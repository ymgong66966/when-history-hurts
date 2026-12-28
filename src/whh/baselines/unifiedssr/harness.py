"""Glue between the JDsearch adapter (`data.py`/`sequence.py`) and the
vendored UnifiedSSR / UnifiedSSR+ source (`vendor_loader.py`), for:

- Training: reuses the vendored `pretrain.run_epoch` unchanged, fed
  `batch.collate_pretrain` batches (see `sequence.py`'s docstring for
  why `collate_pretrain`'s single-step-holdout shape fits this
  baseline's per-session sequences better than `collate_train`'s
  reserve-the-last-3-steps scheme, which assumes one long
  continuous per-user log -- ARMS.md section 1, flagged `possible`).
- Protocol A (the paper's own "1 pos + `test_num_neg` neg" eval, HR@k /
  NDCG@k): reuses the vendored `metrics.evaluate_product` unchanged,
  fed `batch.collate_test` batches. `args.test_neg` toggles the exact
  behavior this task is investigating: `True` ranks only the sampled
  negatives (`test_num_neg`, confirmed 99 in both vendored parsers --
  the task's "1 pos + 99 neg"), `False` ranks against the entire
  product catalog.
- Protocol B (JDsearch's own official eval: candidate set <=200 from
  `candidate_item_ids`/`candidate_labels`, MRR@200/P@1/NDCG@10, same
  convention as `baselines/prodsearch`): a custom single-example scorer
  (`score_candidates_b`), since the vendored `evaluate_product` assumes
  one fixed-size candidate tensor per batch (`test_num_neg`+1 columns)
  and JDsearch's own candidate sets vary in size per session. This
  path does **not** apply the intra/inter sub-sequence correlation
  adjustment `evaluate_product` applies when `args.corr_factor > 0`
  (ARMS.md section 4, flagged `possible` -- only affects Protocol B's
  absolute numbers, not the Protocol A test_neg ablation, which is
  this task's primary question).
"""
from __future__ import annotations

import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Example, is_positive
from .vendor_loader import VendorModules, load_vendor

# Confirmed from both vendored utils/parser.py: id 0 is the padding id,
# and UnifiedSSR's own term embedding reserves t_vocab/t_vocab+1 as
# eos/bos (orig only; the '+' variant's q_embed has no such reservation,
# see vendor_plus/model.py).
PADDING_VALUE = 0


@dataclass
class VocabSizes:
    user_vocab: int
    product_vocab: int
    term_vocab: int  # UnifiedSSR (orig): term_vocab + 2 (bos/eos) is applied internally by model.py
    query_vocab: int  # UnifiedSSR+: distinct-query-id vocab, see sequence.build_query_vocab


def build_args(repo: str, vocab: VocabSizes, overrides: dict | None = None) -> SimpleNamespace:
    """Hyperparameters: each vendored repo's own `utils/parser.py`
    defaults (ARMS.md section 4 records them as `confirmed` -- read
    directly off the vendored file, not guessed), except `corr_factor`
    which this harness defaults to 0 (see module docstring) and
    `save_dir`, which is always a fresh tmp dir.
    """
    save_dir = tempfile.mkdtemp(prefix=f"unifiedssr_{repo}_")
    if repo == "ussr":
        defaults = dict(
            emb_size=32, hid_size=None, sub_seq_num=2, enc_num_layer=2, num_head=4, dropout=0.5,
            train_num_neg=4, test_num_neg=99, test_neg=True, k_list=[5, 10],
            opt_factor=1, opt_warmup=4000, corr_factor=0.0,
        )
    elif repo == "ussr_plus":
        defaults = dict(
            emb_size=112, hid_size=None, sub_seq_num=1, enc_num_layer=1, num_head=4, dropout=0.5,
            train_num_neg=4, test_num_neg=99, test_neg=False, k_list=[5, 10],
            opt_factor=1, opt_warmup=4000, corr_factor=0.0,
        )
    else:
        raise ValueError(f"unknown repo {repo!r}")

    args = SimpleNamespace(
        padding_value=PADDING_VALUE,
        user_vocab=vocab.user_vocab,
        product_vocab=vocab.product_vocab,
        term_vocab=vocab.term_vocab,
        query_vocab=vocab.query_vocab,
        tasks=["search"],
        save_dir=save_dir,
        print_every=10_000,  # quiet by default; --smoke/cli can lower this
        save_every=10_000,  # avoid writing checkpoints every epoch during smoke
        **defaults,
    )
    if overrides:
        for k, v in overrides.items():
            setattr(args, k, v)
    return args


def get_model(vm: VendorModules, args: SimpleNamespace, device: str):
    model = vm.model.get_model(args)
    model.to(device)
    for p in model.parameters():
        if p.dim() > 1:
            torch.nn.init.xavier_uniform_(p)
    model.seq_partition.reset_offset()
    return model


# Every vocab-sized embedding table this baseline's two vendored models have
# (`u_embed`/`p_embed` in both; `q_t_embed` in unifiedssr, `q_embed` in
# unifiedssr+). Checked directly against both vendored model.py files: the
# ONLY place any of them is ever read as a dense full matrix (`.lut.weight`,
# for scoring against the *entire* catalog) is `next_product_predict`/
# `next_product_search`'s p_pred-is-None branch -- and that branch is eval
# -only (invoked under `torch.no_grad()` by `metrics.evaluate_product`'s
# test_neg=False path), never by training's forward (`*_loss` methods, which
# only ever index these tables with a handful of sampled ids per step). So
# every one of them can run with sparse gradients during training with no
# behavior change, and real-data product_vocab alone (9.28M here) makes
# p_embed's dense Adam state (~88% of 1.18B total params) the dominant cause
# of the L4 OOM in optimizer.step() -- switching it (and the other, cheaper
# tables, for the same reason) to sparse=True + SparseAdam means Adam only
# keeps exp_avg/exp_avg_sq for the rows a step actually touched, not all
# ~9.28M rows every step.
_SPARSE_EMBEDDING_ATTRS = ("p_embed", "u_embed", "q_embed", "q_t_embed")


def _enable_sparse_embeddings(model) -> list[torch.nn.Parameter]:
    sparse_params = []
    for attr in _SPARSE_EMBEDDING_ATTRS:
        emb = getattr(model, attr, None)
        if emb is not None:
            emb.lut.sparse = True  # read fresh by nn.Embedding.forward() on every call
            sparse_params.append(emb.lut.weight)
    return sparse_params


class _CompositeOptimizer:
    """Presents the single torch-optimizer-like interface (`.param_groups`,
    `.step()`, `.zero_grad()`) the vendored `NoamOpt`/`pretrain.run_epoch`
    drive (`optimizer.optimizer.zero_grad()`; `NoamOpt.step()` writes `lr`
    into every entry of `.param_groups` then calls `.step()`) over two real
    optimizers -- a dense `Adam` for everything else and a `SparseAdam` for
    the sparse-gradient embedding tables above. A single torch Optimizer
    instance can't mix sparse and dense gradients (`SparseAdam` raises on a
    dense grad, `Adam`'s default implementation does not accept a sparse
    one), so this just fans `step()`/`zero_grad()` out to both.
    """

    def __init__(self, *optimizers):
        self._optimizers = [opt for opt in optimizers if opt is not None]
        self.param_groups = [pg for opt in self._optimizers for pg in opt.param_groups]

    def step(self):
        for opt in self._optimizers:
            opt.step()

    def zero_grad(self):
        for opt in self._optimizers:
            opt.zero_grad()


def save_checkpoint(
    path: Path, model, dense_optimizer, sparse_optimizer, noam_opt, epoch: int
) -> None:
    """Saves everything `load_checkpoint` needs to resume training with a
    continuous NoamOpt warmup/decay schedule: model weights, both real
    optimizers' own state (`dense_optimizer`/`sparse_optimizer` -- vendored
    `NoamOpt` only wraps them for the `lr` schedule, it has no state of its
    own worth saving besides `_step`/`_rate`), and the NoamOpt step/rate
    themselves (resuming at `_step=0` would restart the warmup from
    scratch, silently changing the training's own LR curve).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "dense_optimizer_state_dict": dense_optimizer.state_dict(),
            "sparse_optimizer_state_dict": sparse_optimizer.state_dict() if sparse_optimizer is not None else None,
            "noam_step": noam_opt._step,
            "noam_rate": noam_opt._rate,
        },
        path,
    )


def load_checkpoint(path: Path, model, dense_optimizer, sparse_optimizer, noam_opt, device: str) -> int:
    """Loads model/optimizer/NoamOpt state from `path` into the given
    (already-constructed, same-architecture) objects, in place. Returns
    the epoch the checkpoint was saved after -- the caller resumes at
    that epoch + 1, not epoch 1.
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    dense_optimizer.load_state_dict(ckpt["dense_optimizer_state_dict"])
    if sparse_optimizer is not None and ckpt.get("sparse_optimizer_state_dict") is not None:
        sparse_optimizer.load_state_dict(ckpt["sparse_optimizer_state_dict"])
    noam_opt._step = ckpt["noam_step"]
    noam_opt._rate = ckpt["noam_rate"]
    return ckpt["epoch"]


def train_model(
    vm: VendorModules,
    records: list[dict],
    args: SimpleNamespace,
    num_epoch: int,
    batch_size: int,
    device: str,
    seed: int = 0,
    checkpoint_dir: Path | None = None,
    resume_from: Path | None = None,
    on_epoch_end: Callable[[object, int], None] | None = None,
):
    """One epoch == one pass over `records` via vendored
    `pretrain.run_epoch`, using `batch.collate_pretrain` (see module
    docstring for why).

    If `checkpoint_dir` is given, a checkpoint (model + both real
    optimizers' state + NoamOpt's step/rate) is saved to
    `checkpoint_dir/epoch_<N>.pt` after every epoch `N`, and
    `on_epoch_end(model, N)` (if given) is called right after -- the
    caller uses this to run eval and refresh `--rank_output`/
    `--metrics_output` with that epoch's results, instead of waiting
    for the full `num_epoch` run to finish.

    If `resume_from` is given (a path written by a previous
    `checkpoint_dir` run), model/optimizer/NoamOpt state is restored
    from it before training starts, and the epoch loop below starts at
    `checkpoint_epoch + 1` instead of 1 -- the NoamOpt step count comes
    along with it, so the warmup/decay schedule stays continuous across
    the resume instead of restarting from step 0.
    """
    torch.manual_seed(seed)
    model = get_model(vm, args, device)

    total_params = sum(p.numel() for p in model.parameters())
    # params + grad + Adam's exp_avg + exp_avg_sq, fp32 -- the steady-state
    # resident memory optimizer.step() runs against (excludes activations
    # and any transient per-step allocator spike, e.g. foreach's temp buffer).
    sparse_params = _enable_sparse_embeddings(model)
    sparse_param_ids = {id(p) for p in sparse_params}
    dense_params = [p for p in model.parameters() if id(p) not in sparse_param_ids]
    sparse_numel = sum(p.numel() for p in sparse_params)
    # params + grad + Adam's exp_avg + exp_avg_sq, fp32. Dense params pay this in
    # full every step; sparse (embedding) params only pay it for the rows a step
    # actually touches -- the "dense_full" figure is what the old all-dense Adam
    # would have needed (and what OOM'd), kept here only as a point of comparison.
    est_resident_gb_dense_only = sum(p.numel() for p in dense_params) * 4 * 4 / 1e9
    est_resident_gb_dense_full = total_params * 4 * 4 / 1e9
    print(
        f"[train_model] emb_size={args.emb_size} vocab(user={args.user_vocab}, "
        f"product={args.product_vocab}, term={args.term_vocab}, query={args.query_vocab}) "
        f"total_params={total_params:,} sparse_params={sparse_numel:,} "
        f"est_resident_mem(dense remainder only)~={est_resident_gb_dense_only:.2f}GB "
        f"est_resident_mem(if all dense, old behavior)~={est_resident_gb_dense_full:.2f}GB",
        file=sys.stderr, flush=True,
    )

    batch_sampler = vm.batch.BatchSampler(records, batch_size)
    data_loader = DataLoader(
        records, batch_sampler=batch_sampler, collate_fn=lambda x: vm.batch.collate_pretrain(x, args)
    )
    batch_num = max(len(data_loader), 1)

    dense_optimizer = torch.optim.Adam(dense_params, lr=0, betas=(0.9, 0.98), eps=1e-9, foreach=False)
    sparse_optimizer = (
        # SparseAdam validates lr>0 at construction (unlike Adam, which accepts the
        # placeholder lr=0 above) -- NoamOpt overwrites every param_group's 'lr'
        # before each real step anyway, so this value itself is never used.
        torch.optim.SparseAdam(sparse_params, lr=1e-9, betas=(0.9, 0.98), eps=1e-9) if sparse_params else None
    )
    optimizer = vm.optimizer.NoamOpt(
        args.emb_size, args.opt_factor, args.opt_warmup,
        _CompositeOptimizer(dense_optimizer, sparse_optimizer),
    )

    start_epoch = 1
    if resume_from is not None:
        last_done_epoch = load_checkpoint(resume_from, model, dense_optimizer, sparse_optimizer, optimizer, device)
        start_epoch = last_done_epoch + 1
        print(
            f"[train_model] resumed from {resume_from}: last completed epoch={last_done_epoch} "
            f"noam_step={optimizer._step} -- continuing at epoch={start_epoch}",
            file=sys.stderr, flush=True,
        )
        if start_epoch > num_epoch:
            print(
                f"[train_model] checkpoint's epoch={last_done_epoch} already >= --num_epoch={num_epoch}; "
                "nothing left to train this invocation",
                file=sys.stderr, flush=True,
            )

    start = time.time()
    steps = 0
    for epoch_idx in range(start_epoch, num_epoch + 1):
        vm.pretrain.run_epoch(args, model, data_loader, optimizer, epoch_idx, batch_num, device)
        steps += batch_num
        if checkpoint_dir is not None:
            ckpt_path = checkpoint_dir / f"epoch_{epoch_idx}.pt"
            save_checkpoint(ckpt_path, model, dense_optimizer, sparse_optimizer, optimizer, epoch_idx)
            print(f"[train_model] saved checkpoint {ckpt_path}", file=sys.stderr, flush=True)
        if on_epoch_end is not None:
            on_epoch_end(model, epoch_idx)
    elapsed = time.time() - start

    if start_epoch > num_epoch and on_epoch_end is not None:
        # Checkpoint was already past --num_epoch (e.g. re-running the same
        # --num_epoch after a resume that already covered it) -- still give
        # the caller one on_epoch_end call so eval/rank_output/metrics_output
        # reflect the checkpoint's model instead of being left empty.
        on_epoch_end(model, start_epoch - 1)

    return {
        "model": model,
        "epochs": num_epoch,
        "start_epoch": start_epoch,
        "steps": steps,
        "sec_per_step": elapsed / max(steps, 1),
    }


def evaluate_protocol_a(
    vm: VendorModules,
    model,
    eval_records: list[dict],
    args: SimpleNamespace,
    test_neg: bool,
    batch_size: int,
    device: str,
) -> dict:
    """Runs the vendored `metrics.evaluate_product` unchanged, with
    `args.test_neg` set to the value under test. Returns HR@k/NDCG@k
    for every k in `args.k_list`.
    """
    local_args = SimpleNamespace(**vars(args))
    local_args.test_neg = test_neg

    n = len(eval_records)
    # Both vendored `model.py:next_product_search`/`next_product_predict`
    # call a bare `.squeeze()` on a [BS, EmbSize] tensor, which collapses
    # the batch dim too when BS==1 -- a pre-existing upstream bug (see
    # `_chunk_no_singletons`'s docstring). A trailing batch of exactly 1
    # record would hit it here too; drop it rather than patch the
    # vendored file (loses at most 1 of `n` eval records).
    last_batch_size = (n % batch_size) or batch_size
    drop_last = last_batch_size == 1

    data_loader = DataLoader(
        eval_records, shuffle=False, batch_size=batch_size, drop_last=drop_last,
        collate_fn=lambda x: vm.batch.collate_test(x, local_args),
    )
    evaluated_n = (n - 1) if drop_last else n
    hits, ndcgs = vm.metrics.evaluate_product(model, data_loader, max(evaluated_n, 1), local_args, device)
    return {
        "test_neg": test_neg,
        "n": evaluated_n,
        "k_list": list(local_args.k_list),
        "hit_at_k": [float(h) for h in hits],
        "ndcg_at_k": [float(n) for n in ndcgs],
    }


def _forward_search(vm: VendorModules, model, inputs: dict):
    """Dispatches `model.forward('search', inputs)` + the matching
    `next_product_search` call, branching on which vendored repo's
    `model.py` is loaded (orig returns a 2-tuple and slices off
    position 0 -- the prepended pad/BOS slot `collate_test`'s 'search'
    branch adds; '+' returns a 3-tuple incl. `q_last` and does not
    slice -- see `vendor/unifiedssr/model.py:forward` vs.
    `vendor/unifiedssr_plus/model.py:forward`, and each repo's own
    `metrics.py:evaluate_product`'s 'search' branch, which this
    mirrors).
    """
    out = model.forward("search", inputs)
    if vm.repo == "ussr":
        p_out, q_out = out
        p_out, q_out = p_out[:, 1:, :], q_out[:, 1:, :]
        return lambda p_pred=None: model.next_product_search(p_out, q_out, inputs["pid_last_idx"], p_pred)
    else:  # ussr_plus
        p_out, q_out, q_last = out
        return lambda p_pred=None: model.next_product_search(p_out, q_out, q_last, inputs["pid_last_idx"], p_pred)


def _to_device(value, device: str):
    """Moves a `collate_test`/`collate_pretrain` batch value to `device`,
    recursing into (possibly nested) lists. `unifiedssr` (orig)'s 'search'
    batches carry `qrys_in` as `list[list[Tensor]]` (variable-length
    per-step query-term tensors, never padded into one tensor -- see
    `vendor/unifiedssr/batch.py:collate_test`'s 'search' branch), which a
    flat `.to(device) if torch.is_tensor(...) else ...` check silently
    leaves on CPU (a plain Python list has no `.to()`), since the training
    path's own vendored device transfer (`pretrain.run_epoch`) already
    handles exactly this nested-list case. `unifiedssr+`'s `qrys_in` is
    already a single padded tensor (`vendor/unifiedssr_plus/batch.py`), so
    this only ever recurses for the orig model's eval path.
    """
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, list):
        return [_to_device(v, device) for v in value]
    return value


def _chunk_no_singletons(items: list, chunk_size: int) -> list[list]:
    """Splits `items` into chunks of `chunk_size`, merging a trailing
    chunk of exactly 1 item into the previous chunk. Needed because
    both vendored `model.py:next_product_search` methods call a bare
    `.squeeze()` (not `.squeeze(1)`) on a `[BS, EmbSize]` tensor --
    at `BS==1` this collapses the batch dim too, corrupting the score
    shape (a genuine pre-existing upstream bug, not something this
    worker's code should silently patch in the vendored files; see
    `vendor/unifiedssr/VENDOR.md`). `score_candidates_b_batch` is
    therefore never called with fewer than 2 records.
    """
    if len(items) <= 1:
        return [items] if items else []
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2] = chunks[-2] + chunks[-1]
        chunks.pop()
    return chunks


def score_candidates_b_batch(
    vm: VendorModules, model, records: list[dict], candidate_lists: list[list[int]], args, device: str
) -> list[np.ndarray]:
    """Protocol B scorer for a batch of >=2 sessions: returns one
    logit array per session, in that session's own
    `candidate_item_ids` order (candidate sets vary in size across
    sessions, so they're padded with product id 0 to a common width
    for the batched `next_product_search` call, then sliced back to
    each session's real candidate count -- the padding entries never
    affect a real candidate's own dot-product score).

    `collate_test`'s 'search' branch unconditionally rejection-samples
    `args.test_num_neg` (99) unique negatives from `[1, args.product_vocab)`
    via its own `neg_sampling` (vendored `batch.py`) -- a result this
    function immediately throws away (`batch["pid_pred"]` is overwritten
    below with this call's own candidate lists). With `product_vocab`
    now dense-remapped to the real distinct item count (see
    `sequence.remap_item_ids`) instead of the old inflated `max(raw
    wid) + 1`, a small eval set (e.g. the synthetic fixture, or any real
    split with <100 distinct items) can have fewer than 99 available
    negatives, which makes that rejection loop mathematically
    unsatisfiable -- it hangs forever. Call `collate_test` with
    `test_num_neg=1` (always satisfiable once `product_vocab >= 3`)
    instead of the real `args.test_num_neg`, since the sampled value is
    never used.
    """
    assert len(records) >= 2, "see _chunk_no_singletons: batch size 1 hits a vendored squeeze() bug"
    model.eval()
    collate_args = SimpleNamespace(**vars(args))
    collate_args.test_num_neg = 1
    task, batch = vm.batch.collate_test(records, collate_args)
    assert task == "search"
    for key in batch:
        batch[key] = _to_device(batch[key], device)

    max_c = max(len(c) for c in candidate_lists)
    padded = [c + [0] * (max_c - len(c)) for c in candidate_lists]
    batch["pid_pred"] = torch.tensor(padded, dtype=torch.long, device=device)

    with torch.no_grad():
        scorer = _forward_search(vm, model, batch)
        logits = scorer(batch["pid_pred"]).cpu().numpy()

    return [logits[i, : len(candidate_lists[i])] for i in range(len(records))]


def mrr_at_k(ranked_ids: list[int], positive_ids: set[int], k: int | None = None) -> float:
    for rank, item_id in enumerate(ranked_ids[:k] if k else ranked_ids, start=1):
        if item_id in positive_ids:
            return 1.0 / rank
    return 0.0


def precision_at_1(ranked_ids: list[int], positive_ids: set[int]) -> float:
    return 1.0 if ranked_ids and ranked_ids[0] in positive_ids else 0.0


def ndcg_at_k(ranked_ids: list[int], relevance: dict[int, float], k: int = 10, binary: bool = True) -> float:
    def gain(rel: float) -> float:
        return (1.0 if rel > 0 else 0.0) if binary else rel

    dcg = 0.0
    for i, item_id in enumerate(ranked_ids[:k], start=1):
        g = gain(relevance.get(item_id, 0.0))
        if g:
            dcg += g / np.log2(i + 1)
    ideal_gains = sorted((gain(r) for r in relevance.values()), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 1) for i, g in enumerate(ideal_gains, start=1) if g)
    return dcg / idcg if idcg > 0 else 0.0


_TIE_BREAK_EPS = 1e-6


def evaluate_protocol_b(
    vm: VendorModules,
    model,
    examples_with_records: list[tuple[Example, dict]],
    args,
    device: str,
    tie_break_seed: int = 0,
    chunk_size: int = 16,
    rank_sink: list | None = None,
) -> list[dict]:
    """One entry per session with >=1 label>0 candidate and >=2
    candidates total -- same filter as `baselines/prodsearch`'s "full"
    eval set (ARMS.md section 2). Scored in chunks via
    `score_candidates_b_batch` (see `_chunk_no_singletons`).

    If `rank_sink` is given, one row per *scored* session (the Benchmark
    rank-parquet schema is per-query, not per-candidate) --
    `{session_id, user_key, rank}`, `rank` 1-indexed and equal to the
    best (lowest) rank among that session's label>0 candidates -- is
    appended to it as a side effect, for callers that want this
    per-query ranking (e.g. a parquet export), without changing this
    function's own return value or the aggregate metrics. Sessions this
    function never sees (filtered out upstream -- no query, no
    query-bearing history, no positive candidate, <2 candidates) are
    not in `rank_sink` at all; the caller reconciles those as "missing"
    against the full session population, since this function only has
    the already-filtered `examples_with_records`.

    Ties are broken by a uniform jitter in [-`_TIE_BREAK_EPS`,
    `_TIE_BREAK_EPS`) from `numpy.random.default_rng(tie_break_seed +
    i)` (`i` = this session's 0-based index in this call's iteration
    order), added to the raw score before the descending sort that
    produces `rank`.
    """
    usable = []
    for ex, record in examples_with_records:
        positive_ids = {item_id for item_id, label in zip(ex.candidate_item_ids, ex.labels) if is_positive(label)}
        if positive_ids and len(ex.candidate_item_ids) >= 2:
            usable.append((ex, record, positive_ids))

    out = []
    i = 0
    for chunk in _chunk_no_singletons(usable, chunk_size):
        records = [record for _, record, _ in chunk]
        candidate_lists = [ex.candidate_item_ids for ex, _, _ in chunk]
        score_rows = score_candidates_b_batch(vm, model, records, candidate_lists, args, device)

        for (ex, _, positive_ids), scores in zip(chunk, score_rows):
            jitter = np.random.default_rng(tie_break_seed + i).uniform(-_TIE_BREAK_EPS, _TIE_BREAK_EPS, size=scores.shape)
            order = np.argsort(-(scores + jitter))
            ranked = [ex.candidate_item_ids[j] for j in order]
            relevance = dict(zip(ex.candidate_item_ids, ex.labels))
            out.append(
                {
                    "user_key": ex.user_key,
                    "mrr": mrr_at_k(ranked, positive_ids, k=200),
                    "p1": precision_at_1(ranked, positive_ids),
                    "ndcg10": ndcg_at_k(ranked, relevance, k=10, binary=True),
                }
            )
            if rank_sink is not None:
                ranks = np.empty_like(order)
                ranks[order] = np.arange(1, len(order) + 1)
                best_rank = min(int(ranks[j]) for j, lbl in enumerate(ex.labels) if is_positive(lbl))
                rank_sink.append(
                    {
                        "session_id": ex.session_id,
                        "user_key": ex.user_key,
                        "rank": best_rank,
                    }
                )
            i += 1
    return out


def aggregate_b(metrics: list[dict]) -> dict:
    if not metrics:
        return {"n": 0, "mrr": None, "p1": None, "ndcg10": None}
    return {
        "n": len(metrics),
        "mrr": float(np.mean([m["mrr"] for m in metrics])),
        "p1": float(np.mean([m["p1"] for m in metrics])),
        "ndcg10": float(np.mean([m["ndcg10"] for m in metrics])),
    }


def paired_bootstrap_by_user(
    metrics_a: list[dict], metrics_b: list[dict], metric: str = "mrr", n_boot: int = 1000, seed: int = 0
) -> dict:
    by_user_a: dict = {}
    for m in metrics_a:
        by_user_a.setdefault(m["user_key"], []).append(m[metric])
    by_user_b: dict = {}
    for m in metrics_b:
        by_user_b.setdefault(m["user_key"], []).append(m[metric])

    users = sorted(set(by_user_a) & set(by_user_b))
    if not users:
        return {"users": 0, "delta": None, "ci95": None}

    user_mean_a = np.array([np.mean(by_user_a[u]) for u in users])
    user_mean_b = np.array([np.mean(by_user_b[u]) for u in users])
    observed_delta = float((user_mean_a - user_mean_b).mean())

    rng = np.random.default_rng(seed)
    n = len(users)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[i] = (user_mean_a[idx] - user_mean_b[idx]).mean()

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"users": n, "delta": observed_delta, "ci95": [float(lo), float(hi)]}
