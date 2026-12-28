"""Entrypoint: load data, (optionally) word2vec-init, train, evaluate.

Two training/eval regimes:
  - "full": evaluated on sessions with `release_split == "test"` (the
    whole build, "即全量") and >=1 label>0 candidate, comparable to the
    published MAI/TEM numbers. Trained on a SEPARATE, self-supervised
    set built entirely from history.parquet (`build_training_examples_
    from_history`) -- never from sessions.parquet's own candidates/
    labels. This replaces an earlier version that trained 5 epochs
    directly on the same sessions.parquet rows it then evaluated on
    (train==test); the benchmark caught this 2026-12-22 and signed off
    on this fix (see `data.build_training_examples_from_history`'s and
    `data.assert_no_test_step_leakage`'s docstrings for the exact
    semantics and the hard assertion that guards it).
  - "out_of_user": trained ONLY on sessions whose `user_hash_split ==
    "train"`, evaluated on sessions whose `user_hash_split` is
    `dev`/`test` and has >=1 positive candidate -- true held-out-user
    generalization, comparable to the benchmark's out-of-user
    popularity row (0.3351). Still trains directly on sessions.parquet,
    which is fine here: train/eval sessions differ by user, so there is
    no train==test overlap to begin with.

--smoke runs both regimes on a tiny synthetic fixture (generated on the
fly if --data_dir is not given) for a handful of steps, to prove the
code path works and to produce a wall-clock number to extrapolate
GPU-hour estimates from. It never reports a real metric.
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from whh import config as whh_config

from .data import (
    ITEM_TERM_COLUMNS,
    Example,
    JDsearchTorchDataset,
    assert_no_test_step_leakage,
    build_examples,
    build_training_examples_from_history,
    load_tables,
    remap_term_ids,
    user_split_groups,
)
from .evaluate import aggregate, score_and_evaluate
from .train import TrainConfig, train
from .w2v_init import assert_valid_v2_w2v, build_sentences, train_word2vec

# Published / benchmark reference rows, for the report only -- never
# overwritten by a real run. See ARMS.md section 6.
REFERENCE_ROWS = {
    "benchmark_out_of_user_popularity": {"mrr": 0.3351, "source": "benchmark (reproduced)"},
    "benchmark_in_user_memory_tiebreak_popularity": {"mrr": 0.3942, "source": "benchmark (reproduced)"},
    "benchmark_memory_drop_24h_before_test": {"mrr": 0.3524, "source": "benchmark (reproduced)"},
    "benchmark_memory_only_dedup_same_day": {"mrr": 0.1470, "source": "benchmark (reproduced)"},
    "mai_published": {"mrr": 0.2672, "source": "published (MAI/JDsearch paper)"},
    "tem_published": {"mrr": 0.2229, "source": "published (MAI/JDsearch paper)"},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["zam", "tem"], required=True)
    p.add_argument("--data_dir", type=Path, default=None, help="JDsearch build/v1 directory")
    p.add_argument("--smoke", action="store_true", help="run on a synthetic fixture, few steps only")
    p.add_argument("--eval_mode", choices=["full", "out_of_user", "both"], default="both")
    p.add_argument("--history_limit", type=int, default=50)
    p.add_argument("--embedding_size", type=int, default=128)
    p.add_argument("--num_negatives", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--w2v_init", action="store_true", default=True)
    p.add_argument("--no_w2v_init", dest="w2v_init", action="store_false")
    p.add_argument("--verify_sha256", action="store_true", default=True)
    p.add_argument("--no_verify_sha256", dest="verify_sha256", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--w2v_sample_frac",
        type=float,
        default=1.0,
        help=(
            "Run word2vec init on only this fraction of sentences (a "
            "deterministic head-slice), for a quick timing smoke test "
            "before committing to the full corpus. Default 1.0 = full."
        ),
    )
    p.add_argument(
        "--ranks_out",
        type=str,
        default=None,
        help=(
            "If set, write a per-query rank export (session_id=row_index, "
            "user_key, best_positive_rank, missing) for the 'full' regime to "
            "this parquet path."
        ),
    )
    p.add_argument(
        "--ranks_out_oou",
        type=str,
        default=None,
        help="If set, write a per-query rank export for the 'out_of_user' regime to this parquet path.",
    )
    p.add_argument(
        "--w2v_min_count",
        type=int,
        default=5,
        help=(
            "gensim Word2Vec min_count: drop term ids appearing fewer than "
            "this many times across the whole sentence corpus. 1 (keep "
            "everything) exhausted 48 GiB of RAM at real JDsearch scale "
            "(12.3M sentences); 5 is the default."
        ),
    )
    p.add_argument(
        "--w2v_workers",
        type=int,
        default=4,
        help="gensim Word2Vec workers (lowered from an earlier os.cpu_count()-based 8 after the same exhaustion).",
    )
    p.add_argument(
        "--cache_local",
        type=Path,
        default=None,
        help=(
            "Local path for the pickled precompute cache (term_vocab_size, "
            "item_term_ids, item_vocab_ids, sessions df, full-regime examples/"
            "train_examples). If it exists, load_tables/remap_term_ids/"
            "build_examples/build_training_examples_from_history are all "
            "skipped. If given but missing, computed fresh and written here "
            "(and published to --cache_artifact_dir if also given)."
        ),
    )
    p.add_argument(
        "--cache_artifact_dir",
        type=str,
        default=None,
        help=(
            "Artifact directory used to share the precompute cache between runs "
            "(e.g. ZAM and TEM reading the same build). Read before falling back "
            "to a fresh compute; the fresh result is published here afterwards so "
            "the next run can skip straight to it."
        ),
    )
    p.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=None,
        help="If set, save model.state_dict() + a small metrics json after each epoch, under <checkpoint_dir>/<regime>/.",
    )
    p.add_argument(
        "--checkpoint_artifact_dir",
        type=str,
        default=None,
        help="Artifact directory to also publish each epoch's checkpoint/metrics to (needs --checkpoint_dir too).",
    )
    return p.parse_args(argv)


_CACHE_FILENAME = "prodsearch_precompute_cache_v2.pkl"


def assert_v2_precompute_1indexed(cache: dict, label: str = "") -> None:
    """Hard check that no real term id in the cached tables/examples is 0
    (0 is strictly reserved for padding_idx=0) and min_real_term_id == 1.
    """
    vocab_size = int(cache["term_vocab_size"])
    min_t: int | None = None
    max_t = 0

    def scan_seq(seq_iter) -> None:
        nonlocal min_t, max_t
        for terms in seq_iter:
            if terms is not None and len(terms):
                lo = int(min(terms))
                hi = int(max(terms))
                min_t = lo if min_t is None else min(min_t, lo)
                if hi > max_t:
                    max_t = hi

    items = cache["items"]
    for col in ITEM_TERM_COLUMNS:
        if col in items.columns:
            scan_seq(items[col])
    scan_seq(cache["sessions"]["query_terms"])
    if "query_terms" in cache["history"].columns:
        scan_seq(cache["history"]["query_terms"])
    scan_seq(ex.query_terms for ex in cache["examples"])

    if min_t is not None:
        if min_t != 1:
            raise AssertionError(
                f"{label}expected 1-indexed real term ids (min_real_term_id==1), got min={min_t}"
            )
        if max_t >= vocab_size:
            raise AssertionError(
                f"{label}max_real_term_id={max_t} >= term_vocab_size={vocab_size}"
            )
    print(
        f"{label}verified 1-indexed vocab: min_real_term_id={min_t}, max_real_term_id={max_t}, "
        f"term_vocab_size={vocab_size} (0 reserved strictly for padding).",
        flush=True,
    )


def migrate_v1_jd_precompute_cache(v1_cache: dict) -> dict:
    """Deterministically shift every 0-indexed v1 term id by +1 so real
    terms occupy 1..V and 0 is strictly reserved for padding (`V+1` rows).
    """
    def shift_terms(terms):
        if terms is None or len(terms) == 0:
            return terms
        if isinstance(terms, np.ndarray):
            return terms + 1
        return [int(t) + 1 for t in terms]

    items = v1_cache["items"].copy()
    for col in ITEM_TERM_COLUMNS:
        if col in items.columns:
            items[col] = items[col].map(shift_terms)

    sessions = v1_cache["sessions"].copy()
    sessions["query_terms"] = sessions["query_terms"].map(shift_terms)

    history = v1_cache["history"].copy()
    if "query_terms" in history.columns:
        history["query_terms"] = history["query_terms"].map(shift_terms)

    examples = [
        Example(
            session_id=ex.session_id,
            user_key=ex.user_key,
            query_terms=[int(t) + 1 for t in ex.query_terms],
            history_item_ids=list(ex.history_item_ids),
            candidate_item_ids=list(ex.candidate_item_ids),
            labels=list(ex.labels),
            row_index=ex.row_index,
        )
        for ex in v1_cache["examples"]
    ]

    v2_cache = {
        "term_vocab_size": int(v1_cache["term_vocab_size"]) + 1,
        "items": items,
        "sessions": sessions,
        "history": history,
        "examples": examples,
    }
    assert_v2_precompute_1indexed(v2_cache, label="[migrate_v1_jd] ")
    return v2_cache


def build_item_dicts(items: "pd.DataFrame", need_vocab: bool = True) -> tuple[dict, dict]:
    """item_term_ids (name_terms only -- the item's model representation)
    and item_vocab_ids (name+brand+category -- word2vec sentence-building
    only), built by zipping columns directly rather than
    `items.apply(fn, axis=1)` -- that reconstructs a full pd.Series
    (touching every column) per row just to read 1-6 of them, confirmed
    2026-12-22 as a real bottleneck at real scale (items.parquet has
    millions of rows; benchmarked 2M rows: 24.7s -> 3.8s).

    Deliberately NOT part of the precompute cache (see
    `_load_or_build_precompute`'s docstring): these are plain Python
    dicts with one entry per catalog item (millions, real scale), and
    pickling/unpickling that many small dict/list objects hit the same
    OOM-risk class of problem `build_training_examples_from_history`'s
    caching did. Cheap enough (seconds, after the zip fix) to just
    rebuild from the cached `items` DataFrame every run instead.
    """
    item_term_ids = dict(zip(items["wid"], (list(t or []) for t in items["name_terms"])))
    if not need_vocab:
        return item_term_ids, {}

    vocab_cols = [c for c in ("name_terms", "brand_terms", "cate_terms_1", "cate_terms_2", "cate_terms_3", "cate_terms_4") if c in items.columns]
    item_vocab_ids = {}
    for wid, *term_lists in zip(items["wid"], *(items[c] for c in vocab_cols)):
        merged: list[int] = []
        for terms in term_lists:
            if terms:
                merged.extend(terms)
        item_vocab_ids[wid] = merged

    return item_term_ids, item_vocab_ids


def _load_or_build_precompute(args) -> dict:
    """Returns {"term_vocab_size", "items", "sessions", "history",
    "examples"}, from --cache_local (if it exists), else --cache_artifact_dir (if
    given and found there), else a fresh compute from --data_dir --
    written to --cache_local and uploaded to --cache_artifact_dir afterward either
    way, so a second pod (e.g. the other of ZAM/TEM) never repeats
    load_tables (confirmed ~568s/~9.5min on real data).

    Deliberately does NOT cache `build_training_examples_from_history`'s
    output (9.2M Example objects on real data) or `build_item_dicts`'s
    output (one dict entry per catalog item, also millions): pickling/
    unpickling either pushed a 64Gi pod to within ~7GB of its memory
    limit mid-deserialization (2026-12-22, two separate real runs --
    the first caught train_examples_full, fixing that alone still left
    item_term_ids/item_vocab_ids in the cache and the SAME near-OOM
    recurred on the very next run). Now that both builders are fast on
    real data (~87s and a few seconds respectively, after their own
    fixes), the cache holds only compact, columnar DataFrames
    (`items`/`sessions`/`history`) and `examples` (173,831 objects --
    small enough not to be a problem); `main()` always rebuilds
    `train_examples_full` and the item dicts fresh, cache hit or not.
    """
    if args.cache_local and args.cache_local.exists():
        print(f"[{args.model}] loading precompute cache from local {args.cache_local} ...", flush=True)
        with open(args.cache_local, "rb") as f:
            cache = pickle.load(f)
        assert_v2_precompute_1indexed(cache, label=f"[{args.model}] ")
        return cache

    if args.cache_local and args.cache_artifact_dir:
        artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{_CACHE_FILENAME}"
        print(f"[{args.model}] no local cache; trying {artifact_path} ...", flush=True)
        args.cache_local.parent.mkdir(parents=True, exist_ok=True)
        if whh_config.try_publish_artifact(artifact_path, str(args.cache_local)):
            print(f"[{args.model}] downloaded precompute cache from {artifact_path}.", flush=True)
            with open(args.cache_local, "rb") as f:
                cache = pickle.load(f)
            assert_v2_precompute_1indexed(cache, label=f"[{args.model}] ")
            return cache
        print(f"[{args.model}] no cache at {artifact_path} yet; computing fresh.", flush=True)

    print(f"[{args.model}] loading tables from {args.data_dir} (verify_sha256={args.verify_sha256}) ...", flush=True)
    load_start = time.time()
    tables = load_tables(args.data_dir, verify=args.verify_sha256)
    raw_term_vocab_size = tables.term_vocab_size
    remap_term_ids(tables)
    print(
        f"[{args.model}] tables loaded in {time.time() - load_start:.1f}s; remapped term ids: "
        f"raw max_term+1={raw_term_vocab_size} -> {tables.term_vocab_size} distinct terms; "
        f"building examples (history_limit={args.history_limit}) ...",
        flush=True,
    )
    examples = build_examples(tables, history_limit=args.history_limit)
    print(f"[{args.model}] built {len(examples)} examples.", flush=True)

    cache = {
        "term_vocab_size": tables.term_vocab_size,
        "items": tables.items,
        "sessions": tables.sessions,
        "history": tables.history,
        "examples": examples,
    }
    assert_v2_precompute_1indexed(cache, label=f"[{args.model}] ")

    if args.cache_local:
        args.cache_local.parent.mkdir(parents=True, exist_ok=True)
        with open(args.cache_local, "wb") as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[{args.model}] wrote precompute cache to {args.cache_local}.", flush=True)
        if args.cache_artifact_dir:
            artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{_CACHE_FILENAME}"
            whh_config.publish_artifact(args.cache_local, artifact_path)
            print(f"[{args.model}] published precompute cache to {artifact_path}.", flush=True)

    return cache


def _write_ranks(ranks_df, dest: str, label: str) -> None:
    out_path = Path(dest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ranks_df.to_parquet(out_path, index=False)
    print(f"[{label}] wrote {len(ranks_df)} rank rows to {out_path}", flush=True)


def _load_or_build_w2v(args, name: str, train_examples: list[Example], item_vocab_ids: dict, vocab_size: int):
    """Word2vec init is pure preprocessing of the data, independent of
    which model (ZAM/TEM) consumes it -- cached by regime/vocab_size/
    embedding_size/min_count/seed (not by --model), so ZAM computes it
    once and TEM (or a rerun) loads the same cached [vocab_size, dim]
    matrix in O(seconds) instead of repeating gensim training (RL
    direction 2026-12-22, to stop paying for it 2-4x per real run).
    Shares --cache_local's directory and --cache_artifact_dir's prefix with the
    precompute cache.
    """
    cache_key = f"w2v_v2_{name}_v{vocab_size}_dim{args.embedding_size}_mc{args.w2v_min_count}_seed{args.seed}.npy"
    local_path = (args.cache_local.parent / cache_key) if args.cache_local else None

    if local_path and local_path.exists():
        print(f"[{args.model}/{name}] loading cached w2v matrix from {local_path} ...", flush=True)
        emb = torch.from_numpy(np.load(local_path))
        assert_valid_v2_w2v(emb, vocab_size, label=f"[{args.model}/{name}] ")
        print(f"[{args.model}/{name}] verified w2v[0]==0 and w2v[1]!=0 (shape={tuple(emb.shape)}).", flush=True)
        return emb

    if local_path and args.cache_artifact_dir:
        artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{cache_key}"
        if whh_config.try_publish_artifact(artifact_path, str(local_path)):
            print(f"[{args.model}/{name}] downloaded cached w2v matrix from {artifact_path}.", flush=True)
            emb = torch.from_numpy(np.load(local_path))
            assert_valid_v2_w2v(emb, vocab_size, label=f"[{args.model}/{name}] ")
            print(f"[{args.model}/{name}] verified w2v[0]==0 and w2v[1]!=0 (shape={tuple(emb.shape)}).", flush=True)
            return emb
        print(f"[{args.model}/{name}] no w2v cache at {artifact_path} yet; training fresh.", flush=True)

    print(f"[{args.model}/{name}] building word2vec sentences ...", flush=True)
    query_sentences = [ex.query_terms for ex in train_examples]
    # word2vec sentences draw from the richer per-item vocabulary
    # (name+brand+category terms), not from item_term_ids (which is
    # name_terms-only, the item's model representation) -- see
    # data.item_vocab_terms.
    sentences = build_sentences(item_vocab_ids, query_sentences)
    print(f"[{args.model}/{name}] word2vec pretraining on {len(sentences)} sentences ...", flush=True)
    pretrained = train_word2vec(
        sentences,
        vocab_size=vocab_size,
        dim=args.embedding_size,
        epochs=1 if args.smoke else 3,
        seed=args.seed,
        sample_frac=args.w2v_sample_frac,
        min_count=args.w2v_min_count,
        workers=args.w2v_workers,
    )
    assert_valid_v2_w2v(pretrained, vocab_size, label=f"[{args.model}/{name}] ")
    print(f"[{args.model}/{name}] word2vec pretraining done; verified w2v[0]==0 and w2v[1]!=0.", flush=True)

    if local_path:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(local_path, pretrained.numpy())
        print(f"[{args.model}/{name}] wrote w2v matrix cache to {local_path}.", flush=True)
        if args.cache_artifact_dir:
            artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{cache_key}"
            whh_config.publish_artifact(str(local_path), artifact_path, check=True)
            print(f"[{args.model}/{name}] uploaded w2v matrix cache to {artifact_path}.", flush=True)

    return pretrained


def build_out_of_user_splits(
    sessions: "pd.DataFrame",
    history: "pd.DataFrame",
    examples: list[Example],
    history_limit: int = 50,
    seed: int = 0,
) -> tuple[list[Example], list[Example]]:
    """Build out-of-user train/eval splits:
      - train_examples: self-supervised examples built strictly from the 80%
        train users' `history.parquet` rows (~7.39M examples at real scale,
        matching `full`'s history-only training regime without touching any
        held-out dev/test user row);
      - eval_examples: `sessions.parquet` test-query examples for the 20%
        held-out (`dev` | `test`) users.
    """
    groups = user_split_groups(sessions, seed=seed)
    train_users = set(groups["train"])
    held_users = set(groups["dev"]) | set(groups["test"])
    overlap_users = train_users & held_users
    if overlap_users:
        raise AssertionError(
            f"out_of_user leakage: {len(overlap_users)} users are in both the train and "
            f"held-out (dev/test) groups, e.g. {list(overlap_users)[:5]}."
        )

    sid_to_user = dict(zip(sessions["session_id"], sessions["user_key"]))
    train_sids = {sid for sid, u in sid_to_user.items() if u in train_users}
    held_sids = {sid for sid, u in sid_to_user.items() if u in held_users}
    if train_sids & held_sids:
        raise AssertionError("out_of_user leakage: train_sids and held_sids overlap")

    train_history = history[history["session_id"].isin(train_sids)]
    if set(train_history["session_id"]) & held_sids:
        raise AssertionError("out_of_user leakage: train_history contains held-out session_ids")

    train_examples_oou = build_training_examples_from_history(train_history, history_limit=history_limit)
    assert_no_test_step_leakage(train_examples_oou, train_history)
    leaked_users = {sid_to_user.get(ex.session_id) for ex in train_examples_oou} & held_users
    if leaked_users:
        raise AssertionError(f"out_of_user leakage: train_examples contain held-out users {list(leaked_users)[:5]}")

    eval_examples_oou = [ex for ex in examples if ex.user_key in held_users]
    return train_examples_oou, eval_examples_oou


def _run_regime(
    name: str,
    train_examples: list[Example],
    eval_examples: list[Example],
    item_term_ids: dict,
    item_vocab_ids: dict,
    vocab_size: int,
    args,
) -> dict:
    train_n_examples = len(train_examples)
    dataset = JDsearchTorchDataset(
        train_examples,
        item_term_ids,
        vocab_size,
        history_limit=args.history_limit,
        num_negatives=args.num_negatives,
        seed=args.seed,
    )

    pretrained = None
    if args.w2v_init:
        pretrained = _load_or_build_w2v(args, name, train_examples, item_vocab_ids, vocab_size)

    del train_examples
    gc.collect()

    config = TrainConfig(
        model_name=args.model,
        embedding_size=args.embedding_size,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        max_steps=args.max_steps,
        checkpoint_dir=(args.checkpoint_dir / name) if args.checkpoint_dir else None,
        checkpoint_artifact_prefix=(f"{args.checkpoint_artifact_dir.rstrip('/')}/{name}" if args.checkpoint_artifact_dir else None),
    )
    print(f"[{args.model}/{name}] train_examples={train_n_examples} eval_examples={len(eval_examples)}", flush=True)
    result = train(dataset, vocab_size, config, pretrained_term_emb=pretrained, log_prefix=f"[{args.model}/{name}] ")
    del dataset
    gc.collect()

    print(
        f"[{args.model}/{name}] training done in {result['elapsed_sec']:.1f}s on "
        f"device={result['device']}, starting eval ...",
        flush=True,
    )
    ranks_dest = None
    if name == "full" and args.ranks_out:
        ranks_dest = args.ranks_out
    elif name == "out_of_user" and getattr(args, "ranks_out_oou", None):
        ranks_dest = args.ranks_out_oou
    want_ranks = bool(ranks_dest)
    eval_start = time.time()
    metrics, ranks_df = score_and_evaluate(
        result["model"],
        eval_examples,
        item_term_ids,
        history_limit=args.history_limit,
        device=result["device"],
        tie_break_seed=args.seed,
        want_ranks=want_ranks,
    )
    eval_elapsed = time.time() - eval_start

    if want_ranks and ranks_dest:
        print(f"[{args.model}/{name}] exporting per-session ranks to {ranks_dest} ...", flush=True)
        _write_ranks(ranks_df, ranks_dest, label=f"{args.model}/{name}")

    return {
        "regime": name,
        "train_n_examples": train_n_examples,
        "train_steps": result["steps"],
        "train_sec_per_step": result["sec_per_step"],
        "final_loss": result["final_loss"],
        "eval_sec": eval_elapsed,
        "metrics": aggregate(metrics),
    }


def main(argv=None) -> dict:
    args = parse_args(argv)

    if args.smoke:
        args.max_steps = args.max_steps or 20
        tmp = tempfile.mkdtemp(prefix="prodsearch_smoke_")
        from whh.baselines.prodsearch.fixtures.make_fixture import make as make_fixture

        make_fixture(Path(tmp), seed=args.seed)
        args.data_dir = Path(tmp)
        args.verify_sha256 = False
        print(f"[smoke] synthetic fixture written to {tmp} -- not real data", file=sys.stderr)

    if args.data_dir is None:
        raise SystemExit("--data_dir is required unless --smoke is set")

    cache = _load_or_build_precompute(args)
    term_vocab_size = cache["term_vocab_size"]

    regimes_needed = ["full", "out_of_user"] if args.eval_mode == "both" else [args.eval_mode]
    need_vocab = bool(args.w2v_init)
    if need_vocab and args.cache_local:
        all_cached = True
        args.cache_local.parent.mkdir(parents=True, exist_ok=True)
        for rname in regimes_needed:
            ckey = f"w2v_v2_{rname}_v{term_vocab_size}_dim{args.embedding_size}_mc{args.w2v_min_count}_seed{args.seed}.npy"
            lpath = args.cache_local.parent / ckey
            if not lpath.exists() and args.cache_artifact_dir:
                spath = f"{args.cache_artifact_dir.rstrip('/')}/{ckey}"
                if whh_config.try_publish_artifact(spath, str(lpath)):
                    print(f"[{args.model}/{rname}] prefetched cached w2v matrix from {spath}.", flush=True)
            if not lpath.exists():
                all_cached = False
        if all_cached:
            need_vocab = False

    item_term_ids, item_vocab_ids = build_item_dicts(cache.pop("items"), need_vocab=need_vocab)
    sessions = cache.pop("sessions")
    examples = cache.pop("examples")
    history = cache.pop("history")
    del cache
    gc.collect()

    report = {"model": args.model, "smoke": args.smoke, "regimes": {}}

    history_oou = None
    if args.eval_mode in ("out_of_user", "both"):
        groups_pre = user_split_groups(sessions, seed=args.seed)
        train_users_pre = set(groups_pre["train"])
        sid_to_user_pre = dict(zip(sessions["session_id"], sessions["user_key"]))
        train_sids_pre = {sid for sid, u in sid_to_user_pre.items() if u in train_users_pre}
        history_oou = history[history["session_id"].isin(train_sids_pre)][
            ["session_id", "event_rank", "item_wid", "query_terms"]
        ].copy()

    if args.eval_mode in ("full", "both"):
        build_start = time.time()
        train_examples_full = build_training_examples_from_history(history, history_limit=args.history_limit)
        print(
            f"[{args.model}/full] built {len(train_examples_full)} self-supervised training "
            f"examples from history.parquet only in {time.time() - build_start:.1f}s "
            "(sessions.parquet untouched for training; rebuilt fresh every run, not cached -- "
            "see _load_or_build_precompute's docstring).",
            flush=True,
        )
        assert_no_test_step_leakage(train_examples_full, history)
        print(f"[{args.model}/full] assert_no_test_step_leakage passed.", flush=True)
        del history
        gc.collect()
        report["regimes"]["full"] = _run_regime(
            "full", train_examples_full, examples, item_term_ids, item_vocab_ids, term_vocab_size, args
        )
        del train_examples_full
        gc.collect()
    else:
        del history
        gc.collect()

    if args.eval_mode in ("out_of_user", "both"):
        assert history_oou is not None
        oou_start = time.time()
        train_examples_oou, eval_examples_oou = build_out_of_user_splits(
            sessions, history_oou, examples, history_limit=args.history_limit, seed=args.seed
        )
        print(
            f"[{args.model}/out_of_user] built {len(train_examples_oou)} self-supervised training "
            f"examples from 80% train-users' history.parquet in {time.time() - oou_start:.1f}s "
            f"(train_users & held_users == set() and assert_no_test_step_leakage passed; "
            f"eval_examples={len(eval_examples_oou)}).",
            flush=True,
        )
        del history_oou
        gc.collect()
        report["regimes"]["out_of_user"] = _run_regime(
            "out_of_user", train_examples_oou, eval_examples_oou, item_term_ids, item_vocab_ids,
            term_vocab_size, args,
        )
        del train_examples_oou
        gc.collect()

    report["reference_rows"] = REFERENCE_ROWS
    if args.smoke:
        report["note"] = "SMOKE RUN on synthetic fixture data -- not a real result"

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
