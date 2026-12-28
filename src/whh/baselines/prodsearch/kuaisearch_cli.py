"""Entrypoint for KuaiSearch build/v1.1: tokenize+word2vec-init, train, evaluate.

Single regime (no JDsearch-style "full" vs "out_of_user" split): trains
directly on `part=="train"` sessions, evaluates on the confirmed
19,790-distinct-session `part=="test"` & `row_type=="purchase"`
population (see `kuaisearch_data`'s module docstring) -- KuaiSearch
build/v1.1 already ships its own strictly time-isolated train/test
split, so there is no separate held-out-user regime to add on top.

Reuses JDsearch's model-agnostic pieces as-is: `data.JDsearchTorchDataset`
(packs the (now KuaiSearch-specific) item/example data into the same
compact numpy matrices), `train.train`/`TrainConfig` (same training
loop, checkpointing), `evaluate.score_and_evaluate` (same batched-GPU
scoring), and `cli._write_ranks` (same rank-export writer). Only the
*data* side (tokenization, vocab, train/eval example construction) is
KuaiSearch-specific, in `kuaisearch_data.py`.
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

from .cli import _write_ranks
from .data import JDsearchTorchDataset
from .evaluate import aggregate, score_and_evaluate
from .kuaisearch_data import (
    CSRWord2VecSentences,
    TermVocab,
    assert_no_session_overlap,
    build_eval_item_term_ids_from_csr,
    build_train_examples,
    build_vocab,
    eval_sessions,
    load_kuaisearch_tables,
    pretokenize_tables_csr,
)
from .train import TrainConfig, train
from .w2v_init import assert_valid_v2_w2v, train_word2vec
from whh import config as whh_config

# Published reference rows, for the report only -- never overwritten
# by a real run.
REFERENCE_ROWS = {
    "mai_published": {"mrr": 0.2672, "source": "published (MAI/JDsearch paper)"},
    "tem_published": {"mrr": 0.2229, "source": "published (MAI/JDsearch paper)"},
}

_CACHE_FILENAME = "kuaisearch_precompute_cache_v2.pkl"


def assert_v2_kuai_csr_1indexed(csr: dict[str, np.ndarray], vocab_size: int, label: str = "") -> None:
    mins = []
    maxs = []
    for k in ("title_indices", "vocab_indices", "query_indices"):
        arr = csr[k]
        if len(arr):
            mins.append(int(arr.min()))
            maxs.append(int(arr.max()))
    if mins:
        min_t = min(mins)
        max_t = max(maxs)
        if min_t != 1:
            raise AssertionError(f"{label}expected 1-indexed CSR tokens (min_real_term_id==1), got min={min_t}")
        if max_t >= vocab_size:
            raise AssertionError(f"{label}CSR max token {max_t} >= vocab_size {vocab_size}")
        print(
            f"{label}verified 1-indexed CSR tokens: min_real_term_id={min_t}, max_real_term_id={max_t}, "
            f"vocab_size={vocab_size} (0 reserved strictly for padding).",
            flush=True,
        )


def migrate_v1_kuai_caches(v1_precompute: dict, v1_csr: dict[str, np.ndarray]) -> tuple[dict, dict[str, np.ndarray]]:
    """Deterministically migrate 0-indexed v1 KuaiSearch precompute + CSR
    caches to 1-indexed v2 (real terms 1..V, 0 reserved for padding).
    """
    w2id_v1 = v1_precompute["word_to_id"]
    if w2id_v1 and min(w2id_v1.values()) != 0:
        raise ValueError(f"expected 0-indexed v1 word_to_id, got min={min(w2id_v1.values())}")
    w2id_v2 = {w: int(idx) + 1 for w, idx in w2id_v1.items()}
    vocab_v2 = TermVocab(word_to_id=w2id_v2)
    v2_precompute = {"tables": v1_precompute["tables"], "word_to_id": w2id_v2}

    v2_csr = {
        "item_keys": v1_csr["item_keys"],
        "title_indptr": v1_csr["title_indptr"],
        "title_indices": v1_csr["title_indices"] + np.int32(1),
        "vocab_indptr": v1_csr["vocab_indptr"],
        "vocab_indices": v1_csr["vocab_indices"] + np.int32(1),
        "session_ids": v1_csr["session_ids"],
        "query_indptr": v1_csr["query_indptr"],
        "query_indices": v1_csr["query_indices"] + np.int32(1),
    }
    assert_v2_kuai_csr_1indexed(v2_csr, vocab_v2.vocab_size, label="[migrate_v1_kuai] ")
    return v2_precompute, v2_csr


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["zam", "tem"], required=True)
    p.add_argument("--data_dir", type=Path, default=None, help="KuaiSearch build/v1.1 directory")
    p.add_argument("--smoke", action="store_true", help="run on a synthetic fixture, few steps only")
    p.add_argument("--history_limit", type=int, default=50)
    p.add_argument("--embedding_size", type=int, default=128)
    p.add_argument("--num_negatives", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1024, help="GPU default (CPU: pass a smaller value)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--w2v_init", action="store_true", default=True)
    p.add_argument("--no_w2v_init", dest="w2v_init", action="store_false")
    p.add_argument("--w2v_min_count", type=int, default=5)
    p.add_argument("--w2v_workers", type=int, default=4)
    p.add_argument("--w2v_sample_frac", type=float, default=1.0)
    p.add_argument("--vocab_min_freq", type=int, default=5)
    p.add_argument(
        "--train_positives",
        choices=["purchase_only", "purchase_and_click"],
        default="purchase_and_click",
        help="Whether clicked-only candidates count as training positives (eval always uses purchases only).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ranks_out", type=str, default=None)
    p.add_argument("--cache_local", type=Path, default=None)
    p.add_argument("--cache_artifact_dir", type=str, default=None)
    p.add_argument("--checkpoint_dir", type=Path, default=None)
    p.add_argument("--checkpoint_artifact_dir", type=str, default=None)
    return p.parse_args(argv)


def _load_or_build_precompute(args) -> dict:
    """Returns {"tables", "word_to_id"}, from --cache_local (if it
    exists), else --cache_artifact_dir, else a fresh compute from --data_dir.

    Mirrors prodsearch.cli._load_or_build_precompute's shape: cache only
    compact, columnar things (the 4 KuaiSearch DataFrames, and the
    vocab's word_to_id mapping -- bounded by distinct surviving words
    after min_freq filtering, not by item/session count) -- never
    item_term_ids/item_vocab_ids/train_examples/eval_examples or the
    vocab's own tokenization `_cache` (one entry per referenced item/
    query, millions at real scale -- the same OOM-risk class JDsearch's
    cache hit twice on 2026-12-22). `main()` rebuilds all of those fresh
    every run, cache hit or not -- cheap now that items.parquet is
    pre-filtered to referenced items and history.groupby is vectorized
    (see kuaisearch_data.py).
    """
    if args.cache_local and args.cache_local.exists():
        print(f"[{args.model}] loading precompute cache from local {args.cache_local} ...", flush=True)
        with open(args.cache_local, "rb") as f:
            return pickle.load(f)

    if args.cache_local and args.cache_artifact_dir:
        artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{_CACHE_FILENAME}"
        print(f"[{args.model}] no local cache; trying {artifact_path} ...", flush=True)
        args.cache_local.parent.mkdir(parents=True, exist_ok=True)
        if whh_config.try_publish_artifact(artifact_path, str(args.cache_local)):
            print(f"[{args.model}] downloaded precompute cache from {artifact_path}.", flush=True)
            with open(args.cache_local, "rb") as f:
                return pickle.load(f)
        print(f"[{args.model}] no cache at {artifact_path} yet; computing fresh.", flush=True)

    print(f"[{args.model}] loading KuaiSearch tables from {args.data_dir} ...", flush=True)
    load_start = time.time()
    tables = load_kuaisearch_tables(args.data_dir)
    print(
        f"[{args.model}] tables loaded in {time.time() - load_start:.1f}s "
        f"(sessions={len(tables.sessions)}, history={len(tables.history)}, "
        f"labels={len(tables.labels)}, items={len(tables.items)} referenced-only); "
        f"building vocab (min_freq={args.vocab_min_freq}) ...",
        flush=True,
    )
    vocab_start = time.time()
    vocab = build_vocab(tables, min_freq=args.vocab_min_freq)
    print(
        f"[{args.model}] vocab built in {time.time() - vocab_start:.1f}s: {vocab.vocab_size} distinct terms.",
        flush=True,
    )

    cache = {"tables": tables, "word_to_id": vocab.word_to_id}

    if args.cache_local:
        args.cache_local.parent.mkdir(parents=True, exist_ok=True)
        with open(args.cache_local, "wb") as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[{args.model}] wrote precompute cache to {args.cache_local}.", flush=True)
        if args.cache_artifact_dir:
            artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{_CACHE_FILENAME}"
            whh_config.publish_artifact(str(args.cache_local), artifact_path, check=True)
            print(f"[{args.model}] uploaded precompute cache to {artifact_path}.", flush=True)

    return cache


def _load_or_build_csr(args, tables, vocab: TermVocab) -> dict[str, np.ndarray]:
    csr_key = f"kuaisearch_csr_v2_v{vocab.vocab_size}_mf{args.vocab_min_freq}.npz"
    local_path = (args.cache_local.parent / csr_key) if args.cache_local else None

    if local_path and local_path.exists():
        print(f"[{args.model}] loading tokenized CSR cache from {local_path} ...", flush=True)
        with np.load(local_path) as data:
            csr = {k: data[k] for k in data.files}
        assert_v2_kuai_csr_1indexed(csr, vocab.vocab_size, label=f"[{args.model}] ")
        return csr

    if local_path and args.cache_artifact_dir:
        artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{csr_key}"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if whh_config.try_publish_artifact(artifact_path, str(local_path)):
            print(f"[{args.model}] downloaded tokenized CSR cache from {artifact_path}.", flush=True)
            with np.load(local_path) as data:
                csr = {k: data[k] for k in data.files}
            assert_v2_kuai_csr_1indexed(csr, vocab.vocab_size, label=f"[{args.model}] ")
            return csr
        print(f"[{args.model}] no tokenized CSR cache at {artifact_path} yet; computing fresh.", flush=True)

    t0 = time.time()
    print(f"[{args.model}] pretokenizing items + queries into compact CSR arrays ...", flush=True)
    csr = pretokenize_tables_csr(tables, vocab)
    assert_v2_kuai_csr_1indexed(csr, vocab.vocab_size, label=f"[{args.model}] ")
    print(f"[{args.model}] CSR pretokenization done in {time.time() - t0:.1f}s.", flush=True)

    if local_path:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(local_path, **csr)
        print(f"[{args.model}] wrote tokenized CSR cache to {local_path}.", flush=True)
        if args.cache_artifact_dir:
            artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{csr_key}"
            whh_config.publish_artifact(str(local_path), artifact_path, check=True)
            print(f"[{args.model}] uploaded tokenized CSR cache to {artifact_path}.", flush=True)

    return csr


def _load_or_build_w2v(args, train_examples, vocab_indptr: np.ndarray, vocab_indices: np.ndarray, vocab_size: int):
    """Same caching contract as prodsearch.cli._load_or_build_w2v:
    keyed by vocab_size/embedding_size/min_count/seed, not by --model,
    so ZAM and TEM (or a rerun) share one trained matrix.
    """
    cache_key = f"kuai_w2v_v2_v{vocab_size}_dim{args.embedding_size}_mc{args.w2v_min_count}_seed{args.seed}.npy"
    local_path = (args.cache_local.parent / cache_key) if args.cache_local else None

    if local_path and local_path.exists():
        print(f"[{args.model}] loading cached w2v matrix from {local_path} ...", flush=True)
        emb = torch.from_numpy(np.load(local_path))
        assert_valid_v2_w2v(emb, vocab_size, label=f"[{args.model}] ")
        print(f"[{args.model}] verified w2v[0]==0 and w2v[1]!=0 (shape={tuple(emb.shape)}).", flush=True)
        return emb

    if local_path and args.cache_artifact_dir:
        artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{cache_key}"
        if whh_config.try_publish_artifact(artifact_path, str(local_path)):
            print(f"[{args.model}] downloaded cached w2v matrix from {artifact_path}.", flush=True)
            emb = torch.from_numpy(np.load(local_path))
            assert_valid_v2_w2v(emb, vocab_size, label=f"[{args.model}] ")
            print(f"[{args.model}] verified w2v[0]==0 and w2v[1]!=0 (shape={tuple(emb.shape)}).", flush=True)
            return emb
        print(f"[{args.model}] no w2v cache at {artifact_path} yet; training fresh.", flush=True)

    print(f"[{args.model}] building streaming word2vec sentence view ...", flush=True)
    query_sentences = [ex.query_terms for ex in train_examples]
    sentences = CSRWord2VecSentences(vocab_indptr, vocab_indices, query_sentences)
    print(f"[{args.model}] word2vec pretraining on {len(sentences)} sentences ...", flush=True)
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
    assert_valid_v2_w2v(pretrained, vocab_size, label=f"[{args.model}] ")
    print(f"[{args.model}] word2vec pretraining done; verified w2v[0]==0 and w2v[1]!=0.", flush=True)

    if local_path:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(local_path, pretrained.numpy())
        print(f"[{args.model}] wrote w2v matrix cache to {local_path}.", flush=True)
        if args.cache_artifact_dir:
            artifact_path = f"{args.cache_artifact_dir.rstrip('/')}/{cache_key}"
            whh_config.publish_artifact(str(local_path), artifact_path, check=True)
            print(f"[{args.model}] uploaded w2v matrix cache to {artifact_path}.", flush=True)

    return pretrained


def main(argv=None) -> dict:
    args = parse_args(argv)

    if args.smoke:
        args.max_steps = args.max_steps or 20
        tmp = tempfile.mkdtemp(prefix="kuaisearch_smoke_")
        from whh.baselines.prodsearch.fixtures.make_kuaisearch_fixture import make as make_fixture

        make_fixture(Path(tmp), seed=args.seed)
        args.data_dir = Path(tmp)
        print(f"[smoke] synthetic KuaiSearch fixture written to {tmp} -- not real data", file=sys.stderr)

    if args.data_dir is None:
        raise SystemExit("--data_dir is required unless --smoke is set")

    cache = _load_or_build_precompute(args)
    tables = cache.pop("tables")
    vocab = TermVocab(word_to_id=cache.pop("word_to_id"))
    del cache
    vocab_size = vocab.vocab_size

    csr = _load_or_build_csr(args, tables, vocab)
    # Free the 16M-row raw string items DataFrame immediately once CSR exists.
    tables.items = tables.items.iloc[0:0]
    gc.collect()

    query_csr = (csr["session_ids"], csr["query_indptr"], csr["query_indices"])
    print(f"[{args.model}] building train/eval examples (history_limit={args.history_limit}) ...", flush=True)
    build_start = time.time()
    train_examples = build_train_examples(
        tables, vocab, history_limit=args.history_limit, train_positives=args.train_positives, query_csr=query_csr
    )
    eval_examples = eval_sessions(tables, vocab, history_limit=args.history_limit, query_csr=query_csr)
    print(
        f"[{args.model}] built {len(train_examples)} train / {len(eval_examples)} eval examples "
        f"in {time.time() - build_start:.1f}s.",
        flush=True,
    )
    assert_no_session_overlap(train_examples, eval_examples)
    print(f"[{args.model}] assert_no_session_overlap passed.", flush=True)

    del tables, query_csr
    csr.pop("session_ids", None)
    csr.pop("query_indptr", None)
    csr.pop("query_indices", None)
    gc.collect()

    pretrained = None
    if args.w2v_init:
        pretrained = _load_or_build_w2v(
            args, train_examples, csr["vocab_indptr"], csr["vocab_indices"], vocab_size
        )
    csr.pop("vocab_indptr", None)
    csr.pop("vocab_indices", None)
    gc.collect()

    dataset = JDsearchTorchDataset(
        train_examples,
        None,
        vocab_size,
        history_limit=args.history_limit,
        num_negatives=args.num_negatives,
        seed=args.seed,
        prepacked_items=(csr["item_keys"], csr["title_indptr"], csr["title_indices"]),
    )
    eval_item_term_ids = build_eval_item_term_ids_from_csr(
        eval_examples,
        csr.pop("item_keys"),
        csr.pop("title_indptr"),
        csr.pop("title_indices"),
        history_limit=args.history_limit,
    )
    del csr
    gc.collect()

    config = TrainConfig(
        model_name=args.model,
        embedding_size=args.embedding_size,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        max_steps=args.max_steps,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_artifact_prefix=args.checkpoint_artifact_dir,
    )
    train_n_examples = len(train_examples)
    print(f"[{args.model}] train_examples={train_n_examples} eval_examples={len(eval_examples)}", flush=True)
    del train_examples
    gc.collect()
    result = train(dataset, vocab_size, config, pretrained_term_emb=pretrained, log_prefix=f"[{args.model}] ")

    print(
        f"[{args.model}] training done in {result['elapsed_sec']:.1f}s on device={result['device']}, starting eval ...",
        flush=True,
    )
    want_ranks = bool(args.ranks_out)
    eval_start = time.time()
    metrics, ranks_df = score_and_evaluate(
        result["model"],
        eval_examples,
        eval_item_term_ids,
        history_limit=args.history_limit,
        device=result["device"],
        tie_break_seed=args.seed,
        want_ranks=want_ranks,
    )
    eval_elapsed = time.time() - eval_start

    if want_ranks:
        print(f"[{args.model}] exporting per-session ranks ...", flush=True)
        _write_ranks(ranks_df, args.ranks_out, label=args.model)

    report = {
        "model": args.model,
        "dataset": "kuaisearch",
        "smoke": args.smoke,
        "train_n_examples": train_n_examples,
        "train_steps": result["steps"],
        "train_sec_per_step": result["sec_per_step"],
        "final_loss": result["final_loss"],
        "eval_sec": eval_elapsed,
        "metrics": aggregate(metrics),
        "reference_rows": REFERENCE_ROWS,
    }
    if args.smoke:
        report["note"] = "SMOKE RUN on synthetic fixture data -- not a real result"

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
