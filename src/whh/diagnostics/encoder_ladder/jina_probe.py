"""Step A1 & A2: `jinaai/jina-reranker-v3.5` zero-shot dev5000 probe, 200-session throughput benchmark, and sharded listwise encoder."""
from __future__ import annotations

import argparse
import datetime
import json
import pickle
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel

from .data_cache import CleanCSRSplit, load_clean_shared_cache
from .fusion_oof import FusionModelInput, run_5fold_user_oof_fusion
from .metrics import (
    build_records_from_flat_scores,
    cgroup_mem_gb,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)
from .paths import format_cst_eta
from whh import config as whh_config


def rerank_session_jina_v35(
    model: Any,
    query: str,
    cand_titles: list[str],
    return_embeddings: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Runs official `model.rerank(query, cands, return_embeddings=...)` and scatters back by `res['index']`!"""
    n_c = len(cand_titles)
    safe_q = query if query else "商品推荐"
    safe_docs = [t if t else "商品" for t in cand_titles]
    results = model.rerank(safe_q, safe_docs, top_n=n_c, return_embeddings=return_embeddings)
    if len(results) != n_c:
        raise AssertionError(f"Jina rerank returned {len(results)} results for {n_c} candidates")

    scores = np.empty(n_c, dtype=np.float32)
    embs: np.ndarray | None = None
    seen = np.zeros(n_c, dtype=np.bool_)
    for res in results:
        idx = int(res["index"])
        if seen[idx]:
            raise AssertionError(f"Duplicate candidate index {idx} in Jina rerank output")
        seen[idx] = True
        scores[idx] = float(res["relevance_score"])
        if return_embeddings and res.get("embedding") is not None:
            v = np.asarray(res["embedding"], dtype=np.float32)
            if embs is None:
                embs = np.empty((n_c, v.shape[-1]), dtype=np.float16)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-6:
                v = v / nrm
            embs[idx] = v.astype(np.float16)
    if not np.all(seen):
        raise AssertionError("Missing candidate indices in Jina rerank output")
    return scores, embs


def encode_split_jina_shard(
    model: Any,
    split: CleanCSRSplit,
    item_titles: list[str],
    query_texts: list[str],
    out_dir: str | Path,
    shard_id: int = 0,
    num_shards: int = 1,
    return_embeddings: bool = True,
    bench_sessions: int = 200,
    artifact_out_dir: str | None = None,
    log_fn=print,
) -> dict[str, Any]:
    """Encodes `split` sessions `[shard_id::num_shards]` with `jina-reranker-v3.5` listwise pass."""
    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    n_tot = len(split)
    row_indices = np.arange(shard_id, n_tot, num_shards, dtype=np.int64)
    n_sh = len(row_indices)

    starts = split.cand_indptr[row_indices]
    ends = split.cand_indptr[row_indices + 1]
    lens = (ends - starts).astype(np.int64)
    c_sh = int(lens.sum())

    sh_indptr = np.zeros(n_sh + 1, dtype=np.int64)
    np.cumsum(lens, out=sh_indptr[1:])
    sh_scores = np.empty(c_sh, dtype=np.float32)
    sh_embs: np.ndarray | None = None

    t_loop0 = time.time()
    bench_logged = False
    bench_stats: dict[str, Any] = {}

    for k, row_i in enumerate(row_indices.tolist()):
        cs, ce = int(starts[k]), int(ends[k])
        q_str = query_texts[int(split.query_bank_idx[row_i])]
        c_strs = [item_titles[int(lid)] for lid in split.cand_local_item[cs:ce].tolist()]
        sc, emb = rerank_session_jina_v35(model, q_str, c_strs, return_embeddings=return_embeddings)
        os_i, oe_i = int(sh_indptr[k]), int(sh_indptr[k + 1])
        sh_scores[os_i:oe_i] = sc
        if return_embeddings and emb is not None:
            if sh_embs is None:
                sh_embs = np.empty((c_sh, emb.shape[1]), dtype=np.float16)
            sh_embs[os_i:oe_i] = emb

        done = k + 1
        if (not bench_logged and done == min(bench_sessions, n_sh)) or done % 500 == 0 or done == n_sh:
            el = max(1e-6, time.time() - t_loop0)
            rate = done / el
            rem = (n_sh - done) / max(1e-6, rate)
            train_1gpu_min = 138_261 / max(1e-6, rate) / 60.0
            train_4gpu_min = train_1gpu_min / 4.0
            if not bench_logged and done == min(bench_sessions, n_sh):
                bench_logged = True
                bench_stats = {
                    "bench_sessions": done,
                    "bench_elapsed_sec": round(el, 2),
                    "sessions_per_sec_1gpu": round(rate, 2),
                    "est_dev5000_1gpu_min": round(5000.0 / max(1e-6, rate) / 60.0, 2),
                    "est_train138k_1gpu_min": round(train_1gpu_min, 2),
                    "est_train138k_4gpu_min": round(train_4gpu_min, 2),
                    "shard_eta_cst": format_cst_eta(rem),
                }
                (out_p / f"bench_{split.name}_sh{shard_id}.json").write_text(
                    json.dumps(bench_stats, indent=2), encoding="utf-8"
                )
            log_fn(
                f"[jina-v3.5 {split.name} sh={shard_id}/{num_shards}] {done}/{n_sh} "
                f"({rate:.1f} sess/s | est_train_4xL40S={train_4gpu_min:.1f}m | ETA={format_cst_eta(rem)} | mem={cgroup_mem_gb()}GB)"
            )

    tag = f"{split.name}" if num_shards == 1 else f"{split.name}_shard_{shard_id}_of_{num_shards}"
    if num_shards == 1:
        sc_fn = "dev5000_jina_scores.npy" if split.name == "dev5000" else f"{split.name}_jina_scores.npy"
        em_fn = "dev5000_jina_cand_embs.npy" if split.name == "dev5000" else f"{split.name}_jina_cand_embs.npy"
    else:
        sc_fn = f"{tag}_jina_scores.npy"
        em_fn = f"{tag}_jina_cand_embs.npy"

    np.save(out_p / sc_fn, sh_scores)
    if sh_embs is not None:
        np.save(out_p / em_fn, sh_embs)
    if num_shards > 1:
        np.savez_compressed(out_p / f"{tag}_meta.npz", row_indices=row_indices, sh_indptr=sh_indptr)

    meta = {
        "split": split.name,
        "shard_id": shard_id,
        "num_shards": num_shards,
        "n_sessions": n_sh,
        "n_candidates": c_sh,
        "elapsed_sec": round(time.time() - t0, 2),
        "bench": bench_stats,
    }
    (out_p / f"{tag}_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if artifact_out_dir:
        whh_config.sync_artifact_dir(str(out_p) + "/", artifact_out_dir.rstrip("/") + "/", check=True)
    return meta


def merge_jina_shards(
    split: CleanCSRSplit,
    shard_dir: str | Path,
    num_shards: int,
    out_dir: str | Path,
    has_embeddings: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Merges `num_shards` Jina shard files back into canonical `split.cand_indptr` order."""
    sp_dir = Path(shard_dir)
    op = Path(out_dir)
    op.mkdir(parents=True, exist_ok=True)
    c_tot = int(split.cand_indptr[-1])
    full_scores = np.empty(c_tot, dtype=np.float32)
    full_embs: np.ndarray | None = None
    seen_rows = np.zeros(len(split), dtype=np.bool_)

    for sh in range(num_shards):
        tag = f"{split.name}_shard_{sh}_of_{num_shards}"
        with np.load(sp_dir / f"{tag}_meta.npz") as zm:
            rows = zm["row_indices"]
            sh_ptr = zm["sh_indptr"]
        sc = np.load(sp_dir / f"{tag}_jina_scores.npy")
        em = np.load(sp_dir / f"{tag}_jina_cand_embs.npy") if has_embeddings else None
        if em is not None and full_embs is None:
            full_embs = np.lib.format.open_memmap(
                str(op / f"{split.name}_jina_cand_embs.npy"), mode="w+", dtype=np.float16, shape=(c_tot, em.shape[1])
            )
        for k, r_i in enumerate(rows.tolist()):
            seen_rows[r_i] = True
            cs, ce = int(split.cand_indptr[r_i]), int(split.cand_indptr[r_i + 1])
            os_i, oe_i = int(sh_ptr[k]), int(sh_ptr[k + 1])
            full_scores[cs:ce] = sc[os_i:oe_i]
            if full_embs is not None and em is not None:
                full_embs[cs:ce] = em[os_i:oe_i]

    if not np.all(seen_rows):
        raise AssertionError(f"Incomplete Jina shards for {split.name}: missing {int((~seen_rows).sum())} rows")
    sc_name = "dev5000_jina_scores.npy" if split.name == "dev5000" else f"{split.name}_jina_scores.npy"
    np.save(op / sc_name, full_scores)
    if full_embs is not None:
        full_embs.flush()
    return full_scores, full_embs


def evaluate_jina_zero_shot_and_fusion(
    dev_split: CleanCSRSplit,
    jina_scores: np.ndarray,
    out_dir: str | Path,
    baseline_score_specs: list[tuple[str, str, bool]] | None = None,
    bench_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluates zero-shot `jina-reranker-v3.5` on locked `dev5000` + instant 5-fold OOF fusion with Stage-1 MoE baselines."""
    op = Path(out_dir)
    op.mkdir(parents=True, exist_ok=True)
    records = build_records_from_flat_scores(
        session_ids=dev_split.session_ids,
        user_keys=dev_split.user_keys,
        cls_list=dev_split.cls_list,
        trap=dev_split.trap,
        cand_indptr=dev_split.cand_indptr,
        gold_idx=dev_split.gold_idx,
        mp_rk=dev_split.mp_rk,
        pb_rk=dev_split.pb_rk,
        flat_scores=jina_scores,
    )
    zero_shot_slices = summarize_dev5000_records(records, compute_ci=True, verify_anchors=True)
    write_dev5000_ranks_parquet(records, str(op / "dev5000_ranks.parquet"), expected_sids=dev_split.session_ids.tolist())

    fusions: dict[str, Any] = {}
    if baseline_score_specs:
        jina_inp = FusionModelInput("jina_v35_zeroshot", jina_scores, is_log_prob=False)
        loaded_bases: list[FusionModelInput] = []
        for nm, fp, is_lp in baseline_score_specs:
            if Path(fp).exists():
                b_inp = FusionModelInput(nm, np.load(fp), is_log_prob=is_lp)
                loaded_bases.append(b_inp)
                fusions[f"{nm}_plus_jina_v35"] = run_5fold_user_oof_fusion(
                    [b_inp, jina_inp], dev_split, out_dir=op / f"oof_{nm}_plus_jina"
                )
        if len(loaded_bases) >= 2:
            fusions["all_bases_plus_jina_v35"] = run_5fold_user_oof_fusion(
                [*loaded_bases, jina_inp], dev_split, out_dir=op / "oof_all_plus_jina"
            )

    payload = {
        "model": "jinaai/jina-reranker-v3.5",
        "mode": "zero_shot_listwise_uncapped_dev5000",
        "eval_split": "STRICTLY locked dev5000 ONLY (test_19790 & dev_holdout_15738 UNTOUCHED)",
        "product_key_used": False,
        "bench": bench_stats or {},
        "slices": zero_shot_slices,
        "oof_fusions": {
            k: {
                "best_single_model": v["best_single_model"],
                "best_single_all_mrr": v["best_single_all_mrr"],
                "best_oof_method": v["best_oof_method"],
                "best_oof_all_mrr": v["best_oof_all_mrr"],
                "best_oof_trap_mrr": v["oof_methods"][v["best_oof_method"]]["TRAP"]["mrr"],
                "best_oof_new_cat_mrr": v["oof_methods"][v["best_oof_method"]]["new_category"]["mrr"],
                "delta_vs_best_single": v["delta_vs_best_single"]["ALL"],
            }
            for k, v in fusions.items()
        },
    }
    (op / "dev5000_jina_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--split", default="dev5000", choices=["dev5000", "train"])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", action="store_true")
    ap.add_argument("--no-embeddings", action="store_true")
    ap.add_argument("--bench-sessions", type=int, default=200)
    ap.add_argument("--baseline-spec", action="append", default=[], help="name:path.npy[:logp]")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    args = ap.parse_args(argv)

    tr_sp, dv_sp, _, _, _ = load_clean_shared_cache(args.cache_dir, use_id=False, use_w2v=False, dense_mode="none")
    target_split = dv_sp if args.split == "dev5000" else tr_sp

    if args.merge_shards:
        merge_jina_shards(
            target_split, args.out_dir, num_shards=args.num_shards, out_dir=args.out_dir, has_embeddings=not args.no_embeddings
        )
        if args.artifact_out_dir:
            whh_config.sync_artifact_dir(str(Path(args.out_dir)) + "/", args.artifact_out_dir.rstrip("/") + "/", check=True)
        return

    if not args.model_dir:
        raise ValueError("--model-dir is required when not running --merge-shards")

    with open(Path(args.text_cache_dir) / "text_banks.pkl", "rb") as fh:
        tb = pickle.load(fh)

    t_load = time.time()
    model = AutoModel.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"[jina-probe] Loaded JinaForRanking from {args.model_dir} on {device} in {time.time()-t_load:.1f}s")

    meta = encode_split_jina_shard(
        model=model, split=target_split, item_titles=tb["item_titles"], query_texts=tb["query_texts"],
        out_dir=args.out_dir, shard_id=args.shard_id, num_shards=args.num_shards,
        return_embeddings=not args.no_embeddings, bench_sessions=args.bench_sessions, artifact_out_dir=None,
    )

    if args.split == "dev5000" and args.num_shards == 1:
        sc = np.load(Path(args.out_dir) / "dev5000_jina_scores.npy")
        bspecs = []
        for s in args.baseline_spec:
            pts = s.split(":")
            bspecs.append((pts[0], pts[1], len(pts) > 2 and pts[2] == "logp"))
        res = evaluate_jina_zero_shot_and_fusion(dv_sp, sc, args.out_dir, baseline_score_specs=bspecs, bench_stats=meta.get("bench"))
        print(
            f"[jina-probe RESULT] zero-shot dev5000 ALL={res['slices']['ALL']['mrr']:.4f} "
            f"TRAP={res['slices']['TRAP']['mrr']:.4f} new_cat={res['slices']['new_category']['mrr']:.4f} "
            f"NDCG@10={res['slices']['ALL']['ndcg10']:.4f} R@1={res['slices']['ALL']['r1']:.4f} | "
            f"fusions={json.dumps(res['oof_fusions'])}"
        )

    if args.artifact_out_dir:
        whh_config.sync_artifact_dir(str(Path(args.out_dir)) + "/", args.artifact_out_dir.rstrip("/") + "/", check=True)


if __name__ == "__main__":
    main()
