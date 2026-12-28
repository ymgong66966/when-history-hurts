"""Canonical `dev5000` 8-slice metrics, DDP unique-pair scorer, & zero-drift `w->0+` 5-fold user-OOF `v12_arm1b_abc` fusion."""
from __future__ import annotations

import collections
import itertools
import time
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn

from .blind_top24 import (
    assert_select_blind_top24_signature_clean,
    build_model_2d_gate_features,
    compute_blind_top24_coverage_report,
)
from .compliance import cgroup_mem_gb, format_cst_eta
from .dataset import MmapUTF8Bank
from .modeling_lora import (
    Qwen3YesNoTemplateTokenizer,
    assert_intact_frozen_lm_head,
    forward_yes_no_scores,
    supports_logits_to_keep,
)

ALL_SLICES: tuple[str, ...] = (
    "ALL",
    "TRAP",
    "repurchase",
    "reclick",
    "new_category",
    "new_in_bought_category",
    "new_in_clicked_category",
    "no_history",
)

RANKS_ARROW_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("best_positive_rank", pa.int64()),
        ("missing", pa.bool_()),
        ("rr", pa.float64()),
        ("cls", pa.string()),
        ("trap", pa.bool_()),
        ("p_repeat_gate", pa.float32()),
        ("mp_rk", pa.int64()),
        ("pb_rk", pa.int64()),
    ]
)


def first_positive_rank_from_scores(scores: np.ndarray, gold_idx: int, tie_break_position: bool = False) -> int:
    sc = np.asarray(scores, dtype=np.float64)
    if sc.ndim != 1 or not (0 <= int(gold_idx) < sc.shape[0]):
        raise ValueError(f"Invalid scores shape {sc.shape} or gold_idx {gold_idx}")
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite candidate scores passed to first_positive_rank_from_scores")
    g_idx = int(gold_idx)
    g_sc = float(sc[g_idx])
    strictly_greater = int(np.sum(sc > g_sc))
    if tie_break_position:
        ties_other = int(np.sum(sc == g_sc)) - 1
        if ties_other > 0:
            ties_before = int(np.sum(sc[:g_idx] == g_sc))
            return int(1 + strictly_greater + ties_before)
    return int(1 + strictly_greater)


def compute_multi_metrics(ranks: list[int] | np.ndarray) -> dict[str, float]:
    r = np.asarray(ranks, dtype=np.float64)
    if r.size == 0:
        return {"mrr": 0.0, "mrr_exact": 0.0, "ndcg5": 0.0, "ndcg10": 0.0, "r1": 0.0, "r3": 0.0, "r5": 0.0, "r10": 0.0}
    rr = 1.0 / r
    return {
        "mrr": round(float(np.mean(rr)), 4),
        "mrr_exact": round(float(np.mean(rr)), 6),
        "ndcg5": round(float(np.mean(np.where(r <= 5, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "ndcg10": round(float(np.mean(np.where(r <= 10, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "r1": round(float(np.mean(r <= 1)), 4),
        "r3": round(float(np.mean(r <= 3)), 4),
        "r5": round(float(np.mean(r <= 5)), 4),
        "r10": round(float(np.mean(r <= 10)), 4),
    }


def paired_user_bootstrap_ci(
    pairs: list[tuple[str, float]],
    n_boot: int = 1000,
    seed: int = 0,
) -> list[float]:
    if not pairs:
        return [0.0, 0.0]
    by_u: dict[str, list[float]] = collections.defaultdict(list)
    for u, x in pairs:
        by_u[str(u)].append(float(x))
    us = list(by_u.keys())
    sums = np.array([np.sum(by_u[u]) for u in us], dtype=np.float64)
    counts = np.array([len(by_u[u]) for u in us], dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_u = len(us)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def compute_paired_diff_summary(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    if len(records_a) != len(records_b):
        raise ValueError(f"Record length mismatch: {len(records_a)} vs {len(records_b)}")
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        pairs: list[tuple[str, float]] = []
        for ra, rb in zip(records_a, records_b):
            if int(ra["session_id"]) != int(rb["session_id"]):
                raise AssertionError(f"Session alignment mismatch: {ra['session_id']} != {rb['session_id']}")
            take = True if sn == "ALL" else (bool(ra["trap"]) if sn == "TRAP" else (str(ra["cls"]) == sn))
            if take:
                pairs.append((str(ra["user_key"]), float(ra["rr"]) - float(rb["rr"])))
        if not pairs:
            continue
        diffs = [d for _, d in pairs]
        ci = paired_user_bootstrap_ci(pairs, n_boot=n_boot, seed=seed)
        out[sn] = {
            "n": len(pairs),
            "diff_mrr": round(float(np.mean(diffs)), 4),
            "diff_mrr_exact": round(float(np.mean(diffs)), 6),
            "diff_bps": round(float(np.mean(diffs)) * 10000.0, 2),
            "ci_95": ci,
            "ci_95_bps": [round(ci[0] * 10000.0, 1), round(ci[1] * 10000.0, 1)],
        }
    return out


def build_records_from_flat_scores(
    session_ids: np.ndarray,
    user_keys: Sequence[str],
    cls_list: Sequence[str],
    trap: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    mp_rk: np.ndarray,
    pb_rk: np.ndarray,
    flat_scores: np.ndarray,
    tie_break_position: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i in range(len(session_ids)):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        rk = first_positive_rank_from_scores(flat_scores[cs:ce], int(gold_idx[i]), tie_break_position=tie_break_position)
        m_rk = int(mp_rk[i])
        p_rk = int(pb_rk[i])
        records.append(
            {
                "session_id": int(session_ids[i]),
                "user_key": str(user_keys[i]),
                "cls": str(cls_list[i]),
                "trap": bool(trap[i]),
                "rk": rk,
                "rr": 1.0 / float(rk),
                "mp_rk": m_rk,
                "mp_rr": 1.0 / float(m_rk),
                "pb_rk": p_rk,
                "pb_rr": 1.0 / float(p_rk),
                "p_repeat_gate": 0.0,
            }
        )
    return records


def summarize_dev5000_records(
    records: list[dict[str, Any]],
    compute_ci: bool = True,
    verify_anchors: bool = True,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        if sn == "ALL":
            ps = records
        elif sn == "TRAP":
            ps = [p for p in records if bool(p["trap"])]
        else:
            ps = [p for p in records if p["cls"] == sn]
        if not ps:
            continue
        rks = np.array([int(p["rk"]) for p in ps], dtype=np.int64)
        rrs = 1.0 / rks.astype(np.float64)
        mp_rrs = np.array([float(p["mp_rr"]) for p in ps], dtype=np.float64)
        pb_rrs = np.array([float(p["pb_rr"]) for p in ps], dtype=np.float64)

        d: dict[str, Any] = {
            "n": len(ps),
            **compute_multi_metrics(rks),
            "mem_pop_mrr": round(float(np.mean(mp_rrs)), 4),
            "pop_bm25_mrr": round(float(np.mean(pb_rrs)), 4),
        }
        d["vs_mem_pop"] = round(d["mrr"] - d["mem_pop_mrr"], 4)
        d["vs_pop_bm25"] = round(d["mrr"] - d["pop_bm25_mrr"], 4)
        if compute_ci:
            d["mrr_ci"] = paired_user_bootstrap_ci([(str(p["user_key"]), float(rr)) for p, rr in zip(ps, rrs)])
            d["vs_mem_pop_ci"] = paired_user_bootstrap_ci(
                [(str(p["user_key"]), float(rr - mp_rr)) for p, rr, mp_rr in zip(ps, rrs, mp_rrs)]
            )
        out[sn] = d

    if verify_anchors and len(records) == 5000:
        all_mp = out["ALL"]["mem_pop_mrr"]
        all_pb = out["ALL"]["pop_bm25_mrr"]
        nh_mp = out["no_history"]["mem_pop_mrr"]
        if abs(all_mp - 0.3424) > 1e-4:
            raise AssertionError(f"Canonical dev5000 ALL mem_pop_mrr drift: expected 0.3424, got {all_mp}")
        if abs(all_pb - 0.3197) > 1e-4:
            raise AssertionError(f"Canonical dev5000 ALL pop_bm25_mrr drift: expected 0.3197, got {all_pb}")
        if abs(nh_mp - 0.3173) > 1e-4:
            raise AssertionError(f"Canonical dev5000 no_history mem_pop_mrr drift: expected 0.3173, got {nh_mp}")
    return out


def write_dev5000_ranks_parquet(
    records: list[dict[str, Any]],
    path: str,
    expected_sids: list[int] | None = None,
) -> pa.Table:
    arrays = [
        pa.array([int(r["session_id"]) for r in records], type=pa.int64()),
        pa.array([str(r["user_key"]) for r in records], type=pa.string()),
        pa.array([int(r["rk"]) for r in records], type=pa.int64()),
        pa.array([False for _ in records], type=pa.bool_()),
        pa.array([float(r["rr"]) for r in records], type=pa.float64()),
        pa.array([str(r["cls"]) for r in records], type=pa.string()),
        pa.array([bool(r["trap"]) for r in records], type=pa.bool_()),
        pa.array([np.float32(0.0) for _ in records], type=pa.float32()),
        pa.array([int(r["mp_rk"]) for r in records], type=pa.int64()),
        pa.array([int(r["pb_rk"]) for r in records], type=pa.int64()),
    ]
    tbl = pa.Table.from_arrays(arrays, schema=RANKS_ARROW_SCHEMA)
    if expected_sids is not None and tbl["session_id"].to_pylist() != expected_sids:
        raise AssertionError(f"dev5000 session_id mismatch when writing {path}")
    pq.write_table(tbl, path, compression="zstd")
    return tbl


@torch.inference_mode()
def score_pair_arrays_ddp(
    model: nn.Module,
    helper: Qwen3YesNoTemplateTokenizer,
    pair_query_ids: np.ndarray,
    pair_doc_ids: np.ndarray,
    query_bank: MmapUTF8Bank,
    doc_bank: MmapUTF8Bank,
    device: torch.device,
    max_batch_size: int = 384,
    max_batch_tokens: int = 49152,
    rank: int = 0,
    world_size: int = 1,
    tag: str = "eval",
    log_fn=print,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deduplicates `(query_id, doc_id)` pairs globally and scores across `world_size` GPUs with length-sorted batching."""
    assert_select_blind_top24_signature_clean()
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()
    assert_intact_frozen_lm_head(raw_model, max(helper.pos_id, helper.neg_id))
    use_ltk = supports_logits_to_keep(raw_model)

    t0 = time.time()
    q_arr = np.asarray(pair_query_ids, dtype=np.int64)
    d_arr = np.asarray(pair_doc_ids, dtype=np.int64)
    m_tot = len(q_arr)
    max_d = int(d_arr.max()) + 1 if m_tot > 0 else 1
    keys = q_arr * max_d + d_arr
    uniq_keys, inv_idx = np.unique(keys, return_inverse=True)
    n_uniq = len(uniq_keys)
    uniq_q = (uniq_keys // max_d).astype(np.int32)
    uniq_d = (uniq_keys % max_d).astype(np.int32)

    my_u_idx = np.arange(rank, n_uniq, world_size, dtype=np.int64)
    uniq_scores_t = torch.zeros(n_uniq, dtype=torch.float32, device=device)

    if rank == 0:
        log_fn(
            f"[{tag}] Scoring {m_tot:,} pairs ({n_uniq:,} unique (q,doc) pairs) across {world_size} GPU(s) "
            f"(max_bs={max_batch_size}, max_toks={max_batch_tokens})..."
        )

    if len(my_u_idx) > 0:
        my_pairs = [(query_bank[int(uniq_q[u])], doc_bank[int(uniq_d[u])]) for u in my_u_idx.tolist()]
        my_seqs = helper.encode_pairs_unpadded(my_pairs)
        lengths = np.array([len(s) for s in my_seqs], dtype=np.int32)
        order = np.argsort(lengths, kind="mergesort")
        my_scores_sorted = np.empty(len(my_u_idx), dtype=np.float32)

        t_loop = time.time()
        st = 0
        b_i = 0
        while st < len(order):
            b_i += 1
            # Since sorted ascending, look ahead safely using dynamic token budget
            est_len = int(lengths[int(order[min(len(order) - 1, st + max_batch_size - 1)])])
            dyn_bs = max(32, min(max_batch_size, max_batch_tokens // max(1, ((est_len + 7) // 8) * 8)))
            ed = min(len(order), st + dyn_bs)
            chunk = order[st:ed]
            batch_seqs = [my_seqs[int(k)] for k in chunk.tolist()]
            inp, am = helper.pad_token_lists(batch_seqs, device=device)
            sc = forward_yes_no_scores(
                raw_model,
                inp,
                am,
                pos_id=helper.pos_id,
                neg_id=helper.neg_id,
                use_logits_to_keep=use_ltk,
            )
            my_scores_sorted[st:ed] = sc.detach().cpu().numpy().astype(np.float32)
            st = ed

            if rank == 0 and (b_i == 5 or b_i % 40 == 0 or st == len(order)):
                el = max(1e-6, time.time() - t_loop)
                rate_gpu = st / el
                rem = (len(order) - st) / max(1e-6, rate_gpu)
                log_fn(
                    f"[{tag} rank0] {st:,}/{len(order):,} shard pairs | "
                    f"{rate_gpu * world_size:.1f} uniq_pairs/s cluster | ETA={format_cst_eta(rem)} | mem={cgroup_mem_gb()}GB"
                )

        my_scores = np.empty(len(my_u_idx), dtype=np.float32)
        my_scores[order] = my_scores_sorted
        uniq_scores_t[torch.from_numpy(my_u_idx).to(device)] = torch.from_numpy(my_scores).to(device)

    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(uniq_scores_t, op=dist.ReduceOp.SUM)

    uniq_scores_np = uniq_scores_t.detach().cpu().numpy().astype(np.float32)
    pair_scores = uniq_scores_np[inv_idx].astype(np.float32)
    if not np.all(np.isfinite(pair_scores)):
        raise AssertionError(f"Non-finite scores produced during {tag}!")

    if was_training:
        raw_model.train()

    elapsed = round(time.time() - t0, 2)
    stats = {
        "tag": tag,
        "total_pairs": m_tot,
        "unique_qdoc_pairs": n_uniq,
        "world_size": world_size,
        "elapsed_sec": elapsed,
        "cluster_unique_pairs_per_sec": round(n_uniq / max(1e-6, elapsed), 2),
        "score_mean": round(float(pair_scores.mean()), 4) if m_tot > 0 else 0.0,
        "score_std": round(float(pair_scores.std()), 4) if m_tot > 0 else 0.0,
        "score_q05_q50_q95": (
            [round(float(x), 4) for x in np.quantile(pair_scores, [0.05, 0.50, 0.95])] if m_tot > 0 else [0.0, 0.0, 0.0]
        ),
    }
    return pair_scores, stats


def evaluate_blind_top24_scores(
    session_ids: np.ndarray,
    user_keys: Sequence[str],
    cls_list: Sequence[str],
    trap: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    mp_rk: np.ndarray,
    pb_rk: np.ndarray,
    stage1_flat_logits: np.ndarray,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    sel_scores: np.ndarray,
    compute_ci: bool = True,
    verify_dev5000_anchors: bool = False,
) -> dict[str, Any]:
    """Evaluates pure-text scores inside the 100% label-blind Stage-1 Top-24 pool (+ Stage-1 tail & internal covered MRR)."""
    cov = compute_blind_top24_coverage_report(cand_indptr, sel_indptr, sel_global, gold_idx, trap)
    n_sess = len(session_ids)
    top24_s1_tail_flat = np.empty_like(stage1_flat_logits, dtype=np.float32)

    covered_rrs_all: list[float] = []
    covered_rrs_trap: list[float] = []
    mp_fb_rrs_all: list[float] = []
    mp_fb_rrs_trap: list[float] = []

    for i in range(n_sess):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        s1_seg = stage1_flat_logits[cs:ce]
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        g_local = sel_global[ss:se] - cs
        sc_top = sel_scores[ss:se]
        floor = float(sc_top.min()) - 20.0 if len(sc_top) > 0 else -20.0
        seg_out = floor + (s1_seg - float(s1_seg.max()) - 1.0)
        seg_out[g_local] = sc_top
        top24_s1_tail_flat[cs:ce] = seg_out

        g_glob = cs + int(gold_idx[i])
        hits = np.flatnonzero(sel_global[ss:se] == g_glob)
        if len(hits) == 1:
            pos = int(hits[0])
            rk_in = int(1 + np.sum(sc_top > sc_top[pos]))
            rr_in = 1.0 / float(rk_in)
            covered_rrs_all.append(rr_in)
            mp_fb_rrs_all.append(rr_in)
            if bool(trap[i]):
                covered_rrs_trap.append(rr_in)
                mp_fb_rrs_trap.append(rr_in)
        else:
            rr_fb = 1.0 / float(mp_rk[i])
            mp_fb_rrs_all.append(rr_fb)
            if bool(trap[i]):
                mp_fb_rrs_trap.append(rr_fb)

    recs = build_records_from_flat_scores(
        session_ids, user_keys, cls_list, trap, cand_indptr, gold_idx, mp_rk, pb_rk, top24_s1_tail_flat
    )
    slices = summarize_dev5000_records(recs, compute_ci=compute_ci, verify_anchors=verify_dev5000_anchors)
    return {
        "blind_top24_coverage": cov,
        "pure_top24_stage1_tail": slices,
        "pure_top24_covered_only": {
            "n_covered_all": len(covered_rrs_all),
            "ALL_mrr_given_covered": round(float(np.mean(covered_rrs_all)), 4) if covered_rrs_all else 0.0,
            "n_covered_trap": len(covered_rrs_trap),
            "TRAP_mrr_given_covered": round(float(np.mean(covered_rrs_trap)), 4) if covered_rrs_trap else 0.0,
        },
        "top24_mem_pop_fallback_ref": {
            "ALL_mrr": round(float(np.mean(mp_fb_rrs_all)), 4) if mp_fb_rrs_all else 0.0,
            "TRAP_mrr": round(float(np.mean(mp_fb_rrs_trap)), 4) if mp_fb_rrs_trap else 0.0,
        },
    }


# --- Zero-Drift (`w -> 0+`) 5-Fold User-Disjoint OOF Residual Fusion with `v12_arm1b_abc` (0.3820) ---


def assign_user_key_folds(user_keys: Sequence[str], n_folds: int = 5, seed: int = 42) -> np.ndarray:
    by_u: dict[str, list[int]] = collections.defaultdict(list)
    for idx, u in enumerate(user_keys):
        by_u[str(u)].append(idx)
    uniq_u = sorted(by_u.keys())
    rng = np.random.default_rng(seed)
    shuf_u = [uniq_u[int(i)] for i in rng.permutation(len(uniq_u))]
    shuf_u.sort(key=lambda u: -len(by_u[u]))
    counts = [0] * n_folds
    folds = np.full(len(user_keys), -1, dtype=np.int32)
    for u in shuf_u:
        bf = int(np.argmin(counts))
        folds[np.array(by_u[u], dtype=np.int64)] = bf
        counts[bf] += len(by_u[u])
    for f in range(n_folds):
        vu = {str(user_keys[i]) for i in range(len(user_keys)) if folds[i] == f}
        tu = {str(user_keys[i]) for i in range(len(user_keys)) if folds[i] != f}
        if not vu.isdisjoint(tu):
            raise AssertionError(f"user_key overlap in fold {f}")
    return folds


def canonicalize_tie_safe_signal(
    flat_scores: np.ndarray,
    cand_indptr: np.ndarray,
    mode: str = "log_prob",
    is_log_prob: bool = True,
) -> np.ndarray:
    raw = np.asarray(flat_scores, dtype=np.float64)
    c_tot = int(cand_indptr[-1])
    if raw.shape != (c_tot,) or not np.all(np.isfinite(raw)):
        raise ValueError(f"Invalid flat_scores shape={raw.shape}")
    out = np.empty(c_tot, dtype=np.float64)
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = raw[cs:ce]
        mu, sd = float(seg.mean()), float(seg.std())
        z = (seg - mu) / sd if sd > 1e-12 else np.zeros_like(seg)
        if mode == "log_prob":
            base = seg if is_log_prob else (2.2 * z)
            mx = float(base.max())
            vec = base - (mx + float(np.log(np.exp(base - mx).sum())))
        else:
            vec = z
        uniq_sorted = np.unique(vec)
        min_gap = float(np.min(np.diff(uniq_sorted))) if len(uniq_sorted) > 1 else 1.0
        tie_step = min(1e-5, max(1e-7, 0.05 * min_gap / max(1, len(seg))))
        seen_cnt: dict[float, int] = {}
        adj = vec.copy()
        for j, v in enumerate(vec.tolist()):
            c_idx = seen_cnt.get(v, 0)
            if c_idx > 0:
                adj[j] = v - tie_step * float(c_idx)
            seen_cnt[v] = c_idx + 1
        out[cs:ce] = adj
    return out


def build_sparse_topk_zero_mean_delta(
    scores: np.ndarray,
    sel_global: np.ndarray,
    sel_indptr: np.ndarray,
    cand_indptr: np.ndarray,
) -> np.ndarray:
    sc_all = np.asarray(scores, dtype=np.float64)
    sel_g = np.asarray(sel_global, dtype=np.int64)
    s_ptr = np.asarray(sel_indptr, dtype=np.int64)
    c_ptr = np.asarray(cand_indptr, dtype=np.int64)
    delta = np.zeros(int(c_ptr[-1]), dtype=np.float64)
    for i in range(len(c_ptr) - 1):
        a, b = int(s_ptr[i]), int(s_ptr[i + 1])
        if b <= a:
            continue
        idx = sel_g[a:b]
        seg = sc_all[a:b]
        sd = float(seg.std())
        if sd > 1e-6:
            delta[idx] = (seg - float(seg.mean())) / (sd + 1e-6)
    return delta


def eval_flat_ranks_and_mrr_exact(
    flat_scores: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    rows: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    idx_rows = np.arange(len(cand_indptr) - 1, dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    rks = np.empty(len(idx_rows), dtype=np.int64)
    for out_i, r in enumerate(idx_rows.tolist()):
        cs, ce = int(cand_indptr[r]), int(cand_indptr[r + 1])
        rks[out_i] = first_positive_rank_from_scores(flat_scores[cs:ce], int(gold_idx[r]), tie_break_position=True)
    return rks, (float(np.mean(1.0 / rks.astype(np.float64))) if len(rks) > 0 else 0.0)


def blend_residual_signals(
    anchor_sig: np.ndarray,
    cand_sigs: list[np.ndarray],
    weights: Sequence[float] | np.ndarray,
    is_additive: Sequence[bool] | None = None,
) -> np.ndarray:
    out = anchor_sig.astype(np.float64, copy=True)
    add_flags = [False] * len(cand_sigs) if is_additive is None else [bool(x) for x in is_additive]
    for sig, w, add_f in zip(cand_sigs, weights, add_flags):
        wv = float(w)
        out = out + (wv * sig if add_f else wv * (sig - anchor_sig))
    return out


def assert_zero_weight_invariance(
    anchor_sig: np.ndarray,
    cand_sigs: list[np.ndarray],
    cand_names: list[str],
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    eps_w: float = 1e-9,
    is_additive: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Hard continuity check: `eval(w=1e-9) == eval(w=0.0)` with exact per-session rank equality (`w -> 0+`)."""
    n_c = len(cand_sigs)
    rks_zero, mrr_zero = eval_flat_ranks_and_mrr_exact(
        blend_residual_signals(anchor_sig, cand_sigs, np.zeros(n_c), is_additive=is_additive),
        cand_indptr,
        gold_idx,
    )
    checks: dict[str, Any] = {"w0_mrr_exact": round(mrr_zero, 6), "eps_w": eps_w, "per_candidate_passed": {}}
    for k, nm in enumerate(cand_names):
        w_eps = np.zeros(n_c, dtype=np.float64)
        w_eps[k] = eps_w
        rks_eps, mrr_eps = eval_flat_ranks_and_mrr_exact(
            blend_residual_signals(anchor_sig, cand_sigs, w_eps, is_additive=is_additive),
            cand_indptr,
            gold_idx,
        )
        if not np.array_equal(rks_eps, rks_zero) or abs(mrr_eps - mrr_zero) > 0.0:
            raise AssertionError(f"ZERO-WEIGHT INVARIANCE FAILED on {nm}: eval(w={eps_w})={mrr_eps:.8f} != {mrr_zero:.8f}")
        checks["per_candidate_passed"][nm] = True
    return checks


def run_v12_5fold_user_oof_fusion(
    v12_anchor_log_probs: np.ndarray,
    dev_eval: dict[str, Any],
    full_domain_scores: np.ndarray,
    sel_top24_scores: np.ndarray,
    verify_anchors: bool = True,
) -> dict[str, Any]:
    """Evaluates `w -> 0+` continuous 5-fold user-disjoint OOF residual fusion with `v12_arm1b_abc` (`0.3820`)."""
    indptr = dev_eval["cand_indptr"]
    gold_idx = dev_eval["gold_idx"]
    user_keys = [str(u) for u in dev_eval["user_keys"].tolist()]
    cls_list = [str(c) for c in dev_eval["cls_list"].tolist()]
    sids = dev_eval["session_ids"]
    trap = dev_eval["trap"]
    mp_rk = dev_eval["mp_rk"]
    pb_rk = dev_eval["pb_rk"]

    anc_sig = canonicalize_tie_safe_signal(v12_anchor_log_probs, indptr, mode="log_prob", is_log_prob=True)
    full_sig = canonicalize_tie_safe_signal(full_domain_scores, indptr, mode="log_prob", is_log_prob=False)
    top24_delta = build_sparse_topk_zero_mean_delta(
        sel_top24_scores, dev_eval["sel_top24_global"], dev_eval["sel_top24_indptr"], indptr
    )

    folds = assign_user_key_folds(user_keys, n_folds=5, seed=42)
    anc_recs = build_records_from_flat_scores(
        sids, user_keys, cls_list, trap, indptr, gold_idx, mp_rk, pb_rk, anc_sig, tie_break_position=True
    )
    anc_sm = summarize_dev5000_records(anc_recs, compute_ci=True, verify_anchors=verify_anchors)

    grid_1d = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.35)
    grid_2d_d = (0.0, 0.01, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25)
    grid_2d_s = (0.0, 0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20)

    specs = [
        (
            "v12_arm1b_abc_plus_qwen3_domain_full",
            ["qwen3_domain_full"],
            [full_sig],
            [False],
            [np.array([w], dtype=np.float64) for w in grid_1d],
        ),
        (
            "v12_arm1b_abc_plus_qwen3_domain_top24_sparse",
            ["qwen3_domain_top24_sparse"],
            [top24_delta],
            [True],
            [np.array([w], dtype=np.float64) for w in grid_1d],
        ),
        (
            "v12_arm1b_abc_plus_qwen3_domain_joint",
            ["qwen3_domain_full", "qwen3_domain_top24_sparse"],
            [full_sig, top24_delta],
            [False, True],
            [np.array([wd, ws], dtype=np.float64) for wd, ws in itertools.product(grid_2d_d, grid_2d_s)],
        ),
    ]

    results: dict[str, Any] = {}
    best_key = ""
    best_mrr_exact = -1.0
    best_oof_flat = anc_sig.copy()
    best_oof_recs = anc_recs

    for cfg_name, c_names, c_sigs, add_flags, w_grid in specs:
        inv_proof = assert_zero_weight_invariance(
            anc_sig, c_sigs, c_names, indptr, gold_idx, eps_w=1e-9, is_additive=add_flags
        )
        oof_flat = np.empty(int(indptr[-1]), dtype=np.float64)
        fold_weights: list[dict[str, float]] = []
        for f in range(5):
            tr_rows = np.flatnonzero(folds != f)
            va_rows = np.flatnonzero(folds == f)
            best_w = np.zeros(len(c_sigs), dtype=np.float64)
            best_obj = -1.0
            for wt in w_grid:
                sc_tr = blend_residual_signals(anc_sig, c_sigs, wt, is_additive=add_flags)
                rks_tr, mrr_tr = eval_flat_ranks_and_mrr_exact(sc_tr, indptr, gold_idx, rows=tr_rows)
                ndcg_tr = float(np.mean(np.where(rks_tr <= 10, 1.0 / np.log2(rks_tr.astype(np.float64) + 1.0), 0.0)))
                obj = mrr_tr + 0.02 * ndcg_tr
                if obj > best_obj + 1e-8:
                    best_obj = obj
                    best_w = wt.copy()
            fold_weights.append({nm: round(float(wv), 4) for nm, wv in zip(c_names, best_w)})
            sc_va = blend_residual_signals(anc_sig, c_sigs, best_w, is_additive=add_flags)
            for r in va_rows.tolist():
                cs, ce = int(indptr[r]), int(indptr[r + 1])
                oof_flat[cs:ce] = sc_va[cs:ce]

        oof_recs = build_records_from_flat_scores(
            sids, user_keys, cls_list, trap, indptr, gold_idx, mp_rk, pb_rk, oof_flat, tie_break_position=True
        )
        oof_sm = summarize_dev5000_records(oof_recs, compute_ci=True, verify_anchors=verify_anchors)
        paired = compute_paired_diff_summary(oof_recs, anc_recs, n_boot=1000, seed=0)
        results[cfg_name] = {
            "anchor": "v12_arm1b_abc",
            "anchor_all_mrr": anc_sm["ALL"]["mrr"],
            "anchor_all_mrr_exact": anc_sm["ALL"]["mrr_exact"],
            "anchor_trap_mrr": anc_sm["TRAP"]["mrr"],
            "zero_weight_invariance_proof": inv_proof,
            "fold_weights": fold_weights,
            "oof_all_mrr": oof_sm["ALL"]["mrr"],
            "oof_all_mrr_exact": oof_sm["ALL"]["mrr_exact"],
            "oof_trap_mrr": oof_sm["TRAP"]["mrr"],
            "oof_slices": oof_sm,
            "paired_vs_v12_arm1b_abc_1000x_user_bootstrap": paired,
        }
        if float(oof_sm["ALL"]["mrr_exact"]) > best_mrr_exact:
            best_mrr_exact = float(oof_sm["ALL"]["mrr_exact"])
            best_key = cfg_name
            best_oof_flat = oof_flat
            best_oof_recs = oof_recs

    return {
        "anchor_v12_arm1b_abc_slices": anc_sm,
        "best_oof_config": best_key,
        "configs": results,
        "best_oof_flat_scores": best_oof_flat.astype(np.float32),
        "best_oof_records": best_oof_recs,
    }


def subset_eval_npz_for_rows(eval_d: dict[str, Any], rows: np.ndarray) -> dict[str, Any]:
    """Extracts a row subset (`probe_rows`) from `eval_train138k.npz` preserving blind Top-24 indices."""
    r = np.asarray(rows, dtype=np.int64)
    old_cptr = eval_d["cand_indptr"]
    c_starts, c_ends = old_cptr[r], old_cptr[r + 1]
    c_cnts = c_ends - c_starts
    new_cptr = np.zeros(len(r) + 1, dtype=np.int64)
    np.cumsum(c_cnts, out=new_cptr[1:])

    old_sptr = eval_d["sel_top24_indptr"]
    s_starts, s_ends = old_sptr[r], old_sptr[r + 1]
    s_cnts = s_ends - s_starts
    new_sptr = np.zeros(len(r) + 1, dtype=np.int64)
    np.cumsum(s_cnts, out=new_sptr[1:])

    new_doc = np.empty(int(new_cptr[-1]), dtype=np.int32)
    new_s1 = np.empty(int(new_cptr[-1]), dtype=np.float32)
    new_sglob = np.empty(int(new_sptr[-1]), dtype=np.int64)

    for k, row_i in enumerate(r.tolist()):
        ocs, oce = int(old_cptr[row_i]), int(old_cptr[row_i + 1])
        ncs, nce = int(new_cptr[k]), int(new_cptr[k + 1])
        new_doc[ncs:nce] = eval_d["cand_doc_id"][ocs:oce]
        new_s1[ncs:nce] = eval_d["stage1_oof_logits"][ocs:oce]

        oss, ose = int(old_sptr[row_i]), int(old_sptr[row_i + 1])
        nss, nse = int(new_sptr[k]), int(new_sptr[k + 1])
        new_sglob[nss:nse] = ncs + (eval_d["sel_top24_global"][oss:ose] - ocs)

    return {
        "session_ids": eval_d["session_ids"][r],
        "user_keys": eval_d["user_keys"][r],
        "cls_list": eval_d["cls_list"][r],
        "trap": eval_d["trap"][r],
        "gold_idx": eval_d["gold_idx"][r],
        "mp_rk": eval_d["mp_rk"][r],
        "pb_rk": eval_d["pb_rk"][r],
        "query_id": eval_d["query_id"][r],
        "cand_indptr": new_cptr,
        "cand_doc_id": new_doc,
        "stage1_oof_logits": new_s1,
        "sel_top24_indptr": new_sptr,
        "sel_top24_global": new_sglob,
    }
