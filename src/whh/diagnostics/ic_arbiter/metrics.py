"""Locked `dev5000` canonical evaluation (`first_positive_rank`), multi-metric 1,000x user-clustered bootstrap CIs,
and strict `w -> 0+` continuous 5-fold user-disjoint OOF residual evaluator (`eval(w=1e-9) == eval(w=0.0)` hard-asserted).
"""
from __future__ import annotations

import collections
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import (
    CANONICAL_DEV5000_MEM_POP_MRR,
    CANONICAL_DEV5000_NO_HIST_MEM_POP_MRR,
    CANONICAL_DEV5000_POP_BM25_MRR,
    NO_HISTORY_TRAP_MRR_ANCHOR,
)
from .data import CleanCSRSplit, assign_user_key_hash_folds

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

DEFAULT_OOF_WEIGHT_GRID: tuple[float, ...] = (
    0.0,
    0.005,
    0.01,
    0.015,
    0.02,
    0.03,
    0.04,
    0.05,
    0.06,
    0.08,
    0.10,
    0.12,
    0.15,
    0.18,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.50,
    0.60,
    0.75,
    0.90,
    1.05,
    1.20,
    1.35,
    1.50,
)


def first_positive_rank_from_scores(
    scores: np.ndarray,
    gold_idx: int,
    tie_break_position: bool = False,
) -> int:
    """Canonical 1-indexed `first_positive_rank` on single canonical `gold_idx` (`1 + sum(sc > sc[gold_idx])`)."""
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


def compute_split_mrr_fast(
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    flat_scores: np.ndarray,
    tie_break_position: bool = False,
) -> dict[str, float]:
    n = len(gold_idx)
    rks = np.empty(n, dtype=np.int64)
    for i in range(n):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        rks[i] = first_positive_rank_from_scores(
            flat_scores[cs:ce], int(gold_idx[i]), tie_break_position=tie_break_position
        )
    return compute_multi_metrics(rks)


def compute_multi_metrics(ranks: list[int] | np.ndarray) -> dict[str, float]:
    """Computes MRR, exact MRR (6 decimals), NDCG@5/10, and Recall@1/3/5/10."""
    r = np.asarray(ranks, dtype=np.float64)
    if r.size == 0:
        return {
            "mrr": 0.0,
            "mrr_exact": 0.0,
            "ndcg5": 0.0,
            "ndcg10": 0.0,
            "r1": 0.0,
            "r3": 0.0,
            "r5": 0.0,
            "r10": 0.0,
        }
    if np.any(r < 1):
        raise ValueError("Ranks must be >= 1")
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
    decimals: int = 4,
) -> list[float]:
    """1,000x `user_key`-clustered bootstrap 95% CI."""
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
    return [round(float(lo), decimals), round(float(hi), decimals)]


def _per_record_metric_value(rk: int, metric: str) -> float:
    r = int(rk)
    if metric == "mrr":
        return 1.0 / float(r)
    if metric == "ndcg10":
        return (1.0 / float(np.log2(r + 1.0))) if r <= 10 else 0.0
    if metric == "r1":
        return 1.0 if r <= 1 else 0.0
    if metric == "r10":
        return 1.0 if r <= 10 else 0.0
    raise ValueError(f"Unknown metric: {metric!r}")


def compute_paired_diff_summary(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Computes paired differences (A - B) and 1,000x `user_key` bootstrap 95% CIs across all slices
    plus full multi-metrics (`MRR`, `NDCG@10`, `R@1`, `R@10`) on `ALL` and `TRAP` (and `new_category`, `repurchase`).
    """
    if len(records_a) != len(records_b):
        raise ValueError(f"Record length mismatch: {len(records_a)} vs {len(records_b)}")
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        sub_pairs_idx: list[int] = []
        for idx_i, (ra, rb) in enumerate(zip(records_a, records_b)):
            if int(ra["session_id"]) != int(rb["session_id"]):
                raise AssertionError(f"Session alignment mismatch: {ra['session_id']} != {rb['session_id']}")
            take = True if sn == "ALL" else (bool(ra["trap"]) if sn == "TRAP" else (str(ra["cls"]) == sn))
            if take:
                sub_pairs_idx.append(idx_i)
        if not sub_pairs_idx:
            continue

        mrr_pairs = [
            (str(records_a[i]["user_key"]), float(records_a[i]["rr"]) - float(records_b[i]["rr"]))
            for i in sub_pairs_idx
        ]
        diffs = [d for _, d in mrr_pairs]
        ci_mrr = paired_user_bootstrap_ci(mrr_pairs, n_boot=n_boot, seed=seed)
        ci_mrr_ex = paired_user_bootstrap_ci(mrr_pairs, n_boot=n_boot, seed=seed, decimals=6)
        slice_d: dict[str, Any] = {
            "n": len(sub_pairs_idx),
            "diff_mrr": round(float(np.mean(diffs)), 4),
            "diff_mrr_exact": round(float(np.mean(diffs)), 6),
            "ci_95": ci_mrr,
            "ci_95_exact": ci_mrr_ex,
            "ci_excludes_zero_pos": bool(ci_mrr_ex[0] > 0.0),
        }

        if sn in ("ALL", "TRAP", "new_category", "repurchase"):
            for m_key in ("ndcg10", "r1", "r10"):
                mp = [
                    (
                        str(records_a[i]["user_key"]),
                        _per_record_metric_value(int(records_a[i]["rk"]), m_key)
                        - _per_record_metric_value(int(records_b[i]["rk"]), m_key),
                    )
                    for i in sub_pairs_idx
                ]
                md = [d for _, d in mp]
                slice_d[f"diff_{m_key}"] = round(float(np.mean(md)), 4)
                slice_d[f"diff_{m_key}_exact"] = round(float(np.mean(md)), 6)
                slice_d[f"ci_95_{m_key}"] = paired_user_bootstrap_ci(mp, n_boot=n_boot, seed=seed)

        out[sn] = slice_d
    return out


def compute_trap_vs_no_history_anchor(
    records: list[dict[str, Any]],
    no_hist_trap_anchor: float = NO_HISTORY_TRAP_MRR_ANCHOR,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Computes TRAP MRR delta & 1,000x user-clustered 95% CI vs `no-history` TRAP (`0.2185`)."""
    trap_recs = [r for r in records if bool(r["trap"])]
    if not trap_recs:
        return {"n": 0, "trap_mrr": 0.0, "no_hist_anchor": no_hist_trap_anchor, "diff_mrr": 0.0, "ci_95": [0.0, 0.0]}
    pairs = [(str(r["user_key"]), float(r["rr"]) - float(no_hist_trap_anchor)) for r in trap_recs]
    diffs = [d for _, d in pairs]
    return {
        "n": len(trap_recs),
        "trap_mrr": round(float(np.mean([float(r["rr"]) for r in trap_recs])), 4),
        "no_hist_anchor": round(float(no_hist_trap_anchor), 4),
        "diff_mrr": round(float(np.mean(diffs)), 4),
        "diff_mrr_exact": round(float(np.mean(diffs)), 6),
        "ci_95": paired_user_bootstrap_ci(pairs, n_boot=n_boot, seed=seed),
    }


def summarize_dev5000_records(
    records: list[dict[str, Any]],
    compute_ci: bool = True,
    verify_anchors: bool = True,
) -> dict[str, dict[str, Any]]:
    """Summarizes locked `dev5000` records across ALL, TRAP, and 6 behavioral target classes."""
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
        gates = np.array([float(p.get("p_repeat_gate", 0.0)) for p in ps], dtype=np.float64)

        d: dict[str, Any] = {
            "n": len(ps),
            **compute_multi_metrics(rks),
            "mem_pop_mrr": round(float(np.mean(mp_rrs)), 4),
            "pop_bm25_mrr": round(float(np.mean(pb_rrs)), 4),
        }
        d["vs_mem_pop"] = round(d["mrr"] - d["mem_pop_mrr"], 4)
        d["vs_pop_bm25"] = round(d["mrr"] - d["pop_bm25_mrr"], 4)
        if sn == "TRAP":
            d["vs_no_hist_02185"] = round(d["mrr"] - NO_HISTORY_TRAP_MRR_ANCHOR, 4)
        if compute_ci:
            d["mrr_ci"] = paired_user_bootstrap_ci([(str(p["user_key"]), float(rr)) for p, rr in zip(ps, rrs)])
            d["vs_mem_pop_ci"] = paired_user_bootstrap_ci(
                [(str(p["user_key"]), float(rr - mp_rr)) for p, rr, mp_rr in zip(ps, rrs, mp_rrs)]
            )
            if sn in ("ALL", "TRAP", "new_category", "repurchase"):
                for m_key in ("ndcg10", "r1", "r10"):
                    d[f"{m_key}_ci"] = paired_user_bootstrap_ci(
                        [(str(p["user_key"]), _per_record_metric_value(int(p["rk"]), m_key)) for p in ps]
                    )
        d["mean_p_repeat_gate"] = round(float(np.mean(gates)), 4)
        out[sn] = d

    if verify_anchors and len(records) == 5000:
        all_mp = out["ALL"]["mem_pop_mrr"]
        all_pb = out["ALL"]["pop_bm25_mrr"]
        nh_mp = out["no_history"]["mem_pop_mrr"]
        if abs(all_mp - CANONICAL_DEV5000_MEM_POP_MRR) > 1e-4:
            raise AssertionError(
                f"Canonical dev5000 ALL mem_pop_mrr drift: expected {CANONICAL_DEV5000_MEM_POP_MRR}, got {all_mp}"
            )
        if abs(all_pb - CANONICAL_DEV5000_POP_BM25_MRR) > 1e-4:
            raise AssertionError(
                f"Canonical dev5000 ALL pop_bm25_mrr drift: expected {CANONICAL_DEV5000_POP_BM25_MRR}, got {all_pb}"
            )
        if abs(nh_mp - CANONICAL_DEV5000_NO_HIST_MEM_POP_MRR) > 1e-4:
            raise AssertionError(
                f"Canonical dev5000 no_history mem_pop_mrr drift: expected {CANONICAL_DEV5000_NO_HIST_MEM_POP_MRR}, got {nh_mp}"
            )
    return out


def build_records_from_flat_scores(
    session_ids: np.ndarray,
    user_keys: list[str],
    cls_list: list[str],
    trap: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    mp_rk: np.ndarray,
    pb_rk: np.ndarray,
    flat_scores: np.ndarray,
    gate_probs: np.ndarray | None = None,
    tie_break_position: bool = False,
) -> list[dict[str, Any]]:
    """Reconstructs per-session evaluation records strictly using canonical `first_positive_rank`."""
    records: list[dict[str, Any]] = []
    n = len(session_ids)
    for i in range(n):
        cs = int(cand_indptr[i])
        ce = int(cand_indptr[i + 1])
        sc = flat_scores[cs:ce]
        rk = first_positive_rank_from_scores(sc, int(gold_idx[i]), tie_break_position=tie_break_position)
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
                "p_repeat_gate": float(gate_probs[i]) if gate_probs is not None else 0.0,
            }
        )
    return records


def write_dev5000_ranks_parquet(
    records: list[dict[str, Any]],
    path: str,
    expected_sids: list[int] | None = None,
) -> pa.Table:
    """Writes strictly schema-validated `dev5000_ranks.parquet` using canonical `first_positive_rank`."""
    arrays = [
        pa.array([int(r["session_id"]) for r in records], type=pa.int64()),
        pa.array([str(r["user_key"]) for r in records], type=pa.string()),
        pa.array([int(r["rk"]) for r in records], type=pa.int64()),
        pa.array([False for _ in records], type=pa.bool_()),
        pa.array([float(r["rr"]) for r in records], type=pa.float64()),
        pa.array([str(r["cls"]) for r in records], type=pa.string()),
        pa.array([bool(r["trap"]) for r in records], type=pa.bool_()),
        pa.array([np.float32(r.get("p_repeat_gate", 0.0)) for r in records], type=pa.float32()),
        pa.array([int(r["mp_rk"]) for r in records], type=pa.int64()),
        pa.array([int(r["pb_rk"]) for r in records], type=pa.int64()),
    ]
    tbl = pa.Table.from_arrays(arrays, schema=RANKS_ARROW_SCHEMA)
    if expected_sids is not None:
        sids = tbl["session_id"].to_pylist()
        if sids != expected_sids:
            raise AssertionError(f"dev5000 session_id mismatch when writing {path}")
    pq.write_table(tbl, path, compression="zstd")
    return tbl


# =============================================================================
# Strict w -> 0+ Continuous 5-Fold User-Disjoint OOF Residual Evaluator
# =============================================================================


def canonicalize_tie_safe_z_frontier(
    frontier_flat_scores: np.ndarray,
    cand_indptr: np.ndarray,
    mode: str = "z_score",
) -> np.ndarray:
    """Maps per-session frontier scores to `float64` (`z_score` or `raw_logit`) with deterministic exact-tie
    epsilon resolution so `z_front + w * (s_llm - mean)` is 100% continuous as `w -> 0+`:
      `eval(w=1e-9) == eval(w=0.0)` (exact per-session rank vector equality!).
    """
    raw = np.asarray(frontier_flat_scores, dtype=np.float64)
    c_tot = int(cand_indptr[-1])
    if raw.shape != (c_tot,) or not np.all(np.isfinite(raw)):
        raise ValueError(f"Invalid frontier_flat_scores shape={raw.shape} or non-finite values")
    out = np.empty(c_tot, dtype=np.float64)
    n_sess = len(cand_indptr) - 1

    for i in range(n_sess):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = raw[cs:ce]
        if mode == "z_score":
            mu = float(seg.mean())
            sd = float(seg.std())
            vec = (seg - mu) / sd if sd > 1e-12 else np.zeros_like(seg)
        elif mode == "raw_logit":
            vec = seg.copy()
        else:
            raise ValueError(f"Unknown mode={mode!r}")

        # Resolve exact ties deterministically (preserving `tie_break_position=False` / optimistic tie-safe spacing
        # or canonical ascending index order without flipping any distinct pair `a > b`)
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


def build_centered_topk_sparse_delta(
    sel_llm_scores: np.ndarray,
    sel_global: np.ndarray,
    sel_indptr: np.ndarray,
    cand_indptr: np.ndarray,
    unit_std: bool = False,
) -> np.ndarray:
    """Builds full-length `[C_tot]` zero-padded sparse Top-12 active-pool zero-mean residual `s_llm - mean`."""
    sc_all = np.asarray(sel_llm_scores, dtype=np.float64)
    sel_g = np.asarray(sel_global, dtype=np.int64)
    s_ptr = np.asarray(sel_indptr, dtype=np.int64)
    c_ptr = np.asarray(cand_indptr, dtype=np.int64)
    if s_ptr.shape != c_ptr.shape:
        raise ValueError(f"sel_indptr shape {s_ptr.shape} != cand_indptr shape {c_ptr.shape}")
    if sc_all.ndim != 1 or sel_g.shape != sc_all.shape or int(s_ptr[0]) != 0 or int(s_ptr[-1]) != len(sc_all):
        raise ValueError(
            f"Invalid sparse Top-K shapes: scores={sc_all.shape}, sel={sel_g.shape}, last_ptr={int(s_ptr[-1])}"
        )
    if not np.all(np.isfinite(sc_all)):
        raise ValueError("Non-finite sel_llm_scores in build_centered_topk_sparse_delta")

    delta = np.zeros(int(c_ptr[-1]), dtype=np.float64)
    for i in range(len(c_ptr) - 1):
        a, b = int(s_ptr[i]), int(s_ptr[i + 1])
        if (b - a) < 2:
            continue
        cs, ce = int(c_ptr[i]), int(c_ptr[i + 1])
        idx = sel_g[a:b]
        if bool(np.any((idx < cs) | (idx >= ce))) or len(np.unique(idx)) != len(idx):
            raise ValueError(f"Sparse Top-K sel_global out-of-bounds or duplicate in session {i}: [{cs}, {ce})")
        seg = sc_all[a:b]
        centered = seg - float(seg.mean())
        if unit_std:
            sd = float(seg.std())
            delta[idx] = (centered / (sd + 1e-6)) if sd > 1e-6 else 0.0
        else:
            delta[idx] = centered
    return delta


def _eval_ranks_vec(flat_scores: np.ndarray, cand_indptr: np.ndarray, gold_idx: np.ndarray) -> np.ndarray:
    sc = np.asarray(flat_scores, dtype=np.float64)
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite candidate scores passed to _eval_ranks_vec")
    n = int(len(gold_idx))
    if n == 0:
        return np.empty(0, dtype=np.int64)
    c_ptr = np.asarray(cand_indptr, dtype=np.int64)
    c_lens = c_ptr[1:] - c_ptr[:-1]
    row_ids = np.repeat(np.arange(n, dtype=np.int64), c_lens)
    gold_glob = c_ptr[:-1] + np.asarray(gold_idx, dtype=np.int64)
    g_sc_exp = sc[gold_glob][row_ids]
    g_pos_exp = gold_glob[row_ids]
    cand_pos = np.arange(len(sc), dtype=np.int64)
    beaten = (sc > g_sc_exp) | ((sc == g_sc_exp) & (cand_pos < g_pos_exp))
    return 1 + np.bincount(row_ids, weights=beaten, minlength=n).astype(np.int64)


def assert_w_zero_plus_continuity(
    z_front: np.ndarray,
    sparse_delta: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    eps_w: float = 1e-9,
) -> dict[str, Any]:
    """HARD ASSERT: `eval(z_front + 1e-9 * (s_llm - mean)) == eval(z_front + 0.0 * (s_llm - mean))` on EVERY session!"""
    rks_0 = _eval_ranks_vec(z_front, cand_indptr, gold_idx)
    rks_eps = _eval_ranks_vec(z_front + float(eps_w) * sparse_delta, cand_indptr, gold_idx)
    mrr_0 = float(np.mean(1.0 / rks_0.astype(np.float64)))
    mrr_eps = float(np.mean(1.0 / rks_eps.astype(np.float64)))
    if not np.array_equal(rks_0, rks_eps) or abs(mrr_0 - mrr_eps) > 0.0:
        n_drift = int(np.sum(rks_0 != rks_eps))
        raise AssertionError(
            f"w -> 0+ CONTINUITY VIOLATION: eval(w={eps_w})={mrr_eps:.8f} != eval(w=0.0)={mrr_0:.8f} "
            f"({n_drift} session ranks drifted!)"
        )
    return {
        "eps_w": eps_w,
        "mrr_w0_exact": round(mrr_0, 6),
        "mrr_weps_exact": round(mrr_eps, 6),
        "exact_rank_vector_equal": True,
    }


def evaluate_strict_5fold_user_oof_on_frontier(
    frontier_name: str,
    frontier_flat_scores: np.ndarray,
    dev_split: CleanCSRSplit,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    sel_llm_scores: np.ndarray,
    weight_grid: Sequence[float] = DEFAULT_OOF_WEIGHT_GRID,
    frontier_mode: str = "z_score",
    unit_std_delta: bool = False,
    n_boot: int = 1000,
    verify_anchors: bool = True,
) -> dict[str, Any]:
    """Computes strict `w -> 0+` continuous 5-fold user-disjoint OOF (`z_front + w * (s_llm - mean)`)
    with HARD ASSERT `eval(w=1e-9) == eval(w=0.0)` and 1,000x user-clustered bootstrap 95% CIs across
    `ALL`, `TRAP`, `NDCG@10`, `R@1`, `R@10`, `new_category`, and `repurchase`.
    """
    z_front = canonicalize_tie_safe_z_frontier(frontier_flat_scores, dev_split.cand_indptr, mode=frontier_mode)
    delta = build_centered_topk_sparse_delta(
        sel_llm_scores=sel_llm_scores,
        sel_global=sel_global,
        sel_indptr=sel_indptr,
        cand_indptr=dev_split.cand_indptr,
        unit_std=unit_std_delta,
    )
    continuity = assert_w_zero_plus_continuity(
        z_front=z_front,
        sparse_delta=delta,
        cand_indptr=dev_split.cand_indptr,
        gold_idx=dev_split.gold_idx,
        eps_w=1e-9,
    )

    folds = assign_user_key_hash_folds(dev_split.user_keys, n_folds=5)
    grid = [float(w) for w in weight_grid]
    n_g = len(grid)
    n_sess = len(dev_split)

    rks_mat = np.empty((n_g, n_sess), dtype=np.int64)
    for g_i, w in enumerate(grid):
        rks_mat[g_i] = _eval_ranks_vec(z_front + w * delta, dev_split.cand_indptr, dev_split.gold_idx)

    rr_mat = 1.0 / rks_mat.astype(np.float64)
    ndcg10_mat = np.where(rks_mat <= 10, 1.0 / np.log2(rks_mat.astype(np.float64) + 1.0), 0.0)
    obj_mat = rr_mat + 0.02 * ndcg10_mat

    oracle_idx = int(np.argmax(rr_mat.mean(axis=1)))
    oracle_w = grid[oracle_idx]
    oracle_mrr_exact = round(float(rr_mat[oracle_idx].mean()), 6)
    trap_mask = np.asarray(dev_split.trap, dtype=np.bool_)
    oracle_trap_mrr = round(float(rr_mat[oracle_idx, trap_mask].mean()), 4) if bool(trap_mask.any()) else 0.0

    oof_flat = np.empty_like(z_front, dtype=np.float64)
    fold_weights: list[float] = []
    for fk in range(5):
        tr_mask = folds != fk
        va_rows = np.flatnonzero(folds == fk)
        tr_u = {dev_split.user_keys[int(r)] for r in np.flatnonzero(tr_mask).tolist()}
        va_u = {dev_split.user_keys[int(r)] for r in va_rows.tolist()}
        if not tr_u.isdisjoint(va_u):
            raise AssertionError(f"FATAL: user_key overlap in dev5000 OOF fold {fk}")

        fold_objs = obj_mat[:, tr_mask].mean(axis=1)
        best_g = 0
        best_val = float(fold_objs[0])
        for g_i in range(1, n_g):
            if float(fold_objs[g_i]) > best_val + 1e-9:
                best_val = float(fold_objs[g_i])
                best_g = g_i
        w_k = grid[best_g]
        fold_weights.append(round(w_k, 4))
        sc_k = z_front + w_k * delta
        for r in va_rows.tolist():
            cs, ce = int(dev_split.cand_indptr[r]), int(dev_split.cand_indptr[r + 1])
            oof_flat[cs:ce] = sc_k[cs:ce]

    front_recs = build_records_from_flat_scores(
        dev_split.session_ids,
        dev_split.user_keys,
        dev_split.cls_list,
        dev_split.trap,
        dev_split.cand_indptr,
        dev_split.gold_idx,
        dev_split.mp_rk,
        dev_split.pb_rk,
        z_front,
        tie_break_position=True,
    )
    oof_recs = build_records_from_flat_scores(
        dev_split.session_ids,
        dev_split.user_keys,
        dev_split.cls_list,
        dev_split.trap,
        dev_split.cand_indptr,
        dev_split.gold_idx,
        dev_split.mp_rk,
        dev_split.pb_rk,
        oof_flat,
        tie_break_position=True,
    )
    front_sm = summarize_dev5000_records(front_recs, compute_ci=False, verify_anchors=verify_anchors)
    oof_sm = summarize_dev5000_records(oof_recs, compute_ci=(n_boot > 0), verify_anchors=verify_anchors)
    paired_diff = compute_paired_diff_summary(oof_recs, front_recs, n_boot=max(100, n_boot), seed=0)

    grid_table = [
        {
            "w": round(grid[g_i], 4),
            "ALL_mrr": round(float(rr_mat[g_i].mean()), 4),
            "ALL_mrr_exact": round(float(rr_mat[g_i].mean()), 6),
            "TRAP_mrr": round(float(rr_mat[g_i, trap_mask].mean()), 4) if bool(trap_mask.any()) else 0.0,
            "NDCG10": round(float(ndcg10_mat[g_i].mean()), 4),
        }
        for g_i in range(n_g)
    ]

    return {
        "frontier_name": frontier_name,
        "frontier_mode": frontier_mode,
        "unit_std_delta": unit_std_delta,
        "w_zero_plus_continuity_proof": continuity,
        "frontier_ALL_mrr": front_sm["ALL"]["mrr"],
        "frontier_ALL_mrr_exact": front_sm["ALL"]["mrr_exact"],
        "frontier_TRAP_mrr": front_sm.get("TRAP", {}).get("mrr", 0.0),
        "frontier_repurchase_mrr": front_sm.get("repurchase", {}).get("mrr", 0.0),
        "frontier_new_category_mrr": front_sm.get("new_category", {}).get("mrr", 0.0),
        "oof_5fold_weights": fold_weights,
        "oof_ALL_mrr": oof_sm["ALL"]["mrr"],
        "oof_ALL_mrr_exact": oof_sm["ALL"]["mrr_exact"],
        "oof_TRAP_mrr": oof_sm.get("TRAP", {}).get("mrr", 0.0),
        "oof_TRAP_mrr_exact": oof_sm.get("TRAP", {}).get("mrr_exact", 0.0),
        "oof_NDCG10": oof_sm["ALL"]["ndcg10"],
        "oof_R1": oof_sm["ALL"]["r1"],
        "oof_R10": oof_sm["ALL"]["r10"],
        "oof_new_category_mrr": oof_sm.get("new_category", {}).get("mrr", 0.0),
        "oof_repurchase_mrr": oof_sm.get("repurchase", {}).get("mrr", 0.0),
        "oracle_peak_w": round(oracle_w, 4),
        "oracle_peak_ALL_mrr_exact": oracle_mrr_exact,
        "oracle_peak_TRAP_mrr": oracle_trap_mrr,
        "paired_1000x_user_bootstrap_vs_frontier": paired_diff,
        "oof_slices": oof_sm,
        "weight_grid_curve": grid_table,
        "oof_flat_scores": oof_flat.astype(np.float32),
        "oof_records": oof_recs,
    }
