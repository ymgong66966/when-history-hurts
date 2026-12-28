"""`dev5000` `float32` Evaluation with Exact Analytical Expected Tie-Breaking + `first_positive_rank`,
`< 1%` Tie-Rate & `gold_idx` Permutation Invariance Proofs, Direct `tau * s1 + delta` Anchored Eval,
and 5-Fold User-Disjoint OOF Residual Blending with 1,000x `user_key`-Clustered 95% Bootstrap CIs.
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
        ("expected_rank", pa.float64()),
        ("ties_other", pa.int64()),
        ("missing", pa.bool_()),
        ("rr", pa.float64()),
        ("cls", pa.string()),
        ("trap", pa.bool_()),
        ("mp_rk", pa.int64()),
        ("pb_rk", pa.int64()),
    ]
)

RAW_CENTERED_W_GRID: tuple[float, ...] = (
    0.0,
    0.02,
    0.05,
    0.08,
    0.12,
    0.16,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.65,
    0.80,
    1.00,
    1.25,
    1.50,
    2.00,
    2.50,
    3.00,
    4.00,
    5.00,
)

ZNORM_W_GRID: tuple[float, ...] = (
    0.0,
    0.005,
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.65,
    0.80,
    1.00,
)


def cast_and_check_float32_scores(flat_scores: np.ndarray, expected_len: int | None = None) -> np.ndarray:
    """Casts candidate scores strictly to `np.float32` and verifies finiteness & length."""
    sc = np.asarray(flat_scores, dtype=np.float32)
    if sc.ndim != 1:
        raise ValueError(f"Expected 1D flat_scores, got shape={sc.shape}")
    if expected_len is not None and sc.shape != (int(expected_len),):
        raise ValueError(f"flat_scores shape {sc.shape} != ({int(expected_len)},)")
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite float32 scores detected!")
    return sc


def session_exact_tie_broken_metrics_f32(
    scores_1d: np.ndarray,
    gold_idx: int,
) -> dict[str, Any]:
    """Computes `first_positive_rank` + exact analytical expected tie-broken metrics on `float32` scores.

    Let `s = sum(sc > sc[gold_idx])` and `t = sum(sc == sc[gold_idx]) - 1` (`m = t + 1` tied items at `g_sc`).
    Under uniform tie-breaking over ranks `{s + 1, ..., s + m}`:
      - When `t == 0`: exact canonical `first_positive_rank = 1 + s`, `rr = 1 / (1 + s)`.
      - When `t > 0`: exact analytical expectation `(1 / m) * sum_{j=0}^t f(s + 1 + j)`.
    100% invariant to any permutation of `(scores_1d, gold_idx)` and immune to constant-score tie cheats.
    """
    sc = np.asarray(scores_1d, dtype=np.float32)
    n_c = int(sc.shape[0])
    g = int(gold_idx)
    if sc.ndim != 1 or not (0 <= g < n_c):
        raise ValueError(f"Invalid scores shape={sc.shape} or gold_idx={gold_idx}")
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite float32 candidate scores in session_exact_tie_broken_metrics_f32")

    g_sc = sc[g]
    s = int(np.sum(sc > g_sc))
    t = int(np.sum(sc == g_sc)) - 1
    rk_first = 1 + s

    if t == 0:
        rk_f = float(rk_first)
        return {
            "rk_first": rk_first,
            "exp_rk": rk_f,
            "ties_other": 0,
            "has_gold_tie": False,
            "rr": 1.0 / rk_f,
            "ndcg5": (1.0 / float(np.log2(rk_f + 1.0))) if rk_first <= 5 else 0.0,
            "ndcg10": (1.0 / float(np.log2(rk_f + 1.0))) if rk_first <= 10 else 0.0,
            "r1": 1.0 if rk_first <= 1 else 0.0,
            "r3": 1.0 if rk_first <= 3 else 0.0,
            "r5": 1.0 if rk_first <= 5 else 0.0,
            "r10": 1.0 if rk_first <= 10 else 0.0,
        }

    r_tied = np.arange(s + 1, s + t + 2, dtype=np.float64)
    inv_log2 = 1.0 / np.log2(r_tied + 1.0)
    return {
        "rk_first": rk_first,
        "exp_rk": float(1 + s) + 0.5 * float(t),
        "ties_other": t,
        "has_gold_tie": True,
        "rr": float(np.mean(1.0 / r_tied)),
        "ndcg5": float(np.mean(np.where(r_tied <= 5.0, inv_log2, 0.0))),
        "ndcg10": float(np.mean(np.where(r_tied <= 10.0, inv_log2, 0.0))),
        "r1": float(np.mean(r_tied <= 1.0)),
        "r3": float(np.mean(r_tied <= 3.0)),
        "r5": float(np.mean(r_tied <= 5.0)),
        "r10": float(np.mean(r_tied <= 10.0)),
    }


def eval_expected_rr_and_ndcg10_fast_f32(
    flat_scores: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast vectorized/loop `float32` analytical expected `(rr_vec, ndcg10_vec, gold_tie_rate)` across a split."""
    sc = cast_and_check_float32_scores(flat_scores, expected_len=int(cand_indptr[-1]))
    n = len(gold_idx)
    rr_vec = np.empty(n, dtype=np.float64)
    ndcg10_vec = np.empty(n, dtype=np.float64)
    n_ties = 0
    for i in range(n):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = sc[cs:ce]
        g_sc = seg[int(gold_idx[i])]
        s = int(np.sum(seg > g_sc))
        t = int(np.sum(seg == g_sc)) - 1
        if t == 0:
            rk = s + 1
            rr_vec[i] = 1.0 / float(rk)
            ndcg10_vec[i] = (1.0 / float(np.log2(float(rk) + 1.0))) if rk <= 10 else 0.0
        else:
            n_ties += 1
            r_tied = np.arange(s + 1, s + t + 2, dtype=np.float64)
            rr_vec[i] = float(np.mean(1.0 / r_tied))
            ndcg10_vec[i] = float(np.mean(np.where(r_tied <= 10.0, 1.0 / np.log2(r_tied + 1.0), 0.0)))
    return rr_vec, ndcg10_vec, float(n_ties) / float(max(1, n))


def verify_float32_tie_rate_and_perm_invariance(
    flat_scores: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    max_tie_rate: float = 0.01,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Hard-verifies `float32` `gold_tie_rate < 1%` AND exact `gold_idx` permutation invariance across all sessions."""
    sc = cast_and_check_float32_scores(flat_scores, expected_len=int(cand_indptr[-1]))
    n = len(gold_idx)
    rng = np.random.default_rng(seed)

    perm_sc = np.empty_like(sc, dtype=np.float32)
    perm_gold = np.empty(n, dtype=np.int32)
    dup_fracs: list[float] = []

    orig_rr = np.empty(n, dtype=np.float64)
    orig_ndcg10 = np.empty(n, dtype=np.float64)
    orig_r1 = np.empty(n, dtype=np.float64)
    n_gold_ties = 0

    for i in range(n):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = sc[cs:ce]
        n_c = ce - cs
        m0 = session_exact_tie_broken_metrics_f32(seg, int(gold_idx[i]))
        orig_rr[i] = m0["rr"]
        orig_ndcg10[i] = m0["ndcg10"]
        orig_r1[i] = m0["r1"]
        if m0["has_gold_tie"]:
            n_gold_ties += 1
        if n_c >= 2:
            dup_fracs.append(float(n_c - len(np.unique(seg))) / float(n_c - 1))

        p_order = rng.permutation(n_c)
        perm_sc[cs:ce] = seg[p_order]
        perm_gold[i] = int(np.flatnonzero(p_order == int(gold_idx[i]))[0])

    gold_tie_rate = float(n_gold_ties) / float(max(1, n))
    any_dup_frac = float(np.mean(dup_fracs)) if dup_fracs else 0.0
    if gold_tie_rate >= float(max_tie_rate):
        raise AssertionError(
            f"HARD TIE-RATE FALSIFIER FAILED: float32 gold_tie_rate={gold_tie_rate:.5f} >= {max_tie_rate:.4f} (1%)"
        )

    perm_rr = np.empty(n, dtype=np.float64)
    perm_ndcg10 = np.empty(n, dtype=np.float64)
    perm_r1 = np.empty(n, dtype=np.float64)
    for i in range(n):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        mp = session_exact_tie_broken_metrics_f32(perm_sc[cs:ce], int(perm_gold[i]))
        perm_rr[i] = mp["rr"]
        perm_ndcg10[i] = mp["ndcg10"]
        perm_r1[i] = mp["r1"]

    max_rr_diff = float(np.max(np.abs(orig_rr - perm_rr))) if n > 0 else 0.0
    max_ndcg_diff = float(np.max(np.abs(orig_ndcg10 - perm_ndcg10))) if n > 0 else 0.0
    max_r1_diff = float(np.max(np.abs(orig_r1 - perm_r1))) if n > 0 else 0.0
    if max(max_rr_diff, max_ndcg_diff, max_r1_diff) > 1e-12:
        raise AssertionError(
            f"FATAL PERMUTATION INVARIANCE VIOLATION: max_rr_diff={max_rr_diff}, "
            f"max_ndcg10_diff={max_ndcg_diff}, max_r1_diff={max_r1_diff}"
        )

    return {
        "dtype": "float32",
        "n_sessions": n,
        "gold_tie_count": n_gold_ties,
        "gold_tie_rate": round(gold_tie_rate, 6),
        "mean_within_session_dup_frac": round(any_dup_frac, 6),
        "tie_rate_lt_1pct_verified": True,
        "perm_invariance_max_rr_diff": max_rr_diff,
        "perm_invariance_verified": True,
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


def build_records_from_flat_scores_f32(
    session_ids: np.ndarray,
    user_keys: Sequence[str],
    cls_list: Sequence[str],
    trap: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    mp_rk: np.ndarray,
    pb_rk: np.ndarray,
    flat_scores: np.ndarray,
) -> list[dict[str, Any]]:
    """Builds per-session `dev5000` evaluation records on `float32` scores with exact analytical tie-breaking."""
    sc_all = cast_and_check_float32_scores(flat_scores, expected_len=int(cand_indptr[-1]))
    records: list[dict[str, Any]] = []
    for i in range(len(session_ids)):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        m = session_exact_tie_broken_metrics_f32(sc_all[cs:ce], int(gold_idx[i]))
        m_rk = int(mp_rk[i])
        p_rk = int(pb_rk[i])
        records.append(
            {
                "session_id": int(session_ids[i]),
                "user_key": str(user_keys[i]),
                "cls": str(cls_list[i]),
                "trap": bool(trap[i]),
                "rk_first": int(m["rk_first"]),
                "exp_rk": float(m["exp_rk"]),
                "ties_other": int(m["ties_other"]),
                "has_gold_tie": bool(m["has_gold_tie"]),
                "rr": float(m["rr"]),
                "ndcg5": float(m["ndcg5"]),
                "ndcg10": float(m["ndcg10"]),
                "r1": float(m["r1"]),
                "r3": float(m["r3"]),
                "r5": float(m["r5"]),
                "r10": float(m["r10"]),
                "mp_rk": m_rk,
                "mp_rr": 1.0 / float(m_rk),
                "pb_rk": p_rk,
                "pb_rr": 1.0 / float(p_rk),
            }
        )
    return records


def summarize_dev5000_records(
    records: list[dict[str, Any]],
    compute_ci: bool = True,
    verify_anchors: bool = True,
) -> dict[str, dict[str, Any]]:
    """Summarizes locked `dev5000` records across `ALL`, `TRAP`, and 6 behavioral classes."""
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        if sn == "ALL":
            ps = records
        elif sn == "TRAP":
            ps = [p for p in records if bool(p["trap"])]
        else:
            ps = [p for p in records if str(p["cls"]) == sn]
        if not ps:
            continue

        rrs = np.array([float(p["rr"]) for p in ps], dtype=np.float64)
        mp_rrs = np.array([float(p["mp_rr"]) for p in ps], dtype=np.float64)
        pb_rrs = np.array([float(p["pb_rr"]) for p in ps], dtype=np.float64)
        ties = np.array([bool(p["has_gold_tie"]) for p in ps], dtype=np.bool_)

        d: dict[str, Any] = {
            "n": len(ps),
            "mrr": round(float(np.mean(rrs)), 4),
            "mrr_exact": round(float(np.mean(rrs)), 6),
            "ndcg5": round(float(np.mean([float(p["ndcg5"]) for p in ps])), 4),
            "ndcg10": round(float(np.mean([float(p["ndcg10"]) for p in ps])), 4),
            "r1": round(float(np.mean([float(p["r1"]) for p in ps])), 4),
            "r3": round(float(np.mean([float(p["r3"]) for p in ps])), 4),
            "r5": round(float(np.mean([float(p["r5"]) for p in ps])), 4),
            "r10": round(float(np.mean([float(p["r10"]) for p in ps])), 4),
            "gold_tie_rate": round(float(np.mean(ties)), 6),
            "mem_pop_mrr": round(float(np.mean(mp_rrs)), 4),
            "pop_bm25_mrr": round(float(np.mean(pb_rrs)), 4),
        }
        d["vs_mem_pop"] = round(d["mrr"] - d["mem_pop_mrr"], 4)
        d["vs_pop_bm25"] = round(d["mrr"] - d["pop_bm25_mrr"], 4)
        if sn == "TRAP":
            d["vs_no_hist_02185"] = round(d["mrr"] - NO_HISTORY_TRAP_MRR_ANCHOR, 4)

        if compute_ci:
            d["mrr_ci"] = paired_user_bootstrap_ci([(str(p["user_key"]), float(p["rr"])) for p in ps])
            d["vs_mem_pop_ci"] = paired_user_bootstrap_ci(
                [(str(p["user_key"]), float(p["rr"]) - float(p["mp_rr"])) for p in ps]
            )
            if sn in ("ALL", "TRAP", "new_category", "repurchase"):
                for mk in ("ndcg10", "r1", "r10"):
                    d[f"{mk}_ci"] = paired_user_bootstrap_ci([(str(p["user_key"]), float(p[mk])) for p in ps])
        out[sn] = d

    if verify_anchors and len(records) == 5000:
        if abs(out["ALL"]["mem_pop_mrr"] - CANONICAL_DEV5000_MEM_POP_MRR) > 1e-4:
            raise AssertionError(f"Canonical dev5000 ALL mem_pop_mrr drift: got {out['ALL']['mem_pop_mrr']}")
        if abs(out["ALL"]["pop_bm25_mrr"] - CANONICAL_DEV5000_POP_BM25_MRR) > 1e-4:
            raise AssertionError(f"Canonical dev5000 ALL pop_bm25_mrr drift: got {out['ALL']['pop_bm25_mrr']}")
        if abs(out["no_history"]["mem_pop_mrr"] - CANONICAL_DEV5000_NO_HIST_MEM_POP_MRR) > 1e-4:
            raise AssertionError(f"Canonical dev5000 no_history mem_pop_mrr drift: got {out['no_history']['mem_pop_mrr']}")
    return out


def compute_paired_diff_summary(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Computes paired differences (A minus B) + 1,000x `user_key`-clustered 95% bootstrap CIs across all slices."""
    if len(records_a) != len(records_b):
        raise ValueError(f"Record length mismatch: {len(records_a)} vs {len(records_b)}")
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        idxs: list[int] = []
        for idx_i, (ra, rb) in enumerate(zip(records_a, records_b)):
            if int(ra["session_id"]) != int(rb["session_id"]):
                raise AssertionError(f"Session alignment mismatch: {ra['session_id']} != {rb['session_id']}")
            take = True if sn == "ALL" else (bool(ra["trap"]) if sn == "TRAP" else (str(ra["cls"]) == sn))
            if take:
                idxs.append(idx_i)
        if not idxs:
            continue

        mrr_pairs = [(str(records_a[i]["user_key"]), float(records_a[i]["rr"]) - float(records_b[i]["rr"])) for i in idxs]
        diffs = [d for _, d in mrr_pairs]
        ci4 = paired_user_bootstrap_ci(mrr_pairs, n_boot=n_boot, seed=seed, decimals=4)
        ci6 = paired_user_bootstrap_ci(mrr_pairs, n_boot=n_boot, seed=seed, decimals=6)
        row: dict[str, Any] = {
            "n": len(idxs),
            "diff_mrr": round(float(np.mean(diffs)), 4),
            "diff_mrr_exact": round(float(np.mean(diffs)), 6),
            "diff_bps": round(float(np.mean(diffs)) * 10000.0, 2),
            "ci_95": ci4,
            "ci_95_exact": ci6,
            "ci_excludes_zero_pos": bool(ci6[0] > 0.0),
        }
        if sn in ("ALL", "TRAP", "new_category", "repurchase"):
            for mk in ("ndcg10", "r1", "r10"):
                mp = [(str(records_a[i]["user_key"]), float(records_a[i][mk]) - float(records_b[i][mk])) for i in idxs]
                md = [d for _, d in mp]
                row[f"diff_{mk}"] = round(float(np.mean(md)), 4)
                row[f"diff_{mk}_exact"] = round(float(np.mean(md)), 6)
                row[f"ci_95_{mk}"] = paired_user_bootstrap_ci(mp, n_boot=n_boot, seed=seed, decimals=4)
        out[sn] = row
    return out


def write_dev5000_ranks_parquet(
    records: list[dict[str, Any]],
    path: str,
    expected_sids: list[int] | None = None,
) -> pa.Table:
    arrays = [
        pa.array([int(r["session_id"]) for r in records], type=pa.int64()),
        pa.array([str(r["user_key"]) for r in records], type=pa.string()),
        pa.array([int(r["rk_first"]) for r in records], type=pa.int64()),
        pa.array([float(r["exp_rk"]) for r in records], type=pa.float64()),
        pa.array([int(r["ties_other"]) for r in records], type=pa.int64()),
        pa.array([False for _ in records], type=pa.bool_()),
        pa.array([float(r["rr"]) for r in records], type=pa.float64()),
        pa.array([str(r["cls"]) for r in records], type=pa.string()),
        pa.array([bool(r["trap"]) for r in records], type=pa.bool_()),
        pa.array([int(r["mp_rk"]) for r in records], type=pa.int64()),
        pa.array([int(r["pb_rk"]) for r in records], type=pa.int64()),
    ]
    tbl = pa.Table.from_arrays(arrays, schema=RANKS_ARROW_SCHEMA)
    if expected_sids is not None and tbl["session_id"].to_pylist() != expected_sids:
        raise AssertionError(f"dev5000 session_id mismatch when writing {path}")
    pq.write_table(tbl, path, compression="zstd")
    return tbl


def build_standalone_top20_uncapped_scores_f32(
    cand_indptr: np.ndarray,
    stage1_tail_logits: np.ndarray,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    sel_jina_cos: np.ndarray,
) -> np.ndarray:
    """Orders blind Top-20 strictly by `sel_jina_cos` (`100.0 + cos_f32`), keeping non-Top-20 tail at `s1 - 100.0`.
    Inside Top-20 (100% of ranks 1..20), Stage-1 scores have ZERO influence; outside Top-20, distinct tail scores prevent artificial constant ties.
    """
    s1 = cast_and_check_float32_scores(stage1_tail_logits, expected_len=int(cand_indptr[-1]))
    cos = cast_and_check_float32_scores(sel_jina_cos, expected_len=len(sel_global))
    out = (s1 - np.float32(100.0)).astype(np.float32)
    for i in range(len(cand_indptr) - 1):
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        if se > ss:
            g_idx = sel_global[ss:se]
            out[g_idx] = (np.float32(100.0) + cos[ss:se]).astype(np.float32)
    return out


def build_direct_zero_param_anchored_scores_f32(
    cand_indptr: np.ndarray,
    anchor_flat_logits: np.ndarray,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    sel_jina_cos: np.ndarray,
    tau: float,
    beta: float,
) -> np.ndarray:
    """Computes zero-extra-parameter direct anchored `float32` logits:
      `s_final[top20] = tau * s_anchor[top20] + beta * (cos_f32 - mean(cos_f32))`
      `s_final[~top20] = tau * s_anchor[~top20]`
    """
    s_anc = cast_and_check_float32_scores(anchor_flat_logits, expected_len=int(cand_indptr[-1]))
    cos = cast_and_check_float32_scores(sel_jina_cos, expected_len=len(sel_global))
    tau_f = float(tau)
    beta_f = float(beta)
    out = (np.float32(tau_f) * s_anc).astype(np.float32)
    for i in range(len(cand_indptr) - 1):
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        if (se - ss) >= 2:
            g_idx = sel_global[ss:se]
            seg = cos[ss:se].astype(np.float64)
            delta = (beta_f * (seg - float(seg.mean()))).astype(np.float32)
            out[g_idx] = (out[g_idx].astype(np.float64) + delta.astype(np.float64)).astype(np.float32)
    return out


def build_topk_sparse_delta_f32(
    cand_indptr: np.ndarray,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    sel_jina_cos: np.ndarray,
    unit_std: bool = False,
) -> np.ndarray:
    """Builds `[C_tot]` `float32` zero-mean Top-K residual vector (`0.0` outside Top-K)."""
    cos = cast_and_check_float32_scores(sel_jina_cos, expected_len=len(sel_global))
    delta = np.zeros(int(cand_indptr[-1]), dtype=np.float32)
    for i in range(len(cand_indptr) - 1):
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        if (se - ss) >= 2:
            g_idx = sel_global[ss:se]
            seg = cos[ss:se].astype(np.float64)
            centered = seg - float(seg.mean())
            if unit_std:
                sd = float(seg.std())
                delta[g_idx] = (centered / (sd + 1e-5)).astype(np.float32) if sd > 1e-7 else np.float32(0.0)
            else:
                delta[g_idx] = centered.astype(np.float32)
    return delta


def build_full_pool_centered_delta_f32(
    cand_indptr: np.ndarray,
    full_jina_cos: np.ndarray,
    unit_std: bool = False,
) -> np.ndarray:
    """Builds `[C_tot]` `float32` per-session centered / z-normalized residual across ALL uncapped candidates."""
    cos = cast_and_check_float32_scores(full_jina_cos, expected_len=int(cand_indptr[-1]))
    delta = np.zeros_like(cos, dtype=np.float32)
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        if (ce - cs) >= 2:
            seg = cos[cs:ce].astype(np.float64)
            centered = seg - float(seg.mean())
            if unit_std:
                sd = float(seg.std())
                delta[cs:ce] = (centered / (sd + 1e-5)).astype(np.float32) if sd > 1e-7 else np.float32(0.0)
            else:
                delta[cs:ce] = centered.astype(np.float32)
    return delta


def evaluate_5fold_user_oof_blend_f32(
    anchor_name: str,
    anchor_flat_logits: np.ndarray,
    dev_split: CleanCSRSplit,
    delta_raw_f32: np.ndarray,
    delta_znorm_f32: np.ndarray,
    n_boot: int = 1000,
    verify_anchors: bool = True,
) -> dict[str, Any]:
    """Strict 5-fold user-disjoint OOF residual blend on `float32` scores (`md5(user_key) % 5`, 0 user overlap).

    Evaluates:
      1. `raw_centered`: `(anchor_f32 + w * delta_raw_f32).astype(np.float32)` over `RAW_CENTERED_W_GRID`
      2. `znorm`:        `(anchor_f32 + w * delta_znorm_f32).astype(np.float32)` over `ZNORM_W_GRID`
      3. `nested_5fold`: inner-CV selection over `(family, w)` strictly on `folds != f`
    """
    anc_f32 = cast_and_check_float32_scores(anchor_flat_logits, expected_len=int(dev_split.cand_indptr[-1]))
    d_raw = cast_and_check_float32_scores(delta_raw_f32, expected_len=len(anc_f32))
    d_zn = cast_and_check_float32_scores(delta_znorm_f32, expected_len=len(anc_f32))

    anc_proof = verify_float32_tie_rate_and_perm_invariance(anc_f32, dev_split.cand_indptr, dev_split.gold_idx)
    anc_recs = build_records_from_flat_scores_f32(
        dev_split.session_ids,
        dev_split.user_keys,
        dev_split.cls_list,
        dev_split.trap,
        dev_split.cand_indptr,
        dev_split.gold_idx,
        dev_split.mp_rk,
        dev_split.pb_rk,
        anc_f32,
    )
    anc_sm = summarize_dev5000_records(anc_recs, compute_ci=False, verify_anchors=verify_anchors)

    folds = assign_user_key_hash_folds(dev_split.user_keys, n_folds=5)
    n_sess = len(dev_split)
    trap_mask = np.asarray(dev_split.trap, dtype=np.bool_)

    candidates_spec: list[tuple[str, np.ndarray, tuple[float, ...]]] = [
        ("raw_centered", d_raw, RAW_CENTERED_W_GRID),
        ("znorm", d_zn, ZNORM_W_GRID),
    ]

    precomp: dict[str, dict[str, Any]] = {}
    family_reports: dict[str, Any] = {}

    for fam_nm, d_vec, w_grid in candidates_spec:
        n_g = len(w_grid)
        rr_mat = np.empty((n_g, n_sess), dtype=np.float64)
        ndcg_mat = np.empty((n_g, n_sess), dtype=np.float64)
        for g_i, wv in enumerate(w_grid):
            blended = (anc_f32 + np.float32(wv) * d_vec).astype(np.float32)
            rr_v, nd_v, _ = eval_expected_rr_and_ndcg10_fast_f32(blended, dev_split.cand_indptr, dev_split.gold_idx)
            rr_mat[g_i] = rr_v
            ndcg_mat[g_i] = nd_v
        obj_mat = rr_mat + 0.02 * ndcg_mat
        precomp[fam_nm] = {"delta": d_vec, "grid": w_grid, "rr_mat": rr_mat, "ndcg_mat": ndcg_mat, "obj_mat": obj_mat}

        oof_flat = np.empty_like(anc_f32, dtype=np.float32)
        fold_ws: list[float] = []
        for fk in range(5):
            tr_mask = folds != fk
            va_rows = np.flatnonzero(folds == fk)
            tr_objs = obj_mat[:, tr_mask].mean(axis=1)
            best_g = 0
            best_val = float(tr_objs[0])
            for g_i in range(1, n_g):
                if float(tr_objs[g_i]) > best_val + 1e-8:
                    best_val = float(tr_objs[g_i])
                    best_g = g_i
            w_k = float(w_grid[best_g])
            fold_ws.append(round(w_k, 4))
            sc_k = (anc_f32 + np.float32(w_k) * d_vec).astype(np.float32)
            for r in va_rows.tolist():
                cs, ce = int(dev_split.cand_indptr[r]), int(dev_split.cand_indptr[r + 1])
                oof_flat[cs:ce] = sc_k[cs:ce]

        oof_proof = verify_float32_tie_rate_and_perm_invariance(oof_flat, dev_split.cand_indptr, dev_split.gold_idx)
        oof_recs = build_records_from_flat_scores_f32(
            dev_split.session_ids,
            dev_split.user_keys,
            dev_split.cls_list,
            dev_split.trap,
            dev_split.cand_indptr,
            dev_split.gold_idx,
            dev_split.mp_rk,
            dev_split.pb_rk,
            oof_flat,
        )
        oof_sm = summarize_dev5000_records(oof_recs, compute_ci=(n_boot > 0), verify_anchors=verify_anchors)
        paired = compute_paired_diff_summary(oof_recs, anc_recs, n_boot=max(100, n_boot), seed=0) if n_boot > 0 else {}

        oracle_idx = int(np.argmax(rr_mat.mean(axis=1)))
        family_reports[fam_nm] = {
            "fold_weights": fold_ws,
            "mean_w": round(float(np.mean(fold_ws)), 4),
            "oof_ALL_mrr": oof_sm["ALL"]["mrr"],
            "oof_ALL_mrr_exact": oof_sm["ALL"]["mrr_exact"],
            "oof_TRAP_mrr": oof_sm.get("TRAP", {}).get("mrr", 0.0),
            "oof_TRAP_mrr_exact": oof_sm.get("TRAP", {}).get("mrr_exact", 0.0),
            "oof_NDCG10": oof_sm["ALL"]["ndcg10"],
            "oof_R1": oof_sm["ALL"]["r1"],
            "delta_vs_anchor_ALL_exact": round(float(oof_sm["ALL"]["mrr_exact"]) - float(anc_sm["ALL"]["mrr_exact"]), 6),
            "delta_vs_anchor_ALL_bps": round(
                (float(oof_sm["ALL"]["mrr_exact"]) - float(anc_sm["ALL"]["mrr_exact"])) * 10000.0, 2
            ),
            "oracle_peak_w": round(float(w_grid[oracle_idx]), 4),
            "oracle_peak_ALL_mrr_exact": round(float(rr_mat[oracle_idx].mean()), 6),
            "oracle_peak_TRAP_mrr": round(float(rr_mat[oracle_idx, trap_mask].mean()), 4) if bool(trap_mask.any()) else 0.0,
            "tie_and_perm_proof": oof_proof,
            "paired_vs_anchor": paired,
            "oof_slices": oof_sm,
            "_oof_flat": oof_flat,
            "_oof_recs": oof_recs,
        }

    # Nested 5-fold inner-CV selection across (family, w)
    nested_flat = np.empty_like(anc_f32, dtype=np.float32)
    nested_choices: list[dict[str, Any]] = []
    for fk in range(5):
        tr_mask = folds != fk
        va_rows = np.flatnonzero(folds == fk)
        best_fam = "znorm"
        best_w = 0.0
        best_val = float(precomp["znorm"]["obj_mat"][0, tr_mask].mean())
        for fam_nm, _, w_grid in candidates_spec:
            tr_objs = precomp[fam_nm]["obj_mat"][:, tr_mask].mean(axis=1)
            for g_i, wv in enumerate(w_grid):
                if float(tr_objs[g_i]) > best_val + 1e-8:
                    best_val = float(tr_objs[g_i])
                    best_fam = fam_nm
                    best_w = float(wv)
        nested_choices.append({"fold": fk, "family": best_fam, "w": round(best_w, 4)})
        sc_k = (anc_f32 + np.float32(best_w) * precomp[best_fam]["delta"]).astype(np.float32)
        for r in va_rows.tolist():
            cs, ce = int(dev_split.cand_indptr[r]), int(dev_split.cand_indptr[r + 1])
            nested_flat[cs:ce] = sc_k[cs:ce]

    nested_proof = verify_float32_tie_rate_and_perm_invariance(nested_flat, dev_split.cand_indptr, dev_split.gold_idx)
    nested_recs = build_records_from_flat_scores_f32(
        dev_split.session_ids,
        dev_split.user_keys,
        dev_split.cls_list,
        dev_split.trap,
        dev_split.cand_indptr,
        dev_split.gold_idx,
        dev_split.mp_rk,
        dev_split.pb_rk,
        nested_flat,
    )
    nested_sm = summarize_dev5000_records(nested_recs, compute_ci=(n_boot > 0), verify_anchors=verify_anchors)
    nested_paired = compute_paired_diff_summary(nested_recs, anc_recs, n_boot=max(100, n_boot), seed=0) if n_boot > 0 else {}

    zn_rep = family_reports["znorm"]
    raw_rep = family_reports["raw_centered"]
    zn_flat = zn_rep.pop("_oof_flat")
    zn_recs = zn_rep.pop("_oof_recs")
    raw_rep.pop("_oof_flat")
    raw_rep.pop("_oof_recs")
    _ = zn_flat, zn_recs

    return {
        "anchor_name": anchor_name,
        "anchor_ALL_mrr": anc_sm["ALL"]["mrr"],
        "anchor_ALL_mrr_exact": anc_sm["ALL"]["mrr_exact"],
        "anchor_TRAP_mrr": anc_sm.get("TRAP", {}).get("mrr", 0.0),
        "anchor_NDCG10": anc_sm["ALL"]["ndcg10"],
        "anchor_R1": anc_sm["ALL"]["r1"],
        "anchor_tie_and_perm_proof": anc_proof,
        "znorm_5fold_oof": zn_rep,
        "raw_centered_5fold_oof": raw_rep,
        "nested_5fold_oof": {
            "fold_choices": nested_choices,
            "oof_ALL_mrr": nested_sm["ALL"]["mrr"],
            "oof_ALL_mrr_exact": nested_sm["ALL"]["mrr_exact"],
            "oof_TRAP_mrr": nested_sm.get("TRAP", {}).get("mrr", 0.0),
            "oof_TRAP_mrr_exact": nested_sm.get("TRAP", {}).get("mrr_exact", 0.0),
            "oof_NDCG10": nested_sm["ALL"]["ndcg10"],
            "oof_R1": nested_sm["ALL"]["r1"],
            "delta_vs_anchor_ALL_exact": round(
                float(nested_sm["ALL"]["mrr_exact"]) - float(anc_sm["ALL"]["mrr_exact"]), 6
            ),
            "delta_vs_anchor_ALL_bps": round(
                (float(nested_sm["ALL"]["mrr_exact"]) - float(anc_sm["ALL"]["mrr_exact"])) * 10000.0, 2
            ),
            "tie_and_perm_proof": nested_proof,
            "paired_vs_anchor": nested_paired,
            "oof_slices": nested_sm,
        },
        "oof_flat_scores": nested_flat,
        "oof_records": nested_recs,
    }
