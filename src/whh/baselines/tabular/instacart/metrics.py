"""Strict `first_positive_rank` multi-metric evaluation, 1000x user-clustered bootstrap CIs, and ranks.parquet I/O for Instacart."""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from whh.baselines.tabular.instacart.features import CompactInstacartSplit
from whh.baselines.tabular.metrics import (
    RANKS_PARQUET_SCHEMA,
    verify_ranks_parquet,
    write_ranks_parquet,
)

BENCHMARK_SEED = 20261221
BOOTSTRAP_SEED = 0
N_BOOTSTRAP = 1000
TIE_TOL = 1e-9

METRIC_KEYS_7: tuple[str, ...] = ("mrr", "ndcg5", "ndcg10", "r1", "r3", "r5", "r10")
SIX_CLASSES: tuple[str, ...] = (
    "repurchase",
    "reclick",
    "new_in_bought_category",
    "new_in_clicked_category",
    "new_category",
    "no_history",
)
INSTACART_SLICES: tuple[str, ...] = ("ALL", "TRAP", "non_trap_explore") + SIX_CLASSES


def eval_single_session_first_positive(
    session_id: int,
    cands: np.ndarray,
    scores: np.ndarray,
    first_gold_idx: int,
    tol: float = TIE_TOL,
) -> tuple[int, bool, np.ndarray]:
    """Compute SHA-256 tie-broken `first_positive_rank` + exact uniform tie-block expectation for `first_gold_idx` ONLY."""
    g_idx = int(first_gold_idx)
    if g_idx < 0 or g_idx >= len(cands):
        raise ValueError(f"Invalid first_gold_idx={g_idx} for session {session_id} (len={len(cands)})")
    gold_ik = int(cands[g_idx])
    g_sc = float(scores[g_idx])

    strictly_greater = 0
    tied_iks: list[int] = []
    for j in range(len(scores)):
        sj = float(scores[j])
        if sj > g_sc + tol:
            strictly_greater += 1
        elif abs(sj - g_sc) <= tol:
            tied_iks.append(int(cands[j]))

    m = len(tied_iks)
    assert m >= 1 and gold_ik in tied_iks
    had_tie = m > 1
    lo = 1 + strictly_greater
    hi = lo + m - 1

    if not had_tie:
        first_rk = lo
    else:
        tied_sorted = sorted(
            tied_iks,
            key=lambda it: hashlib.sha256(f"{BENCHMARK_SEED}:{session_id}:{it}".encode("utf-8")).digest(),
        )
        first_rk = lo + tied_sorted.index(gold_ik)

    inv_m = 1.0 / float(m)
    mrr = ndcg5 = ndcg10 = r1 = r3 = r5 = r10 = 0.0
    for r in range(lo, hi + 1):
        mrr += inv_m / float(r)
        if r <= 1:
            r1 += inv_m
        if r <= 3:
            r3 += inv_m
        if r <= 5:
            r5 += inv_m
            ndcg5 += inv_m / math.log2(r + 1.0)
        if r <= 10:
            r10 += inv_m
            ndcg10 += inv_m / math.log2(r + 1.0)

    analytic_vec = np.array([mrr, ndcg5, ndcg10, r1, r3, r5, r10], dtype=np.float64)
    return int(first_rk), bool(had_tie), analytic_vec


def per_session_metrics_from_ranks(ranks: np.ndarray) -> np.ndarray:
    """Convert 1-indexed integer `first_positive_rank` `(N,)` into `(N, 7)` metric matrix."""
    r = np.asarray(ranks, dtype=np.float64)
    inv_log2 = 1.0 / np.log2(r + 1.0)
    return np.column_stack(
        [
            1.0 / r,
            np.where(r <= 5.0, inv_log2, 0.0),
            np.where(r <= 10.0, inv_log2, 0.0),
            (r <= 1.0).astype(np.float64),
            (r <= 3.0).astype(np.float64),
            (r <= 5.0).astype(np.float64),
            (r <= 10.0).astype(np.float64),
        ]
    )


def compute_session_ranks_and_analytic_matrices(
    split: CompactInstacartSplit,
    scores: np.ndarray,
    tol: float = TIE_TOL,
) -> dict[str, Any]:
    """Vectorized `first_positive_rank` fast-path + exact tie-block fallback (`first_gold_idx` ONLY)."""
    sc = np.asarray(scores, dtype=np.float64)
    if sc.shape != split.cands.shape:
        raise ValueError(f"Scores shape {sc.shape} != split candidates shape {split.cands.shape}")
    if not bool(np.isfinite(sc).all()):
        sc = np.where(np.isfinite(sc), sc, -1e30)

    n_sess = sc.shape[0]
    row_arange = np.arange(n_sess, dtype=np.int64)
    gold_sc = sc[row_arange, split.first_gold_idx][:, None]

    tied_with_gold_cnt = (np.abs(sc - gold_sc) <= tol).sum(axis=1)
    tie_mask = tied_with_gold_cnt > 1

    first_ranks = (1 + (sc > (gold_sc + tol)).sum(axis=1)).astype(np.int64)
    mat_metrics = per_session_metrics_from_ranks(first_ranks)
    analytic_metrics = mat_metrics.copy()

    tied_indices = np.flatnonzero(tie_mask)
    for idx_i in tied_indices:
        i = int(idx_i)
        f_rk, _, ana_vec = eval_single_session_first_positive(
            session_id=int(split.sids[i]),
            cands=split.cands[i],
            scores=sc[i],
            first_gold_idx=int(split.first_gold_idx[i]),
            tol=tol,
        )
        first_ranks[i] = f_rk
        analytic_metrics[i] = ana_vec

    if tied_indices.size > 0:
        mat_metrics = per_session_metrics_from_ranks(first_ranks)

    return dict(
        first_positive_ranks=first_ranks,
        n_tied_sessions=int(tied_indices.size),
        materialized_mat=mat_metrics,
        analytic_mat=analytic_metrics,
    )


def cluster_bootstrap_matrix(
    user_keys: np.ndarray | list[str],
    mat: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Vectorized 1,000x user_key-clustered session-weighted bootstrap 95% percentile CIs (`seed=0`)."""
    n_rows, n_cols = mat.shape
    if n_rows == 0:
        z = np.zeros(n_cols, dtype=np.float64)
        return z, z, z, 0, 0

    u_to_i: dict[str, int] = {}
    u_idx = np.empty(n_rows, dtype=np.int64)
    for r_i, u in enumerate(user_keys):
        u_s = str(u)
        idx = u_to_i.get(u_s)
        if idx is None:
            idx = len(u_to_i)
            u_to_i[u_s] = idx
        u_idx[r_i] = idx

    n_u = len(u_to_i)
    u_cnt = np.bincount(u_idx, minlength=n_u).astype(np.float64)
    u_sum = np.zeros((n_u, n_cols), dtype=np.float64)
    np.add.at(u_sum, u_idx, mat)

    point = mat.mean(axis=0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_u, size=(n_boot, n_u))
    samp_cnt = u_cnt[draws].sum(axis=1, keepdims=True)
    samp_sum = u_sum[draws].sum(axis=1)
    boot_means = samp_sum / samp_cnt
    lo, hi = np.percentile(boot_means, [2.5, 97.5], axis=0)
    return point, lo, hi, n_rows, n_u


def get_slice_mask(split: CompactInstacartSplit, slice_name: str) -> np.ndarray:
    n = split.n_sessions
    if slice_name == "ALL":
        return np.ones(n, dtype=bool)
    if slice_name == "TRAP":
        return split.traps
    if slice_name == "non_trap_explore":
        return (split.clss != "repurchase") & (split.clss != "reclick") & (~split.traps)
    return split.clss == slice_name


def evaluate_instacart_scores(
    split: CompactInstacartSplit,
    scores: np.ndarray,
    compute_ci: bool = False,
    reference_mats: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Full 7-metric + 6-class + TRAP evaluation strictly under `first_positive_rank`."""
    comp = compute_session_ranks_and_analytic_matrices(split, scores)
    first_ranks = comp["first_positive_ranks"]
    mat_m = comp["materialized_mat"]
    ana_m = comp["analytic_mat"]

    if reference_mats is None:
        reference_mats = {
            "pop": compute_session_ranks_and_analytic_matrices(split, split.pop_scores)["analytic_mat"],
            "bm25": compute_session_ranks_and_analytic_matrices(split, split.bm25_scores)["analytic_mat"],
            "mem_pop": compute_session_ranks_and_analytic_matrices(split, split.mem_pop_scores)["analytic_mat"],
            "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(split, split.mem_cnt_pop_scores)["analytic_mat"],
        }

    summary: dict[str, dict[str, Any]] = {}
    analytic_summary: dict[str, dict[str, Any]] = {}
    n_total = split.n_sessions

    for sl in INSTACART_SLICES:
        mask = get_slice_mask(split, sl)
        n_sl = int(mask.sum())
        if n_sl == 0:
            empty_rec = {
                "n": 0,
                "n_users": 0,
                "pct_of_split": 0.0,
                "empty_slice": True,
                "note": "0 sessions in this class on Instacart (purchase-only dataset with >=3 prior orders/user)",
            }
            summary[sl] = empty_rec
            analytic_summary[sl] = dict(empty_rec)
            continue

        u_sl = split.users[mask]
        n_users_sl = int(len(set(str(u) for u in u_sl)))
        pct_sl = round(100.0 * n_sl / float(n_total), 2)

        sub_mat = mat_m[mask]
        sub_ana = ana_m[mask]

        if compute_ci:
            pt, lo, hi, _, _ = cluster_bootstrap_matrix(u_sl, sub_mat)
            pt_a, lo_a, hi_a, _, _ = cluster_bootstrap_matrix(u_sl, sub_ana)
        else:
            pt = sub_mat.mean(axis=0)
            lo = hi = pt
            pt_a = sub_ana.mean(axis=0)
            lo_a = hi_a = pt_a

        rec: dict[str, Any] = {
            "n": n_sl,
            "n_users": n_users_sl,
            "pct_of_split": pct_sl,
            "rank_convention": "first_positive_rank",
        }
        rec_a: dict[str, Any] = {
            "n": n_sl,
            "n_users": n_users_sl,
            "pct_of_split": pct_sl,
            "rank_convention": "first_positive_rank_analytic_tie",
        }

        for m_i, mk in enumerate(METRIC_KEYS_7):
            rec[mk] = round(float(pt[m_i]), 4)
            rec_a[mk] = round(float(pt_a[m_i]), 4)
            if compute_ci:
                rec[f"{mk}_ci95"] = [round(float(lo[m_i]), 4), round(float(hi[m_i]), 4)]
                rec_a[f"{mk}_ci95"] = [round(float(lo_a[m_i]), 4), round(float(hi_a[m_i]), 4)]

        for ref_name, ref_full_mat in reference_mats.items():
            ref_sub = ref_full_mat[mask]
            ref_mrr = round(float(ref_sub[:, 0].mean()), 4)
            diff_mat = sub_mat - ref_sub
            rec[f"{ref_name}_mrr"] = ref_mrr
            rec[f"vs_{ref_name}"] = round(float(diff_mat[:, 0].mean()), 4)
            if compute_ci:
                d_pt, d_lo, d_hi, _, _ = cluster_bootstrap_matrix(u_sl, diff_mat)
                rec[f"vs_{ref_name}_ci95"] = [round(float(d_lo[0]), 4), round(float(d_hi[0]), 4)]
                rec[f"paired_vs_{ref_name}"] = {
                    mk: {
                        "diff": round(float(d_pt[m_i]), 4),
                        "ci95": [round(float(d_lo[m_i]), 4), round(float(d_hi[m_i]), 4)],
                        "rel_pct": round(
                            100.0 * float(d_pt[m_i]) / max(1e-9, float(ref_sub[:, m_i].mean())),
                            2,
                        ),
                    }
                    for m_i, mk in enumerate(METRIC_KEYS_7)
                }

        summary[sl] = rec
        analytic_summary[sl] = rec_a

    # Canonical 7-column RANKS_PARQUET_SCHEMA stores `first_positive_rank` in field `best_positive_rank`
    # matching KuaiSearch tabular_v2 / repeatnet / din_sim rank_convention="first_positive_rank" contract.
    records = [
        dict(
            session_id=int(split.sids[i]),
            user_key=str(split.users[i]),
            best_positive_rank=int(first_ranks[i]),
            missing=False,
            rr=1.0 / float(first_ranks[i]),
            cls=str(split.clss[i]),
            trap=bool(split.traps[i]),
        )
        for i in range(n_total)
    ]

    return dict(
        summary=summary,
        analytic_tie_metrics=analytic_summary,
        records=records,
        materialized_mat=mat_m,
        analytic_mat=ana_m,
        n_ties=int(comp["n_tied_sessions"]),
    )


def ensemble_instacart_seed_scores(scores_by_seed: list[np.ndarray]) -> np.ndarray:
    """Within-session inner z-norm + seed mean + outer z-norm restoring unit variance (`experiment-loop` §6.3)."""
    if not scores_by_seed:
        raise ValueError("scores_by_seed cannot be empty")
    shape0 = scores_by_seed[0].shape
    acc = np.zeros(shape0, dtype=np.float64)
    for sc in scores_by_seed:
        arr = np.asarray(sc, dtype=np.float64)
        if arr.shape != shape0:
            raise ValueError(f"Mismatched seed score shape {arr.shape} vs {shape0}")
        mean = arr.mean(axis=1, keepdims=True)
        std = arr.std(axis=1, keepdims=True)
        normed = np.where(std > 1e-12, (arr - mean) / (std + 1e-6), arr - mean)
        acc += normed
    ens = acc / float(len(scores_by_seed))
    ens_mean = ens.mean(axis=1, keepdims=True)
    ens_std = ens.std(axis=1, keepdims=True)
    ens_outer = np.where(ens_std > 1e-12, (ens - ens_mean) / (ens_std + 1e-6), ens - ens_mean)
    return ens_outer.astype(np.float32)


def compute_cross_model_paired_ci(
    split: CompactInstacartSplit,
    mat_a: np.ndarray,
    mat_b: np.ndarray,
) -> dict[str, Any]:
    """1,000x user-clustered paired bootstrap 95% CIs for Model A minus Model B across all 7 metrics & slices."""
    out: dict[str, Any] = {}
    diff_full = mat_a - mat_b
    for sl in INSTACART_SLICES:
        mask = get_slice_mask(split, sl)
        n_sl = int(mask.sum())
        if n_sl == 0:
            out[sl] = {"n": 0, "empty_slice": True}
            continue
        u_sl = split.users[mask]
        pt, lo, hi, _, n_u = cluster_bootstrap_matrix(u_sl, diff_full[mask])
        base_b = mat_b[mask].mean(axis=0)
        out[sl] = {
            "n": n_sl,
            "n_users": n_u,
            "diff_mrr": round(float(pt[0]), 4),
            "ci95_mrr": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
            "metrics": {
                mk: {
                    "diff": round(float(pt[m_i]), 4),
                    "ci95": [round(float(lo[m_i]), 4), round(float(hi[m_i]), 4)],
                    "rel_pct": round(100.0 * float(pt[m_i]) / max(1e-9, float(base_b[m_i])), 2),
                }
                for m_i, mk in enumerate(METRIC_KEYS_7)
            },
        }
    return out
