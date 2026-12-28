"""Canonical `first_positive_rank` multi-metric evaluation, TRAP/NON_TRAP/6-class decomposition,
1,000x user-clustered bootstrap CIs, 3-seed ensembling, and `ranks_*.parquet` verification.
"""
from __future__ import annotations

import collections
import os
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from whh.baselines.tabular.metrics import (
    RANKS_PARQUET_SCHEMA,
    rank_of_gold,
    verify_ranks_parquet,
    write_ranks_parquet,
)

PARITY_SLICES: tuple[str, ...] = (
    "ALL",
    "TRAP",
    "NON_TRAP",
    "new_category",
    "new_in_bought_category",
    "new_in_clicked_category",
    "no_history",
    "reclick",
    "repurchase",
)

METRIC_KEYS: tuple[str, ...] = (
    "mrr",
    "mrr_exact",
    "ndcg5",
    "ndcg10",
    "r1",
    "r3",
    "r5",
    "r10",
    "vs_mem_pop",
    "vs_pop_bm25",
)


def cgroup_mem_gb() -> float:
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    return round(int(fh.read().strip()) / (1024**3), 2)
            except Exception:
                pass
    return -1.0


def compute_multi_metrics_exact(rks: list[int] | np.ndarray) -> dict[str, float]:
    r = np.asarray(rks, dtype=np.float64)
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
    rr = 1.0 / r
    return dict(
        mrr=round(float(np.mean(rr)), 4),
        mrr_exact=round(float(np.mean(rr)), 6),
        ndcg5=round(float(np.mean(np.where(r <= 5, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        ndcg10=round(float(np.mean(np.where(r <= 10, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        r1=round(float(np.mean(r <= 1)), 4),
        r3=round(float(np.mean(r <= 3)), 4),
        r5=round(float(np.mean(r <= 5)), 4),
        r10=round(float(np.mean(r <= 10)), 4),
    )


def user_clustered_bootstrap_ci(
    pairs: list[tuple[str, float]],
    n_boot: int = 1000,
    seed: int = 0,
) -> list[float]:
    if not pairs:
        return [0.0, 0.0]
    by_user: dict[str, list[float]] = collections.defaultdict(list)
    for u, x in pairs:
        by_user[str(u)].append(float(x))
    users = list(by_user.keys())
    sums = np.array([np.sum(by_user[u]) for u in users], dtype=np.float64)
    counts = np.array([len(by_user[u]) for u in users], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_u = len(users)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    bs = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _slice_matches(rec: dict[str, Any], slice_name: str) -> bool:
    if slice_name == "ALL":
        return True
    if slice_name == "TRAP":
        return bool(rec["trap"])
    if slice_name == "NON_TRAP":
        return not bool(rec["trap"])
    return str(rec["cls"]) == slice_name


def evaluate_flat_scores_on_split(
    session_ids: np.ndarray,
    user_keys: list[str],
    cls_list: list[str],
    trap: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    mp_rk: np.ndarray,
    pb_rk: np.ndarray,
    flat_scores: np.ndarray,
    compute_ci: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Evaluates flat candidate scores `[C_tot]` using canonical `first_positive_rank`."""
    c_tot = int(cand_indptr[-1])
    sc_all = np.asarray(flat_scores, dtype=np.float64)
    if sc_all.ndim != 1 or sc_all.shape[0] != c_tot:
        raise ValueError(f"Expected flat_scores shape ({c_tot},), got {sc_all.shape}")
    if not bool(np.all(np.isfinite(sc_all))):
        raise ValueError("Non-finite candidate scores passed to evaluate_flat_scores_on_split!")

    n_sess = int(session_ids.shape[0])
    records: list[dict[str, Any]] = []
    n_ties = 0
    strict_gt_rr_sum = 0.0

    for i in range(n_sess):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        sc = sc_all[cs:ce]
        g_i = int(gold_idx[i])
        rk, had_tie = rank_of_gold(sc, g_i)
        if had_tie:
            n_ties += 1
        rk_strict_gt = int(1 + np.sum(sc > sc[g_i]))
        strict_gt_rr_sum += 1.0 / float(rk_strict_gt)

        m_rk = int(mp_rk[i])
        p_rk = int(pb_rk[i])
        records.append(
            dict(
                session_id=int(session_ids[i]),
                user_key=str(user_keys[i]),
                best_positive_rank=int(rk),
                missing=False,
                rr=1.0 / float(rk),
                cls=str(cls_list[i]),
                trap=bool(trap[i]),
                mp_rk=m_rk,
                mp_rr=1.0 / float(m_rk),
                pb_rk=p_rk,
                pb_rr=1.0 / float(p_rk),
            )
        )

    summary = summarize_parity_records(records, compute_ci=compute_ci)
    tie_info = dict(
        n_ties=int(n_ties),
        mrr_tie_broken_exact=summary["ALL"]["mrr_exact"],
        mrr_strict_1_plus_gt_exact=round(strict_gt_rr_sum / float(max(1, n_sess)), 6),
    )
    return summary, records, tie_info


def summarize_parity_records(
    records: list[dict[str, Any]],
    compute_ci: bool = False,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sn in PARITY_SLICES:
        ps = [p for p in records if _slice_matches(p, sn)]
        if not ps:
            continue
        rks = [int(p["best_positive_rank"]) for p in ps]
        mm = compute_multi_metrics_exact(rks)
        mp_mrr = round(float(np.mean([float(p["mp_rr"]) for p in ps])), 4)
        pb_mrr = round(float(np.mean([float(p["pb_rr"]) for p in ps])), 4)
        vs_mp = round(float(np.mean([float(p["rr"]) - float(p["mp_rr"]) for p in ps])), 4)
        vs_pb = round(float(np.mean([float(p["rr"]) - float(p["pb_rr"]) for p in ps])), 4)

        d: dict[str, Any] = {
            "n": len(ps),
            **mm,
            "mem_pop_mrr": mp_mrr,
            "pop_bm25_mrr": pb_mrr,
            "vs_mem_pop": vs_mp,
            "vs_pop_bm25": vs_pb,
        }
        if compute_ci:
            d["mrr_ci"] = user_clustered_bootstrap_ci([(str(p["user_key"]), float(p["rr"])) for p in ps])
            d["vs_mem_pop_ci"] = user_clustered_bootstrap_ci(
                [(str(p["user_key"]), float(p["rr"]) - float(p["mp_rr"])) for p in ps]
            )
            d["vs_pop_bm25_ci"] = user_clustered_bootstrap_ci(
                [(str(p["user_key"]), float(p["rr"]) - float(p["pb_rr"])) for p in ps]
            )
        out[sn] = d
    return out


def ensemble_flat_seed_scores(
    flat_scores_by_seed: list[np.ndarray],
    cand_indptr: np.ndarray,
) -> np.ndarray:
    """Within-session z-score standardized mean across seeds (scale & shift invariant)."""
    if not flat_scores_by_seed:
        raise ValueError("flat_scores_by_seed cannot be empty")
    n_seeds = len(flat_scores_by_seed)
    c_tot = int(cand_indptr[-1])
    for s in flat_scores_by_seed:
        if s.shape != (c_tot,):
            raise ValueError(f"Seed flat score shape {s.shape} != ({c_tot},)")

    n_sess = len(cand_indptr) - 1
    out = np.empty(c_tot, dtype=np.float32)
    for i in range(n_sess):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        acc = np.zeros(ce - cs, dtype=np.float64)
        for k in range(n_seeds):
            seg = flat_scores_by_seed[k][cs:ce].astype(np.float64)
            sd = float(seg.std())
            norm_seg = (seg - float(seg.mean())) / (sd + 1e-6) if sd > 1e-12 else (seg - float(seg.mean()))
            acc += norm_seg
        out[cs:ce] = (acc / float(n_seeds)).astype(np.float32)
    return out


def compute_3seed_mean_std_summary(
    seed_summaries: list[dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sn in PARITY_SLICES:
        present = [s[sn] for s in seed_summaries if sn in s]
        if not present:
            continue
        rec: dict[str, Any] = {
            "n": int(present[0]["n"]),
            "mem_pop_mrr": float(present[0]["mem_pop_mrr"]),
            "pop_bm25_mrr": float(present[0]["pop_bm25_mrr"]),
        }
        for mk in METRIC_KEYS:
            vals = np.array([float(p[mk]) for p in present], dtype=np.float64)
            prec = 6 if mk == "mrr_exact" else 4
            mean_v = round(float(vals.mean()), prec)
            std_v = round(float(vals.std(ddof=0)), prec)
            rec[mk] = mean_v
            rec[f"{mk}_std"] = std_v
            if prec == 4:
                rec[f"{mk}_mean_pm_std"] = f"{mean_v:.4f} ± {std_v:.4f}"
            else:
                rec[f"{mk}_mean_pm_std"] = f"{mean_v:.6f} ± {std_v:.6f}"
        out[sn] = rec
    return out


def compute_paired_diff_summary(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if len(records_a) != len(records_b):
        raise ValueError(f"Record length mismatch: {len(records_a)} vs {len(records_b)}")
    out: dict[str, dict[str, Any]] = {}
    for sn in PARITY_SLICES:
        pairs: list[tuple[str, float]] = []
        for pa_rec, pb_rec in zip(records_a, records_b):
            if int(pa_rec["session_id"]) != int(pb_rec["session_id"]):
                raise AssertionError("Session ID mismatch in paired diff computation!")
            if _slice_matches(pa_rec, sn):
                pairs.append((str(pa_rec["user_key"]), float(pa_rec["rr"]) - float(pb_rec["rr"])))
        if not pairs:
            continue
        vals = [v for _, v in pairs]
        out[sn] = dict(
            n=len(pairs),
            diff_mrr=round(float(np.mean(vals)), 4),
            diff_mrr_exact=round(float(np.mean(vals)), 6),
            ci_95=user_clustered_bootstrap_ci(pairs),
        )
    return out


__all__ = [
    "PARITY_SLICES",
    "METRIC_KEYS",
    "RANKS_PARQUET_SCHEMA",
    "cgroup_mem_gb",
    "compute_multi_metrics_exact",
    "user_clustered_bootstrap_ci",
    "evaluate_flat_scores_on_split",
    "summarize_parity_records",
    "ensemble_flat_seed_scores",
    "compute_3seed_mean_std_summary",
    "compute_paired_diff_summary",
    "write_ranks_parquet",
    "verify_ranks_parquet",
]
