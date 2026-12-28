"""Session/pair ranking metrics and 1,000x user_key-clustered bootstrap CIs."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .schema import BOOTSTRAP_SEED, N_BOOTSTRAP
from .ties import (
    expected_hits_at_k,
    expected_ndcg_at_k,
    expected_reciprocal_rank,
    multi_positive_tie_expectations,
)

HIT_KS = (1, 3, 5, 10)
SATURATION_K = 10


@dataclass
class PairMetrics:
    mrr: float
    hits_at_1: float
    hits_at_3: float
    hits_at_5: float
    ndcg_at_10: float
    recall_at_10: float
    n_candidates: int
    hits_at_10: float | None = None
    ndcg_at_10_multipos: float | None = None
    expected_gold_rank: float = 1.0
    gold_rank_lo: int = 1
    gold_rank_hi: int = 1

    def __post_init__(self) -> None:
        if self.hits_at_10 is None:
            self.hits_at_10 = self.recall_at_10
        if self.ndcg_at_10_multipos is None:
            self.ndcg_at_10_multipos = self.ndcg_at_10


def pair_metrics_from_block(block: tuple[int, int], n_candidates: int) -> PairMetrics:
    """block: a single purchased item's final rank block (1-indexed inclusive)."""
    lo, hi = block
    h10 = expected_hits_at_k(block, 10)
    ndcg10 = expected_ndcg_at_k(block, 10)
    return PairMetrics(
        mrr=expected_reciprocal_rank(block),
        hits_at_1=expected_hits_at_k(block, 1),
        hits_at_3=expected_hits_at_k(block, 3),
        hits_at_5=expected_hits_at_k(block, 5),
        ndcg_at_10=ndcg10,
        recall_at_10=h10,
        n_candidates=n_candidates,
        hits_at_10=h10,
        ndcg_at_10_multipos=ndcg10,
        expected_gold_rank=(lo + hi) / 2.0,
        gold_rank_lo=lo,
        gold_rank_hi=hi,
    )


def session_metrics_from_scores(
    candidates: list,
    scores: list[float],
    positive_items: set,
) -> PairMetrics:
    """Session-level metrics over the union of `positive_items` using exact
    analytic tie expectations."""
    exp = multi_positive_tie_expectations(candidates, scores, positive_items)
    h10 = float(exp["hits_at_10"])
    return PairMetrics(
        mrr=float(exp["mrr"]),
        hits_at_1=float(exp["hits_at_1"]),
        hits_at_3=float(exp["hits_at_3"]),
        hits_at_5=float(exp["hits_at_5"]),
        ndcg_at_10=float(exp["ndcg_at_10"]),
        recall_at_10=h10,
        n_candidates=len(candidates),
        hits_at_10=h10,
        ndcg_at_10_multipos=float(exp["ndcg_at_10_multipos"]),
        expected_gold_rank=float(exp["expected_gold_rank"]),
        gold_rank_lo=int(exp["gold_rank_lo"]),
        gold_rank_hi=int(exp["gold_rank_hi"]),
    )


def uniform_random_expected(n_candidates: int, n_positives: int = 1) -> PairMetrics:
    """Analytic expectation under a uniform-random ranking (not simulated)."""
    if n_positives > 1:
        cands = list(range(n_candidates))
        scores = [0.0] * n_candidates
        pos = set(range(min(n_positives, n_candidates)))
        return session_metrics_from_scores(cands, scores, pos)
    n = n_candidates
    mrr = sum(1.0 / i for i in range(1, n + 1)) / n
    ndcg = sum((1.0 / math.log2(i + 1)) for i in range(1, min(10, n) + 1)) / n
    h10 = min(10, n) / n
    return PairMetrics(
        mrr=mrr,
        hits_at_1=min(1, n) / n,
        hits_at_3=min(3, n) / n,
        hits_at_5=min(5, n) / n,
        ndcg_at_10=ndcg,
        recall_at_10=h10,
        n_candidates=n,
        hits_at_10=h10,
        ndcg_at_10_multipos=ndcg,
        expected_gold_rank=(n + 1) / 2.0,
        gold_rank_lo=1,
        gold_rank_hi=n,
    )


def saturation_note(n_candidates_list: list[int], k: int = SATURATION_K) -> dict:
    total = len(n_candidates_list)
    over = sum(1 for n in n_candidates_list if n > k)
    return {
        "k": k,
        "n_sessions": total,
        "share_over_k": (over / total) if total else 0.0,
    }


METRIC_FIELDS = (
    "mrr",
    "ndcg_at_10",
    "hits_at_1",
    "hits_at_3",
    "hits_at_5",
    "hits_at_10",
    "recall_at_10",
)

HEADLINE_V11_FIELDS = (
    "mrr",
    "ndcg_at_10",
    "hits_at_1",
    "hits_at_5",
    "hits_at_10",
)


def mean_metrics(rows: list[PairMetrics], fields: tuple[str, ...] = METRIC_FIELDS) -> dict[str, float]:
    if not rows:
        return {f: float("nan") for f in fields}
    return {f: sum(float(getattr(r, f)) for r in rows) / len(rows) for f in fields}


@dataclass
class UserMetricRow:
    """One evaluated session's metrics tagged with its user_key for cluster bootstrap."""

    user_key: object
    metrics: PairMetrics


@dataclass
class PairedRow:
    """One session/pair's metrics under two arms, plus its user_key."""

    user_key: object
    arm_a: PairMetrics
    arm_b: PairMetrics


def _cluster_bootstrap_arrays(
    user_keys: list[object],
    value_matrix: np.ndarray,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Vectorized user-clustered bootstrap matching v7_summary.json exactly:
    users are resampled with replacement using `np.random.default_rng(seed)`,
    and all sessions belonging to a resampled user move together (session-weighted
    cluster estimator `sum_u S_u / sum_u C_u`).

    `value_matrix`: shape (n_rows, n_fields)
    Returns (point_means, ci_lo, ci_hi, n_unique_users).
    """
    n_rows, n_fields = value_matrix.shape
    if n_rows == 0:
        nan_arr = np.full(n_fields, np.nan, dtype=np.float64)
        return nan_arr, nan_arr, nan_arr, 0

    user_to_idx: dict[object, int] = {}
    row_user_idx = np.empty(n_rows, dtype=np.int64)
    for i, u in enumerate(user_keys):
        uid = user_to_idx.get(u)
        if uid is None:
            uid = len(user_to_idx)
            user_to_idx[u] = uid
        row_user_idx[i] = uid

    n_users = len(user_to_idx)
    user_counts = np.bincount(row_user_idx, minlength=n_users).astype(np.float64)
    user_sums = np.zeros((n_users, n_fields), dtype=np.float64)
    np.add.at(user_sums, row_user_idx, value_matrix)

    point = value_matrix.mean(axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_users, size=(n_resamples, n_users))
    sampled_counts = user_counts[idx].sum(axis=1, keepdims=True)  # (B, 1)
    # Sum across the U sampled user clusters per bootstrap draw: (B, F)
    sampled_sums = user_sums[idx].sum(axis=1)
    boot_means = sampled_sums / sampled_counts
    lo, hi = np.percentile(boot_means, [2.5, 97.5], axis=0)
    return point, lo, hi, n_users


def cluster_bootstrap_by_user(
    rows: list[UserMetricRow],
    fields: tuple[str, ...] = HEADLINE_V11_FIELDS,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, float]]:
    """1,000x user_key-clustered bootstrap 95% CI for single-arm metrics."""
    n_rows = len(rows)
    if n_rows == 0:
        return {
            f: {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_sessions": 0, "n_users": 0}
            for f in fields
        }
    user_keys = [r.user_key for r in rows]
    mat = np.array([[float(getattr(r.metrics, f)) for f in fields] for r in rows], dtype=np.float64)
    point, lo, hi, n_users = _cluster_bootstrap_arrays(user_keys, mat, n_resamples=n_resamples, seed=seed)
    return {
        f: {
            "point": float(point[i]),
            "lo": float(lo[i]),
            "hi": float(hi[i]),
            "n_sessions": n_rows,
            "n_users": n_users,
        }
        for i, f in enumerate(fields)
    }


def paired_bootstrap_by_user(
    rows: list[PairedRow],
    n_resamples: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    fields: tuple[str, ...] = METRIC_FIELDS,
) -> dict[str, dict[str, float]]:
    """Paired user-clustered bootstrap of (arm_a - arm_b) per metric,
    resampled by user_key with replacement."""
    n_rows = len(rows)
    if n_rows == 0:
        return {
            f: {
                "point": float("nan"),
                "lo": float("nan"),
                "hi": float("nan"),
                "n_pairs": 0,
                "n_sessions": 0,
                "n_users": 0,
            }
            for f in fields
        }
    user_keys = [r.user_key for r in rows]
    mat = np.array(
        [[float(getattr(r.arm_a, f)) - float(getattr(r.arm_b, f)) for f in fields] for r in rows],
        dtype=np.float64,
    )
    point, lo, hi, n_users = _cluster_bootstrap_arrays(user_keys, mat, n_resamples=n_resamples, seed=seed)
    return {
        f: {
            "point": float(point[i]),
            "lo": float(lo[i]),
            "hi": float(hi[i]),
            "n_pairs": n_rows,
            "n_sessions": n_rows,
            "n_users": n_users,
        }
        for i, f in enumerate(fields)
    }


def paired_scalar_bootstrap_by_user(
    user_keys: list[object],
    diffs: list[float] | np.ndarray,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """1,000x user_key-clustered bootstrap 95% CI for a scalar per-session
    paired difference array (e.g. TIFU-KNN rr minus v7_alwayson rr)."""
    arr = np.asarray(diffs, dtype=np.float64).reshape(-1, 1)
    point, lo, hi, n_users = _cluster_bootstrap_arrays(user_keys, arr, n_resamples=n_resamples, seed=seed)
    return {
        "point": float(point[0]),
        "lo": float(lo[0]),
        "hi": float(hi[0]),
        "n_sessions": int(arr.shape[0]),
        "n_users": n_users,
    }
