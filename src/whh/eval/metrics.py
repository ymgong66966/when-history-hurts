"""Canonical evaluator: ``first_positive_rank`` with exact analytical tie-breaking in ``float32``.

This module is the single source of truth for every number reported in the paper. It is written
to be read top to bottom; the research trainers under :mod:`whh.models` call into equivalent
per-track copies (``whh.models.components.listwise_core.metrics`` and friends), and
``scripts/eval_pass4_blind.py`` runs the same math over frozen checkpoints.

Protocol
--------
Each session ``s`` contributes **exactly one** canonical target ``g_s`` so that multi-positive
slates cannot inflate a score. With candidate scores :math:`\\hat{y}` over the slate
:math:`\\mathcal{C}_s`:

.. math::
    r_s = 1 + \\sum_{c \\in \\mathcal{C}_s} \\mathbb{I}[\\hat{y}(c) > \\hat{y}(g_s)]

Scores are compared in ``float32``: the models emit ``float32`` log-probabilities, and comparing
them after a widening cast to ``float64`` would silently break ties that the ranker genuinely
produced. Ties are resolved **analytically**, not by a coin flip or by slate position: if
``n_eq`` candidates share the gold score (gold included) and ``n_gt`` strictly beat it, the gold
item is uniformly distributed over ranks ``1 + n_gt .. n_gt + n_eq``, so the expected reciprocal
rank is the mean of ``1/r`` over that block (and likewise for NDCG@k and Recall@k). This is exact,
deterministic, and reduces to ``1 + n_gt + (n_eq - 1)/2`` in expectation over rank. For the
discrete heuristics (``Mem+Pop``, ``Pop+BM25``) whose scores take few distinct values the same
code path yields the ``1 + n_gt + n_eq/2`` convention quoted in the paper.

Neural and tree models tie on fewer than 0.02% of sessions; :func:`evaluate_sessions` reports the
observed tie rate per slice so that an unexpected tie storm (a collapsed head, a constant score)
cannot hide behind a healthy-looking MRR.

Slices
------
``ALL`` plus the six disjoint behaviour classes (``repurchase``, ``reclick``,
``new_in_bought_category``, ``new_in_clicked_category``, ``new_category``, ``no_history``), the
orthogonal ``TRAP`` conflict slice, and the orthogonal ``cold_item`` slice. ``TRAP`` holds exactly
when a previously interacted item appears in the slate as a distractor *and* the purchased item
was never interacted with:

.. math::
    \\mathrm{TRAP}(s) \\iff (\\mathcal{C}_s \\cap \\mathcal{M}_u \\neq \\emptyset)
    \\land (g_s \\notin \\mathcal{M}_u)

Confidence intervals
--------------------
All reported intervals are 1,000x **user-clustered** bootstraps: sessions are resampled in whole
users, because the same shopper contributes many correlated sessions and a session-level bootstrap
would understate the variance. Paired comparisons resample the *difference* in reciprocal rank on
identical sessions, which is what makes a ``+69 bps [+48, +91]`` statement meaningful.
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "BEHAVIOUR_CLASSES",
    "ALL_SLICES",
    "METRIC_KEYS",
    "SessionRank",
    "first_positive_rank",
    "analytic_rank_block",
    "rank_metrics",
    "score_session",
    "evaluate_sessions",
    "user_clustered_bootstrap_ci",
    "paired_user_bootstrap_ci",
    "mem_pop_scores",
    "is_trap_session",
]

#: Six mutually exclusive behaviour classes, highest precedence first.
BEHAVIOUR_CLASSES: tuple[str, ...] = (
    "repurchase",
    "reclick",
    "new_in_bought_category",
    "new_in_clicked_category",
    "new_category",
    "no_history",
)

#: Reporting slices: ALL, the TRAP conflict slice, the six classes, and the cold-item slice.
ALL_SLICES: tuple[str, ...] = ("ALL", "TRAP", *BEHAVIOUR_CLASSES, "cold_item")

METRIC_KEYS: tuple[str, ...] = (
    "mrr", "ndcg5", "ndcg10", "r1", "r3", "r5", "r10", "r20",
)

_EPS_SUM_TO_ONE = 1e-3


# --------------------------------------------------------------------------------------------
# Core rank arithmetic
# --------------------------------------------------------------------------------------------
def first_positive_rank(scores: Sequence[float] | np.ndarray, gold_idx: int) -> int:
    """1-indexed rank of the canonical target, counting only strictly better candidates.

    ``float32`` throughout: ties are *reported*, never broken here. See
    :func:`analytic_rank_block` for the expected-metric treatment of a tie block.
    """
    sc = np.asarray(scores, dtype=np.float32)
    if sc.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {sc.shape}")
    if not 0 <= int(gold_idx) < sc.shape[0]:
        raise ValueError(f"gold_idx {gold_idx} out of range for slate of {sc.shape[0]}")
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite candidate scores passed to first_positive_rank")
    return int(1 + np.sum(sc > sc[int(gold_idx)]))


def analytic_rank_block(scores: Sequence[float] | np.ndarray, gold_idx: int) -> tuple[int, int]:
    """Return ``(n_gt, n_eq)``: candidates strictly above gold, and tied with it (gold included).

    The gold item is then uniformly distributed over ranks ``1 + n_gt`` through ``n_gt + n_eq``.
    """
    sc = np.asarray(scores, dtype=np.float32)
    g = sc[int(gold_idx)]
    return int(np.sum(sc > g)), int(np.sum(sc == g))


def rank_metrics(n_gt: int, n_eq: int) -> dict[str, float]:
    """Exact expected MRR / NDCG@k / Recall@k over the analytical tie block ``(n_gt, n_eq)``."""
    if n_eq < 1:
        raise ValueError("n_eq must include the gold item, so it is >= 1")
    if n_eq == 1:
        r = float(1 + n_gt)
        inv_log = 1.0 / math.log2(r + 1.0)
        return {
            "mrr": 1.0 / r,
            "ndcg5": inv_log if r <= 5.0 else 0.0,
            "ndcg10": inv_log if r <= 10.0 else 0.0,
            "r1": float(r <= 1.0), "r3": float(r <= 3.0), "r5": float(r <= 5.0),
            "r10": float(r <= 10.0), "r20": float(r <= 20.0),
        }
    rp = np.arange(1 + n_gt, 1 + n_gt + n_eq, dtype=np.float64)
    inv_log = 1.0 / np.log2(rp + 1.0)
    return {
        "mrr": float(np.mean(1.0 / rp)),
        "ndcg5": float(np.mean(np.where(rp <= 5.0, inv_log, 0.0))),
        "ndcg10": float(np.mean(np.where(rp <= 10.0, inv_log, 0.0))),
        "r1": float(np.mean(rp <= 1.0)), "r3": float(np.mean(rp <= 3.0)),
        "r5": float(np.mean(rp <= 5.0)), "r10": float(np.mean(rp <= 10.0)),
        "r20": float(np.mean(rp <= 20.0)),
    }


# --------------------------------------------------------------------------------------------
# Session records
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SessionRank:
    """One scored session: its rank block, its slice membership, and its user cluster."""

    session_id: int
    user_key: str
    cls: str
    trap: bool
    n_gt: int
    n_eq: int
    cold_item: bool = False
    metrics: Mapping[str, float] = field(default_factory=dict)

    @property
    def rank(self) -> int:
        """Reported ``first_positive_rank`` (ties are not consumed here)."""
        return 1 + self.n_gt

    @property
    def tied(self) -> bool:
        return self.n_eq > 1

    @property
    def rr(self) -> float:
        """Exact expected reciprocal rank under analytical tie-breaking."""
        return float(self.metrics["mrr"])

    def in_slice(self, name: str) -> bool:
        if name == "ALL":
            return True
        if name == "TRAP":
            return self.trap
        if name == "cold_item":
            return self.cold_item
        return self.cls == name


def is_trap_session(
    candidate_keys: Iterable[Any], gold_key: Any, interacted_keys: Iterable[Any]
) -> bool:
    """TRAP: a seen item sits in the slate as a distractor while the shopper buys something new."""
    memory = set(interacted_keys)
    slate = set(candidate_keys)
    return bool(slate & memory) and gold_key not in memory


def score_session(
    scores: Sequence[float] | np.ndarray,
    gold_idx: int,
    *,
    session_id: int,
    user_key: str,
    cls: str = "ALL",
    trap: bool = False,
    cold_item: bool = False,
    verify_log_prob_sum: bool = False,
) -> SessionRank:
    """Turn one slate of ``float32`` scores into a :class:`SessionRank`.

    With ``verify_log_prob_sum`` the scores are checked to be a single global log-softmax over the
    whole slate, i.e. ``sum(exp(scores)) == 1``. That assertion is what rules out the
    disjoint-simplex failure mode the paper analyses: a two-branch model that normalises seen and
    unseen candidates separately cannot satisfy it.
    """
    sc = np.asarray(scores, dtype=np.float32)
    if verify_log_prob_sum:
        total = float(np.exp(sc.astype(np.float64)).sum())
        if abs(total - 1.0) > _EPS_SUM_TO_ONE:
            raise AssertionError(
                f"Scores on session {session_id} are not one global log-softmax: sum(exp)={total:.6f}"
            )
    n_gt, n_eq = analytic_rank_block(sc, gold_idx)
    return SessionRank(
        session_id=int(session_id), user_key=str(user_key), cls=str(cls), trap=bool(trap),
        n_gt=n_gt, n_eq=n_eq, cold_item=bool(cold_item), metrics=rank_metrics(n_gt, n_eq),
    )


# --------------------------------------------------------------------------------------------
# Bootstrap confidence intervals
# --------------------------------------------------------------------------------------------
def user_clustered_bootstrap_ci(
    pairs: Sequence[tuple[str, float]], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """95% CI of the session-level mean, resampling whole users with replacement.

    ``pairs`` is ``(user_key, value)`` per session. Users, not sessions, are the resampling unit:
    one shopper contributes many correlated sessions, so a session bootstrap is anti-conservative.
    """
    if not pairs:
        return (0.0, 0.0)
    by_user: dict[str, list[float]] = collections.defaultdict(list)
    for user, value in pairs:
        by_user[str(user)].append(float(value))
    users = list(by_user)
    sums = np.array([float(np.sum(by_user[u])) for u in users], dtype=np.float64)
    counts = np.array([len(by_user[u]) for u in users], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(users), size=(n_boot, len(users)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def paired_user_bootstrap_ci(
    a: Sequence[SessionRank],
    b: Sequence[SessionRank],
    slice_name: str = "ALL",
    metric: str = "mrr",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired user-clustered CI of ``a - b`` on identical sessions within one slice."""
    if len(a) != len(b):
        raise ValueError(f"Paired comparison needs aligned records: {len(a)} vs {len(b)}")
    pairs: list[tuple[str, float]] = []
    for ra, rb in zip(a, b):
        if ra.session_id != rb.session_id:
            raise AssertionError(f"Session misalignment: {ra.session_id} != {rb.session_id}")
        if ra.in_slice(slice_name):
            pairs.append((ra.user_key, float(ra.metrics[metric]) - float(rb.metrics[metric])))
    if not pairs:
        return {"n": 0, "diff": 0.0, "ci_95": (0.0, 0.0)}
    diffs = [d for _, d in pairs]
    lo, hi = user_clustered_bootstrap_ci(pairs, n_boot=n_boot, seed=seed)
    return {
        "n": len(pairs),
        "diff": float(np.mean(diffs)),
        "diff_bps": round(float(np.mean(diffs)) * 1e4, 1),
        "ci_95": (lo, hi),
        "ci_95_bps": (round(lo * 1e4, 1), round(hi * 1e4, 1)),
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


# --------------------------------------------------------------------------------------------
# Slice reporting
# --------------------------------------------------------------------------------------------
def evaluate_sessions(
    records: Sequence[SessionRank],
    slices: Sequence[str] = ALL_SLICES,
    compute_ci: bool = True,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Aggregate scored sessions into the paper's slice x metric table.

    Each slice reports ``n``, the eight ranking metrics, the observed tie rate, and (optionally)
    the user-clustered 95% CI on MRR. Empty slices are omitted rather than reported as zero.
    """
    out: dict[str, dict[str, Any]] = {}
    for name in slices:
        members = [r for r in records if r.in_slice(name)]
        if not members:
            continue
        row: dict[str, Any] = {"n": len(members)}
        for key in METRIC_KEYS:
            row[key] = round(float(np.mean([r.metrics[key] for r in members])), 6)
        n_tied = sum(1 for r in members if r.tied)
        row["n_tied_sessions"] = n_tied
        row["tie_rate"] = round(n_tied / len(members), 6)
        if compute_ci:
            lo, hi = user_clustered_bootstrap_ci(
                [(r.user_key, r.rr) for r in members], n_boot=n_boot, seed=seed
            )
            row["mrr_ci_95"] = (round(lo, 6), round(hi, 6))
        out[name] = row
    return out


# --------------------------------------------------------------------------------------------
# Zero-training heuristic anchor used as the evaluation floor on KuaiSearch
# --------------------------------------------------------------------------------------------
def mem_pop_scores(
    log_pop: np.ndarray,
    bm25_rank: np.ndarray,
    bought_before: np.ndarray,
    clicked_before: np.ndarray,
    memory_weight: float = 10.0,
) -> np.ndarray:
    """``Mem+Pop`` slate scores: the non-personalised prior plus an exact-memory boost.

    ``b_s(c) = log(1 + pop) - 0.5 * log(bm25_rank)`` is the strictly causal, non-personalised base
    prior the paper anchors ``USRP`` on; ``Mem+Pop`` adds
    ``10 * min(1, (3 * 1[bought] + 2 * 1[clicked]) / 3)``. Reported as the heuristic floor every
    published neural PPS baseline has to clear, and as the model whose TRAP MRR collapse the paper
    diagnoses. Implemented here so the floor is reproducible without any training run.
    """
    pop = np.asarray(log_pop, dtype=np.float32)
    rk = np.asarray(bm25_rank, dtype=np.float32)
    buy = np.asarray(bought_before, dtype=np.float32)
    clk = np.asarray(clicked_before, dtype=np.float32)
    base = np.log1p(pop) - 0.5 * np.log(np.maximum(rk, 1.0))
    memory = np.minimum(1.0, (3.0 * buy + 2.0 * clk) / 3.0)
    return (base + memory_weight * memory).astype(np.float32)
