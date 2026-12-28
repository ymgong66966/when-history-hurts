"""Unit tests for the canonical evaluator in :mod:`whh.eval.metrics`.

Covers the four properties the paper's numbers depend on:

1. ``first_positive_rank`` counts strictly better candidates and nothing else.
2. Ties are resolved by exact analytical expectation over the tie block, in ``float32``.
3. The slice taxonomy (six disjoint classes, plus the orthogonal TRAP and cold-item slices)
   partitions sessions the way the paper defines it.
4. The 1,000x user-clustered bootstrap resamples whole users, so it is wider than a naive
   session-level bootstrap on clustered data.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from whh.eval.metrics import (
    ALL_SLICES,
    BEHAVIOUR_CLASSES,
    SessionRank,
    analytic_rank_block,
    evaluate_sessions,
    first_positive_rank,
    is_trap_session,
    mem_pop_scores,
    paired_user_bootstrap_ci,
    rank_metrics,
    score_session,
    user_clustered_bootstrap_ci,
)


# ------------------------------------------------------------------ first_positive_rank
def test_first_positive_rank_counts_only_strictly_better() -> None:
    scores = [0.9, 0.5, 0.7, 0.1]
    assert first_positive_rank(scores, 0) == 1
    assert first_positive_rank(scores, 2) == 2
    assert first_positive_rank(scores, 1) == 3
    assert first_positive_rank(scores, 3) == 4


def test_first_positive_rank_ignores_ties_in_the_reported_rank() -> None:
    # Gold tied with two others: the reported rank is 1 + n_gt, the tie enters the metrics only.
    scores = [0.4, 0.8, 0.8, 0.8, 0.9]
    assert first_positive_rank(scores, 1) == 2
    assert analytic_rank_block(scores, 1) == (1, 3)


def test_first_positive_rank_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        first_positive_rank([0.1, 0.2], 5)
    with pytest.raises(ValueError):
        first_positive_rank([0.1, float("nan")], 0)
    with pytest.raises(ValueError):
        first_positive_rank(np.zeros((2, 2)), 0)


def test_comparison_happens_in_float32_not_float64() -> None:
    """Two scores that differ only below float32 resolution must count as tied.

    The models emit float32 log-probabilities. Widening to float64 before comparing would
    manufacture an ordering the ranker never produced, so the evaluator pins float32.
    """
    a = np.float32(0.1)
    b = np.float32(np.float64(0.1) + 1e-12)
    assert np.float32(a) == np.float32(b)
    n_gt, n_eq = analytic_rank_block(np.array([a, b], dtype=np.float32), 0)
    assert (n_gt, n_eq) == (0, 2)


# ------------------------------------------------------------------ analytical tie-breaking
def test_untied_metrics_are_the_plain_rank_metrics() -> None:
    m = rank_metrics(n_gt=2, n_eq=1)  # rank 3
    assert m["mrr"] == pytest.approx(1.0 / 3.0)
    assert m["ndcg10"] == pytest.approx(1.0 / math.log2(4.0))
    assert m["ndcg5"] == pytest.approx(1.0 / math.log2(4.0))
    assert (m["r1"], m["r3"], m["r5"], m["r10"], m["r20"]) == (0.0, 1.0, 1.0, 1.0, 1.0)


def test_tie_block_metrics_are_the_exact_expectation_over_the_block() -> None:
    # 1 strictly better, gold tied with 2 others -> uniform over ranks {2, 3, 4}.
    m = rank_metrics(n_gt=1, n_eq=3)
    assert m["mrr"] == pytest.approx((1 / 2 + 1 / 3 + 1 / 4) / 3)
    assert m["r1"] == 0.0
    assert m["r3"] == pytest.approx(2.0 / 3.0)
    assert m["r5"] == 1.0
    expected_ndcg = sum(1.0 / math.log2(r + 1.0) for r in (2, 3, 4)) / 3
    assert m["ndcg10"] == pytest.approx(expected_ndcg)


def test_tie_block_expected_rank_matches_the_closed_form() -> None:
    """Expected rank over the block equals ``1 + n_gt + (n_eq - 1) / 2``."""
    for n_gt, n_eq in ((0, 2), (3, 4), (10, 7)):
        rp = np.arange(1 + n_gt, 1 + n_gt + n_eq, dtype=np.float64)
        assert float(rp.mean()) == pytest.approx(1 + n_gt + (n_eq - 1) / 2.0)


def test_all_tied_slate_is_uniform() -> None:
    scores = np.full(4, 0.25, dtype=np.float32)
    rec = score_session(scores, 1, session_id=1, user_key="u1")
    assert (rec.n_gt, rec.n_eq) == (0, 4)
    assert rec.rr == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
    assert rec.tied is True


def test_rank_metrics_requires_the_gold_item_in_the_block() -> None:
    with pytest.raises(ValueError):
        rank_metrics(n_gt=0, n_eq=0)


# ------------------------------------------------------------------ global softmax guard
def test_global_softmax_verification_accepts_a_single_normalizer() -> None:
    logits = np.array([2.0, 1.0, 0.5, -1.0], dtype=np.float32)
    log_probs = (logits - np.log(np.exp(logits).sum())).astype(np.float32)
    rec = score_session(log_probs, 0, session_id=7, user_key="u", verify_log_prob_sum=True)
    assert rec.rank == 1


def test_global_softmax_verification_rejects_a_disjoint_simplex() -> None:
    """Two separately normalised branches sum to 2, not 1 — exactly the failure mode in Section 4.1."""
    old = np.array([0.0], dtype=np.float32)  # log(1.0)
    new = np.log(np.full(3, 1 / 3, dtype=np.float32))
    disjoint = np.concatenate([old, new]).astype(np.float32)
    with pytest.raises(AssertionError, match="global log-softmax"):
        score_session(disjoint, 0, session_id=9, user_key="u", verify_log_prob_sum=True)


# ------------------------------------------------------------------ slices
def test_trap_definition() -> None:
    # A seen item is in the slate as a distractor and the shopper buys something new.
    assert is_trap_session(candidate_keys=[1, 2, 3], gold_key=3, interacted_keys=[1]) is True
    # Gold itself was interacted with -> repeat, not TRAP.
    assert is_trap_session(candidate_keys=[1, 2, 3], gold_key=1, interacted_keys=[1]) is False
    # No memory intersects the slate -> no conflict to resolve.
    assert is_trap_session(candidate_keys=[1, 2, 3], gold_key=3, interacted_keys=[9]) is False
    # Empty history -> no_history, never TRAP.
    assert is_trap_session(candidate_keys=[1, 2], gold_key=1, interacted_keys=[]) is False


def _rec(sid: int, user: str, cls: str, n_gt: int, trap: bool = False, cold: bool = False) -> SessionRank:
    return SessionRank(
        session_id=sid, user_key=user, cls=cls, trap=trap, n_gt=n_gt, n_eq=1,
        cold_item=cold, metrics=rank_metrics(n_gt, 1),
    )


def test_slice_membership_is_class_disjoint_but_trap_and_cold_are_orthogonal() -> None:
    rec = _rec(1, "u1", "new_category", n_gt=0, trap=True, cold=True)
    assert rec.in_slice("ALL") and rec.in_slice("TRAP") and rec.in_slice("cold_item")
    assert rec.in_slice("new_category")
    assert not any(rec.in_slice(c) for c in BEHAVIOUR_CLASSES if c != "new_category")


def test_evaluate_sessions_reports_every_non_empty_slice_and_the_tie_rate() -> None:
    records = [
        _rec(1, "u1", "repurchase", 0),
        _rec(2, "u1", "new_category", 1, trap=True),
        _rec(3, "u2", "no_history", 3),
        SessionRank(
            session_id=4, user_key="u2", cls="reclick", trap=False, n_gt=0, n_eq=2,
            metrics=rank_metrics(0, 2),
        ),
    ]
    table = evaluate_sessions(records, compute_ci=False)
    assert table["ALL"]["n"] == 4
    assert table["TRAP"]["n"] == 1
    assert set(table) <= set(ALL_SLICES)
    assert "cold_item" not in table  # empty slices are omitted, not reported as zero
    assert table["ALL"]["tie_rate"] == pytest.approx(0.25)
    assert table["reclick"]["tie_rate"] == 1.0
    assert table["ALL"]["mrr"] == pytest.approx(
        (1.0 + 0.5 + 0.25 + (1 + 0.5) / 2) / 4
    )
    assert table["ALL"]["r1"] == pytest.approx((1.0 + 0.0 + 0.0 + 0.5) / 4)


def test_evaluate_sessions_includes_a_confidence_interval_when_asked() -> None:
    records = [_rec(i, f"u{i % 5}", "ALL", i % 4) for i in range(40)]
    table = evaluate_sessions(records, slices=("ALL",), compute_ci=True, n_boot=200)
    lo, hi = table["ALL"]["mrr_ci_95"]
    assert lo <= table["ALL"]["mrr"] <= hi


# ------------------------------------------------------------------ bootstrap
def test_user_clustered_bootstrap_brackets_the_mean_and_is_deterministic() -> None:
    pairs = [(f"u{i % 10}", float(i % 3)) for i in range(300)]
    lo, hi = user_clustered_bootstrap_ci(pairs, n_boot=500, seed=0)
    mean = float(np.mean([v for _, v in pairs]))
    assert lo <= mean <= hi
    assert (lo, hi) == user_clustered_bootstrap_ci(pairs, n_boot=500, seed=0)


def test_user_clustering_widens_the_interval_on_clustered_data() -> None:
    """Perfectly clustered values: all of a user's sessions agree, so the user is the real unit."""
    rng = np.random.default_rng(0)
    user_values = rng.normal(size=20)
    clustered = [(f"u{u}", float(user_values[u])) for u in range(20) for _ in range(25)]
    unclustered = [(f"s{i}", v) for i, (_, v) in enumerate(clustered)]
    c_lo, c_hi = user_clustered_bootstrap_ci(clustered, n_boot=500, seed=1)
    s_lo, s_hi = user_clustered_bootstrap_ci(unclustered, n_boot=500, seed=1)
    assert (c_hi - c_lo) > 3.0 * (s_hi - s_lo)


def test_empty_bootstrap_is_degenerate_not_an_error() -> None:
    assert user_clustered_bootstrap_ci([]) == (0.0, 0.0)


def test_paired_bootstrap_reports_a_signed_significant_difference() -> None:
    better = [_rec(i, f"u{i % 8}", "ALL", 0) for i in range(80)]
    worse = [_rec(i, f"u{i % 8}", "ALL", 1) for i in range(80)]
    res = paired_user_bootstrap_ci(better, worse, slice_name="ALL", n_boot=400)
    assert res["n"] == 80
    assert res["diff"] == pytest.approx(0.5)
    assert res["diff_bps"] == pytest.approx(5000.0)
    assert res["significant"] is True
    assert res["ci_95"][0] > 0.0


def test_paired_bootstrap_requires_aligned_sessions() -> None:
    a = [_rec(1, "u", "ALL", 0)]
    b = [_rec(2, "u", "ALL", 0)]
    with pytest.raises(AssertionError, match="misalignment"):
        paired_user_bootstrap_ci(a, b)
    with pytest.raises(ValueError):
        paired_user_bootstrap_ci(a, b * 2)


def test_paired_bootstrap_on_an_empty_slice_is_degenerate() -> None:
    a = [_rec(1, "u", "ALL", 0)]
    res = paired_user_bootstrap_ci(a, a, slice_name="TRAP")
    assert res == {"n": 0, "diff": 0.0, "ci_95": (0.0, 0.0)}


# ------------------------------------------------------------------ Mem+Pop anchor
def test_mem_pop_puts_any_remembered_item_above_any_unremembered_one() -> None:
    """This is the exact-memory extreme that the paper diagnoses, not a tuned baseline."""
    scores = mem_pop_scores(
        log_pop=np.array([150.0, 1.0, 1.0]),
        bm25_rank=np.array([1.0, 1.0, 50.0]),
        bought_before=np.array([0.0, 1.0, 0.0]),
        clicked_before=np.array([0.0, 0.0, 1.0]),
    )
    # Index 0 is a top-decile popular item ranked 1st by BM25 but never seen; the bought item (1)
    # and even the merely clicked, BM25-rank-50 item (2) still outrank it. That inversion is the
    # whole diagnosis: exact identity swamps the calibrated conversion prior.
    assert scores.argmax() == 1
    assert scores[2] > scores[0]
    assert scores.dtype == np.float32
    # The boost saturates: bought-and-clicked is worth no more than bought alone.
    both = mem_pop_scores(np.array([1.0]), np.array([1.0]), np.array([1.0]), np.array([1.0]))
    bought_only = mem_pop_scores(np.array([1.0]), np.array([1.0]), np.array([1.0]), np.array([0.0]))
    assert float(both[0]) == pytest.approx(float(bought_only[0]))
