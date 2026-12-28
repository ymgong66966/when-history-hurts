from whh.baselines.tifu_knn.metrics import (
    PairedRow,
    PairMetrics,
    mean_metrics,
    pair_metrics_from_block,
    paired_bootstrap_by_user,
    uniform_random_expected,
)


def test_pair_metrics_from_block_rank1():
    m = pair_metrics_from_block((1, 1), n_candidates=10)
    assert m.mrr == 1.0
    assert m.hits_at_1 == 1.0
    assert m.ndcg_at_10 == 1.0
    assert m.recall_at_10 == 1.0


def test_uniform_random_expected_matches_analytic():
    m = uniform_random_expected(4)
    assert abs(m.mrr - (1 + 0.5 + 1 / 3 + 0.25) / 4) < 1e-9
    assert m.hits_at_1 == 0.25
    assert m.recall_at_10 == 1.0  # n < 10, every item covered


def test_mean_metrics_empty():
    out = mean_metrics([])
    assert all(v != v for v in out.values())  # all NaN


def test_paired_bootstrap_zero_when_arms_equal():
    rows = [
        PairedRow(user_key="u1", arm_a=pair_metrics_from_block((1, 1), 5), arm_b=pair_metrics_from_block((1, 1), 5)),
        PairedRow(user_key="u2", arm_a=pair_metrics_from_block((2, 2), 5), arm_b=pair_metrics_from_block((2, 2), 5)),
    ]
    out = paired_bootstrap_by_user(rows, n_resamples=50, seed=0)
    assert out["mrr"]["point"] == 0.0


def test_paired_bootstrap_users_move_together():
    # both of u1's pairs always move together -> point diff is exact, not noisy
    rows = [
        PairedRow(user_key="u1", arm_a=pair_metrics_from_block((1, 1), 5), arm_b=pair_metrics_from_block((2, 2), 5)),
        PairedRow(user_key="u1", arm_a=pair_metrics_from_block((1, 1), 5), arm_b=pair_metrics_from_block((2, 2), 5)),
    ]
    out = paired_bootstrap_by_user(rows, n_resamples=50, seed=0)
    assert out["mrr"]["point"] == 0.5
    assert out["mrr"]["lo"] == out["mrr"]["hi"] == 0.5
