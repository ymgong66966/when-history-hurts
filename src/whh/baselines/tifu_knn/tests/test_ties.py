from whh.baselines.tifu_knn.ties import (
    expected_hits_at_k,
    expected_ndcg_at_k,
    expected_reciprocal_rank,
    ranks_with_expected_ties,
)


def test_no_ties_simple_rank():
    blocks = ranks_with_expected_ties(["a", "b", "c"], [3.0, 2.0, 1.0])
    assert blocks == {"a": (1, 1), "b": (2, 2), "c": (3, 3)}


def test_tie_block_shared():
    blocks = ranks_with_expected_ties(["a", "b", "c"], [1.0, 1.0, 0.0])
    assert blocks["a"] == (1, 2)
    assert blocks["b"] == (1, 2)
    assert blocks["c"] == (3, 3)


def test_expected_reciprocal_rank_no_tie():
    assert expected_reciprocal_rank((1, 1)) == 1.0
    assert abs(expected_reciprocal_rank((2, 2)) - 0.5) < 1e-9


def test_expected_reciprocal_rank_tie():
    # tied over ranks 1,2 -> mean(1/1, 1/2) = 0.75
    assert abs(expected_reciprocal_rank((1, 2)) - 0.75) < 1e-9


def test_expected_hits_at_k():
    assert expected_hits_at_k((1, 1), 1) == 1.0
    assert expected_hits_at_k((2, 2), 1) == 0.0
    # tied block [1,4], k=3 -> 3/4 covered
    assert abs(expected_hits_at_k((1, 4), 3) - 0.75) < 1e-9


def test_expected_ndcg_at_k_ideal_is_one():
    assert abs(expected_ndcg_at_k((1, 1), 10) - 1.0) < 1e-9


def test_expected_ndcg_at_k_beyond_k_is_zero():
    assert expected_ndcg_at_k((11, 11), 10) == 0.0


def test_expected_ndcg_at_k_tie_straddling_k():
    # tied block [9, 12], k=10: ranks 9,10 count, 11,12 don't
    block = (9, 12)
    import math

    manual = sum((1.0 / math.log2(r + 1)) if r <= 10 else 0.0 for r in range(9, 13)) / 4
    assert abs(expected_ndcg_at_k(block, 10) - manual) < 1e-9
