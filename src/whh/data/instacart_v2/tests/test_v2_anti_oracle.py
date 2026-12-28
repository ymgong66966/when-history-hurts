"""Unit tests for Instacart English Benchmark v2 anti-oracle Gumbel-max sampling, full-order exclusion, and department coarsening."""
from __future__ import annotations

import math
import numpy as np


def gumbel_sample_without_replacement(
    item_keys: np.ndarray,
    log_weights: np.ndarray,
    excluded_set: set[int],
    k: int,
    seed_seq: list[int],
) -> list[int]:
    rng = np.random.default_rng(seed_seq)
    u = np.clip(rng.random(len(log_weights)), 1e-15, 1.0 - 1e-15)
    gumbel_keys = log_weights - np.log(-np.log(u))
    for idx, ik in enumerate(item_keys.tolist()):
        if ik in excluded_set:
            gumbel_keys[idx] = -np.inf
    top_idx = np.argpartition(-gumbel_keys, k)[:k]
    return item_keys[top_idx].tolist()


def test_gumbel_max_exact_first_draw_marginals_and_full_order_exclusion():
    iks = np.array([101, 102, 103, 104, 105], dtype=np.int64)
    pops = np.array([100.0, 30.0, 10.0, 2.0, 0.0], dtype=np.float64)
    logw = 0.75 * np.log(pops + 1.0)
    excluded = {102, 105}  # Simulate full-order O_{u, N_u} exclusion

    counts = {101: 0, 102: 0, 103: 0, 104: 0, 105: 0}
    n_trials = 8000
    for sid in range(n_trials):
        picked = gumbel_sample_without_replacement(iks, logw, excluded, k=1, seed_seq=[20261222, sid, 1])
        assert len(picked) == 1
        assert picked[0] not in excluded
        counts[picked[0]] += 1

    assert counts[102] == 0 and counts[105] == 0
    active_w = np.exp(logw[[0, 2, 3]])
    expected_p = active_w / active_w.sum()
    emp_p = np.array([counts[101], counts[103], counts[104]], dtype=np.float64) / n_trials
    assert np.allclose(emp_p, expected_p, atol=0.015)


def test_sublinear_pop075_sampler_eliminates_rank25_cliff():
    # Synthetic 150-item Zipfian aisle: true positive p_pos(i) ~ pop_i^1.0, negative sampler p_neg(i) ~ (pop_i + 1)^0.75
    n_aisle = 150
    ranks = np.arange(1, n_aisle + 1, dtype=np.float64)
    pops = np.round(5000.0 / (ranks ** 1.1)).astype(np.float64)
    p_pos = pops / pops.sum()
    logw = 0.75 * np.log(pops + 1.0)
    iks = np.arange(1, n_aisle + 1, dtype=np.int64)

    rng = np.random.default_rng(20261222)
    le25_tot = le25_pos = gt25_tot = gt25_pos = 0
    for sid in range(2000):
        g_s = int(rng.choice(iks, p=p_pos))
        negs = gumbel_sample_without_replacement(iks, logw, {g_s}, k=24, seed_seq=[20261222, sid, 1])
        assert g_s not in negs and len(set(negs)) == 24
        for c in [g_s] + negs:
            is_p = 1 if c == g_s else 0
            if c <= 25:
                le25_tot += 1
                le25_pos += is_p
            else:
                gt25_tot += 1
                gt25_pos += is_p

    post_le25 = le25_pos / le25_tot
    post_gt25 = gt25_pos / gt25_tot
    assert post_gt25 < 0.05
    assert post_gt25 < post_le25


def test_single_positive_exact_expectation_random_floor_k50():
    mrr_rand = sum(1.0 / r for r in range(1, 51)) / 50.0
    ndcg5_rand = sum(1.0 / math.log2(r + 1) for r in range(1, 6)) / 50.0
    ndcg10_rand = sum(1.0 / math.log2(r + 1) for r in range(1, 11)) / 50.0
    assert round(mrr_rand, 4) == 0.0900
    assert round(ndcg5_rand, 4) == 0.0590
    assert round(ndcg10_rand, 4) == 0.0909
