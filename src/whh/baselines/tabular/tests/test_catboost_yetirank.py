from __future__ import annotations

import numpy as np
import pytest

from whh.baselines.tabular.catboost_yetirank import (
    CATBOOST_GPU_MAX_GROUP_SIZE,
    build_sorted_catboost_matrix,
    restore_session_scores,
)


def test_catboost_group_sorting_and_exact_order_restoration() -> None:
    rng = np.random.default_rng(55)
    # Unsorted session_ids mimicking (time_index, sid) order in v7_alwayson_test_ranks.jsonl
    unsorted_sids = [828561, 779321, 102, 999999, 500, 424242]
    cand_counts = [4, 17, 9, 6, 12, 5]
    rows = []
    expected_true_scores = []
    for sid, n_c in zip(unsorted_sids, cand_counts):
        x37 = rng.normal(0.0, 1.0, size=(n_c, 37)).astype(np.float32)
        # Encode deterministic signature in col 0 so we can verify zero candidate/session scrambling
        sig = np.array([sid * 100 + j for j in range(n_c)], dtype=np.float32)
        x37[:, 0] = sig
        expected_true_scores.append(sig)
        rows.append(
            dict(
                sid=sid,
                user=f"u_{sid}",
                cls="new_category",
                trap=False,
                gold_idx=n_c - 1,
                base_prior=np.zeros(n_c, dtype=np.float32),
                x37=x37,
                rk_mp_full=1,
            )
        )

    mat = build_sorted_catboost_matrix(rows, is_train=False)
    # 1. Verify group_id is strictly non-decreasing and grouped by sorted session_ids
    assert np.all(np.diff(mat["group_id"]) >= 0)
    unique_gids_in_order = [int(mat["group_id"][0])]
    for g in mat["group_id"][1:]:
        if int(g) != unique_gids_in_order[-1]:
            unique_gids_in_order.append(int(g))
    assert unique_gids_in_order == sorted(unsorted_sids)

    # 2. Simulate model predicting column 0 on sorted X and restore back to unsorted session order
    flat_preds_sorted = mat["X"][:, 0].copy()
    restored = restore_session_scores(flat_preds_sorted, mat["group_lengths_sorted"], mat["perm"])
    assert len(restored) == len(unsorted_sids)
    for orig_i, (got_arr, exp_arr) in enumerate(zip(restored, expected_true_scores)):
        np.testing.assert_array_equal(got_arr, exp_arr, err_msg=f"Mismatch at session index {orig_i}")


def test_catboost_train_group_size_1024_guard_preserves_gold() -> None:
    rng = np.random.default_rng(99)
    n_c = 1150  # Exceeds CatBoost GPU YetiRank 1024 limit
    x37 = rng.normal(0.0, 1.0, size=(n_c, 37)).astype(np.float32)
    bp = np.linspace(-5.0, 5.0, n_c, dtype=np.float32)
    # Put gold at index 3 (very low base_prior) to prove gold is ALWAYS preserved!
    gold_idx = 3
    x37[gold_idx, 0] = 777.0
    rows = [
        dict(
            sid=5001,
            user="u1",
            cls="new_category",
            trap=True,
            gold_idx=gold_idx,
            base_prior=bp,
            x37=x37,
            rk_mp_full=100,
        )
    ]

    mat_train = build_sorted_catboost_matrix(rows, is_train=True)
    assert mat_train["max_orig_group_size"] == 1150
    assert mat_train["max_used_group_size"] == CATBOOST_GPU_MAX_GROUP_SIZE == 1023
    assert mat_train["n_truncated_train_groups"] == 1
    assert mat_train["X"].shape == (1023, 37)
    assert float(mat_train["y"].sum()) == 1.0
    pos_where = int(np.argmax(mat_train["y"]))
    assert float(mat_train["X"][pos_where, 0]) == 777.0

    # Eval mode must NEVER truncate candidates!
    mat_eval = build_sorted_catboost_matrix(rows, is_train=False)
    assert mat_eval["X"].shape == (1150, 37)
    assert mat_eval["n_truncated_train_groups"] == 0


def test_duplicate_session_id_rejected() -> None:
    r = dict(
        sid=123,
        user="u",
        cls="new_category",
        trap=False,
        gold_idx=0,
        base_prior=np.zeros(4, dtype=np.float32),
        x37=np.zeros((4, 37), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Duplicate session_id"):
        build_sorted_catboost_matrix([r, r], is_train=True)
