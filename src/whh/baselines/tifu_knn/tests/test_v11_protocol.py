"""Unit tests for KuaiSearch build/v1.1 4D-ruler alignment, multi-purchase
session deduplication & union, multi-positive tie expectations, strict `< T`
zero-leakage causality, TEST lock enforcement, and parquet rank exports."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from whh.baselines.tifu_knn.data import KuaiSearchData, generate_synthetic_fixture, load_real
from whh.baselines.tifu_knn.metrics import (
    PairMetrics,
    UserMetricRow,
    cluster_bootstrap_by_user,
    paired_scalar_bootstrap_by_user,
)
from whh.baselines.tifu_knn.pipeline import (
    assert_strict_dev_test_isolation,
    build_purchase_baskets,
    build_v11_eval_sessions,
    evaluate_frozen_config_on_sessions,
    filter_purchase_labels,
    score_sessions_with_frozen_config,
    select_best_config_on_dev,
)
from whh.baselines.tifu_knn.run_tifu import main as run_tifu_main, run_v11_experiment
from whh.baselines.tifu_knn.schema import (
    DEV,
    EXPECTED_TEST_CLASS_COUNTS,
    EXPECTED_TEST_PURCHASE_SESSIONS,
    EXPECTED_TEST_TRAP_SESSIONS,
    FORBIDDEN_AS_RANK,
    ITEMS_COLS,
    LABELS_COLS,
    N_BOOTSTRAP,
    REPORT_SLICES,
    ROW_TYPE_CLICK_ONLY,
    ROW_TYPE_PURCHASE,
    SESSIONS_COLS,
    TARGET_CLASSES,
    TEST,
    TRAIN,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_V11_DIR,
    USER_EVENTS_COLS,
)
from whh.baselines.tifu_knn.ties import deterministic_ranked_candidates, multi_positive_tie_expectations
from whh.baselines.tifu_knn.tifu_knn import CausalTifuEngine, PurchaseBasket, TifuKnnConfig


def test_v11_schema_constants_match_datasheet():
    assert EXPECTED_TEST_PURCHASE_SESSIONS == 19_790
    assert EXPECTED_TEST_TRAP_SESSIONS == 3_503
    assert sum(EXPECTED_TEST_CLASS_COUNTS.values()) == 19_790
    assert N_BOOTSTRAP == 1000
    assert TARGET_CLASSES == (
        "repurchase",
        "reclick",
        "new_in_bought_category",
        "new_in_clicked_category",
        "new_category",
        "no_history",
    )
    assert REPORT_SLICES == ("ALL", "TRAP") + TARGET_CLASSES
    assert "row_type" in LABELS_COLS
    assert "candidate_index" in LABELS_COLS
    assert "query_category_text" in SESSIONS_COLS
    assert "category_key" in ITEMS_COLS
    assert "user_key" in USER_EVENTS_COLS and "time_index" in USER_EVENTS_COLS
    assert "raw_item_id" in FORBIDDEN_AS_RANK and "candidate_index" in FORBIDDEN_AS_RANK
    assert DEFAULT_V11_DIR.endswith("/kuaisearch/build/v1.1")
    assert DEFAULT_OUTPUT_DIR.endswith("/runs/tifu_knn")


def test_click_only_rows_excluded_and_multi_purchase_sessions_merged():
    data = generate_synthetic_fixture(seed=42, n_users=30, n_items=40, n_sessions_per_user=10, include_click_only=True)
    assert (data.labels["row_type"] == ROW_TYPE_CLICK_ONLY).sum() > 0

    pur_only = filter_purchase_labels(data.labels)
    assert (pur_only["row_type"] == ROW_TYPE_PURCHASE).all()
    assert not pur_only["purchase_item_key"].isna().any()

    test_pur_rows = pur_only[pur_only["part"] == TEST]
    expected_distinct_sids = test_pur_rows["session_id"].nunique()
    # Ensure fixture has at least one multi-purchase session on test
    assert len(test_pur_rows) > expected_distinct_sids

    sessions, diag = build_v11_eval_sessions(data, part=TEST)
    assert len(sessions) == expected_distinct_sids
    assert diag["n_raw_purchase_label_rows"] == len(test_pur_rows)
    assert diag["n_multi_purchase_sessions"] > 0

    # Verify union of purchase_item_keys per session_id matches labels exactly
    expected_union = (
        test_pur_rows.groupby("session_id")["purchase_item_key"]
        .apply(lambda s: set(int(x) for x in s))
        .to_dict()
    )
    for s in sessions:
        assert set(s.purchase_item_keys) == expected_union[s.session_id]
        assert set(s.purchase_item_keys) <= set(s.candidates)
        assert s.cls in TARGET_CLASSES


def test_v7_reference_alignment_check_enforces_exact_sid_and_user():
    data = generate_synthetic_fixture(seed=7, n_users=15, n_items=25, n_sessions_per_user=8, include_click_only=True)
    sessions, _ = build_v11_eval_sessions(data, part=TEST)
    v7_mock = [
        {"sid": s.session_id, "user": s.user_key, "cls": s.cls, "trap": s.trap, "rr": 0.5, "mp_rr": 0.4}
        for s in reversed(sessions)
    ]
    aligned, diag = build_v11_eval_sessions(
        data, part=TEST, v7_reference_rows=v7_mock, align_v7_slices=True
    )
    # Order follows v7_reference_rows exactly
    assert [s.session_id for s in aligned] == [r["sid"] for r in v7_mock]
    assert diag["v7_sid_exact_match"] == len(sessions)

    # Dropping one sid from v7_reference_rows must raise AssertionError
    with pytest.raises(AssertionError, match="session_id set mismatch"):
        build_v11_eval_sessions(data, part=TEST, v7_reference_rows=v7_mock[:-1])


def test_multi_positive_tie_expectations_matches_exact_permutation_average():
    # Candidates: 1 item at score 0.8 (negative), 5 tied items at score 0.5 (2 positives!), 1 item at score 0.0 (positive)
    cands = [10, 20, 30, 40, 50, 60, 70]
    scores = [0.8, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0]
    positives = {30, 50, 70}

    analytic = multi_positive_tie_expectations(cands, scores, positives)

    # Brute-force all 5! = 120 permutations of the tied score=0.5 block (positions 2..6)
    tied_items = [20, 30, 40, 50, 60]
    perms = list(itertools.permutations(tied_items))
    rr_list, h1_list, h3_list, h5_list, h10_list, ndcg_best_list, ndcg_multi_list, rk_list = (
        [], [], [], [], [], [], [], []
    )
    idcg = sum(1.0 / math.log2(r + 1) for r in (1, 2, 3))
    for perm in perms:
        ranking = [10] + list(perm) + [70]
        pos_ranks = [idx for idx, it in enumerate(ranking, start=1) if it in positives]
        best_r = min(pos_ranks)
        rk_list.append(best_r)
        rr_list.append(1.0 / best_r)
        h1_list.append(1.0 if best_r <= 1 else 0.0)
        h3_list.append(1.0 if best_r <= 3 else 0.0)
        h5_list.append(1.0 if best_r <= 5 else 0.0)
        h10_list.append(1.0 if best_r <= 10 else 0.0)
        ndcg_best_list.append(1.0 / math.log2(best_r + 1) if best_r <= 10 else 0.0)
        dcg = sum(1.0 / math.log2(r + 1) for r in pos_ranks if r <= 10)
        ndcg_multi_list.append(dcg / idcg)

    assert analytic["gold_rank_lo"] == 2
    assert analytic["gold_rank_hi"] == 6
    assert abs(analytic["expected_gold_rank"] - np.mean(rk_list)) < 1e-12
    assert abs(analytic["mrr"] - np.mean(rr_list)) < 1e-12
    assert abs(analytic["hits_at_1"] - np.mean(h1_list)) < 1e-12
    assert abs(analytic["hits_at_3"] - np.mean(h3_list)) < 1e-12
    assert abs(analytic["hits_at_5"] - np.mean(h5_list)) < 1e-12
    assert abs(analytic["hits_at_10"] - np.mean(h10_list)) < 1e-12
    assert abs(analytic["ndcg_at_10"] - np.mean(ndcg_best_list)) < 1e-12
    assert abs(analytic["ndcg_at_10_multipos"] - np.mean(ndcg_multi_list)) < 1e-12


def test_tie_expectations_and_ranked_export_invariant_to_candidate_order():
    cands_a = [101, 202, 303, 404, 505]
    scores_a = [0.0, 0.4, 0.0, 0.4, 0.0]
    pos = {303, 505}

    perm = [3, 0, 4, 1, 2]
    cands_b = [cands_a[i] for i in perm]
    scores_b = [scores_a[i] for i in perm]

    exp_a = multi_positive_tie_expectations(cands_a, scores_a, pos)
    exp_b = multi_positive_tie_expectations(cands_b, scores_b, pos)
    assert exp_a == exp_b

    rk_a, sc_a, best_a = deterministic_ranked_candidates(999, cands_a, scores_a, pos)
    rk_b, sc_b, best_b = deterministic_ranked_candidates(999, cands_b, scores_b, pos)
    assert rk_a == rk_b
    assert sc_a == sc_b
    assert best_a == best_b


def test_causal_tifu_engine_zero_same_time_and_future_leakage():
    base_baskets = [
        PurchaseBasket(time_index=10, user_key="u1", session_id=1, part=TRAIN, item_keys=(100,)),
        PurchaseBasket(time_index=20, user_key="u2", session_id=2, part=TRAIN, item_keys=(100, 200)),
        PurchaseBasket(time_index=40, user_key="u1", session_id=3, part=DEV, item_keys=(300,)),
    ]
    # Poison baskets at exact evaluation timestamp T=50 and future T=51..100
    poison_baskets = base_baskets + [
        PurchaseBasket(time_index=50, user_key="u1", session_id=50, part=TEST, item_keys=(999,)),
        PurchaseBasket(time_index=50, user_key="u2", session_id=51, part=TEST, item_keys=(999,)),
        PurchaseBasket(time_index=60, user_key="u1", session_id=52, part=TEST, item_keys=(888,)),
        PurchaseBasket(time_index=70, user_key="u3", session_id=53, part=TEST, item_keys=(100, 888, 999)),
    ]

    cands = [100, 200, 300, 888, 999]
    eng_clean = CausalTifuEngine(base_baskets, n_groups=3, r_g=0.7, r_b=0.8)
    eng_clean.advance_to(50)
    scores_clean = eng_clean.score_candidates_at_current_time(50, "u1", cands, k=10, alpha=0.6)

    eng_poison = CausalTifuEngine(poison_baskets, n_groups=3, r_g=0.7, r_b=0.8)
    eng_poison.advance_to(50)
    scores_poison = eng_poison.score_candidates_at_current_time(50, "u1", cands, k=10, alpha=0.6)

    assert scores_clean == scores_poison
    # Items 888 and 999 only occur at >= 50, so their score at T=50 must be strictly 0.0
    assert scores_poison[cands.index(888)] == 0.0
    assert scores_poison[cands.index(999)] == 0.0
    # Item 300 was bought by u1 at T=40 < 50, and item 200 by neighbor u2 at T=20 < 50
    assert scores_poison[cands.index(300)] > 0.0
    assert scores_poison[cands.index(200)] > 0.0

    # In train_only mode (max_time_exclusive=30), u1's dev purchase of 300 at T=40 is excluded
    eng_train_only = CausalTifuEngine(poison_baskets, n_groups=3, r_g=0.7, r_b=0.8, max_time_exclusive=30)
    eng_train_only.advance_to(50)
    scores_train_only = eng_train_only.score_candidates_at_current_time(50, "u1", cands, k=10, alpha=0.6)
    assert scores_train_only[cands.index(300)] == 0.0


def test_test_lock_rejects_non_dev_sessions_in_hyperparameter_selection():
    data = generate_synthetic_fixture(seed=11, n_users=20, n_items=30, n_sessions_per_user=8, include_click_only=True)
    baskets = build_purchase_baskets(data)
    dev_sessions, _ = build_v11_eval_sessions(data, part=DEV)
    test_sessions, _ = build_v11_eval_sessions(data, part=TEST)
    assert_strict_dev_test_isolation(dev_sessions, test_sessions)

    with pytest.raises(ValueError, match="TEST LOCK VIOLATION"):
        select_best_config_on_dev(dev_sessions=test_sessions[:5], baskets=baskets)

    with pytest.raises(ValueError, match="TEST LOCK VIOLATION"):
        select_best_config_on_dev(dev_sessions=dev_sessions[:5] + test_sessions[:1], baskets=baskets)


def test_user_clustered_bootstrap_ci_properties():
    rows = [
        UserMetricRow("u1", PairMetrics(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10)),
        UserMetricRow("u1", PairMetrics(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10)),
        UserMetricRow("u2", PairMetrics(0.2, 0.0, 0.0, 1.0, 0.43, 1.0, 10)),
        UserMetricRow("u3", PairMetrics(0.5, 0.0, 1.0, 1.0, 0.63, 1.0, 10)),
    ]
    ci = cluster_bootstrap_by_user(rows, n_resamples=1000, seed=0)
    assert ci["mrr"]["n_sessions"] == 4
    assert ci["mrr"]["n_users"] == 3
    assert abs(ci["mrr"]["point"] - (1.0 + 1.0 + 0.2 + 0.5) / 4) < 1e-12
    assert ci["mrr"]["lo"] <= ci["mrr"]["point"] <= ci["mrr"]["hi"]

    p_ci = paired_scalar_bootstrap_by_user(["u1", "u1", "u2"], [0.5, 0.5, 0.5], n_resamples=200, seed=0)
    assert p_ci["point"] == 0.5 and p_ci["lo"] == 0.5 and p_ci["hi"] == 0.5


def test_end_to_end_v11_smoke_and_parquet_exports(tmp_path: Path):
    out_dir = tmp_path / "smoke_out"
    rc = run_tifu_main(["--smoke", "--output-dir", str(out_dir), "--n-bootstrap", "100"])
    assert rc == 0

    cfg_file = out_dir / "config.json"
    res_file = out_dir / "tifu_knn_results.json"
    dev_pq = out_dir / "tifu_knn_dev_ranks.parquet"
    test_pq = out_dir / "tifu_knn_test_ranks.parquet"

    for f in (cfg_file, res_file, dev_pq, test_pq):
        assert f.exists() and f.stat().st_size > 0

    cfg_data = json.loads(cfg_file.read_text())
    assert cfg_data["test_touched_during_selection"] is False
    assert cfg_data["synthetic"] is True

    res_data = json.loads(res_file.read_text())
    assert res_data["test_evaluation_count"] == 1
    assert set(res_data["test_19790"]["slices"].keys()) == set(REPORT_SLICES)
    for sl_data in res_data["test_19790"]["slices"].values():
        for metric_key in ("mrr", "ndcg_at_10", "hits_at_1", "hits_at_5", "hits_at_10"):
            assert metric_key in sl_data
            assert f"{metric_key}_ci" in sl_data

    test_df = pd.read_parquet(test_pq)
    required_rank_cols = {
        "session_id",
        "user_key",
        "cls",
        "trap",
        "gold_rank",
        "rr",
        "ranked_candidate_keys",
        "ranked_candidate_scores",
    }
    assert required_rank_cols <= set(test_df.columns)
    assert test_df["session_id"].nunique() == len(test_df)

    # Also test --mode micro on real-format parquet files written to tmp_path
    fixture = generate_synthetic_fixture(seed=99, n_users=25, n_items=30, n_sessions_per_user=8, include_click_only=True)
    v11_dir = tmp_path / "v11_mock"
    v11_dir.mkdir()
    fixture.sessions.to_parquet(v11_dir / "sessions.parquet", index=False)
    fixture.labels.to_parquet(v11_dir / "labels.parquet", index=False)
    fixture.history.to_parquet(v11_dir / "history.parquet", index=False)
    fixture.user_events.to_parquet(v11_dir / "user_events.parquet", index=False)

    loaded = load_real(v11_dir)
    assert loaded.user_events is not None and len(loaded.user_events) > 0

    micro_out = tmp_path / "micro_out"
    # Default strict_v11_checks=True must reject any non-19,790 dataset loudly
    with pytest.raises(AssertionError, match="Expected 19790 test purchase sessions"):
        run_v11_experiment(
            mode="micro",
            data_dir=v11_dir,
            output_dir=micro_out,
            smoke=False,
            micro_dev_limit=10,
        )

    micro_res = run_v11_experiment(
        mode="micro",
        data_dir=v11_dir,
        output_dir=micro_out,
        smoke=False,
        micro_dev_limit=10,
        strict_v11_checks=False,
    )
    assert micro_res["test_scored"] is False
    assert (micro_out / "micro_check.json").exists()
    assert (micro_out / "micro_dev_500_ranks.parquet").exists()
