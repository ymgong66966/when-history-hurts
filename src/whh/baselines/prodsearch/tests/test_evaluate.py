import sys
from pathlib import Path


from whh.baselines.prodsearch.data import Example
from whh.baselines.prodsearch.evaluate import (
    SessionMetrics,
    export_ranks,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_by_user,
    precision_at_1,
)
from whh.baselines.prodsearch.model import build_model


def test_mrr_at_k_finds_first_positive():
    ranked = ["a", "b", "c", "d"]
    assert mrr_at_k(ranked, {"c"}) == 1.0 / 3
    assert mrr_at_k(ranked, {"a"}) == 1.0
    assert mrr_at_k(ranked, {"zzz"}) == 0.0


def test_mrr_at_k_respects_cutoff():
    ranked = ["a", "b", "c"]
    assert mrr_at_k(ranked, {"c"}, k=2) == 0.0
    assert mrr_at_k(ranked, {"c"}, k=3) == 1.0 / 3


def test_precision_at_1():
    assert precision_at_1(["a", "b"], {"a"}) == 1.0
    assert precision_at_1(["a", "b"], {"b"}) == 0.0
    assert precision_at_1([], {"a"}) == 0.0


def test_ndcg_binary_vs_graded_gain():
    ranked = ["a", "b", "c"]
    relevance = {"a": 1.0, "b": 3.0, "c": 0.0}
    binary = ndcg_at_k(ranked, relevance, k=3, binary=True)
    graded = ndcg_at_k(ranked, relevance, k=3, binary=False)
    # graded: putting the label=3 item (b) second instead of first costs
    # more relative to ideal than the binary metric does, since binary
    # treats a and b as equally relevant.
    assert graded < binary
    assert 0.0 <= binary <= 1.0
    assert 0.0 <= graded <= 1.0


def test_ndcg_perfect_ranking_is_one():
    ranked = ["a", "b", "c"]
    relevance = {"a": 3.0, "b": 1.0, "c": 0.0}
    assert ndcg_at_k(ranked, relevance, k=3, binary=False) == 1.0


def _metric(user, mrr):
    return SessionMetrics(
        user_key=user, mrr=mrr, p1=0.0, ndcg10=0.0, ndcg10_graded=0.0,
        mrr_purchase_only=None, p1_purchase_only=None,
    )


def test_paired_bootstrap_by_user_matches_observed_delta_sign():
    metrics_a = [_metric("u1", 1.0), _metric("u2", 1.0)]
    metrics_b = [_metric("u1", 0.0), _metric("u2", 0.0)]
    result = paired_bootstrap_by_user(metrics_a, metrics_b, metric="mrr", n_boot=200, seed=0)
    assert result["users"] == 2
    assert result["delta"] == 1.0
    assert result["ci95"][0] >= 0.0  # A strictly beats B on every user -> CI doesn't cross 0


def test_paired_bootstrap_by_user_restricts_to_shared_users():
    metrics_a = [_metric("u1", 1.0)]
    metrics_b = [_metric("u2", 1.0)]
    result = paired_bootstrap_by_user(metrics_a, metrics_b, metric="mrr")
    assert result["users"] == 0
    assert result["delta"] is None


def test_export_ranks_one_row_per_query_with_missing_flagged():
    """Benchmark's rank-export schema (2026-12-22): one row per query,
    keyed by `row_index` (not the Example's own `session_id`), with
    `missing=True` (and a null rank) for queries that evaluate_examples
    would also skip (no label>0 candidate, or <2 candidates total).
    """
    item_term_ids = {f"item{i}": [i, i + 1] for i in range(10)}
    examples = [
        Example(  # qualifies: has a label>0 candidate, >=2 candidates
            session_id="s0",
            user_key="u0",
            query_terms=[1, 2],
            history_item_ids=[],
            candidate_item_ids=["item0", "item1", "item2"],
            labels=[0.0, 1.0, 0.0],
            row_index=5,
        ),
        Example(  # missing: no label>0 candidate at all
            session_id="s1",
            user_key="u1",
            query_terms=[3],
            history_item_ids=[],
            candidate_item_ids=["item3", "item4"],
            labels=[0.0, 0.0],
            row_index=9,
        ),
        Example(  # missing: fewer than 2 candidates
            session_id="s2",
            user_key="u2",
            query_terms=[4],
            history_item_ids=[],
            candidate_item_ids=["item5"],
            labels=[1.0],
            row_index=12,
        ),
    ]
    model = build_model("zam", vocab_size=50, embedding_size=8)
    df = export_ranks(model, examples, item_term_ids, history_limit=5, tie_break_seed=0)

    assert len(df) == 3  # one row per query, nothing dropped
    assert list(df["session_id"]) == [5, 9, 12]  # row_index, not "s0"/"s1"/"s2"
    assert list(df["missing"]) == [False, True, True]
    assert df.loc[0, "best_positive_rank"] in (1, 2, 3)
    assert df.loc[1, "best_positive_rank"] is None or df["best_positive_rank"].isna().loc[1]
    assert df.loc[2, "best_positive_rank"] is None or df["best_positive_rank"].isna().loc[2]


def test_regression_missing_metadata_candidates_get_neg_inf_below_negative_valid_items():
    """Regression (b): candidates missing from item_term_ids (or with empty
    term lists) must receive score == -inf and strictly rank behind valid
    candidates even when valid candidates have strongly negative dot-product
    scores (preventing the old 0.0 > negative_dot bug).
    """
    import numpy as np
    import torch
    from whh.baselines.prodsearch.evaluate import _score_batch, score_and_evaluate

    model = build_model("zam", vocab_size=6, embedding_size=4)
    with torch.no_grad():
        model.zero_vector.zero_()
        model.encoder.term_emb.weight.zero_()
        # Query term 1 = [+2, +2, +2, +2]; valid items 2 & 3 have negative
        # embeddings -> dot products -16.0 and -32.0 (< 0.0!).
        model.encoder.term_emb.weight[1] = torch.tensor([2.0, 2.0, 2.0, 2.0])
        model.encoder.term_emb.weight[2] = torch.tensor([-2.0, -2.0, -2.0, -2.0])  # score = -16.0 (positive target)
        model.encoder.term_emb.weight[3] = torch.tensor([-4.0, -4.0, -4.0, -4.0])  # score = -32.0 (valid negative)

    item_term_ids = {
        "valid_pos": [2],
        "valid_neg": [3],
        "empty_meta": [],  # present in dict, but empty terms
        # "missing_meta" omitted completely from item_term_ids
    }
    ex = Example(
        session_id="s0",
        user_key="u0",
        query_terms=[1],
        history_item_ids=[],
        candidate_item_ids=["missing_meta", "empty_meta", "valid_neg", "valid_pos"],
        labels=[0.0, 0.0, 0.0, 1.0],
        row_index=0,
    )

    raw_scores = _score_batch(model, [ex], item_term_ids, history_limit=5, device="cpu")[0]
    assert raw_scores[0] == -np.inf  # missing_meta
    assert raw_scores[1] == -np.inf  # empty_meta
    assert np.isclose(raw_scores[2], -32.0)
    assert np.isclose(raw_scores[3], -16.0)

    metrics, ranks_df = score_and_evaluate(
        model, [ex], item_term_ids, history_limit=5, device="cpu", tie_break_seed=0, want_ranks=True
    )
    assert len(metrics) == 1
    assert metrics[0].mrr == 1.0
    assert metrics[0].p1 == 1.0
    assert int(ranks_df.loc[0, "best_positive_rank"]) == 1
