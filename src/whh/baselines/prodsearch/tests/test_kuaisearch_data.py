import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


from whh.baselines.prodsearch.kuaisearch_data import (
    KuaiSearchTables,
    _collect_needed_item_keys,
    _history_item_rows_by_session,
    assert_no_session_overlap,
    build_item_term_ids,
    build_train_examples,
    build_vocab,
    eval_sessions,
    load_kuaisearch_tables,
)


def _tiny_tables() -> KuaiSearchTables:
    sessions = pd.DataFrame(
        [
            {"session_id": 1, "user_key": "u1", "time_index": 10, "query": "气炸锅推荐", "candidates": [100, 101, 102], "part": "train"},
            {"session_id": 2, "user_key": "u2", "time_index": 20, "query": "蓝牙耳机", "candidates": [200, 201], "part": "train"},
            {"session_id": 3, "user_key": "u1", "time_index": 30, "query": "气炸锅优惠", "candidates": [100, 103], "part": "test"},
        ]
    )
    labels = pd.DataFrame(
        [
            {"session_id": 1, "part": "train", "row_type": "purchase", "purchase_item_key": 100, "clicked_item_keys": []},
            {"session_id": 2, "part": "train", "row_type": "click_only", "purchase_item_key": None, "clicked_item_keys": [200]},
            {"session_id": 3, "part": "test", "row_type": "purchase", "purchase_item_key": 103, "clicked_item_keys": []},
        ]
    )
    history = pd.DataFrame(
        [
            {"session_id": 1, "event_rank": 0, "type": "click", "item_key": 50, "time_index": 5, "query": None},
            {"session_id": 3, "event_rank": 0, "type": "purchase", "item_key": 100, "time_index": 25, "query": None},
        ]
    )
    items = pd.DataFrame(
        [
            {"item_key": 100, "title": "气炸锅家用", "category_l1": "厨房电器", "category_l2": "", "category_l3": ""},
            {"item_key": 101, "title": "空气炸锅大容量", "category_l1": "厨房电器", "category_l2": "", "category_l3": ""},
            {"item_key": 102, "title": "蓝牙耳机降噪", "category_l1": "数码", "category_l2": "", "category_l3": ""},
            {"item_key": 103, "title": "气炸锅蒸烤一体", "category_l1": "厨房电器", "category_l2": "", "category_l3": ""},
            {"item_key": 200, "title": "蓝牙耳机入耳式", "category_l1": "数码", "category_l2": "", "category_l3": ""},
            {"item_key": 201, "title": "无线耳机运动款", "category_l1": "数码", "category_l2": "", "category_l3": ""},
            {"item_key": 50, "title": "空气炸锅配件", "category_l1": "厨房电器", "category_l2": "", "category_l3": ""},
        ]
    )
    return KuaiSearchTables(sessions=sessions, history=history, labels=labels, items=items)


def test_build_train_examples_uses_only_train_part():
    tables = _tiny_tables()
    vocab = build_vocab(tables, min_freq=1)
    train_examples = build_train_examples(tables, vocab, history_limit=50)
    assert {ex.session_id for ex in train_examples} == {"1", "2"}
    purchase_ex = next(ex for ex in train_examples if ex.session_id == "1")
    assert purchase_ex.candidate_item_ids == [100, 101, 102]
    assert purchase_ex.labels == [3.0, 0.0, 0.0]
    click_ex = next(ex for ex in train_examples if ex.session_id == "2")
    assert click_ex.labels == [1.0, 0.0]


def test_eval_sessions_is_exactly_test_purchase_rows():
    tables = _tiny_tables()
    vocab = build_vocab(tables, min_freq=1)
    eval_examples = eval_sessions(tables, vocab, history_limit=50)
    assert len(eval_examples) == 1
    ex = eval_examples[0]
    assert ex.session_id == "3"
    assert ex.candidate_item_ids == [100, 103]
    assert ex.labels == [0.0, 3.0]  # 103 is the purchased item, not 100


def test_assert_no_session_overlap_catches_overlap():
    from whh.baselines.prodsearch.data import Example

    train = [Example(session_id="1", user_key="", query_terms=[1], history_item_ids=[], candidate_item_ids=[1], labels=[1.0])]
    eval_ = [Example(session_id="1", user_key="", query_terms=[1], history_item_ids=[], candidate_item_ids=[1], labels=[1.0])]
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_session_overlap(train, eval_)


def test_assert_no_session_overlap_passes_when_disjoint():
    tables = _tiny_tables()
    vocab = build_vocab(tables, min_freq=1)
    train_examples = build_train_examples(tables, vocab, history_limit=50)
    eval_examples = eval_sessions(tables, vocab, history_limit=50)
    assert_no_session_overlap(train_examples, eval_examples)  # must not raise


def test_build_item_term_ids_tokenizes_title_only():
    tables = _tiny_tables()
    vocab = build_vocab(tables, min_freq=1)
    item_term_ids = build_item_term_ids(tables, vocab)
    assert set(item_term_ids) == set(tables.items["item_key"])
    assert all(isinstance(v, list) for v in item_term_ids.values())


def test_history_item_rows_by_session_matches_groupby_reference():
    """Correctness check for the vectorized replacement of
    history.groupby("session_id"): random history table, compare
    against the naive groupby-based reference implementation.
    """
    rng = np.random.default_rng(1)
    n_sessions = 500
    rows = []
    for sid in range(n_sessions):
        n = int(rng.integers(0, 8))
        for r in range(n):
            rows.append(
                {
                    "session_id": sid,
                    "event_rank": r,
                    "type": rng.choice(["click", "purchase", "query"]),
                    "item_key": int(rng.integers(1, 1000)),
                }
            )
    history = pd.DataFrame(rows)

    result = _history_item_rows_by_session(history, history_limit=5)

    reference = {}
    for sid, g in history.groupby("session_id"):
        g = g.sort_values("event_rank")
        item_rows = g[g["type"].isin(("click", "purchase"))]
        items = list(item_rows["item_key"])[::-1][:5]
        if items:
            reference[sid] = items

    assert set(result.keys()) == set(reference.keys())
    for sid in reference:
        assert result[sid] == reference[sid]


def test_collect_needed_item_keys_covers_candidates_and_history():
    sessions = pd.DataFrame(
        [{"session_id": 1, "candidates": [10, 20], "clicked": [20], "purchased": []}]
    )
    history = pd.DataFrame([{"session_id": 1, "item_key": 30}])
    needed = _collect_needed_item_keys(sessions, history)
    assert needed == {10, 20, 30}


def test_load_kuaisearch_tables_filters_items_to_needed_only(tmp_path):
    sessions = pd.DataFrame(
        [{"session_id": 1, "user_key": "u1", "time_index": 1, "query": "q", "candidates": [100, 101], "clicked": [], "purchased": [100], "part": "train"}]
    )
    history = pd.DataFrame([{"session_id": 1, "event_rank": 0, "type": "click", "item_key": 50, "time_index": 0, "query": None}])
    labels = pd.DataFrame([{"session_id": 1, "part": "train", "row_type": "purchase", "purchase_item_key": 100, "clicked_item_keys": []}])
    items = pd.DataFrame([{"item_key": i, "title": f"item{i}"} for i in range(1000)])

    sessions.to_parquet(tmp_path / "sessions.parquet")
    history.to_parquet(tmp_path / "history.parquet")
    labels.to_parquet(tmp_path / "labels.parquet")
    items.to_parquet(tmp_path / "items.parquet")

    tables = load_kuaisearch_tables(tmp_path)
    assert set(tables.items["item_key"]) == {50, 100, 101}
