import sys
from pathlib import Path


from whh.baselines.unifiedssr.data import Example
from whh.baselines.unifiedssr.sequence import (
    build_pretrain_records,
    build_pretrain_records_plus,
    build_query_vocab,
    build_search_records,
    build_search_records_plus,
    product_vocab_size,
    remap_user_ids,
    term_vocab_size,
    user_vocab_size,
)


def _example(session_id, user_key, hist_items, hist_queries, query, candidates, labels):
    return Example(
        session_id=session_id, user_key=user_key, query_terms=query,
        history_item_ids=hist_items, history_query_terms=hist_queries,
        candidate_item_ids=candidates, labels=labels,
    )


def test_build_search_records_appends_positive_item_to_history():
    ex = _example("s1", "u1", [100, 101], [[1], [2]], [3], [200, 201], [0.0, 1.0])
    records = build_search_records([ex])
    assert len(records) == 1
    r = records[0]
    assert r["pid_list"] == [100, 101, 201]
    assert r["qry_list"] == [[1], [2], [3]]
    assert r["length"] == 3
    assert r["flag"] == "search"


def test_build_search_records_drops_session_with_no_positive():
    ex = _example("s1", "u1", [100], [[1]], [3], [200, 201], [0.0, 0.0])
    assert build_search_records([ex]) == []


def test_build_search_records_drops_too_short_sequences():
    # no history at all -> pid_list would be length 1, below min_length=2
    ex = _example("s1", "u1", [], [], [3], [200], [1.0])
    assert build_search_records([ex]) == []


def test_build_pretrain_records_never_includes_the_eval_candidate():
    # candidate 201 is the session's held-out positive (label 1.0) -- a
    # training record must never contain it anywhere, unlike
    # build_search_records (see test above), which appends it on purpose.
    ex = _example("s1", "u1", [100, 101], [[1], [2]], [3], [200, 201], [0.0, 1.0])
    records = build_pretrain_records([ex])
    assert len(records) == 1
    r = records[0]
    assert r["pid_list"] == [100, 101]
    assert 201 not in r["pid_list"]
    assert r["qry_list"] == [[1], [2]]
    assert [3] not in r["qry_list"]
    assert r["length"] == 2


def test_build_pretrain_records_does_not_need_a_positive_candidate_at_all():
    # no positive candidate anywhere in this session -- build_search_records
    # would drop it (see test above); build_pretrain_records never looks at
    # candidates/labels at all, so it's unaffected.
    ex = _example("s1", "u1", [100, 101], [[1], [2]], [3], [200, 201], [0.0, 0.0])
    records = build_pretrain_records([ex])
    assert len(records) == 1
    assert records[0]["pid_list"] == [100, 101]


def test_build_pretrain_records_drops_too_short_history():
    # only 1 history step -- below min_length=2, regardless of candidates
    ex = _example("s1", "u1", [100], [[1]], [3], [200, 201], [0.0, 1.0])
    assert build_pretrain_records([ex]) == []


def test_build_pretrain_records_plus_never_includes_the_eval_query():
    ex = _example("s1", "u1", [100, 101], [[1, 2], [3, 4]], [5, 6], [200, 201], [0.0, 1.0])
    vocab = build_query_vocab([ex])  # sized from ALL examples, incl. the eval query -- fine, see its docstring
    records = build_pretrain_records_plus([ex], vocab)
    r = records[0]
    assert r["pid_list"] == [100, 101]
    assert r["qry_ids"] == [vocab.id_for([1, 2]), vocab.id_for([3, 4])]
    assert vocab.id_for([5, 6]) not in r["qry_ids"]


def test_build_query_vocab_dedupes_identical_queries():
    ex1 = _example("s1", "u1", [100], [[1, 2]], [1, 2], [200], [1.0])
    ex2 = _example("s2", "u1", [100], [[1, 2]], [1, 2], [200], [1.0])
    vocab = build_query_vocab([ex1, ex2])
    # only one distinct query tuple (1, 2) across both examples
    assert vocab.size == 2  # padding id 0 + the one distinct query


def test_build_search_records_plus_uses_query_ids():
    ex = _example("s1", "u1", [100], [[1, 2]], [3, 4], [200, 201], [0.0, 1.0])
    vocab = build_query_vocab([ex])
    records = build_search_records_plus([ex], vocab)
    r = records[0]
    assert r["pid_list"] == [100, 201]
    assert r["qry_ids"] == [vocab.id_for([1, 2]), vocab.id_for([3, 4])]
    assert all(isinstance(q, int) for q in r["qry_ids"])


def test_remap_user_ids_is_dense_and_stable():
    ex1 = _example("s1", "user_b", [100], [[1]], [2], [200], [1.0])
    ex2 = _example("s2", "user_a", [100], [[1]], [2], [200], [1.0])
    remapped, id_map = remap_user_ids([ex1, ex2])
    assert set(id_map.values()) == {0, 1}
    assert remapped[0].user_key == id_map["user_b"]
    assert remapped[1].user_key == id_map["user_a"]


def test_vocab_sizes_are_max_plus_one():
    ex = _example("s1", 0, [5, 7], [[1, 9], [2]], [3], [10, 20], [0.0, 1.0])
    assert product_vocab_size([ex]) == 21  # max(5,7,10,20) + 1
    assert term_vocab_size([ex]) == 10  # max(1,9,2,3) + 1
    assert user_vocab_size([ex]) == 1  # max(0) + 1
