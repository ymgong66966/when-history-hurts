from whh.baselines.tifu_knn.popularity import build_train_purchase_counts, popularity_ranks


def test_build_train_purchase_counts():
    rows = [{"item_key": "a"}, {"item_key": "a"}, {"item_key": "b"}]
    counts = build_train_purchase_counts(rows)
    assert counts == {"a": 2, "b": 1}


def test_popularity_ranks_descending_by_count():
    counts = {"a": 5, "b": 2}
    blocks = popularity_ranks(["a", "b", "c"], counts)
    assert blocks["a"] == (1, 1)
    assert blocks["b"] == (2, 2)
    assert blocks["c"] == (3, 3)  # zero-count item, unambiguous last


def test_popularity_ranks_ties_among_zero_count():
    counts = {"a": 5}
    blocks = popularity_ranks(["a", "b", "c"], counts)
    assert blocks["a"] == (1, 1)
    assert blocks["b"] == (2, 3)
    assert blocks["c"] == (2, 3)
