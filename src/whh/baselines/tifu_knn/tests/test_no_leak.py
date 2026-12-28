from whh.baselines.tifu_knn.data import generate_synthetic_fixture
from whh.baselines.tifu_knn.pipeline import _train_purchase_rows
from whh.baselines.tifu_knn.schema import FORBIDDEN_AS_RANK, TRAIN


def test_train_purchase_rows_only_from_train_part():
    data = generate_synthetic_fixture()
    rows = _train_purchase_rows(data)
    train_session_ids = set(data.sessions[data.sessions["part"] == TRAIN]["session_id"])
    label_sessions_used = {
        row["session_id"]
        for row in data.labels.to_dict("records")
        if row["part"] == TRAIN
    }
    assert label_sessions_used <= train_session_ids
    assert len(rows) == sum(1 for r in data.labels.to_dict("records") if r["part"] == TRAIN)


def test_forbidden_columns_documented():
    assert "item_key" in FORBIDDEN_AS_RANK
    assert "candidate_index" in FORBIDDEN_AS_RANK


def test_popularity_counts_exclude_dev_and_test():
    from whh.baselines.tifu_knn.popularity import build_train_purchase_counts

    data = generate_synthetic_fixture()
    rows = _train_purchase_rows(data)
    counts = build_train_purchase_counts(rows)
    train_total = sum(counts.values())
    all_purchase_total = len(data.labels)
    # unless every pair happens to be train part, train-only counts must be a
    # strict subset of all purchases (dev/test purchases must not be counted)
    non_train = sum(1 for r in data.labels.to_dict("records") if r["part"] != TRAIN)
    assert non_train > 0  # sanity: fixture actually has dev/test pairs
    assert train_total < all_purchase_total
