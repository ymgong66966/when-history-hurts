"""Popularity-base reference arm: rank by descending train-part purchase
count of item_key, frozen before scoring dev/test. Same definition as the
step-1 package's "train-period popularity" reference arm, used here as the
no-learning floor TIFU-KNN is meant to beat on repeat-aware classes. See
ARMS.md.
"""
from __future__ import annotations

from .ties import ranks_with_expected_ties


def build_train_purchase_counts(train_purchase_rows: list[dict]) -> dict[object, int]:
    """train_purchase_rows: dicts with item_key, part == 'train' only."""
    counts: dict[object, int] = {}
    for row in train_purchase_rows:
        counts[row["item_key"]] = counts.get(row["item_key"], 0) + 1
    return counts


def popularity_ranks(
    candidate_item_keys: list,
    train_purchase_counts: dict[object, int],
) -> dict[object, tuple[int, int]]:
    scores = [train_purchase_counts.get(item, 0) for item in candidate_item_keys]
    return ranks_with_expected_ties(candidate_item_keys, scores)
