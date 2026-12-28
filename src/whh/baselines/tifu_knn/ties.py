"""Exact-expectation tie handling for single- and multi-positive sessions.

Ties are never broken by input order, raw item_key magnitude, or
candidate_index. Every metric uses exact analytic expectation over uniform
permutations of tied score blocks. For rank exports (ranks.parquet) that
require a materialized candidate list and integer jitter rank alongside the
exact expected rank, `deterministic_ranked_candidates` breaks ties via a
session-keyed SHA-256 PRF so the ordering is 100% invariant to input candidate
order and uncorrelated with numeric item_key values.
"""
from __future__ import annotations

import hashlib
import math

TOL = 1e-9


def score_blocks(item_keys: list, scores: list[float]) -> list[tuple[int, int, float, list]]:
    """Partitions candidates by descending score (within TOL) into 1-indexed
    inclusive blocks `(lo, hi, block_score, items_in_block)`."""
    if len(item_keys) != len(scores):
        raise ValueError(f"item_keys ({len(item_keys)}) and scores ({len(scores)}) length mismatch")
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    blocks: list[tuple[int, int, float, list]] = []
    i = 0
    n = len(order)
    while i < n:
        j = i
        anchor = float(scores[order[i]])
        while j + 1 < n and abs(float(scores[order[j + 1]]) - anchor) <= TOL:
            j += 1
        lo, hi = i + 1, j + 1  # 1-indexed inclusive
        blocks.append((lo, hi, anchor, [item_keys[idx] for idx in order[i : j + 1]]))
        i = j + 1
    return blocks


def ranks_with_expected_ties(item_keys: list, scores: list[float]) -> dict[object, tuple[int, int]]:
    """1-indexed rank block per item, descending by score.

    Returns item_key -> (rank_low, rank_high) inclusive. Items with
    (numerically) equal scores share one block spanning consecutive ranks;
    order among tied items is never used for anything, including which rank
    each nominally holds.
    """
    blocks: dict[object, tuple[int, int]] = {}
    for lo, hi, _, block_items in score_blocks(item_keys, scores):
        for item in block_items:
            blocks[item] = (lo, hi)
    return blocks


def expected_reciprocal_rank(block: tuple[int, int]) -> float:
    lo, hi = block
    return sum(1.0 / r for r in range(lo, hi + 1)) / (hi - lo + 1)


def expected_hits_at_k(block: tuple[int, int], k: int) -> float:
    lo, hi = block
    m = hi - lo + 1
    covered = max(0, min(hi, k) - lo + 1)
    return covered / m


def expected_ndcg_at_k(block: tuple[int, int], k: int) -> float:
    """Single relevant item per pair, so IDCG@k = 1 (the ideal rank is 1,
    DCG = 1/log2(1+1) = 1). Expectation taken uniformly over the ranks the
    tied block spans, same convention as expected_hits_at_k/expected_reciprocal_rank:
    a rank beyond k contributes 0, a rank r <= k contributes 1/log2(r+1).
    """
    lo, hi = block
    m = hi - lo + 1
    total = 0.0
    for r in range(lo, hi + 1):
        if r <= k:
            total += 1.0 / math.log2(r + 1)
    return total / m


def multi_positive_tie_expectations(
    item_keys: list,
    scores: list[float],
    positive_items: set,
) -> dict[str, float | int]:
    """Exact analytic expectations for a session whose positive set is the
    union `positive_items` (size >= 1) over `item_keys`.

    Let the highest-scoring tied block containing at least one positive span
    1-indexed positions [lo, hi] of size m = hi - lo + 1, with c = |block & P|
    positives inside that block. Under a uniform random permutation of that
    block, the best positive rank R_min takes value r = lo + j (for j in
    0..m-c) with exact probability:
        P(R_min = lo + j) = C(m - 1 - j, c - 1) / C(m, c).

    When |positive_items| == 1 (c == 1), this reduces identically to
    `expected_reciprocal_rank`, `expected_hits_at_k`, and `expected_ndcg_at_k`.
    """
    if not positive_items:
        raise ValueError("positive_items must be non-empty")
    blocks = score_blocks(item_keys, scores)

    first_pos_block: tuple[int, int, int] | None = None
    expected_dcg10_multipos = 0.0

    for lo, hi, _, block_items in blocks:
        c_block = sum(1 for it in block_items if it in positive_items)
        if c_block == 0:
            continue
        if first_pos_block is None:
            first_pos_block = (lo, hi, c_block)
        m_block = hi - lo + 1
        if lo <= 10:
            discount_sum = sum(1.0 / math.log2(r + 1) for r in range(lo, min(10, hi) + 1))
            expected_dcg10_multipos += (c_block / m_block) * discount_sum

    if first_pos_block is None:
        raise ValueError("None of positive_items appeared in item_keys (candidate miss)")

    lo, hi, c = first_pos_block
    m = hi - lo + 1

    # Exact recurrence: p_0 = c / m; p_{j+1} = p_j * (m - c - j) / (m - 1 - j)
    p = c / m
    mrr = 0.0
    hits_1 = 0.0
    hits_3 = 0.0
    hits_5 = 0.0
    hits_10 = 0.0
    ndcg_10_best = 0.0

    for j in range(m - c + 1):
        r = lo + j
        mrr += p / r
        if r <= 1:
            hits_1 += p
        if r <= 3:
            hits_3 += p
        if r <= 5:
            hits_5 += p
        if r <= 10:
            hits_10 += p
            ndcg_10_best += p / math.log2(r + 1)
        if j < m - c:
            p = p * (m - c - j) / (m - 1 - j)

    n_pos_found = min(10, len(positive_items))
    idcg_10 = sum(1.0 / math.log2(r + 1) for r in range(1, n_pos_found + 1))
    ndcg_10_multipos = (expected_dcg10_multipos / idcg_10) if idcg_10 > 0 else 0.0
    expected_gold_rank = lo + (m - c) / (c + 1)

    return {
        "gold_rank_lo": lo,
        "gold_rank_hi": hi,
        "expected_gold_rank": expected_gold_rank,
        "mrr": mrr,
        "hits_at_1": hits_1,
        "hits_at_3": hits_3,
        "hits_at_5": hits_5,
        "hits_at_10": hits_10,
        "ndcg_at_10": ndcg_10_best,
        "ndcg_at_10_multipos": ndcg_10_multipos,
    }


def deterministic_ranked_candidates(
    session_id: object,
    item_keys: list,
    scores: list[float],
    positive_items: set,
    seed: int = 20261221,
) -> tuple[list, list[float], int]:
    """Produces a materialized (ranked_item_keys, ranked_scores, best_pos_rank)
    for rank-export files (ranks.parquet).

    Strict score differences always determine block order; ONLY tied items
    within the same TOL score block are ordered by a session-specific SHA-256
    digest `sha256(f"{seed}:{session_id}:{item}")`, making the materialized
    ranking completely invariant to input candidate order (`candidate_index`)
    and uncorrelated with numeric `item_key` magnitude.
    """
    blocks = score_blocks(item_keys, scores)
    score_by_item = dict(zip(item_keys, scores))
    ranked_items: list = []
    ranked_scores: list[float] = []

    for _, _, _, block_items in blocks:
        if len(block_items) == 1:
            it = block_items[0]
            ranked_items.append(it)
            ranked_scores.append(float(score_by_item[it]))
        else:
            tied_sorted = sorted(
                block_items,
                key=lambda it: hashlib.sha256(f"{seed}:{session_id}:{it}".encode("utf-8")).digest(),
            )
            for it in tied_sorted:
                ranked_items.append(it)
                ranked_scores.append(float(score_by_item[it]))

    best_pos_rank = next(idx for idx, it in enumerate(ranked_items, start=1) if it in positive_items)
    return ranked_items, ranked_scores, best_pos_rank
