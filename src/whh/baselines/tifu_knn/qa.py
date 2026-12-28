"""Look-at-outputs: sampled sessions and one worked example, for manual read
and for the report. See ARMS.md, "Report" / "Look at outputs"."""
from __future__ import annotations

import random

from .ties import expected_hits_at_k, expected_ndcg_at_k, expected_reciprocal_rank


def sample_sessions_per_class(pair_results, per_class: int = 20, seed: int = 20261221) -> dict[str, list]:
    """A fixed-seed sample of `per_class` pairs per target_class, for manual
    reading -- includes sessions where the arm does worse than the base, not
    only favorable ones (no cherry-picking by outcome)."""
    rng = random.Random(seed)
    by_class: dict[str, list] = {}
    for r in pair_results:
        by_class.setdefault(r.target_class, []).append(r)
    out = {}
    for cls, rows in by_class.items():
        rows = list(rows)
        rng.shuffle(rows)
        out[cls] = rows[:per_class]
    return out


def worked_example(pair_result, arm_name: str, base_name: str) -> dict:
    """One session worked through every metric column, for the report."""
    base_block = pair_result.final_blocks_by_arm[base_name][pair_result.purchase_item]
    arm_block = pair_result.final_blocks_by_arm[arm_name][pair_result.purchase_item]
    return {
        "session_id": pair_result.session_id,
        "query": pair_result.query,
        "n_candidates": pair_result.n_candidates,
        "purchase_item": pair_result.purchase_item,
        "target_class": pair_result.target_class,
        "base_rank_block": base_block,
        "arm_rank_block": arm_block,
        "base_metrics": _metrics_dict(base_block),
        "arm_metrics": _metrics_dict(arm_block),
    }


def _metrics_dict(block: tuple[int, int]) -> dict:
    return {
        "mrr": expected_reciprocal_rank(block),
        "hits@1": expected_hits_at_k(block, 1),
        "hits@3": expected_hits_at_k(block, 3),
        "hits@5": expected_hits_at_k(block, 5),
        "ndcg@10": expected_ndcg_at_k(block, 10),
        "recall@10": expected_hits_at_k(block, 10),
    }
