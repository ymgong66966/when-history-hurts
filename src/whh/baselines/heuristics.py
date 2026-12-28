"""Zero-training anchors: ``Pop+BM25``, ``Mem+Pop``, ``FreqMem+Pop``, and ``No-History``.

These cost nothing to run and decide how every other row in the paper should be read. Across 34
audited papers citing JDsearch and KuaiSearch, *none* reports an exact-memory heuristic, and under
unified leakage-audited protocols every re-evaluated neural personalization model (ZAM, TEM,
TIFU-KNN, UnifiedSSR+, pure-sequence RepeatNet) trails ``Mem+Pop`` by 0.017 to 0.091 MRR on both
Chinese benchmarks. The same memorization is what wrecks discovery: ``Mem+Pop`` cuts TRAP MRR by
34% / 37% / 28% relative to the matched ``No-History`` control.

Three anchors, three jobs:

``Pop+BM25``
    The strictly causal, non-personalised prior ``b_s(c)`` that USRP is anchored on. No history at
    all, so it is the floor that personalization must beat to justify itself.
``Mem+Pop`` / ``FreqMem+Pop``
    ``Pop+BM25`` plus an exact-identity memory boost. ``Mem+Pop`` is binary-ish (bought outranks
    clicked); ``FreqMem+Pop`` weights by repurchase frequency and recency and is the right floor in
    a replenishment regime (Instacart-v2, 61.6% repeat, ``FreqMem+Pop = 0.5851``).
``No-History``
    The same architecture as the model under test with every user-history feature strictly zeroed.
    It is the *TRAP ceiling*: whatever TRAP MRR an always-on-memory ranker gives up, this is what it
    gave it up against.

All functions are pure NumPy over one slate and feed :mod:`whh.eval.metrics` directly, so a
reviewer can reproduce the floors without a GPU or a training run.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "pop_bm25_scores",
    "mem_pop_scores",
    "freq_mem_pop_scores",
    "no_history_mask",
    "HEURISTIC_REFERENCE",
]

#: Published anchor values, so a reproduction run can assert against the paper directly.
HEURISTIC_REFERENCE: dict[str, dict[str, float]] = {
    "kuaisearch_dev_diag": {"mem_pop_mrr": 0.3424, "pop_bm25_mrr": 0.3197, "no_history_mem_pop_mrr": 0.3173},
    "kuaisearch_blind_val": {"mem_pop_mrr": 0.3477, "pop_bm25_mrr": 0.3222, "mem_pop_trap_mrr": 0.1353},
    "kuaisearch_blind_test": {"mem_pop_mrr": 0.3577, "pop_bm25_mrr": 0.3287, "mem_pop_trap_mrr": 0.1391},
    "jdsearch_test": {"mem_pop_24h_mrr": 0.3516, "oou_pop_mrr": 0.3324, "mem_pop_trap_mrr": 0.1552},
    "instacart_v2_test": {"freq_mem_pop_mrr": 0.5851, "pop_mrr": 0.1652, "freq_mem_pop_trap_mrr": 0.0912},
}


def pop_bm25_scores(train_pop: np.ndarray, bm25_rank: np.ndarray) -> np.ndarray:
    """``b_s(c) = log(1 + pop) - 0.5 * log(bm25_rank)``.

    ``train_pop`` counts purchases strictly before ``t_cut`` (never test conversions); ``bm25_rank``
    is the 1-indexed character-bigram BM25 rank of the candidate within the slate.
    """
    pop = np.asarray(train_pop, dtype=np.float32)
    rk = np.maximum(np.asarray(bm25_rank, dtype=np.float32), 1.0)
    return (np.log1p(pop) - 0.5 * np.log(rk)).astype(np.float32)


def mem_pop_scores(
    train_pop: np.ndarray,
    bm25_rank: np.ndarray,
    bought_before: np.ndarray,
    clicked_before: np.ndarray,
    memory_weight: float = 10.0,
) -> np.ndarray:
    """``Pop+BM25`` plus ``10 * min(1, (3 * 1[bought] + 2 * 1[clicked]) / 3)``.

    The weight is large enough that any remembered item outranks any unremembered one, which is the
    point: this is the exact-memory extreme, not a tuned baseline. ``bought_before`` and
    ``clicked_before`` are strictly ``< t`` indicators over the user's own history.
    """
    base = pop_bm25_scores(train_pop, bm25_rank)
    buy = np.asarray(bought_before, dtype=np.float32)
    clk = np.asarray(clicked_before, dtype=np.float32)
    memory = np.minimum(1.0, (3.0 * buy + 2.0 * clk) / 3.0)
    return (base + float(memory_weight) * memory).astype(np.float32)


def freq_mem_pop_scores(
    train_pop: np.ndarray,
    bm25_rank: np.ndarray,
    purchase_count_before: np.ndarray,
    orders_since_last: np.ndarray,
    memory_weight: float = 10.0,
    recency_half_life: float = 4.0,
) -> np.ndarray:
    """Frequency-and-recency memory, the right floor in a replenishment regime.

    ``purchase_count_before`` is how many times the user bought this exact item strictly before
    ``t``; ``orders_since_last`` is the basket gap since the most recent of those purchases
    (``inf``, or any large value, when the item was never bought). The boost is
    ``memory_weight * log1p(count) * 2 ** (-gap / half_life)``, so a weekly staple outranks a
    one-off purchase from a year ago, which is what makes ``FreqMem+Pop`` reach 0.5851 MRR on
    Instacart-v2 while ordinary ``Mem+Pop`` does not.
    """
    base = pop_bm25_scores(train_pop, bm25_rank)
    cnt = np.asarray(purchase_count_before, dtype=np.float32)
    gap = np.asarray(orders_since_last, dtype=np.float32)
    decay = np.where(np.isfinite(gap), np.exp2(-np.maximum(gap, 0.0) / float(recency_half_life)), 0.0)
    return (base + float(memory_weight) * np.log1p(cnt) * decay).astype(np.float32)


def no_history_mask(feature_names: list[str], history_prefixes: tuple[str, ...] = ("hist_", "exact_", "mem_", "user_")) -> np.ndarray:
    """Boolean mask selecting the columns a ``No-History`` control must zero.

    The control shares the trunk, the slate statistics, and the causal funnels with the model under
    test; only user-history columns are zeroed, so the TRAP gap it exposes is attributable to
    history and not to capacity.
    """
    return np.array(
        [any(str(n).startswith(p) for p in history_prefixes) for n in feature_names], dtype=bool
    )
