import sys
from pathlib import Path


from whh.baselines.unifiedssr.harness import mrr_at_k, ndcg_at_k, precision_at_1
from whh.baselines.unifiedssr.vendor_loader import load_vendor


def test_mrr_at_k():
    assert mrr_at_k([1, 2, 3], {2}) == 0.5
    assert mrr_at_k([1, 2, 3], {9}) == 0.0
    assert mrr_at_k([1, 2, 3], {3}, k=2) == 0.0  # outside top-k


def test_precision_at_1():
    assert precision_at_1([5, 6], {5}) == 1.0
    assert precision_at_1([5, 6], {6}) == 0.0
    assert precision_at_1([], {5}) == 0.0


def test_ndcg_at_k_perfect_ranking_is_one():
    relevance = {1: 1.0, 2: 0.0, 3: 1.0}
    assert ndcg_at_k([1, 3, 2], relevance, k=10, binary=True) == 1.0


def test_ndcg_at_k_no_relevant_is_zero():
    relevance = {1: 0.0, 2: 0.0}
    assert ndcg_at_k([1, 2], relevance, k=10) == 0.0


def test_load_vendor_isolates_module_namespaces():
    """Both vendored repos ship a `model.py`/`metrics.py` with the same
    bare module name; `load_vendor` must not leak one repo's modules
    into the other (see vendor_loader.py's docstring)."""
    ussr = load_vendor("ussr")
    assert ussr.repo == "ussr"
    # orig's UnifiedSSR.__init__ has no q_vocab param (it averages query-term
    # embeddings instead of a learned per-query-id lookup, see
    # vendor/unifiedssr_plus/VENDOR.md)
    assert "q_vocab" not in ussr.model.UnifiedSSR.__init__.__code__.co_varnames

    ussr_plus = load_vendor("ussr_plus")
    assert ussr_plus.repo == "ussr_plus"
    assert "q_vocab" in ussr_plus.model.UnifiedSSR.__init__.__code__.co_varnames

    # switching back must re-resolve the original (not plus's) module
    ussr_again = load_vendor("ussr")
    assert "q_vocab" not in ussr_again.model.UnifiedSSR.__init__.__code__.co_varnames


def test_load_vendor_unknown_repo_raises():
    import pytest

    with pytest.raises(ValueError):
        load_vendor("not_a_repo")
