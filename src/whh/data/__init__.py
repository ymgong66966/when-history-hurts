"""Leakage-audited benchmark builders for the three evaluation benchmarks.

``whh.data.kuaisearch``    KuaiSearch v1.1 (Chinese, out-of-time, 12.6% repeat)
``whh.data.jdsearch``      JDsearch (Chinese, unseen-user, long slates, 4.3% repeat)
``whh.data.instacart_v2``  Instacart-v2 (English, unseen-user, 61.6% repeat)

Each package ships the exact build pipeline, its datasheet, and the audits that caught the two
leaks documented in ``docs/LEAKAGE_AUDIT.md``: the cross-split product-key cluster leak and the
static Top-K negative-sampler oracle.
"""
from __future__ import annotations

__all__ = ["kuaisearch", "jdsearch", "instacart_v2"]
