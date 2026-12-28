"""KuaiSearch v1.1 build, causal feature blocks, and Pass-4 feature caches.

``build/``          the v1.1 release pipeline (``p0`` download/verify through ``p7`` datasheet)
``blocks/``         strictly causal feature-block extractors (A/B/C signed, D/E/F entity)
``pass4/``          the frozen Pass-4 feature caches consumed by the blind evaluator
``decomposition/``  the 6-class / TRAP decomposition and the cross-split leak check
``common.py``       SHA-256 pinned source files and environment-driven build roots

Protocol constants live next to the code that enforces them: training and all corpus statistics are
strictly ``time_index < 1,546,477``; ``dev_holdout_15738`` and ``test_19790`` are never read during
development. The cross-split ``product_key`` and every raw ``item_key`` / ``seller_key`` ID are
banned at both AST and runtime level.
"""
from __future__ import annotations

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
WARMUP_CUT = 296_285

__all__ = ["TRAIN_CUT", "TEST_CUT", "WARMUP_CUT"]
