"""Instacart-v2: the English high-repeat grocery benchmark (deterministic build + anti-oracle probe).

``build_v2.py``            the deterministic release build (zero user overlap across splits)
``stage0_build_cache.py``  the 18d Stage-0 feature cache over the frozen release
``eval_baselines_v2.py``   the seven-arm baseline sweep, including the zero-history GBDT probe
``DATASHEET_v2.md``        the release datasheet

The v1 build is deliberately absent: it carried a static Top-25 negative-sampler oracle
(``P(y=1 | rank > 25) = 99.66%``) and is superseded by the full-support smoothed-popularity v2
sampler (96.23% coverage, ``P(y=1 | rank > 25) = 1.39%``). See ``docs/LEAKAGE_AUDIT.md``.
"""
from __future__ import annotations
