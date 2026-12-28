"""When History Hurts: diagnosing and resolving repeat-explore interference in product search.

Top-level package for the SIGIR 2027 submission. Start at :mod:`whh.models.usrp` for the
architecture, :mod:`whh.eval.metrics` for the evaluation protocol, and ``docs/CODE_MAP.md`` for the
paper-section-to-file index.

Subpackages
-----------
``whh.config``       environment-driven data and artifact roots (no hard-coded machine paths)
``whh.eval``         the canonical float32 exact-analytical-tie-breaking evaluator
``whh.data``         leakage-audited benchmark builders and causal feature pipelines
``whh.models``       USRP and every extension, plus the shared collators and losses
``whh.baselines``    heuristic, tabular, and published neural PPS baselines under feature parity
``whh.diagnostics``  the 24M--14B LLM scaling and long-slate diagnostics
"""
from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["config", "data", "eval", "models", "baselines", "diagnostics"]
