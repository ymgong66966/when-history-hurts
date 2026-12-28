"""Baselines, all evaluated under identical splits, features, and metrics.

``heuristics.py``  zero-training Pop+BM25 / Mem+Pop / FreqMem+Pop / No-History anchors
``tabular/``       same-feature CatBoost YetiRank and DCN-v2 (KuaiSearch 660d, Instacart-v2)
``parity/``        the Full-660d feature-parity harness and the frozen Pass-4 re-evaluation
``prodsearch/``    ZAM (CIKM'19) and TEM (SIGIR'20)
``tifu_knn/``      TIFU-KNN (SIGIR'20)
``unifiedssr/``    UnifiedSSR+
``repeatnet/``     RepeatNet (AAAI'19), pure-sequence and causal-prior variants
``din_sim/``       DIN (KDD'18) and SIM (CIKM'20)

Feature parity is the whole point: an architectural claim measured against a baseline on a weaker
feature matrix is uninterpretable, so the tabular baselines receive the same Full-660d matrix that
feeds USRP-Signed *plus* 30 auxiliary demographic features USRP-Signed never sees.
"""
from __future__ import annotations

__all__ = ["heuristics", "tabular", "parity", "prodsearch", "tifu_knn", "unifiedssr", "repeatnet", "din_sim"]
