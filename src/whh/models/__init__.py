"""USRP and its extensions.

``usrp.py``             canonical reference implementation — read this first
``signed_dynamics.py``  the 4-polarity signed event-stream ranker and trainer (USRP-Signed)
``esmm.py``             entire-space CTR x CVR factorization (saturation control)
``esmm_signed.py``      the signed-stream variant of the same factorization
``pairformer.py``       pairwise-bias attention + SoftMRR surrogate (saturation control)
``pairformer_v2.py``    4-layer zero-init Pairformer with gated auxiliary bypasses
``hyperslate.py``       uncapped O(M.K) ISAB routing + entity hypergraph + the MMR grid
``components/``         collators, loaders, market priors, losses, metrics, OOF machinery
``moe_ablations/``      the 4-arm no-hist / single-list / separate-simplex / logit-space suites
"""
from __future__ import annotations

__all__ = ["usrp", "signed_dynamics", "esmm", "pairformer", "hyperslate", "components", "moe_ablations"]
