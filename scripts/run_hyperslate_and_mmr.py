#!/usr/bin/env python3
"""``HyperSlate`` long-slate recall rescue and the 237-configuration post-hoc MMR grid.

Thin entrypoint over :mod:`whh.models.hyperslate`, which holds the authentic trainer. Two
independent diagnostics about the *shape* of the candidate set rather than the model scoring it
(Section 7.4):

**Truncation blindness.** Any ``O(K^2)`` reranking module has to cap ``K``, and the standard cap is
a Top-``K`` prefix of the first-stage prior. On long KuaiSearch slates (``M > 64``) that prefix
excludes **38.1%** of gold purchases outright, so no amount of reranking capacity can recover them.
Uncapped ``O(M.K)`` routing — all ``M`` items attending through ``K = 12`` learned ISAB prototypes
plus brand, seller, and category hyperedges — restores coverage to **89.7%** and turns coverage into
recall: ``+102`` bps ALL R@20 ``[+34, +174]`` and ``+583`` bps deep-pool tail R@20 ``[+90, +1041]``.
Linear cost makes it affordable; zero-initialisation makes it safe.

**Diversification fights the posterior.** Top-10 slates are visibly redundant (``94.7%`` contain
similar or same-seller items), so diversification looks indicated. A 237-configuration MMR grid
under 5-fold user-level cross-validation instead costs **-30 to -34 bps of ALL R@10**, worsening on
longer slates: a session resolves to one purchase, so a well-calibrated posterior concentrated on
one intent *necessarily* puts near-identical candidates at the top, and pruning them trades
probability mass for variety the task never rewards.

Usage::

    # Step 0 redundancy diagnostic, then the three HyperSlate arms
    python scripts/run_hyperslate_and_mmr.py --arm R2 --seeds 0,1,2 \\
        --cache-root $WHH_DATA_DIR/kuaisearch --out-dir $WHH_OUTPUT_DIR/runs/hyperslate

    # 237-configuration post-hoc MMR grid under 5-fold user-level CV
    python scripts/run_hyperslate_and_mmr.py --arm mmr_pareto_oof --out-dir $WHH_OUTPUT_DIR/runs/mmr

Arms: ``R1`` multi-cutoff metric objective, ``R2`` ``R1`` plus uncapped full-slate hypergraph
routing (this is ``HyperSlate``), ``R3`` ``R2`` plus the epistemic cold-item confidence gate and the
conditional submodular Top-10 slate decoder, ``mmr_pareto_oof`` the diversification grid. Run
``--help`` for the full flag list.
"""
from __future__ import annotations

import sys

from whh.models import hyperslate


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("--about", "--readme"):
        print(__doc__)
        return 0
    hyperslate.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
