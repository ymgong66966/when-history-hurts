#!/usr/bin/env python3
"""KuaiSearch training entrypoint: ``USRP-Signed`` / ``USRP-Click`` / ``+ESMM`` / ``+Pairformer``.

One CLI in front of the four KuaiSearch stages so a collaborator does not have to know which module
owns which arm. Each stage is the authentic trainer; this script only dispatches to it and forwards
every remaining argument untouched::

    # USRP-Signed (4-polarity signed event stream), 3 seeds on Dev-Diag
    python scripts/train_usrp_kuaisearch.py signed --arm S3_v2 --seeds 0,1,2 \\
        --cache-root $WHH_DATA_DIR/kuaisearch --out-dir $WHH_OUTPUT_DIR/runs/usrp_signed

    # USRP-Signed + ESMM (entire-space CTR x CVR factorization)
    python scripts/train_usrp_kuaisearch.py esmm --arm E1 --seeds 0,1,2

    # USRP-Signed + ESMM + Pairformer + SoftMRR
    python scripts/train_usrp_kuaisearch.py pairformer --arm P3_res --seeds 0,1,2

    # The same signed trunk under an explicit CTR x CVR head (unified arms)
    python scripts/train_usrp_kuaisearch.py esmm-signed --arm U2 --seeds 0,1,2

Stage -> module -> paper row
----------------------------
======================  =====================================  ========================================
``signed``              :mod:`whh.models.signed_dynamics`      ``USRP-Signed`` (Tables 1-2, Figure 5a)
``esmm``                :mod:`whh.models.esmm`                 ``USRP-Signed + ESMM`` (Section 6.1.3)
``esmm-signed``         :mod:`whh.models.esmm_signed`          unified signed + CTR x CVR arms
``pairformer``          :mod:`whh.models.pairformer`           ``+ Pairformer (+SoftMRR)`` (Section 6.1.4)
``pairformer-v2``       :mod:`whh.models.pairformer_v2`        4-layer zero-init Pairformer variants
======================  =====================================  ========================================

Protocol reminder: architecture search, hyperparameter tuning, and checkpoint selection run on
Dev-Diag (``n = 5,000``) only. The frozen checkpoints are then scored once on Blind-Val and
Blind-Test by ``scripts/eval_pass4_blind.py``, with no feedback into development. Run
``scripts/run_hyperslate_and_mmr.py`` for the long-slate recall rescue and the MMR grid.
"""
from __future__ import annotations

import importlib
import sys

STAGES: dict[str, str] = {
    "signed": "whh.models.signed_dynamics",
    "esmm": "whh.models.esmm",
    "esmm-signed": "whh.models.esmm_signed",
    "pairformer": "whh.models.pairformer",
    "pairformer-v2": "whh.models.pairformer_v2",
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in STAGES:
        print(__doc__)
        print("stages: " + ", ".join(sorted(STAGES)))
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    stage, rest = argv[0], argv[1:]
    module = importlib.import_module(STAGES[stage])
    # Each stage parses its own flags from sys.argv, so hand them over verbatim.
    sys.argv = [f"{sys.argv[0]} {stage}", *rest]
    module.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
