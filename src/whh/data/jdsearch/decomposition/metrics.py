"""Generic class-decomposition of a model's rank parquet, any model.

Input schema this script requires (any model's rank parquet, Modeling's
DIN/ZAM/TEM/UnifiedSSR+ included):

  A Parquet file with at least:
    session_id  int64   FK to classes.parquet's session_id (one JDsearch
                        query == one row == one user).
    <rank-col>  int     1-indexed rank the model assigns to the best-ranked
                        positive (label > 0) candidate among the released
                        ones, for that session. Column name is given by
                        --rank-col (default "rank"); classify.py's own
                        self-check output uses "rank_mem24" / "rank_pop".

  Tie-breaking: if the model does not already break ties between candidates
  with equal scores, break them before writing this file (e.g. add a tiny
  seeded random value to the score) and document the seed. This script does
  not re-break ties -- it trusts the rank column as given.

  Missing gold: if a session has no row in the rank parquet (the model did
  not score it, or the positive candidate fell outside whatever the model
  scored), that session is excluded from the MRR for its class and counted
  under "missing" in the output, per class. It is not treated as rank =
  worst-possible, since that would silently understate the model.

  user_key column is optional; if absent, session_id doubles as the
  bootstrap-by-user key (true for JDsearch, one session per user).

classes.parquet (produced by classify.py, v2): session_id, user_key,
target_class, trap, has_purchase_candidate, target_class_purchase_only,
trap_purchase_only, n_candidates, n_positives, n_positives_in_M, gold_wid,
gold_label, gold_in_full_M, unknown_category_gold, user_hash_split,
target_class_v1, trap_v1, trap_v1_overlap_has_positive (the last three are
the superseded v1 definitions, kept for diagnostics only). Full definitions
in README.md "target_class definitions (v2)".

--class-col/--trap-col select which pair of columns to decompose by,
defaulting to the v2 target_class/trap. Pass target_class_purchase_only/
trap_purchase_only for the purchase-only variant (KuaiSearch's gold is a
purchase, so that variant is the one comparable to KuaiSearch); combine
with --require-true has_purchase_candidate so the denominator is only
sessions that have a label==3 candidate at all (CLAIMS.md's "MRR, purchase
only" row uses the same restriction), and with --rank-col
rank_*_purchase_only so the MRR itself is also purchase-only.

Output: JSON with, for ALL plus every class value plus the TRAP overlay
plus (optionally) the user_hash_split held-out subset: n, proportion of the
chosen denominator, MRR, and a 95% bootstrap-by-user CI (1000 resamples,
fixed seed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from whh.data.jdsearch.decomposition.bootstrap import bootstrap_mean_ci

CLASS_ORDER = [
    "repurchase",
    "reclick",
    "repeat_cart_follow",
    "new_in_bought",
    "new_in_clicked",
    "new_category",
    "no_history",
]


def summarize_group(mrr: np.ndarray, users: np.ndarray, denom: int, seed: int) -> dict:
    n = len(mrr)
    lo, hi = bootstrap_mean_ci(mrr, users, seed=seed)
    return dict(
        n=int(n),
        proportion_of_denom=round(n / denom, 4) if denom else None,
        mrr=round(float(mrr.mean()), 4) if n else None,
        ci95=[lo, hi] if n else None,
    )


def decompose(
    classes: pd.DataFrame,
    ranks: pd.DataFrame,
    rank_col: str,
    seed: int = 0,
    held_out_only: bool = False,
    class_col: str = "target_class",
    trap_col: str = "trap",
    require_true: str | None = None,
) -> dict:
    if held_out_only:
        classes = classes[classes["user_hash_split"].isin(["dev", "test"])]
    if require_true:
        classes = classes[classes[require_true].astype(bool)]
    denom = len(classes)

    merged = classes.merge(ranks[["session_id", rank_col]], on="session_id", how="left")
    missing = merged[rank_col].isna()
    merged["mrr"] = 1.0 / merged[rank_col]

    out: dict = {
        "n_total_denom": denom,
        "rank_col": rank_col,
        "class_col": class_col,
        "trap_col": trap_col,
        "held_out_only": held_out_only,
        "require_true": require_true,
    }
    scored = merged[~missing]

    out["ALL"] = summarize_group(scored["mrr"].to_numpy(), scored["user_key"].to_numpy(), denom, seed)
    out["ALL"]["missing"] = int(missing.sum())

    for cls in CLASS_ORDER:
        sub = scored[scored[class_col] == cls]
        g = summarize_group(sub["mrr"].to_numpy(), sub["user_key"].to_numpy(), denom, seed)
        g["missing"] = int(missing[merged[class_col] == cls].sum())
        out[cls] = g

    trap_mask = merged[trap_col].astype(bool)
    trap_sub = scored[scored[trap_col].astype(bool)]
    g = summarize_group(trap_sub["mrr"].to_numpy(), trap_sub["user_key"].to_numpy(), denom, seed)
    g["missing"] = int(missing[trap_mask].sum())
    out["TRAP"] = g

    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classes", type=Path, required=True)
    p.add_argument("--ranks", type=Path, required=True)
    p.add_argument("--rank-col", default="rank")
    p.add_argument("--class-col", default="target_class")
    p.add_argument("--trap-col", default="trap")
    p.add_argument("--require-true", default=None, help="only keep rows where this bool column is true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--held-out-only", action="store_true")
    args = p.parse_args()

    classes = pd.read_parquet(args.classes)
    ranks = pd.read_parquet(args.ranks)
    out = decompose(
        classes,
        ranks,
        args.rank_col,
        seed=args.seed,
        held_out_only=args.held_out_only,
        class_col=args.class_col,
        trap_col=args.trap_col,
        require_true=args.require_true,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, v)


if __name__ == "__main__":
    main()
