"""Decompose mem24's MRR gain over pop into per-class contributions.

Exact identity: with w_c = n_c / N (N = denominator used by metrics.py,
n_c = queries in class c), and per-class per-query MRR means,

    Delta_ALL = MRR_mem[ALL] - MRR_pop[ALL] = sum_c w_c * Delta_c

so each class's share of the overall gain is (w_c * Delta_c) / Delta_ALL.
This requires both metrics.py runs to share the same classes.parquet /
denominator (same --held-out-only setting), otherwise w_c won't sum to 1
over the reported classes and the identity breaks -- the script checks this
and fails loudly rather than silently.

Input: the two JSON files metrics.py writes (one with --rank-col rank_mem24,
one with --rank-col rank_pop).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from whh.data.jdsearch.decomposition.metrics import CLASS_ORDER


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mem-json", type=Path, required=True)
    p.add_argument("--pop-json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    mem = json.load(open(args.mem_json))
    pop = json.load(open(args.pop_json))
    assert mem["n_total_denom"] == pop["n_total_denom"], "denominators differ, cannot decompose"
    assert mem["held_out_only"] == pop["held_out_only"], "mix of all-query and held-out-only runs"
    N = mem["n_total_denom"]

    delta_all = mem["ALL"]["mrr"] - pop["ALL"]["mrr"]
    rows = {}
    w_sum = 0.0
    weighted_delta_sum = 0.0
    for cls in CLASS_ORDER:
        n_c = mem[cls]["n"]
        w_c = n_c / N
        w_sum += w_c
        delta_c = (mem[cls]["mrr"] - pop[cls]["mrr"]) if (mem[cls]["mrr"] is not None and pop[cls]["mrr"] is not None) else None
        contrib = w_c * delta_c if delta_c is not None else 0.0
        weighted_delta_sum += contrib
        rows[cls] = dict(
            n=n_c,
            weight=round(w_c, 4),
            mrr_mem=mem[cls]["mrr"],
            mrr_pop=pop[cls]["mrr"],
            delta=round(delta_c, 4) if delta_c is not None else None,
            contribution_to_delta_all=round(contrib, 4),
        )

    out = dict(
        n_total_denom=N,
        held_out_only=mem["held_out_only"],
        mrr_mem_all=mem["ALL"]["mrr"],
        mrr_pop_all=pop["ALL"]["mrr"],
        delta_all=round(delta_all, 4),
        class_weight_sum_check=round(w_sum, 4),
        weighted_delta_sum_check=round(weighted_delta_sum, 4),
        per_class=rows,
    )
    repurchase_reclick_share = (
        (rows["repurchase"]["contribution_to_delta_all"] + rows["reclick"]["contribution_to_delta_all"])
        / delta_all
        if delta_all
        else None
    )
    out["repurchase_plus_reclick_share_of_delta_all"] = (
        round(repurchase_reclick_share, 4) if repurchase_reclick_share is not None else None
    )
    out["repurchase_plus_reclick_query_share"] = round(
        rows["repurchase"]["weight"] + rows["reclick"]["weight"], 4
    )
    if "repeat_cart_follow" in rows:
        all_repeat_contrib = (
            rows["repurchase"]["contribution_to_delta_all"]
            + rows["reclick"]["contribution_to_delta_all"]
            + rows["repeat_cart_follow"]["contribution_to_delta_all"]
        )
        out["all_repeat_share_of_delta_all"] = round(all_repeat_contrib / delta_all, 4) if delta_all else None
        out["all_repeat_query_share"] = round(
            rows["repurchase"]["weight"] + rows["reclick"]["weight"] + rows["repeat_cart_follow"]["weight"], 4
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
