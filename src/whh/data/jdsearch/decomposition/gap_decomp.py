"""Split the memory+pop vs published-model MRR gap into a popularity part
and a memory part, using only the numbers metrics.py already produced (no
training, no new computation beyond arithmetic):

    (mem+pop - MAI) = (pop - MAI) + (mem+pop - pop)

This only holds under the same metric MAI was reported under: MRR,
first-positive (best rank among all label>0 candidates), on all 171,728
queries, official candidate list. CLAIMS.md also reports a "strictest"
JDsearch definition (purchase-only gold, memory and popularity restricted
accordingly) under which pop is close to MAI already -- that is a
different row, not this one, and the split below does not apply to it.
Pass --mem-json/--pop-json for the all-queries, first-positive run
(metrics.py defaults, rank-col rank_mem24 / rank_pop, no --require-true);
passing the purchase-only run's json here would silently mix definitions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MAI_MRR = 0.2672  # published MAI (EMNLP'24), MRR@200, first-positive, all 171,728 queries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mem-json", type=Path, required=True, help="metrics.py output, rank-col rank_mem24")
    p.add_argument("--pop-json", type=Path, required=True, help="metrics.py output, rank-col rank_pop")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    mem = json.load(open(args.mem_json))
    pop = json.load(open(args.pop_json))
    if mem.get("require_true") or pop.get("require_true"):
        raise SystemExit(
            "refusing to decompose a purchase-only-restricted run against MAI's "
            "first-positive, all-queries definition -- pass the unrestricted "
            "rank_mem24/rank_pop metrics.py outputs"
        )
    assert mem["n_total_denom"] == pop["n_total_denom"], "denominators differ"
    assert mem["held_out_only"] == pop["held_out_only"], "mix of all-query and held-out-only runs"

    mrr_mem = mem["ALL"]["mrr"]
    mrr_pop = pop["ALL"]["mrr"]
    pop_part = round(mrr_pop - MAI_MRR, 4)
    mem_part = round(mrr_mem - mrr_pop, 4)
    total_gap = round(mrr_mem - MAI_MRR, 4)

    out = dict(
        definition="MRR, first-positive, official candidates, all 171,728 queries (see CLAIMS.md); "
        "memory excludes last 24h (all event types), popularity is leave-one-user-out",
        n_total_denom=mem["n_total_denom"],
        held_out_only=mem["held_out_only"],
        mai_mrr=MAI_MRR,
        pop_mrr=mrr_pop,
        mem_pop_mrr=mrr_mem,
        total_gap_mem_pop_minus_mai=total_gap,
        popularity_part_pop_minus_mai=pop_part,
        memory_part_mem_pop_minus_pop=mem_part,
        popularity_share_of_gap=round(pop_part / total_gap, 4) if total_gap else None,
        memory_share_of_gap=round(mem_part / total_gap, 4) if total_gap else None,
        check_parts_sum_to_total=round(pop_part + mem_part, 4) == total_gap,
        note="CLAIMS.md's strictest (purchase-only) definition puts pop close to MAI already -- "
        "that is a different row and this split does not apply to it, see docstring",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
