"""Rebuild per-user H_true / H_foreign windows from history.parquet.

JDsearch has no absolute, cross-user timestamp -- only a relative
rel_time within each user's own event sequence. So "strictly earlier
than this session" cannot be defined across users. Instead, for ANY
user u (whether playing the role of the pair's own user or of a donor
"foreign" user), the window used in counterfactual pairing is simply:

    u's own history (purchase/click events only, cart/follow dropped),
    most recent `hist_cap` events, in ascending event_rank order.

This is the same function whether u is the pair's subject (H_true) or
the donor (H_foreign) -- there is no session-specific cutoff to apply
to a foreign user, since there is no shared clock. See
pairs/README.md in the build output for the full writeup of this
limitation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HIST_CAP = 200
MATCH_TYPES = {"purchase", "click"}


def build_user_windows(history_path: Path, hist_cap: int = HIST_CAP) -> dict[int, dict]:
    """Returns session_id -> {"items": np.int64[], "types": np.object_[],
    "len": int}, ascending event_rank order, purchase/click only, capped
    to the most recent `hist_cap` events.
    """
    table = pq.read_table(
        history_path, columns=["session_id", "event_rank", "type", "item_wid"]
    )
    df = table.to_pandas()
    df = df[df["type"].isin(MATCH_TYPES)]
    df = df.sort_values(["session_id", "event_rank"], kind="mergesort")

    windows: dict[int, dict] = {}
    for sid, grp in df.groupby("session_id", sort=False):
        items = grp["item_wid"].to_numpy(dtype=np.int64)
        types = grp["type"].to_numpy(dtype=object)
        if len(items) > hist_cap:
            items = items[-hist_cap:]
            types = types[-hist_cap:]
        windows[int(sid)] = {"items": items, "types": types, "len": int(len(items))}
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--session-id", type=int, required=True)
    parser.add_argument("--hist-cap", type=int, default=HIST_CAP)
    args = parser.parse_args()

    windows = build_user_windows(args.history, args.hist_cap)
    w = windows.get(args.session_id)
    if w is None:
        print(json.dumps({"session_id": args.session_id, "items": [], "types": [], "len": 0}))
        return
    print(
        json.dumps(
            {
                "session_id": args.session_id,
                "items": w["items"].tolist(),
                "types": w["types"].tolist(),
                "len": w["len"],
            }
        )
    )


if __name__ == "__main__":
    main()
