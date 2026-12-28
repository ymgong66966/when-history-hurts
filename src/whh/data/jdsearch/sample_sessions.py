"""Sample sessions with at least one purchase and expand them for review.

Writes a JSON list of dicts, each containing:
- session_id, user_key
- n_query_terms, n_candidates
- purchased wids with their resolved category (cate_id_3, falling back to
  cate_id_2; null if the wid has no product metadata) and target_class
- the last 10 history events (by event_rank, i.e. closest to the test
  query)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from whh.data.jdsearch.target_class import resolve_category


def build_items_lookup(items) -> dict:
    wids = items.column("wid").to_pylist()
    cate3 = items.column("cate_id_3").to_pylist()
    cate2 = items.column("cate_id_2").to_pylist()
    return {w: (c3, c2) for w, c3, c2 in zip(wids, cate3, cate2)}


def expand_session(session: dict, history_rows: list[dict], items: dict) -> dict:
    last_10 = sorted(history_rows, key=lambda r: r["event_rank"])[-10:]
    return {
        "session_id": session["session_id"],
        "user_key": session["user_key"],
        "n_query_terms": len(session["query_terms"]),
        "n_candidates": len(session["candidates"]),
        "purchased": [
            {
                "wid": wid,
                "category": resolve_category(items, wid),
                "target_class": tc,
            }
            for wid, tc in zip(session["purchased"], session["target_class"])
        ],
        "history_last_10": [
            {
                "event_rank": h["event_rank"],
                "type": h["type"],
                "item_wid": h["item_wid"],
                "rel_time": h["rel_time"],
            }
            for h in last_10
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("-n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()

    sessions = pq.read_table(args.build_dir / "sessions.parquet").to_pylist()
    history = pq.read_table(args.build_dir / "history.parquet").to_pylist()
    items_table = pq.read_table(args.build_dir / "items.parquet")
    items = build_items_lookup(items_table)

    history_by_session: dict[int, list[dict]] = {}
    for row in history:
        history_by_session.setdefault(row["session_id"], []).append(row)

    purchasers = [s for s in sessions if s["purchased"]]
    rng = random.Random(args.seed)
    picked = rng.sample(purchasers, min(args.n, len(purchasers)))
    picked.sort(key=lambda s: s["session_id"])

    out = [
        expand_session(s, history_by_session.get(s["session_id"], []), items)
        for s in picked
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {len(out)} sessions to {args.output}")


if __name__ == "__main__":
    main()
