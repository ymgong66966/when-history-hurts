"""Print the expanded sessions/history rows for a few sample users."""
from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("-n", type=int, default=3)
    args = parser.parse_args()

    sessions = pq.read_table(args.output_dir / "sessions.parquet").to_pylist()
    history = pq.read_table(args.output_dir / "history.parquet").to_pylist()

    by_session = {}
    for row in history:
        by_session.setdefault(row["session_id"], []).append(row)

    for session in sessions[: args.n]:
        sid = session["session_id"]
        print(f"=== session_id={sid} user_key={session['user_key']} ===")
        print(f"query_terms: {session['query_terms']}")
        print(
            f"candidates: {session['candidates']} labels: {session['candidate_labels']}"
        )
        print(
            f"purchased={session['purchased']} clicked={session['clicked']} "
            f"carted={session['carted']}"
        )
        print(
            f"has_purchase={session['has_purchase']} has_click={session['has_click']} "
            f"has_cart={session['has_cart']}"
        )
        print(
            f"target_class={session['target_class']} "
            f"history_cart_same_wid={session['history_cart_same_wid']} "
            f"history_follow_same_wid={session['history_follow_same_wid']}"
        )
        print(f"user_hash_split={session['user_hash_split']} release_split={session['release_split']}")
        print("history:")
        for h in sorted(by_session.get(sid, []), key=lambda r: r["event_rank"]):
            print(
                f"  rank={h['event_rank']} type={h['type']} item_wid={h['item_wid']} "
                f"query_terms={h['query_terms']} rel_time={h['rel_time']}"
            )
        print()


if __name__ == "__main__":
    main()
