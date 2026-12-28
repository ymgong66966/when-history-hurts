"""Build reports/summary.json from the built sessions/history/items tables."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def target_class_distribution(sessions, split_col: str) -> dict:
    splits = sessions.column(split_col).to_pylist()
    target_classes = sessions.column("target_class").to_pylist()
    dist: dict[str, Counter] = {}
    for split, classes in zip(splits, target_classes):
        bucket = dist.setdefault(split, Counter())
        for c in classes:
            bucket[c] += 1
    return {split: dict(counter) for split, counter in dist.items()}


def missing_meta_wids(sessions, history, items) -> dict:
    known_wids = set(items.column("wid").to_pylist())

    referenced = set()
    for candidates in sessions.column("candidates").to_pylist():
        referenced.update(candidates)
    for wid in history.column("item_wid").to_pylist():
        referenced.add(wid)

    missing = referenced - known_wids
    return {
        "distinct_referenced_wids": len(referenced),
        "distinct_missing_wids": len(missing),
        "distinct_known_wids": len(known_wids),
    }


def build_summary(build_dir: Path) -> dict:
    sessions = pq.read_table(build_dir / "sessions.parquet")
    history = pq.read_table(build_dir / "history.parquet")
    items = pq.read_table(build_dir / "items.parquet")

    unknown_category_count = sum(
        1 for classes in sessions.column("target_class").to_pylist() for c in classes
        if c == "unknown_category"
    )

    return {
        "row_counts": {
            "sessions": sessions.num_rows,
            "history": history.num_rows,
            "items": items.num_rows,
        },
        "target_class_distribution_by_release_split": target_class_distribution(
            sessions, "release_split"
        ),
        "target_class_distribution_by_user_hash_split": target_class_distribution(
            sessions, "user_hash_split"
        ),
        "unknown_category_count": unknown_category_count,
        "missing_meta_wids": missing_meta_wids(sessions, history, items),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summary = build_summary(args.build_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
