"""Parse JDsearch raw text files into zstd Parquet tables.

Usage:
    python3 -m jdsearch.build --input-dir <dir with user_behavior_data*.txt and
        product_meta_data*.txt> --output-dir <dir to write sessions.parquet,
        history.parquet, items.parquet>

Paths are CLI arguments so the same code runs unchanged on a cluster pod
against the full dataset.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from whh.data.jdsearch.parsing import BehaviorRow, ItemRow
from whh.data.jdsearch.target_class import classify_session

SESSIONS_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("query_terms", pa.list_(pa.int32())),
        ("candidates", pa.list_(pa.int64())),
        ("candidate_labels", pa.list_(pa.float32())),
        ("purchased", pa.list_(pa.int64())),
        ("clicked", pa.list_(pa.int64())),
        ("carted", pa.list_(pa.int64())),
        ("has_purchase", pa.bool_()),
        ("has_click", pa.bool_()),
        ("has_cart", pa.bool_()),
        ("target_class", pa.list_(pa.string())),
        ("history_cart_same_wid", pa.list_(pa.bool_())),
        ("history_follow_same_wid", pa.list_(pa.bool_())),
        ("user_hash_split", pa.string()),
        ("release_split", pa.string()),
    ]
)

HISTORY_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("event_rank", pa.int32()),
        ("type", pa.string()),
        ("item_wid", pa.int64()),
        ("query_terms", pa.list_(pa.int32())),
        ("rel_time", pa.int64()),
    ]
)

ITEMS_SCHEMA = pa.schema(
    [
        ("wid", pa.int64()),
        ("name_terms", pa.list_(pa.int32())),
        ("brand_id", pa.int64()),
        ("brand_terms", pa.list_(pa.int32())),
        ("cate_id_1", pa.int64()),
        ("cate_terms_1", pa.list_(pa.int32())),
        ("cate_id_2", pa.int64()),
        ("cate_terms_2", pa.list_(pa.int32())),
        ("cate_id_3", pa.int64()),
        ("cate_terms_3", pa.list_(pa.int32())),
        ("cate_id_4", pa.int64()),
        ("cate_terms_4", pa.list_(pa.int32())),
        ("shop_id", pa.int64()),
    ]
)

# This is the only header line JDsearch's sample files ship (the full
# release files have no header); skip it if present so both work unchanged.
BEHAVIOR_HEADER = (
    "query\tcandidate_wid_list\tcandidate_label_list\thistory_qry_list\t"
    "history_wid_list\thistory_type_list\thistory_time_list"
)
META_HEADER = (
    "wid\tname\tbrand_id\tbrand_name\tcate_id_1\tcate_name_1\tcate_id_2\t"
    "cate_name_2\tcate_id_3\tcate_name_3\tcate_id_4\tcate_name_4\tshop_id"
)


def user_hash_split(user_key: str, train: float = 0.8, dev: float = 0.1) -> str:
    """Deterministic 80/10/10 train/dev/test split keyed on user_key."""
    digest = hashlib.sha256(user_key.encode("utf-8")).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    if frac < train:
        return "train"
    if frac < train + dev:
        return "dev"
    return "test"


def iter_data_lines(path: Path, header: str):
    with path.open(encoding="utf-8") as f:
        first = True
        for line in f:
            stripped = line.rstrip("\n")
            if first:
                first = False
                if stripped == header:
                    continue
            if stripped == "":
                continue
            yield stripped


def build_sessions_and_history(behavior_path: Path, items: dict):
    sessions_cols = {k: [] for k in (c.name for c in SESSIONS_SCHEMA)}
    history_cols = {k: [] for k in (c.name for c in HISTORY_SCHEMA)}
    unknown_category_count = 0

    for session_id, line in enumerate(iter_data_lines(behavior_path, BEHAVIOR_HEADER)):
        row = BehaviorRow(line)
        user_key = f"user_{session_id}"

        purchased = [
            w for w, l in zip(row.candidate_wids, row.candidate_labels) if l == 3.0
        ]
        clicked = [
            w for w, l in zip(row.candidate_wids, row.candidate_labels) if l == 1.0
        ]
        carted = [
            w for w, l in zip(row.candidate_wids, row.candidate_labels) if l == 2.0
        ]

        target_class, cart_flags, follow_flags = classify_session(
            purchased, row.history_types, row.history_wids, items
        )
        unknown_category_count += sum(1 for c in target_class if c == "unknown_category")

        sessions_cols["session_id"].append(session_id)
        sessions_cols["user_key"].append(user_key)
        sessions_cols["query_terms"].append(row.query_terms)
        sessions_cols["candidates"].append(row.candidate_wids)
        sessions_cols["candidate_labels"].append(row.candidate_labels)
        sessions_cols["purchased"].append(purchased)
        sessions_cols["clicked"].append(clicked)
        sessions_cols["carted"].append(carted)
        sessions_cols["has_purchase"].append(bool(purchased))
        sessions_cols["has_click"].append(bool(clicked))
        sessions_cols["has_cart"].append(bool(carted))
        sessions_cols["target_class"].append(target_class)
        sessions_cols["history_cart_same_wid"].append(cart_flags)
        sessions_cols["history_follow_same_wid"].append(follow_flags)
        sessions_cols["user_hash_split"].append(user_hash_split(user_key))
        # Every line in the JDsearch release already *is* the held-out test
        # query with its preceding history baked in; there is no separate
        # train partition to recover at this granularity.
        sessions_cols["release_split"].append("test")

        rel_time = 0
        for rank, (wid, htype, qterms, dt) in enumerate(
            zip(row.history_wids, row.history_types, row.history_qry, row.history_time)
        ):
            rel_time += dt
            history_cols["session_id"].append(session_id)
            history_cols["event_rank"].append(rank)
            history_cols["type"].append(htype)
            history_cols["item_wid"].append(wid)
            history_cols["query_terms"].append(qterms)
            history_cols["rel_time"].append(rel_time)

    sessions_table = pa.table(sessions_cols, schema=SESSIONS_SCHEMA)
    history_table = pa.table(history_cols, schema=HISTORY_SCHEMA)
    return sessions_table, history_table, unknown_category_count


def build_items(meta_path: Path):
    cols = {k: [] for k in (c.name for c in ITEMS_SCHEMA)}
    categories: dict[int, tuple[int, int]] = {}
    for line in iter_data_lines(meta_path, META_HEADER):
        row = ItemRow(line)
        cols["wid"].append(row.wid)
        cols["name_terms"].append(row.name_terms)
        cols["brand_id"].append(row.brand_id)
        cols["brand_terms"].append(row.brand_terms)
        cols["cate_id_1"].append(row.cate_id[0])
        cols["cate_terms_1"].append(row.cate_terms[0])
        cols["cate_id_2"].append(row.cate_id[1])
        cols["cate_terms_2"].append(row.cate_terms[1])
        cols["cate_id_3"].append(row.cate_id[2])
        cols["cate_terms_3"].append(row.cate_terms[2])
        cols["cate_id_4"].append(row.cate_id[3])
        cols["cate_terms_4"].append(row.cate_terms[3])
        cols["shop_id"].append(row.shop_id)
        categories[row.wid] = (row.cate_id[2], row.cate_id[1])
    return pa.table(cols, schema=ITEMS_SCHEMA), categories


def find_input_file(input_dir: Path, prefix: str) -> Path:
    candidates = sorted(input_dir.glob(f"{prefix}*.txt"))
    if not candidates:
        raise FileNotFoundError(f"no {prefix}*.txt found under {input_dir}")
    return candidates[0]


def run(input_dir: Path, output_dir: Path) -> dict:
    behavior_path = find_input_file(input_dir, "user_behavior_data")
    meta_path = find_input_file(input_dir, "product_meta_data")

    items_table, categories = build_items(meta_path)
    sessions_table, history_table, unknown_category_count = build_sessions_and_history(
        behavior_path, categories
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(sessions_table, output_dir / "sessions.parquet", compression="zstd")
    pq.write_table(history_table, output_dir / "history.parquet", compression="zstd")
    pq.write_table(items_table, output_dir / "items.parquet", compression="zstd")

    return {
        "sessions_rows": sessions_table.num_rows,
        "history_rows": history_table.num_rows,
        "items_rows": items_table.num_rows,
        "unknown_category_count": unknown_category_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    stats = run(args.input_dir, args.output_dir)
    print(stats)


if __name__ == "__main__":
    main()
