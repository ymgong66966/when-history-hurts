"""Phase 1: stream recall_train.jsonl once.

Builds sessions_raw.parquet (one row per session, raw item ids kept for now)
and a boolean referenced-item bitmap (npy) used to filter items_train.jsonl
in phase 2 without ever loading it whole.
"""
import json
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from whh.data.kuaisearch.common import RECALL_PATH, SCRATCH_DIR, sha256_file, SHA256

MAX_ITEM_ID_GUESS = 18_605_583  # items_train.jsonl line count + 1 (ids are 1-based)


def main():
    t0 = time.time()
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    assert sha256_file(RECALL_PATH) == SHA256["recall_train.jsonl"], "recall_train hash mismatch"

    session_ids = []
    user_ids = []
    time_indices = []
    queries = []
    release_splits = []
    impressed_lists = []
    clicked_lists = []
    purchased_lists = []

    referenced = np.zeros(MAX_ITEM_ID_GUESS, dtype=bool)
    clicked_or_purchased = np.zeros(MAX_ITEM_ID_GUESS, dtype=bool)
    max_seen = 0
    n = 0
    with open(RECALL_PATH, "r") as f:
        for line in f:
            d = json.loads(line)
            n += 1
            session_ids.append(d["session_id"])
            user_ids.append(d["user_id"])
            time_indices.append(d["time_index"])
            queries.append(d["query"])
            release_splits.append(d["split"])
            imp = d["impressed_item_ids"]
            clk = d["clicked_item_ids"]
            pur = d["purchased_item_ids"]
            impressed_lists.append(imp)
            clicked_lists.append(clk)
            purchased_lists.append(pur)
            if imp:
                arr = np.asarray(imp, dtype=np.int64)
                m = arr.max()
                if m > max_seen:
                    max_seen = int(m)
                referenced[arr] = True
            if clk:
                arr = np.asarray(clk, dtype=np.int64)
                m = arr.max()
                if m > max_seen:
                    max_seen = int(m)
                referenced[arr] = True
                clicked_or_purchased[arr] = True
            if pur:
                arr = np.asarray(pur, dtype=np.int64)
                m = arr.max()
                if m > max_seen:
                    max_seen = int(m)
                referenced[arr] = True
                clicked_or_purchased[arr] = True
            if n % 500_000 == 0:
                print(f"  scanned {n} sessions ({time.time()-t0:.0f}s)", flush=True)

    print(f"total sessions={n} max_item_id_seen={max_seen} ({time.time()-t0:.0f}s)")

    table = pa.table({
        "session_id": pa.array(session_ids, type=pa.int64()),
        "user_id": pa.array(user_ids, type=pa.int64()),
        "time_index": pa.array(time_indices, type=pa.int64()),
        "query": pa.array(queries, type=pa.string()),
        "release_split": pa.array(release_splits, type=pa.string()),
        "impressed_item_ids": pa.array(impressed_lists, type=pa.list_(pa.int64())),
        "clicked_item_ids": pa.array(clicked_lists, type=pa.list_(pa.int64())),
        "purchased_item_ids": pa.array(purchased_lists, type=pa.list_(pa.int64())),
    })
    pq.write_table(table, f"{SCRATCH_DIR}/sessions_raw.parquet", compression="zstd")
    print(f"wrote sessions_raw ({time.time()-t0:.0f}s)")

    ref_ids = np.nonzero(referenced[:max_seen + 1])[0]
    np.save(f"{SCRATCH_DIR}/referenced_item_ids.npy", ref_ids)
    print(f"referenced distinct item ids: {len(ref_ids)} ({time.time()-t0:.0f}s)")

    cop_ids = np.nonzero(clicked_or_purchased[:max_seen + 1])[0]
    np.save(f"{SCRATCH_DIR}/clicked_or_purchased_item_ids.npy", cop_ids)
    print(f"clicked-or-purchased distinct item ids: {len(cop_ids)} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
