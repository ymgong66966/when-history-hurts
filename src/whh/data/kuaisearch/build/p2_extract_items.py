"""Phase 2: stream items_train.jsonl once, keep only items referenced by any
session (impressed/clicked/purchased), write items_raw.parquet incrementally.
Never loads the 7.8GB file whole.
"""
import json
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from whh.data.kuaisearch.common import ITEMS_PATH, SCRATCH_DIR, sha256_file, SHA256

CHUNK = 1_000_000


def main():
    t0 = time.time()
    assert sha256_file(ITEMS_PATH) == SHA256["items_train.jsonl"], "items_train hash mismatch"

    ref_ids = np.load(f"{SCRATCH_DIR}/referenced_item_ids.npy")
    ref_set = set(ref_ids.tolist())
    print(f"loaded {len(ref_set)} referenced ids ({time.time()-t0:.0f}s)")

    schema = pa.schema([
        ("item_id", pa.int64()),
        ("item_title", pa.string()),
        ("brand_id", pa.int64()),
        ("brand_name", pa.string()),
        ("seller_id", pa.int64()),
        ("seller_name", pa.string()),
        ("category_level1_id", pa.int64()),
        ("category_level1_name", pa.string()),
        ("category_level2_id", pa.int64()),
        ("category_level2_name", pa.string()),
        ("category_level3_id", pa.int64()),
        ("category_level3_name", pa.string()),
    ])
    writer = pq.ParquetWriter(f"{SCRATCH_DIR}/items_raw.parquet", schema, compression="zstd")

    cols = {k: [] for k in schema.names}
    n_read = 0
    n_kept = 0

    def flush():
        if not cols["item_id"]:
            return
        table = pa.table({k: pa.array(v, type=schema.field(k).type) for k, v in cols.items()}, schema=schema)
        writer.write_table(table)
        for v in cols.values():
            v.clear()

    with open(ITEMS_PATH, "r") as f:
        for line in f:
            n_read += 1
            # Fast pre-check without full json.loads: extract item_id cheaply.
            d = json.loads(line)
            iid = d["item_id"]
            if iid in ref_set:
                n_kept += 1
                cols["item_id"].append(iid)
                cols["item_title"].append(d["item_title"])
                cols["brand_id"].append(d["brand_id"])
                cols["brand_name"].append(d["brand_name"])
                cols["seller_id"].append(d["seller_id"])
                cols["seller_name"].append(d["seller_name"])
                cols["category_level1_id"].append(d["category_level1_id"])
                cols["category_level1_name"].append(d["category_level1_name"])
                cols["category_level2_id"].append(d["category_level2_id"])
                cols["category_level2_name"].append(d["category_level2_name"])
                cols["category_level3_id"].append(d["category_level3_id"])
                cols["category_level3_name"].append(d["category_level3_name"])
                if len(cols["item_id"]) >= CHUNK:
                    flush()
            if n_read % 2_000_000 == 0:
                print(f"  read {n_read} / kept {n_kept} ({time.time()-t0:.0f}s)", flush=True)

    flush()
    writer.close()
    print(f"done: read={n_read} kept={n_kept} missing={len(ref_set) - n_kept} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
