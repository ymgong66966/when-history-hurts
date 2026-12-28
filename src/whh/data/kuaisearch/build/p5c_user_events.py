"""v1.1 addendum: user_events.parquet — every click/purchase event, one row
each, untruncated (no 200-event cap), post non-product filtering. Any
session's full strictly-earlier history = same user_key, time_index <
that session's, no truncation. Complements history.parquet (the 200-event
convenience window, which also includes query events); this file holds
only click/purchase and is the ground truth for any history length.

Run after phase 5 (sessions.parquet) and phase 3 (items.parquet) exist.
Writes to OUT_DIR (main build) and EARLY_DIR.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from whh.data.kuaisearch.common import OUT_DIR, EARLY_DIR


def main():
    t0 = time.time()
    os.makedirs(EARLY_DIR, exist_ok=True)

    sessions = pd.read_parquet(f"{OUT_DIR}/sessions.parquet",
                                columns=["session_id", "user_key", "time_index", "part", "clicked", "purchased"])
    print(f"loaded sessions={len(sessions)} ({time.time()-t0:.0f}s)", flush=True)

    items = pd.read_parquet(f"{OUT_DIR}/items.parquet", columns=["item_key", "product_key"])
    max_key = int(items["item_key"].max())
    prod_lu = np.full(max_key + 1, -1, dtype=np.int64)
    prod_lu[items["item_key"].values] = items["product_key"].values
    print(f"loaded items={len(items)} ({time.time()-t0:.0f}s)", flush=True)

    rows = {"user_key": [], "session_id": [], "time_index": [], "part": [],
            "type": [], "item_key": [], "product_key": []}

    cols = sessions.to_dict("list")
    n = len(sessions)
    for idx in range(n):
        uk = cols["user_key"][idx]
        sid = cols["session_id"][idx]
        ti = cols["time_index"][idx]
        part = cols["part"][idx]
        for ik in cols["clicked"][idx]:
            rows["user_key"].append(uk)
            rows["session_id"].append(sid)
            rows["time_index"].append(ti)
            rows["part"].append(part)
            rows["type"].append("click")
            rows["item_key"].append(int(ik))
            rows["product_key"].append(int(prod_lu[ik]))
        for ik in cols["purchased"][idx]:
            rows["user_key"].append(uk)
            rows["session_id"].append(sid)
            rows["time_index"].append(ti)
            rows["part"].append(part)
            rows["type"].append("purchase")
            rows["item_key"].append(int(ik))
            rows["product_key"].append(int(prod_lu[ik]))
        if idx % 500_000 == 0:
            print(f"  processed {idx}/{n} sessions ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df = df.sort_values(["user_key", "time_index"], kind="mergesort").reset_index(drop=True)
    print(f"built user_events rows={len(df)} ({time.time()-t0:.0f}s)", flush=True)

    table = pa.table({
        "user_key": pa.array(df["user_key"], type=pa.string()),
        "session_id": pa.array(df["session_id"], type=pa.int64()),
        "time_index": pa.array(df["time_index"], type=pa.int64()),
        "part": pa.array(df["part"], type=pa.string()),
        "type": pa.array(df["type"], type=pa.string()),
        "item_key": pa.array(df["item_key"], type=pa.int64()),
        "product_key": pa.array(df["product_key"], type=pa.int64()),
    })
    pq.write_table(table, f"{OUT_DIR}/user_events.parquet", compression="zstd")
    pq.write_table(table, f"{EARLY_DIR}/user_events.parquet", compression="zstd")
    print(f"wrote user_events.parquet rows={len(df)} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
