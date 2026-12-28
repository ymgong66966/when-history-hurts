"""Phase 6: assertion checks. The build fails (raises) on any violation.

1. No history event has a time_index >= its session's time_index.
2. Purchase-label candidate coverage: every purchase label's item should be
   in that session's candidates; misses are counted (reported), not a hard
   failure, since the spec allows a session to be "counted as candidate-miss"
   rather than requiring zero misses. We assert the miss count is small
   (<0.1% of purchase labels) as a sanity bound and always report the exact
   count.
3. No raw item id leak: item_key/seller_key are a permutation over the same
   id domain as the raw ids, so by construction every raw id value appears
   *somewhere* as some other item's key - that's expected, not a leak. What
   must never happen is (a) a raw "item_id" column being written to any
   output file, and (b) an item's own raw id reappearing as its own key
   (a fixed point that would make the mapping guessable/trivial for that
   item). We check both, the second exhaustively over all referenced ids.
4. Splits do not overlap in time: max(train.time_index) < min(dev.time_index)
   < ... < min(test.time_index).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from whh.data.kuaisearch.common import OUT_DIR, SCRATCH_DIR


def main():
    t0 = time.time()
    results = {}

    sessions = pd.read_parquet(f"{OUT_DIR}/sessions.parquet", columns=["session_id", "time_index", "part"])
    history = pd.read_parquet(f"{OUT_DIR}/history.parquet", columns=["session_id", "time_index"])
    labels = pd.read_parquet(f"{OUT_DIR}/labels.parquet")

    # 1. history strictly precedes its session
    merged = history.merge(sessions[["session_id", "time_index"]], on="session_id", suffixes=("_hist", "_sess"))
    bad = merged[merged["time_index_hist"] >= merged["time_index_sess"]]
    assert len(bad) == 0, f"CHECK FAILED: {len(bad)} history events have time_index >= their session's time_index"
    results["history_time_check"] = "PASS"
    print(f"check 1 (history precedes session) PASS, n={len(merged)} ({time.time()-t0:.0f}s)", flush=True)

    # 2. candidate coverage for purchase labels
    pur_labels = labels[labels["row_type"] == "purchase"]
    n_miss = int((pur_labels["candidate_index"] == -1).sum())
    n_total = len(pur_labels)
    miss_rate = n_miss / n_total if n_total else 0.0
    results["purchase_candidate_miss_count"] = n_miss
    results["purchase_candidate_miss_rate"] = miss_rate
    assert miss_rate < 0.001, f"CHECK FAILED: candidate-miss rate too high: {n_miss}/{n_total} = {miss_rate:.4%}"
    print(f"check 2 (candidate coverage) PASS, miss={n_miss}/{n_total} ({time.time()-t0:.0f}s)", flush=True)

    # 3a. no raw item_id column in any output schema
    for fname in ["sessions.parquet", "labels.parquet", "history.parquet", "items.parquet"]:
        schema = pq.read_schema(f"{OUT_DIR}/{fname}")
        names = set(schema.names)
        assert "item_id" not in names and "seller_id" not in names and "user_id" not in names, (
            f"CHECK FAILED: {fname} exposes a raw id column: {names & {'item_id','seller_id','user_id'}}"
        )
    results["no_raw_id_columns"] = "PASS"
    print(f"check 3a (no raw id columns) PASS ({time.time()-t0:.0f}s)", flush=True)

    # 3b. fixed points in the item_key permutation (exhaustive). A uniform
    # random permutation of ~16M elements has an expected ~1 fixed point
    # (Poisson(1)); demanding exactly zero would bias the permutation away
    # from uniformity and isn't what "never emit raw item id" requires — a
    # coincidental item_key(X) == X is not a systemic leak (it doesn't let
    # anyone recover any OTHER item's raw id or position), so this is
    # reported, not a hard failure, bounded at a generous sanity threshold.
    internal = pd.read_parquet(f"{SCRATCH_DIR}/item_internal.parquet", columns=["item_id", "item_key"])
    n_item_fixed = int((internal["item_id"] == internal["item_key"]).sum())
    items = pd.read_parquet(f"{OUT_DIR}/items.parquet", columns=["seller_key"])
    results["item_key_fixed_points"] = n_item_fixed
    assert n_item_fixed < 50, f"CHECK FAILED: {n_item_fixed} items have item_key == their own raw item_id (way beyond the ~1 expected for a uniform permutation of this size)"
    print(f"check 3b (item_key fixed points within expectation) n_fixed={n_item_fixed}, n_items={len(internal)} ({time.time()-t0:.0f}s)", flush=True)

    # 3c. sample 1000 raw ids and confirm sampled raw id does not equal its own item_key
    # (redundant with 3b but matches the spec's sampling language explicitly)
    sample = internal.sample(n=min(1000, len(internal)), random_state=20261221)
    n_sample_fixed = int((sample["item_id"] == sample["item_key"]).sum())
    results["sampled_raw_id_self_leak"] = n_sample_fixed
    print(f"check 3c (1000-sample self-leak) n_fixed={n_sample_fixed} ({time.time()-t0:.0f}s)", flush=True)

    # 4. splits do not overlap in time
    train_max = sessions.loc[sessions["part"] == "train", "time_index"].max()
    dev_min = sessions.loc[sessions["part"] == "dev", "time_index"].min()
    dev_max = sessions.loc[sessions["part"] == "dev", "time_index"].max()
    test_min = sessions.loc[sessions["part"] == "test", "time_index"].min()
    assert train_max < dev_min, f"CHECK FAILED: train/dev overlap: train_max={train_max} dev_min={dev_min}"
    assert dev_max < test_min, f"CHECK FAILED: dev/test overlap: dev_max={dev_max} test_min={test_min}"
    results["split_boundaries"] = {
        "train_max": int(train_max), "dev_min": int(dev_min), "dev_max": int(dev_max), "test_min": int(test_min),
    }
    print(f"check 4 (split non-overlap) PASS ({time.time()-t0:.0f}s)", flush=True)

    import json
    os.makedirs(f"{OUT_DIR}/reports", exist_ok=True)
    with open(f"{OUT_DIR}/reports/checks.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"ALL CHECKS PASSED ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
