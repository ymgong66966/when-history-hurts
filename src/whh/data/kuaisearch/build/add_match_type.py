"""Patch h_true_match_type onto the 6 existing pairs_{group}_{part}.parquet
files. For the repurchase group (product-level): 'purchase' if H_true has
a purchase event of target_product_key, 'click_only' (reclick) if H_true
only has click events of it, never a purchase. Null for transfer/null
groups (the column doesn't apply there).
"""
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCRATCH = "/tmp/ks-build/pairs_scratch"
PAIRS_DIR = "/tmp/ks-build/pairs_out"
HIST_CAP = 200


def main():
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

    log("loading items.parquet ...")
    items = pd.read_parquet(f"{SCRATCH}/items.parquet", columns=["item_key", "product_key"])
    max_key = int(items["item_key"].max())
    item_product = np.full(max_key + 1, -1, dtype=np.int64)
    item_product[items["item_key"].values] = items["product_key"].values

    log("loading user_events.parquet ...")
    ue = pd.read_parquet(f"{SCRATCH}/user_events.parquet")
    uk_arr = ue["user_key"].values
    ti_arr = ue["time_index"].values
    prod_arr = ue["product_key"].values
    typ_arr = ue["type"].values
    n_ue = len(ue)
    user_bounds = {}
    start = 0
    for i in range(1, n_ue + 1):
        if i == n_ue or uk_arr[i] != uk_arr[start]:
            user_bounds[uk_arr[start]] = (start, i)
            start = i
    del ue
    log(f"indexed users={len(user_bounds)}")

    def window(user_key, cutoff_ti):
        b = user_bounds.get(user_key)
        if b is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=object)
        s, e = b
        cut = s + np.searchsorted(ti_arr[s:e], cutoff_ti, side="left")
        lo = max(s, cut - HIST_CAP)
        return prod_arr[lo:cut], typ_arr[lo:cut]

    sessions = pd.read_parquet(f"{SCRATCH}/sessions.parquet", columns=["session_id", "time_index"])
    sess_ti = sessions.set_index("session_id")["time_index"]
    log(f"sessions loaded rows={len(sessions)}")

    counts = {}
    for group in ["repurchase", "transfer", "null"]:
        for part in ["train", "test"]:
            fname = f"pairs_{group}_{part}.parquet"
            df = pd.read_parquet(f"{PAIRS_DIR}/{fname}")
            if group != "repurchase":
                df["h_true_match_type"] = pd.array([None] * len(df), dtype=object)
            else:
                match_types = []
                for _, row in df.iterrows():
                    sid = int(row["session_id"])
                    ti = int(sess_ti.loc[sid])
                    h_prods, h_types = window(row["user_key"], ti)
                    mask = h_prods == int(row["target_product_key"])
                    sub_types = h_types[mask]
                    if (sub_types == "purchase").any():
                        match_types.append("purchase")
                    elif (sub_types == "click").any():
                        match_types.append("click_only")
                    else:
                        match_types.append(None)  # shouldn't happen; condition guarantees a match
                df["h_true_match_type"] = match_types
                vc = df["h_true_match_type"].value_counts(dropna=False).to_dict()
                counts[f"{group}_{part}"] = {str(k): int(v) for k, v in vc.items()}

            table = pa.Table.from_pandas(df, preserve_index=False)
            pq.write_table(table, f"{PAIRS_DIR}/{fname}", compression="zstd")
            log(f"patched {fname} rows={len(df)}")

    log(f"repurchase match_type counts: {counts}")
    import json
    with open(f"{PAIRS_DIR}/match_type_counts.json", "w") as f:
        json.dump(counts, f, indent=2)
    log("done")


if __name__ == "__main__":
    main()
