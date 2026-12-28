#!/usr/bin/env python3
import json, shutil
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow.compute as pc
import numpy as np, pandas as pd
from whh import config as whh_config

V = str(whh_config.data_path("kuaisearch", "build", "v1.1"))
SCRATCH = "./work/zam_tem_leak"

def dl(release_path, local_dst):
    """Stage one release file into the local scratch directory (idempotent)."""
    local_dst = Path(local_dst)
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    if local_dst.exists() and local_dst.stat().st_size > 0:
        return str(local_dst)
    shutil.copyfile(release_path, local_dst)
    return str(local_dst)

out = {}

ses_lp = dl(f"{V}/sessions.parquet", f"{SCRATCH}/sessions.parquet")
lab_lp = dl(f"{V}/labels.parquet", f"{SCRATCH}/labels.parquet")

ses = pq.read_table(ses_lp, columns=["session_id", "part", "time_index"]).to_pandas()
lab = pq.read_table(lab_lp, columns=["session_id", "part", "row_type", "purchase_item_key"]).to_pandas()

# 1. time-index boundary check: part=="train" strictly before part=="dev"/"test"
t_train_max = int(ses.loc[ses["part"] == "train", "time_index"].max())
t_dev_min = int(ses.loc[ses["part"] == "dev", "time_index"].min())
t_test_min = int(ses.loc[ses["part"] == "test", "time_index"].min())
t_dev_max = int(ses.loc[ses["part"] == "dev", "time_index"].max())
out["t_train_max"] = t_train_max
out["t_dev_min"] = t_dev_min
out["t_dev_max"] = t_dev_max
out["t_test_min"] = t_test_min
out["train_before_dev"] = t_train_max < t_dev_min
out["train_before_test"] = t_train_max < t_test_min
out["dev_before_test"] = t_dev_max < t_test_min

# 2. test positive item_keys: do they appear as train positives (any session, any part=="train")
test_purch = lab[(lab["part"] == "test") & (lab["row_type"] == "purchase")][["session_id", "purchase_item_key"]].drop_duplicates()
test_purch = test_purch.merge(ses, on="session_id", how="left")  # time_index of the test session
train_purch_rows = lab[(lab["part"] == "train") & (lab["row_type"] == "purchase")][["session_id", "purchase_item_key"]].drop_duplicates()
train_purch_rows = train_purch_rows.merge(ses[["session_id", "time_index"]], on="session_id", how="left")

# For each distinct train-positive item_key, the set of time_indices at which it was purchased in train
train_item_times = train_purch_rows.groupby("purchase_item_key")["time_index"].apply(lambda s: sorted(s.tolist()))

n_test = len(test_purch)
n_appears_in_train = 0
n_appears_before = 0
n_appears_after = 0
for row in test_purch.itertuples():
    times = train_item_times.get(row.purchase_item_key)
    if times is None:
        continue
    n_appears_in_train += 1
    before = sum(1 for t in times if t < row.time_index)
    after = sum(1 for t in times if t >= row.time_index)
    if before > 0:
        n_appears_before += 1
    if after > 0:
        n_appears_after += 1

out["n_test_purchase_rows"] = n_test
out["n_test_positive_appears_in_train_positives"] = n_appears_in_train
out["share_appears_in_train"] = n_appears_in_train / n_test
out["n_with_train_occurrence_before_test_time"] = n_appears_before
out["n_with_train_occurrence_at_or_after_test_time"] = n_appears_after

# 3. same check, but broken out by target_class_v2 (reuse the already-built file)
tc_lp = dl(f"{V}/reports/target_class_v2.parquet", f"{SCRATCH}/target_class_v2.parquet")
tc = pq.read_table(tc_lp).to_pandas()
tc_test = tc[tc["part"] == "test"][["session_id", "purchase_item_key", "target_class_v2"]]
test_purch2 = test_purch.merge(tc_test, on=["session_id", "purchase_item_key"], how="left")

by_class = {}
for cls, grp in test_purch2.groupby("target_class_v2"):
    n = len(grp)
    appears = 0
    after = 0
    for row in grp.itertuples():
        times = train_item_times.get(row.purchase_item_key)
        if times is None:
            continue
        appears += 1
        if sum(1 for t in times if t >= row.time_index) > 0:
            after += 1
    by_class[cls] = {"n": n, "n_appears_in_train": appears, "n_after": after}
out["by_class"] = by_class

DECOMP_OUT = str(whh_config.output_path("kuaisearch", "decomposition", "zam_tem"))

Path(SCRATCH).mkdir(parents=True, exist_ok=True)
with open(f"{SCRATCH}/leak_check_result.json", "w") as f:
    json.dump(out, f, indent=1, default=str)

Path(DECOMP_OUT).mkdir(parents=True, exist_ok=True)
shutil.copyfile(f"{SCRATCH}/leak_check_result.json", f"{DECOMP_OUT}/leak_check_result.json")

print(json.dumps(out, default=str)[:60000])
