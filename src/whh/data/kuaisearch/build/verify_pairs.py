"""Independent verifier for the counterfactual pairs (does NOT import
pairs_builder.py). Recomputes H_true / H_foreign directly from
user_events.parquet, items.parquet and sessions.parquet per the PAIRS_SPEC
definitions, samples 2,000 pairs per file (fewer if a file has less), and
reports violation counts. Also runs full-file (non-sampled) checks:
per-user dedup within each file, and train/test session non-overlap.
"""
import json
import os
import random
import time

import numpy as np
import pandas as pd

SEED = 20261221
SCRATCH = "/tmp/ks-build/pairs_scratch"
PAIRS_DIR = "/tmp/ks-build/pairs_out"
HIST_CAP = 200
SAMPLE_N = 2000


def main():
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

    log("loading items.parquet ...")
    items = pd.read_parquet(f"{SCRATCH}/items.parquet",
                             columns=["item_key", "product_key", "category_key",
                                      "brand_name", "brand_is_null", "seller_key"])
    max_key = int(items["item_key"].max())
    item_product = np.full(max_key + 1, -1, dtype=np.int64)
    item_category = np.full(max_key + 1, "", dtype=object)
    item_brand = np.full(max_key + 1, "", dtype=object)
    item_brand_null = np.ones(max_key + 1, dtype=bool)
    item_seller = np.full(max_key + 1, -1, dtype=np.int64)
    ik = items["item_key"].values
    item_product[ik] = items["product_key"].values
    item_category[ik] = items["category_key"].values
    item_brand[ik] = items["brand_name"].values
    item_brand_null[ik] = items["brand_is_null"].values != ""
    item_seller[ik] = items["seller_key"].values
    log(f"items loaded rows={len(items)}")

    log("loading user_events.parquet ...")
    ue = pd.read_parquet(f"{SCRATCH}/user_events.parquet")
    uk_arr = ue["user_key"].values
    ti_arr = ue["time_index"].values
    item_arr = ue["item_key"].values
    prod_arr_ue = ue["product_key"].values
    typ_arr = ue["type"].values
    n_ue = len(ue)
    user_bounds = {}
    start = 0
    for i in range(1, n_ue + 1):
        if i == n_ue or uk_arr[i] != uk_arr[start]:
            user_bounds[uk_arr[start]] = (start, i)
            start = i
    del ue
    log(f"user_events indexed users={len(user_bounds)}")

    def window_full(user_key, cutoff_ti):
        """Like window(), but also returns product_key and type arrays."""
        b = user_bounds.get(user_key)
        if b is None:
            return (np.empty(0, dtype=np.int64),) * 2 + (np.empty(0, dtype=object),)
        s, e = b
        cut = s + np.searchsorted(ti_arr[s:e], cutoff_ti, side="left")
        lo = max(s, cut - HIST_CAP)
        return item_arr[lo:cut], prod_arr_ue[lo:cut], typ_arr[lo:cut]

    def window(user_key, cutoff_ti):
        """Recomputed independently: events strictly before cutoff_ti, most
        recent HIST_CAP kept, ascending order. Returns (item_keys, time_indices)."""
        b = user_bounds.get(user_key)
        if b is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        s, e = b
        cut = s + np.searchsorted(ti_arr[s:e], cutoff_ti, side="left")
        lo = max(s, cut - HIST_CAP)
        return item_arr[lo:cut], ti_arr[lo:cut]

    def bucket_of(n):
        for lo, hi in [(1, 2), (3, 5), (6, 10), (11, 30), (31, 100), (101, 200)]:
            if lo <= n <= hi:
                return f"{lo}-{hi}"
        return None

    log("loading sessions.parquet ...")
    sessions = pd.read_parquet(f"{SCRATCH}/sessions.parquet", columns=["session_id", "time_index"])
    sess_ti = sessions.set_index("session_id")["time_index"]
    log(f"sessions loaded rows={len(sessions)}")

    def category_match(h_items, target_cat):
        if target_cat == "":
            return np.zeros(0, dtype=bool)
        return item_category[h_items] == target_cat

    def violates_exclusion(group, target_product, target_cat, target_brand, target_brand_null, target_seller,
                            h_items):
        if (item_product[h_items] == target_product).any():
            return True
        if group in ("transfer", "null"):
            mask = category_match(h_items, target_cat)
            if group == "null":
                return bool(mask.any())
            if mask.any():
                sub = h_items[mask]
                brand_ok = (not target_brand_null) and (item_brand[sub] == target_brand).any()
                seller_ok = (item_seller[sub] == target_seller).any()
                if brand_ok or seller_ok:
                    return True
        return False

    rng = random.Random(SEED)
    report = {}
    overall_violations = 0
    overall_checked = 0

    all_session_ids_by_part = {"train": set(), "test": set()}

    for group in ["repurchase", "transfer", "null"]:
        for part in ["train", "test"]:
            fname = f"pairs_{group}_{part}.parquet"
            df = pd.read_parquet(f"{PAIRS_DIR}/{fname}")
            n = len(df)
            all_session_ids_by_part[part].update(df["session_id"].tolist())

            # full-file dedup check
            dup_users = n - df["user_key"].nunique()

            sample_n = min(SAMPLE_N, n)
            idx = rng.sample(range(n), k=sample_n) if n else []

            v = {
                "n_pairs": n, "n_sampled": sample_n, "dup_users_full_file": int(dup_users),
                "bucket_mismatch": 0, "h_true_len_mismatch": 0, "h_foreign_len_mismatch": 0,
                "h_true_condition_not_satisfied": 0, "h_foreign_exclusion_violated": 0,
                "h_true_time_bound_violated": 0, "h_foreign_time_bound_violated": 0,
                "h_true_match_type_wrong": 0,
            }
            for i in idx:
                row = df.iloc[i]
                sid = int(row["session_id"])
                ti = int(sess_ti.loc[sid])
                uk, fu = row["user_key"], row["foreign_user_key"]
                tik, tprod = int(row["target_item_key"]), int(row["target_product_key"])
                tcat, tbrand, tbrand_null, tseller = (item_category[tik], item_brand[tik],
                                                       bool(item_brand_null[tik]), int(item_seller[tik]))

                h_true_items, h_true_ti = window(uk, ti)
                h_foreign_items, h_foreign_ti = window(fu, ti)

                if len(h_true_items) and h_true_ti[-1] >= ti:
                    v["h_true_time_bound_violated"] += 1
                if len(h_foreign_items) and h_foreign_ti[-1] >= ti:
                    v["h_foreign_time_bound_violated"] += 1

                if len(h_true_items) != int(row["h_true_len"]):
                    v["h_true_len_mismatch"] += 1
                if len(h_foreign_items) != int(row["h_foreign_len"]):
                    v["h_foreign_len_mismatch"] += 1
                if bucket_of(len(h_true_items)) != row["hist_bucket"] or bucket_of(len(h_foreign_items)) != row["hist_bucket"]:
                    v["bucket_mismatch"] += 1

                if group == "repurchase":
                    cond_ok = (item_product[h_true_items] == tprod).any()
                elif group == "transfer":
                    prod_in_true = (item_product[h_true_items] == tprod).any()
                    mask = category_match(h_true_items, tcat)
                    if mask.any():
                        sub = h_true_items[mask]
                        brand_ok = (not tbrand_null) and (item_brand[sub] == tbrand).any()
                        seller_ok = (item_seller[sub] == tseller).any()
                        cat_attr_ok = brand_ok or seller_ok
                    else:
                        cat_attr_ok = False
                    cond_ok = (not prod_in_true) and cat_attr_ok
                else:  # null
                    prod_in_true = (item_product[h_true_items] == tprod).any()
                    cat_in_true = category_match(h_true_items, tcat).any()
                    cond_ok = (not prod_in_true) and (not cat_in_true)
                if not cond_ok:
                    v["h_true_condition_not_satisfied"] += 1

                if violates_exclusion(group, tprod, tcat, tbrand, tbrand_null, tseller, h_foreign_items):
                    v["h_foreign_exclusion_violated"] += 1

                stored_match_type = row.get("h_true_match_type")
                if group == "repurchase":
                    _, h_true_prod_full, h_true_typ_full = window_full(uk, ti)
                    pmask = h_true_prod_full == tprod
                    sub_typ = h_true_typ_full[pmask]
                    if (sub_typ == "purchase").any():
                        recomputed = "purchase"
                    elif (sub_typ == "click").any():
                        recomputed = "click_only"
                    else:
                        recomputed = None
                    if recomputed != stored_match_type:
                        v["h_true_match_type_wrong"] += 1
                else:
                    if stored_match_type is not None and not pd.isna(stored_match_type):
                        v["h_true_match_type_wrong"] += 1

            total_viol = (v["bucket_mismatch"] + v["h_true_len_mismatch"] + v["h_foreign_len_mismatch"] +
                          v["h_true_condition_not_satisfied"] + v["h_foreign_exclusion_violated"] +
                          v["h_true_time_bound_violated"] + v["h_foreign_time_bound_violated"] +
                          v["dup_users_full_file"] + v["h_true_match_type_wrong"])
            overall_violations += total_viol
            overall_checked += sample_n
            report[f"{group}_{part}"] = v
            log(f"  {group}/{part}: n={n} sampled={sample_n} violations={total_viol} "
                f"dup_users={dup_users} {v}")

    train_test_overlap = all_session_ids_by_part["train"] & all_session_ids_by_part["test"]
    report["train_test_session_overlap"] = len(train_test_overlap)
    report["overall_sampled"] = overall_checked
    report["overall_violations"] = overall_violations
    log(f"train_test_session_overlap={len(train_test_overlap)}")
    log(f"TOTAL: sampled={overall_checked} violations={overall_violations}")

    with open(f"{PAIRS_DIR}/verify_pairs_report.json", "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    log("wrote verify_pairs_report.json")


if __name__ == "__main__":
    main()
