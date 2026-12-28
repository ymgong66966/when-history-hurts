"""Independent verifier for the JDsearch counterfactual pairs. Does NOT
import jdsearch.pairs_builder or jdsearch.rebuild_foreign_history -- every
window/classification function here is reimplemented from scratch against
history.parquet and items.parquet, per the PAIRS_SPEC (JDsearch variant)
definitions in pairs/README.md.

Samples 2,000 pairs per file (fewer if a file has less), reports violation
counts, and separately runs full-file (non-sampled) checks: per-user
dedup within each file, and train/test session non-overlap. Also writes
pairs_examples.json: 5 pairs per (group, split) cell, each expanded with
the target's category/brand/shop, the H_true events that satisfy the
group condition, and three H_foreign violation counts (wid match,
category match, category+brand-or-shop match).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SEED = 20261221
SAMPLE_N = 2000
HIST_CAP = 200
MATCH_TYPES = {"purchase", "click"}
GROUPS = ["repurchase", "transfer", "null"]
SPLITS = ["train", "test"]
BUCKETS = [(1, 2), (3, 5), (6, 10), (11, 30), (31, 100), (101, 200)]


def bucket_of(n: int) -> str | None:
    for lo, hi in BUCKETS:
        if lo <= n <= hi:
            return f"{lo}-{hi}"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/jd-build/build"))
    parser.add_argument("--pairs-dir", type=Path, default=Path("/tmp/jd-build/pairs_out"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--examples", type=Path, default=None)
    args = parser.parse_args()
    report_path = args.report or (args.pairs_dir / "verify_pairs_report.json")
    examples_path = args.examples or (args.pairs_dir / "pairs_examples.json")

    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

    log("loading items.parquet ...")
    items_df = pd.read_parquet(
        args.build_dir / "items.parquet",
        columns=["wid", "cate_id_1", "cate_id_2", "cate_id_3", "brand_id", "shop_id"],
    )
    max_wid = int(items_df["wid"].max())
    cate_key = np.zeros(max_wid + 1, dtype=np.int64)
    cate_1 = np.zeros(max_wid + 1, dtype=np.int64)
    brand_id = np.zeros(max_wid + 1, dtype=np.int64)
    shop_id = np.zeros(max_wid + 1, dtype=np.int64)
    wid_arr = items_df["wid"].to_numpy()
    cate_key[wid_arr] = np.where(
        items_df["cate_id_3"] != 0, items_df["cate_id_3"], items_df["cate_id_2"]
    )
    cate_1[wid_arr] = items_df["cate_id_1"].to_numpy()
    brand_id[wid_arr] = items_df["brand_id"].to_numpy()
    shop_id[wid_arr] = items_df["shop_id"].to_numpy()
    log(f"items loaded rows={len(items_df)} max_wid={max_wid}")

    def clip(a):
        return np.clip(a, 0, max_wid)

    log("loading history.parquet and rebuilding windows independently ...")
    hist_df = pd.read_parquet(
        args.build_dir / "history.parquet", columns=["session_id", "event_rank", "type", "item_wid"]
    )
    hist_df = hist_df[hist_df["type"].isin(MATCH_TYPES)]
    hist_df = hist_df.sort_values(["session_id", "event_rank"], kind="mergesort")
    windows = {}
    for sid, grp in hist_df.groupby("session_id", sort=False):
        w_items = grp["item_wid"].to_numpy(dtype=np.int64)
        w_types = grp["type"].to_numpy(dtype=object)
        if len(w_items) > HIST_CAP:
            w_items = w_items[-HIST_CAP:]
            w_types = w_types[-HIST_CAP:]
        windows[int(sid)] = (w_items, w_types)
    log(f"windows rebuilt for {len(windows)} sessions")

    log("loading sessions.parquet ...")
    sessions = pd.read_parquet(args.build_dir / "sessions.parquet", columns=["session_id", "user_key"])
    uk_to_sid = dict(zip(sessions["user_key"], sessions["session_id"]))
    log(f"sessions loaded rows={len(sessions)}")

    def window_for_user(uk):
        sid = uk_to_sid.get(uk)
        if sid is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=object)
        return windows.get(sid, (np.empty(0, dtype=np.int64), np.empty(0, dtype=object)))

    def category_match_mask(h_items, tcat):
        if tcat == 0 or len(h_items) == 0:
            return np.zeros(0, dtype=bool)
        return cate_key[clip(h_items)] == tcat

    def cat_brand_shop_match(h_items, tcat, tbrand, tshop):
        mask = category_match_mask(h_items, tcat)
        if not mask.any():
            return False
        sub = h_items[mask]
        brand_ok = tbrand != 0 and (brand_id[clip(sub)] == tbrand).any()
        shop_ok = (shop_id[clip(sub)] == tshop).any()
        return bool(brand_ok or shop_ok)

    def violates_exclusion(group, target_wid, tcat, tbrand, tshop, f_items):
        if len(f_items) and (f_items == target_wid).any():
            return True
        if group == "null":
            return bool(category_match_mask(f_items, tcat).any())
        if group == "transfer":
            return cat_brand_shop_match(f_items, tcat, tbrand, tshop)
        return False

    rng = random.Random(SEED)
    report = {}
    overall_violations = 0
    overall_checked = 0
    all_sids_by_split = {"train": set(), "test": set()}
    all_examples = []

    for group in GROUPS:
        for split in SPLITS:
            fname = f"pairs_{group}_{split}.parquet"
            df = pd.read_parquet(args.pairs_dir / fname)
            n = len(df)
            all_sids_by_split[split].update(df["session_id"].tolist())
            dup_users = n - df["user_key"].nunique()

            sample_n = min(SAMPLE_N, n)
            idx = rng.sample(range(n), k=sample_n) if n else []

            v = {
                "n_pairs": n,
                "n_sampled": sample_n,
                "dup_users_full_file": int(dup_users),
                "bucket_mismatch": 0,
                "h_true_len_mismatch": 0,
                "h_foreign_len_mismatch": 0,
                "h_true_condition_not_satisfied": 0,
                "h_foreign_exclusion_violated": 0,
                "h_true_match_type_wrong": 0,
                "target_wid_in_f_items_checked_separately": 0,
            }

            for i in idx:
                row = df.iloc[i]
                uk, fu = row["user_key"], row["foreign_user_key"]
                tw = int(row["target_wid"])
                tcat = int(cate_key[tw]) if tw <= max_wid else 0
                tbrand = int(brand_id[tw]) if tw <= max_wid else 0
                tshop = int(shop_id[tw]) if tw <= max_wid else 0

                h_items, h_types = window_for_user(uk)
                f_items, _ = window_for_user(fu)

                if len(h_items) != int(row["h_true_len"]):
                    v["h_true_len_mismatch"] += 1
                if len(f_items) != int(row["h_foreign_len"]):
                    v["h_foreign_len_mismatch"] += 1
                if bucket_of(len(h_items)) != row["hist_bucket"] or bucket_of(len(f_items)) != row["hist_bucket"]:
                    v["bucket_mismatch"] += 1

                if group == "repurchase":
                    cond_ok = len(h_items) > 0 and (h_items == tw).any()
                elif group == "transfer":
                    prod_in_true = len(h_items) > 0 and (h_items == tw).any()
                    cond_ok = (not prod_in_true) and cat_brand_shop_match(h_items, tcat, tbrand, tshop)
                else:
                    prod_in_true = len(h_items) > 0 and (h_items == tw).any()
                    cat_in_true = category_match_mask(h_items, tcat).any()
                    cond_ok = (not prod_in_true) and (not cat_in_true)
                if not cond_ok:
                    v["h_true_condition_not_satisfied"] += 1

                if violates_exclusion(group, tw, tcat, tbrand, tshop, f_items):
                    v["h_foreign_exclusion_violated"] += 1

                stored_match_type = row.get("h_true_match_type")
                if group == "repurchase":
                    mask = h_items == tw
                    sub_types = h_types[mask]
                    recomputed = (
                        "purchase" if "purchase" in sub_types else ("click_only" if len(sub_types) else None)
                    )
                    if recomputed != stored_match_type:
                        v["h_true_match_type_wrong"] += 1
                else:
                    if stored_match_type is not None and not (isinstance(stored_match_type, float) and pd.isna(stored_match_type)):
                        v["h_true_match_type_wrong"] += 1

            total_viol = sum(
                v[k]
                for k in (
                    "bucket_mismatch",
                    "h_true_len_mismatch",
                    "h_foreign_len_mismatch",
                    "h_true_condition_not_satisfied",
                    "h_foreign_exclusion_violated",
                    "dup_users_full_file",
                    "h_true_match_type_wrong",
                )
            )
            overall_violations += total_viol
            overall_checked += sample_n
            report[f"{group}_{split}"] = v
            log(f"  {group}/{split}: n={n} sampled={sample_n} violations={total_viol} {v}")

            # ---- examples: 5 per cell ----
            ex_idx = rng.sample(range(n), k=min(5, n)) if n else []
            for i in ex_idx:
                row = df.iloc[i]
                uk, fu = row["user_key"], row["foreign_user_key"]
                tw = int(row["target_wid"])
                tcat = int(cate_key[tw]) if tw <= max_wid else 0
                tbrand = int(brand_id[tw]) if tw <= max_wid else 0
                tshop = int(shop_id[tw]) if tw <= max_wid else 0
                h_items, h_types = window_for_user(uk)
                f_items, _ = window_for_user(fu)

                matching_mask = category_match_mask(h_items, tcat) if tcat else np.zeros(len(h_items), dtype=bool)
                if group == "repurchase":
                    sel = h_items == tw
                elif group == "transfer":
                    sub_full_mask = matching_mask
                    if sub_full_mask.any():
                        sub = h_items[sub_full_mask]
                        brand_hits = (brand_id[clip(sub)] == tbrand) & (tbrand != 0)
                        shop_hits = shop_id[clip(sub)] == tshop
                        keep = brand_hits | shop_hits
                        matching_items = sub[keep]
                        matching_types = h_types[sub_full_mask][keep]
                    else:
                        matching_items, matching_types = np.empty(0, dtype=np.int64), np.empty(0, dtype=object)
                    sel = None
                else:
                    sel = None

                if group == "repurchase":
                    h_true_matching_events = [
                        {"item_wid": int(it), "type": str(ty)}
                        for it, ty in zip(h_items[sel], h_types[sel])
                    ]
                elif group == "transfer":
                    h_true_matching_events = [
                        {"item_wid": int(it), "type": str(ty)}
                        for it, ty in zip(matching_items, matching_types)
                    ]
                else:
                    h_true_matching_events = []

                wid_violation = int(len(f_items) and (f_items == tw).sum())
                f_cat_mask = category_match_mask(f_items, tcat)
                cat_violation = int(f_cat_mask.sum())
                if f_cat_mask.any():
                    fsub = f_items[f_cat_mask]
                    cat_attr_violation = int(
                        (((brand_id[clip(fsub)] == tbrand) & (tbrand != 0)) | (shop_id[clip(fsub)] == tshop)).sum()
                    )
                else:
                    cat_attr_violation = 0

                all_examples.append(
                    {
                        "pair_id": row["pair_id"],
                        "group": group,
                        "split": split,
                        "session_id": int(row["session_id"]),
                        "user_key": uk,
                        "foreign_user_key": fu,
                        "target_wid": tw,
                        "target_type": row["target_type"],
                        "target_category_key": tcat,
                        "target_brand_id": tbrand,
                        "target_shop_id": tshop,
                        "h_true_matching_events": h_true_matching_events,
                        "h_foreign_violation_counts": {
                            "wid_match": wid_violation,
                            "category_match": cat_violation,
                            "category_and_brand_or_shop_match": cat_attr_violation,
                        },
                    }
                )

    train_test_overlap = all_sids_by_split["train"] & all_sids_by_split["test"]
    report["train_test_session_overlap"] = len(train_test_overlap)
    report["overall_sampled"] = overall_checked
    report["overall_violations"] = overall_violations
    log(f"train_test_session_overlap={len(train_test_overlap)}")
    log(f"TOTAL: sampled={overall_checked} violations={overall_violations}")

    with open(report_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    log(f"wrote {report_path}")

    with open(examples_path, "w") as f:
        json.dump(all_examples, f, ensure_ascii=False, indent=2, default=str)
    log(f"wrote {examples_path} n={len(all_examples)}")


if __name__ == "__main__":
    main()
