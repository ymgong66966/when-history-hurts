"""KuaiSearch counterfactual pairing v1 (PAIRS_SPEC), run against v1.1.

Each pair: same session/query/candidates/target, history swapped between
the user's real history (H_true) and another user's history (H_foreign).
Three groups: repurchase, transfer, null (mirror). History is rebuilt from
user_events.parquet (full, untruncated click/purchase events), then both
H_true and H_foreign are cut to the most recent 200 events before the
relevant cutoff time_index (H_true's cutoff = the session's own
time_index; H_foreign's cutoff = the SAME session's time_index, applied to
a different user) to match history.parquet's convention. hist_bucket is
computed on the post-truncation length.

Outputs 6 parquet files (pairs_{group}_{part}.parquet) plus
pairs_examples.json (20 expanded samples) to OUT_DIR/pairs/.
"""
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261221
SCRATCH = "/tmp/ks-build/pairs_scratch"
OUT_DIR = "/tmp/ks-build/pairs_out"
TARGET_PER_CELL = 10_000
MAX_FOREIGN_TRIES = 250
HIST_CAP = 200

BUCKETS = [(1, 2), (3, 5), (6, 10), (11, 30), (31, 100), (101, 200)]


def bucket_of(n):
    for lo, hi in BUCKETS:
        if lo <= n <= hi:
            return f"{lo}-{hi}"
    return None


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    log = lambda msg: print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

    log("loading items.parquet ...")
    items = pd.read_parquet(f"{SCRATCH}/items.parquet",
                             columns=["item_key", "product_key", "category_key", "category_l1",
                                      "brand_name", "brand_is_null", "seller_key"])
    max_key = int(items["item_key"].max())
    item_product = np.full(max_key + 1, -1, dtype=np.int64)
    item_category = np.full(max_key + 1, "", dtype=object)
    item_l1 = np.full(max_key + 1, "", dtype=object)
    item_brand = np.full(max_key + 1, "", dtype=object)
    item_brand_null = np.ones(max_key + 1, dtype=bool)
    item_seller = np.full(max_key + 1, -1, dtype=np.int64)
    ik = items["item_key"].values
    item_product[ik] = items["product_key"].values
    item_category[ik] = items["category_key"].values
    item_l1[ik] = items["category_l1"].values
    item_brand[ik] = items["brand_name"].values
    item_brand_null[ik] = items["brand_is_null"].values != ""
    item_seller[ik] = items["seller_key"].values
    log(f"items loaded rows={len(items)}")

    log("loading user_events.parquet ...")
    ue = pd.read_parquet(f"{SCRATCH}/user_events.parquet")
    uk_arr = ue["user_key"].values
    ti_arr = ue["time_index"].values
    item_arr = ue["item_key"].values
    prod_arr = ue["product_key"].values
    n_ue = len(ue)
    log(f"user_events loaded rows={n_ue}")

    # user_key -> (start, end) contiguous slice, since ue is sorted by (user_key, time_index)
    user_bounds = {}
    start = 0
    for i in range(1, n_ue + 1):
        if i == n_ue or uk_arr[i] != uk_arr[start]:
            user_bounds[uk_arr[start]] = (start, i)
            start = i
    log(f"indexed {len(user_bounds)} users")
    del ue

    def window(user_key, cutoff_ti):
        """Events for user_key with time_index < cutoff_ti, most recent
        HIST_CAP, as (item_keys, product_keys) arrays, ascending time order."""
        b = user_bounds.get(user_key)
        if b is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        s, e = b
        # ti_arr[s:e] ascending; find cut point via searchsorted
        cut = s + np.searchsorted(ti_arr[s:e], cutoff_ti, side="left")
        lo = max(s, cut - HIST_CAP)
        return item_arr[lo:cut], prod_arr[lo:cut]

    log("loading sessions.parquet ...")
    sessions = pd.read_parquet(f"{SCRATCH}/sessions.parquet",
                                columns=["session_id", "user_key", "time_index", "part", "query_category"])
    users_by_part = {p: set(g["user_key"].tolist()) for p, g in sessions.groupby("part")}
    log(f"sessions loaded rows={len(sessions)}; users_by_part sizes="
        f"{ {p: len(v) for p, v in users_by_part.items()} }")

    log("loading labels.parquet ...")
    labels = pd.read_parquet(f"{SCRATCH}/labels.parquet")
    log(f"labels loaded rows={len(labels)}")

    # ---- classify a (session, target_item_key) into a group, given H_true ----
    def classify(target_item_key, h_true_items, h_true_prods):
        tp = item_product[target_item_key]
        tcat = item_category[target_item_key]
        tbrand = item_brand[target_item_key]
        tbrand_null = item_brand_null[target_item_key]
        tseller = item_seller[target_item_key]

        if tp in h_true_prods:
            return "repurchase", tp, tcat, tbrand, tbrand_null, tseller
        # category match among H_true events?
        h_cats = item_category[h_true_items]
        cat_mask = (h_cats == tcat) & (tcat != "")
        if cat_mask.any():
            h_brands = item_brand[h_true_items[cat_mask]]
            h_sellers = item_seller[h_true_items[cat_mask]]
            brand_ok = (not tbrand_null) and (h_brands == tbrand).any()
            seller_ok = (h_sellers == tseller).any()
            if brand_ok or seller_ok:
                return "transfer", tp, tcat, tbrand, tbrand_null, tseller
            return None, tp, tcat, tbrand, tbrand_null, tseller  # category match w/o brand/seller: no group
        return "null", tp, tcat, tbrand, tbrand_null, tseller

    def foreign_excluded(group, target_product, target_cat, target_brand, target_brand_null, target_seller,
                          f_items, f_prods):
        if target_product in f_prods:
            return True
        if group in ("transfer", "null"):
            f_cats = item_category[f_items]
            cat_mask = (f_cats == target_cat) & (target_cat != "")
            if group == "null":
                return bool(cat_mask.any())
            if cat_mask.any():
                f_brands = item_brand[f_items[cat_mask]]
                f_sellers = item_seller[f_items[cat_mask]]
                brand_ok = (not target_brand_null) and (f_brands == target_brand).any()
                seller_ok = (f_sellers == target_seller).any()
                if brand_ok or seller_ok:
                    return True
        return False

    def match_tier(query_category, target_l1, f_items):
        f_cats = item_category[f_items]
        if query_category and (f_cats == query_category).any():
            return "query_category"
        f_l1 = item_l1[f_items]
        if target_l1 and (f_l1 == target_l1).any():
            return "category_l1"
        return "random"

    # ---- build candidate pools per part ----
    sess_cols = sessions.set_index("session_id")[["user_key", "time_index", "part", "query_category"]]

    def build_candidates(part):
        """Returns dict group -> list of candidate dicts (purchase), and a
        separate dict for click-based supplementary candidates."""
        pur = labels[(labels["part"] == part) & (labels["row_type"] == "purchase")]
        clk = labels[(labels["part"] == part) & (labels["row_type"] == "click_only")]

        pools_purchase = defaultdict(list)
        pools_click = defaultdict(list)
        seen_user_purchase = defaultdict(set)  # group -> set of user_key already have a purchase candidate
        drop_no_hist = 0

        def process(row_iter, target_type, pools, seen_users):
            nonlocal drop_no_hist
            for sid, item_keys in row_iter:
                srow = sess_cols.loc[sid]
                uk = srow["user_key"]
                ti = int(srow["time_index"])
                qcat = srow["query_category"]
                h_items, h_prods = window(uk, ti)
                h_len = len(h_items)
                if h_len == 0:
                    drop_no_hist += 1
                    continue
                bucket = bucket_of(h_len)
                if bucket is None:
                    continue
                for tik in item_keys:
                    group, tp, tcat, tbrand, tbrand_null, tseller = classify(tik, h_items, h_prods)
                    if group is None:
                        continue
                    if uk in seen_users[group]:
                        continue
                    seen_users[group].add(uk)
                    pools[group].append({
                        "session_id": sid, "user_key": uk, "time_index": ti, "part": part,
                        "query_category": qcat, "target_item_key": int(tik), "target_product_key": int(tp),
                        "target_category": tcat, "target_brand": tbrand, "target_brand_null": bool(tbrand_null),
                        "target_seller": int(tseller), "target_type": target_type,
                        "hist_bucket": bucket, "h_true_len": h_len,
                    })
                    break  # one candidate target per session is enough

        process(zip(pur["session_id"].tolist(), ([int(k)] for k in pur["purchase_item_key"].tolist())),
                "purchase", pools_purchase, seen_user_purchase)
        seen_user_click = defaultdict(set)
        process(zip(clk["session_id"].tolist(), ([int(x) for x in lst] for lst in clk["clicked_item_keys"].tolist())),
                "click", pools_click, seen_user_click)
        return pools_purchase, pools_click, drop_no_hist

    results = {}
    train_used_users = defaultdict(set)  # group -> set of user_key used in train
    overlap_removed = defaultdict(int)
    foreign_fail = defaultdict(int)
    drop_no_hist_total = {}

    for part in ["train", "test"]:
        log(f"building candidates for part={part} ...")
        pools_purchase, pools_click, drop_no_hist = build_candidates(part)
        drop_no_hist_total[part] = drop_no_hist
        for group in ["repurchase", "transfer", "null"]:
            log(f"  {part}/{group}: purchase_candidates={len(pools_purchase[group])} "
                f"click_candidates={len(pools_click[group])}")

        pool_users = list(users_by_part[part])
        rng = random.Random(str((SEED, part)))
        rng.shuffle(pool_users)

        for group in ["repurchase", "transfer", "null"]:
            cand_lists = [("purchase", pools_purchase[group]), ("click", pools_click[group])]
            final_pairs = []
            used_users = set()
            counts = {"purchase": 0, "click": 0}
            match_level_counts = defaultdict(int)
            bucket_counts = defaultdict(int)

            for ttype, cands in cand_lists:
                cand_rng = random.Random(str((SEED, part, group, ttype)))
                cands_shuffled = cands[:]
                cand_rng.shuffle(cands_shuffled)
                for c in cands_shuffled:
                    if len(final_pairs) >= TARGET_PER_CELL:
                        break
                    if ttype == "click" and counts["purchase"] >= TARGET_PER_CELL:
                        break
                    uk = c["user_key"]
                    if uk in used_users:
                        continue
                    if part == "test" and uk in train_used_users[group]:
                        overlap_removed[group] += 1
                        continue

                    search_rng = random.Random(str((SEED, part, group, c["session_id"], c["target_item_key"])))
                    tries = 0
                    chosen = None
                    chosen_tier = None
                    idx_ptr = search_rng.randrange(len(pool_users)) if pool_users else 0
                    seen_this = set()
                    while tries < MAX_FOREIGN_TRIES and tries < len(pool_users):
                        fu = pool_users[(idx_ptr + tries) % len(pool_users)]
                        tries += 1
                        if fu == uk or fu in seen_this:
                            continue
                        seen_this.add(fu)
                        f_items, f_prods = window(fu, c["time_index"])
                        f_len = len(f_items)
                        if bucket_of(f_len) != c["hist_bucket"]:
                            continue
                        if foreign_excluded(group, c["target_product_key"], c["target_category"],
                                             c["target_brand"], c["target_brand_null"], c["target_seller"],
                                             f_items, f_prods):
                            continue
                        tier = match_tier(c["query_category"], item_l1[c["target_item_key"]], f_items)
                        if chosen is None or (tier == "query_category") or \
                           (tier == "category_l1" and chosen_tier == "random"):
                            chosen = (fu, f_len)
                            chosen_tier = tier
                            if tier == "query_category":
                                break
                    if chosen is None:
                        foreign_fail[group] += 1
                        continue

                    used_users.add(uk)
                    counts[ttype] += 1
                    match_level_counts[chosen_tier] += 1
                    bucket_counts[c["hist_bucket"]] += 1
                    final_pairs.append({
                        "pair_id": f"{group}_{part}_{len(final_pairs)}",
                        "session_id": c["session_id"], "user_key": uk, "foreign_user_key": chosen[0],
                        "target_item_key": c["target_item_key"], "target_product_key": c["target_product_key"],
                        "target_type": ttype, "group": group, "part": part, "hist_bucket": c["hist_bucket"],
                        "match_level": chosen_tier, "h_true_len": c["h_true_len"], "h_foreign_len": chosen[1],
                    })
                if len(final_pairs) >= TARGET_PER_CELL:
                    break

            results[(group, part)] = {
                "pairs": final_pairs, "counts": dict(counts),
                "match_level_counts": dict(match_level_counts), "bucket_counts": dict(bucket_counts),
            }
            if part == "train":
                train_used_users[group] = used_users
            log(f"  {part}/{group}: final={len(final_pairs)} purchase={counts['purchase']} "
                f"click={counts['click']} foreign_fail={foreign_fail[group]}")

    # ---- write outputs ----
    schema = pa.schema([
        ("pair_id", pa.string()), ("session_id", pa.int64()), ("user_key", pa.string()),
        ("foreign_user_key", pa.string()), ("target_item_key", pa.int64()), ("target_product_key", pa.int64()),
        ("target_type", pa.string()), ("group", pa.string()), ("part", pa.string()), ("hist_bucket", pa.string()),
        ("match_level", pa.string()), ("h_true_len", pa.int64()), ("h_foreign_len", pa.int64()),
    ])
    file_rowcounts = {}
    for group in ["repurchase", "transfer", "null"]:
        for part in ["train", "test"]:
            pairs = results[(group, part)]["pairs"]
            df = pd.DataFrame(pairs) if pairs else pd.DataFrame(columns=[f.name for f in schema])
            table = pa.Table.from_pandas(df, schema=schema, preserve_index=False) if pairs else pa.Table.from_pylist([], schema=schema)
            fname = f"pairs_{group}_{part}.parquet"
            pq.write_table(table, f"{OUT_DIR}/{fname}", compression="zstd")
            file_rowcounts[fname] = len(pairs)
    log(f"wrote 6 pairs files: {file_rowcounts}")

    # ---- checks (assert) ----
    check_results = {}

    all_train_sids = set()
    all_test_sids = set()
    for group in ["repurchase", "transfer", "null"]:
        for p in results[(group, "train")]["pairs"]:
            all_train_sids.add(p["session_id"])
        for p in results[(group, "test")]["pairs"]:
            all_test_sids.add(p["session_id"])
    overlap_sessions = all_train_sids & all_test_sids
    check_results["train_test_session_overlap"] = len(overlap_sessions)
    assert len(overlap_sessions) == 0, f"train/test share {len(overlap_sessions)} sessions"

    n_time_bound_checked = 0
    n_exclusion_checked = 0
    for group in ["repurchase", "transfer", "null"]:
        for part in ["train", "test"]:
            pairs = results[(group, part)]["pairs"]
            users_seen = set()
            for p in pairs:
                assert p["user_key"] not in users_seen, f"dup user in {group}/{part}"
                users_seen.add(p["user_key"])

                ti = int(sess_cols.loc[p["session_id"], "time_index"])
                fu = p["foreign_user_key"]
                b = user_bounds.get(fu)
                if b is not None:
                    s, e = b
                    cut = s + np.searchsorted(ti_arr[s:e], ti, side="left")
                    if cut > s:
                        assert ti_arr[cut - 1] < ti, f"H_foreign event not strictly earlier for pair {p['pair_id']}"
                n_time_bound_checked += 1

                f_items, f_prods = window(fu, ti)
                tik = p["target_item_key"]
                tp, tcat = item_product[tik], item_category[tik]
                tbrand, tbrand_null, tseller = item_brand[tik], item_brand_null[tik], item_seller[tik]
                assert not foreign_excluded(group, tp, tcat, tbrand, tbrand_null, tseller, f_items, f_prods), \
                    f"H_foreign violates exclusion condition for pair {p['pair_id']}"
                n_exclusion_checked += 1
    check_results["per_user_dedup"] = "PASS"
    check_results["foreign_time_bound_checked"] = n_time_bound_checked
    check_results["foreign_time_bound"] = "PASS"
    check_results["foreign_exclusion_checked"] = n_exclusion_checked
    check_results["foreign_exclusion"] = "PASS"
    log(f"checks: {check_results}")

    # ---- distributions / summary ----
    summary = {"wall_seconds": time.time() - t0, "drop_no_history": drop_no_hist_total,
               "overlap_removed": dict(overlap_removed), "foreign_match_failed": dict(foreign_fail),
               "cells": {}}
    for group in ["repurchase", "transfer", "null"]:
        for part in ["train", "test"]:
            r = results[(group, part)]
            summary["cells"][f"{group}_{part}"] = {
                "counts": r["counts"], "match_level_counts": r["match_level_counts"],
                "bucket_counts": r["bucket_counts"],
            }
    summary["checks"] = check_results
    with open(f"{OUT_DIR}/pairs_summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log(f"wrote pairs_summary.json")

    # ---- examples ----
    rng_ex = random.Random(SEED)
    all_pairs_flat = []
    for group in ["repurchase", "transfer", "null"]:
        for part in ["train", "test"]:
            all_pairs_flat.extend(results[(group, part)]["pairs"])
    sample_pairs = rng_ex.sample(all_pairs_flat, k=min(20, len(all_pairs_flat)))

    needed_keys = set()
    windows_cache = {}
    for p in sample_pairs:
        ti = int(sess_cols.loc[p["session_id"], "time_index"])
        h_true_items, _ = window(p["user_key"], ti)
        h_foreign_items, _ = window(p["foreign_user_key"], ti)
        windows_cache[p["pair_id"]] = (h_true_items, h_foreign_items)
        needed_keys.add(p["target_item_key"])
        needed_keys.update(int(i) for i in h_true_items[-10:])
        needed_keys.update(int(i) for i in h_foreign_items[-10:])

    titles_small = pd.read_parquet(f"{SCRATCH}/items.parquet", columns=["item_key", "title"])
    titles_small = titles_small[titles_small["item_key"].isin(needed_keys)]
    title_lu = dict(zip(titles_small["item_key"], titles_small["title"]))

    examples = []
    for p in sample_pairs:
        h_true_items, h_foreign_items = windows_cache[p["pair_id"]]
        examples.append({
            **p,
            "target_title": title_lu.get(p["target_item_key"]),
            "h_true_titles": [title_lu.get(int(i)) for i in h_true_items[-10:]],
            "h_foreign_titles": [title_lu.get(int(i)) for i in h_foreign_items[-10:]],
        })
    with open(f"{OUT_DIR}/pairs_examples.json", "w") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2, default=str)
    log(f"wrote pairs_examples.json n={len(examples)}")

    log("DONE")


if __name__ == "__main__":
    main()
