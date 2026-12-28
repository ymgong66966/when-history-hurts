"""Rewrite pairs_examples.json with full audit detail: 5 pairs per
(group, split), 30 total, seed 20261221. For each pair: query text,
target title/category_key/brand/seller_key; every H_true event that
satisfies the group's matching condition (title, type, time_index, and
its time_index difference from the session); H_foreign's first 5 titles;
and four H_foreign violation counts (same_product, same_category_any,
same_category_and_brand, same_category_and_seller) so a reviewer can
confirm the group's exclusion condition holds — repurchase requires
same_product==0; transfer requires same_product==0 and
(same_category_and_brand==0 and same_category_and_seller==0); null
requires same_product==0 and same_category_any==0. (same_category_any is
a 4th count added beyond the three requested, since null's exclusion is
on "any category match", a strict superset of the brand/seller-qualified
sub-counts — without it a category match with neither matching brand nor
seller would look clean on the three sub-counts alone.)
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


def main():
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

    log("loading items.parquet ...")
    items = pd.read_parquet(f"{SCRATCH}/items.parquet",
                             columns=["item_key", "product_key", "category_key", "title",
                                      "brand_name", "brand_is_null", "seller_key"])
    max_key = int(items["item_key"].max())
    item_product = np.full(max_key + 1, -1, dtype=np.int64)
    item_category = np.full(max_key + 1, "", dtype=object)
    item_title = np.full(max_key + 1, "", dtype=object)
    item_brand = np.full(max_key + 1, "", dtype=object)
    item_brand_null = np.ones(max_key + 1, dtype=bool)
    item_seller = np.full(max_key + 1, -1, dtype=np.int64)
    ik = items["item_key"].values
    item_product[ik] = items["product_key"].values
    item_category[ik] = items["category_key"].values
    item_title[ik] = items["title"].values
    item_brand[ik] = items["brand_name"].values
    item_brand_null[ik] = items["brand_is_null"].values != ""
    item_seller[ik] = items["seller_key"].values
    log(f"items loaded rows={len(items)}")

    log("loading user_events.parquet ...")
    ue = pd.read_parquet(f"{SCRATCH}/user_events.parquet")
    uk_arr = ue["user_key"].values
    ti_arr = ue["time_index"].values
    item_arr = ue["item_key"].values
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

    def window(user_key, cutoff_ti):
        b = user_bounds.get(user_key)
        if b is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=object)
        s, e = b
        cut = s + np.searchsorted(ti_arr[s:e], cutoff_ti, side="left")
        lo = max(s, cut - HIST_CAP)
        return item_arr[lo:cut], ti_arr[lo:cut], typ_arr[lo:cut]

    log("loading sessions.parquet ...")
    sessions = pd.read_parquet(f"{SCRATCH}/sessions.parquet", columns=["session_id", "time_index", "query"])
    sess_by_id = sessions.set_index("session_id")
    log(f"sessions loaded rows={len(sessions)}")

    rng = random.Random(SEED)
    examples = []
    for group in ["repurchase", "transfer", "null"]:
        for part in ["train", "test"]:
            fname = f"pairs_{group}_{part}.parquet"
            df = pd.read_parquet(f"{PAIRS_DIR}/{fname}")
            n_pick = min(5, len(df))
            idx = rng.sample(range(len(df)), k=n_pick)
            for i in idx:
                row = df.iloc[i]
                sid = int(row["session_id"])
                ti = int(sess_by_id.loc[sid, "time_index"])
                query = sess_by_id.loc[sid, "query"]
                tik = int(row["target_item_key"])
                tprod = int(row["target_product_key"])
                tcat = item_category[tik]
                tbrand = item_brand[tik]
                tbrand_null = bool(item_brand_null[tik])
                tseller = int(item_seller[tik])

                h_true_items, h_true_ti, h_true_typ = window(row["user_key"], ti)
                h_foreign_items, h_foreign_ti, h_foreign_typ = window(row["foreign_user_key"], ti)

                # H_true events satisfying the group's matching condition
                true_matches = []
                for j in range(len(h_true_items)):
                    hik = h_true_items[j]
                    hprod = item_product[hik]
                    hcat = item_category[hik]
                    if group == "repurchase":
                        cond = (hprod == tprod)
                    elif group == "transfer":
                        if hcat != tcat or tcat == "":
                            cond = False
                        else:
                            hbrand = item_brand[hik]
                            hseller = item_seller[hik]
                            cond = ((not tbrand_null) and hbrand == tbrand) or (hseller == tseller)
                    else:  # null: no matches expected at all; list none
                        cond = False
                    if cond:
                        true_matches.append({
                            "title": item_title[hik], "type": h_true_typ[j],
                            "time_index": int(h_true_ti[j]), "time_diff": ti - int(h_true_ti[j]),
                        })

                # H_foreign violation counts
                f_prods = item_product[h_foreign_items]
                f_cats = item_category[h_foreign_items]
                f_brands = item_brand[h_foreign_items]
                f_sellers = item_seller[h_foreign_items]
                same_product = int((f_prods == tprod).sum())
                cat_mask = (f_cats == tcat) & (tcat != "")
                same_category_any = int(cat_mask.sum())
                same_category_and_brand = int((cat_mask & (not tbrand_null) & (f_brands == tbrand)).sum())
                same_category_and_seller = int((cat_mask & (f_sellers == tseller)).sum())

                examples.append({
                    "group": group, "part": part, "pair_id": row["pair_id"],
                    "session_id": sid, "query": query,
                    "target_item_key": tik, "target_title": item_title[tik],
                    "target_category_key": tcat, "target_brand": tbrand, "target_brand_is_null": tbrand_null,
                    "target_seller_key": tseller,
                    "user_key": row["user_key"], "foreign_user_key": row["foreign_user_key"],
                    "hist_bucket": row["hist_bucket"], "match_level": row["match_level"],
                    "h_true_len": int(row["h_true_len"]), "h_foreign_len": int(row["h_foreign_len"]),
                    "h_true_matching_events": true_matches,
                    "h_foreign_first5_titles": [item_title[k] for k in h_foreign_items[:5]],
                    "h_foreign_violation_counts": {
                        "same_product": same_product,
                        "same_category_any": same_category_any,
                        "same_category_and_brand": same_category_and_brand,
                        "same_category_and_seller": same_category_and_seller,
                    },
                })
            log(f"  {group}/{part}: {n_pick} examples")

    os.makedirs(PAIRS_DIR, exist_ok=True)
    with open(f"{PAIRS_DIR}/pairs_examples.json", "w") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2, default=str)
    log(f"wrote pairs_examples.json n={len(examples)}")


if __name__ == "__main__":
    main()
