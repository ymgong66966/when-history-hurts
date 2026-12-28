"""Phase 4: enrich sessions with item identity, non-product filtering, a
deterministic per-session candidate shuffle, and the query-category features
that don't need history (query_category over all candidates,
query_category_text from the query text alone). Writes an internal,
pod-scratch-only sessions_enriched.parquet consumed by phase 5 (which adds
the history-dependent fields and writes the final outputs).
"""
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from whh.data.kuaisearch.common import SCRATCH_DIR, SEED, TRAIN_MAX, DEV_MAX, char_bigrams


def shuffled_order(session_id: int, n: int) -> np.ndarray:
    rs = np.random.RandomState([SEED, session_id & 0xFFFFFFFF, (session_id >> 32) & 0xFFFFFFFF])
    order = np.arange(n)
    rs.shuffle(order)
    return order


def pick_majority_category(cat_list):
    if not cat_list:
        return None
    counts = Counter(cat_list)
    maxc = max(counts.values())
    winners = sorted(k for k, v in counts.items() if v == maxc)
    return winners[0]


def pick_text_category(query: str, distinct_cat_to_name: dict):
    if not distinct_cat_to_name:
        return None
    qbig = char_bigrams(query)
    best = None
    best_score = -1
    for cat, full_name in sorted(distinct_cat_to_name.items()):
        score = len(qbig & char_bigrams(full_name))
        if score > best_score:
            best_score = score
            best = cat
    return best


def main():
    t0 = time.time()
    sessions = pd.read_parquet(f"{SCRATCH_DIR}/sessions_raw.parquet")
    internal = pd.read_parquet(f"{SCRATCH_DIR}/item_internal.parquet")
    print(f"loaded sessions={len(sessions)} items_internal={len(internal)} ({time.time()-t0:.0f}s)", flush=True)

    max_id = int(internal["item_id"].max())
    item_key_lu = np.full(max_id + 1, -1, dtype=np.int64)
    product_key_lu = np.full(max_id + 1, -1, dtype=np.int64)
    is_non_product_lu = np.zeros(max_id + 1, dtype=bool)
    l1_lu = np.full(max_id + 1, "", dtype=object)
    l2_lu = np.full(max_id + 1, "", dtype=object)
    l3_lu = np.full(max_id + 1, "", dtype=object)
    cat_key_lu = np.full(max_id + 1, "", dtype=object)
    ids = internal["item_id"].values
    item_key_lu[ids] = internal["item_key"].values
    product_key_lu[ids] = internal["product_key"].values
    is_non_product_lu[ids] = internal["is_non_product"].values
    l1_lu[ids] = internal["category_l1"].values
    l2_lu[ids] = internal["category_l2"].values
    l3_lu[ids] = internal["category_l3"].values
    cat_key_lu[ids] = internal["category_key"].values

    out_rows = {
        "session_id": [], "user_id": [], "time_index": [], "query": [],
        "part": [], "release_split": [],
        "candidate_item_keys": [], "candidate_cat_key": [],
        "clicked_item_keys": [], "clicked_product_keys": [], "clicked_cat_key": [], "clicked_candidate_indices": [],
        "purchased_item_keys": [], "purchased_product_keys": [], "purchased_cat_key": [], "purchased_candidate_indices": [],
        "query_category": [], "query_category_text": [],
    }

    n = len(sessions)
    sess_cols = sessions[["session_id", "user_id", "time_index", "query", "release_split",
                           "impressed_item_ids", "clicked_item_ids", "purchased_item_ids"]].to_dict("list")

    agree = 0
    total_with_cat = 0

    for idx in range(n):
        sid = sess_cols["session_id"][idx]
        uid = sess_cols["user_id"][idx]
        ti = sess_cols["time_index"][idx]
        q = sess_cols["query"][idx]
        rsplit = sess_cols["release_split"][idx]
        imp = np.asarray(sess_cols["impressed_item_ids"][idx], dtype=np.int64)
        clk = np.asarray(sess_cols["clicked_item_ids"][idx], dtype=np.int64)
        pur = np.asarray(sess_cols["purchased_item_ids"][idx], dtype=np.int64)

        imp = imp[~is_non_product_lu[imp]] if len(imp) else imp
        clk = clk[~is_non_product_lu[clk]] if len(clk) else clk
        pur = pur[~is_non_product_lu[pur]] if len(pur) else pur

        order = shuffled_order(sid, len(imp))
        imp_shuffled = imp[order]
        cand_keys = item_key_lu[imp_shuffled]
        cand_l1 = l1_lu[imp_shuffled]
        cand_l2 = l2_lu[imp_shuffled]
        cand_cat_key = cat_key_lu[imp_shuffled]

        pos_lookup = {int(k): p for p, k in enumerate(cand_keys)}

        clk_keys = item_key_lu[clk]
        clk_prod = product_key_lu[clk]
        clk_cat_key = cat_key_lu[clk].tolist() if len(clk) else []
        clk_pos = [pos_lookup.get(int(k), -1) for k in clk_keys]

        pur_keys = item_key_lu[pur]
        pur_prod = product_key_lu[pur]
        pur_cat_key = cat_key_lu[pur].tolist() if len(pur) else []
        pur_pos = [pos_lookup.get(int(k), -1) for k in pur_keys]

        if ti < TRAIN_MAX:
            part = "train"
        elif ti < DEV_MAX:
            part = "dev"
        else:
            part = "test"

        qcat = pick_majority_category(list(cand_cat_key)) if len(cand_cat_key) else None

        # distinct category_key -> joined L1+L2+L3 name (for the text-match
        # variant only), using the first occurrence's L1/L2/L3 (order is the
        # session's own original, unshuffled, impressed order, so this is
        # deterministic regardless of the shuffle).
        distinct_cat_to_name = {}
        for i2 in range(len(imp)):
            ck = cat_key_lu[imp[i2]]
            if ck and ck not in distinct_cat_to_name:
                distinct_cat_to_name[ck] = f"{l1_lu[imp[i2]]}{l2_lu[imp[i2]]}{l3_lu[imp[i2]]}"

        qcat_text = pick_text_category(q, distinct_cat_to_name) if distinct_cat_to_name else None
        if qcat is not None and qcat_text is not None:
            total_with_cat += 1
            if qcat == qcat_text:
                agree += 1

        out_rows["session_id"].append(sid)
        out_rows["user_id"].append(uid)
        out_rows["time_index"].append(ti)
        out_rows["query"].append(q)
        out_rows["part"].append(part)
        out_rows["release_split"].append(rsplit)
        out_rows["candidate_item_keys"].append(cand_keys.tolist())
        out_rows["candidate_cat_key"].append(cand_cat_key.tolist())
        out_rows["clicked_item_keys"].append(clk_keys.tolist())
        out_rows["clicked_product_keys"].append(clk_prod.tolist())
        out_rows["clicked_cat_key"].append(clk_cat_key)
        out_rows["clicked_candidate_indices"].append(clk_pos)
        out_rows["purchased_item_keys"].append(pur_keys.tolist())
        out_rows["purchased_product_keys"].append(pur_prod.tolist())
        out_rows["purchased_cat_key"].append(pur_cat_key)
        out_rows["purchased_candidate_indices"].append(pur_pos)
        out_rows["query_category"].append(qcat)
        out_rows["query_category_text"].append(qcat_text)

        if idx % 500_000 == 0:
            print(f"  enriched {idx}/{n} ({time.time()-t0:.0f}s)", flush=True)

    table = pa.table({
        "session_id": pa.array(out_rows["session_id"], type=pa.int64()),
        "user_id": pa.array(out_rows["user_id"], type=pa.int64()),
        "time_index": pa.array(out_rows["time_index"], type=pa.int64()),
        "query": pa.array(out_rows["query"], type=pa.string()),
        "part": pa.array(out_rows["part"], type=pa.string()),
        "release_split": pa.array(out_rows["release_split"], type=pa.string()),
        "candidate_item_keys": pa.array(out_rows["candidate_item_keys"], type=pa.list_(pa.int64())),
        "clicked_item_keys": pa.array(out_rows["clicked_item_keys"], type=pa.list_(pa.int64())),
        "clicked_product_keys": pa.array(out_rows["clicked_product_keys"], type=pa.list_(pa.int64())),
        "clicked_cat_key": pa.array(out_rows["clicked_cat_key"], type=pa.list_(pa.string())),
        "clicked_candidate_indices": pa.array(out_rows["clicked_candidate_indices"], type=pa.list_(pa.int64())),
        "purchased_item_keys": pa.array(out_rows["purchased_item_keys"], type=pa.list_(pa.int64())),
        "purchased_product_keys": pa.array(out_rows["purchased_product_keys"], type=pa.list_(pa.int64())),
        "purchased_cat_key": pa.array(out_rows["purchased_cat_key"], type=pa.list_(pa.string())),
        "purchased_candidate_indices": pa.array(out_rows["purchased_candidate_indices"], type=pa.list_(pa.int64())),
        "query_category": pa.array(out_rows["query_category"], type=pa.string()),
        "query_category_text": pa.array(out_rows["query_category_text"], type=pa.string()),
    })
    pq.write_table(table, f"{SCRATCH_DIR}/sessions_enriched.parquet", compression="zstd")

    rate = agree / total_with_cat if total_with_cat else 0.0
    print(f"query_category vs query_category_text agreement: {agree}/{total_with_cat} = {rate:.4f}", flush=True)
    import json
    with open(f"{SCRATCH_DIR}/p4_agreement.json", "w") as f:
        json.dump({"agree": agree, "total_with_cat": total_with_cat, "rate": rate}, f)
    print(f"done phase 4 ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
