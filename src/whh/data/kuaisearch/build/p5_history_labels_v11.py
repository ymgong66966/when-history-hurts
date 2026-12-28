"""Phase 5: per-user chronological walk.

Builds, for every user, a capped rolling history buffer (<=200 most recent
prior click/purchase/query events, strictly smaller time_index, same-session
events excluded), then emits the final sessions.parquet, history.parquet and
labels.parquet (one row per (session_id, purchased item), plus one row per
click-only session, per the Modeling interface addendum).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from whh.data.kuaisearch.common import SCRATCH_DIR, OUT_DIR, user_key

HISTORY_CAP = 200


def target_class(p_item_key, p_product_key, p_cat,
                  hist_purchase_items, hist_purchase_products, hist_purchase_cat,
                  hist_click_items, hist_click_products, hist_click_cat,
                  has_any_history):
    if p_item_key in hist_purchase_items:
        item_cls = "repurchase"
    elif p_item_key in hist_click_items:
        item_cls = "reclick"
    elif p_cat and p_cat in hist_purchase_cat:
        item_cls = "new_in_bought_category"
    elif p_cat and p_cat in hist_click_cat:
        item_cls = "new_in_clicked_category"
    elif has_any_history:
        item_cls = "new_category"
    else:
        item_cls = "no_history"

    if p_product_key in hist_purchase_products:
        prod_cls = "repurchase"
    elif p_product_key in hist_click_products:
        prod_cls = "reclick"
    elif p_cat and p_cat in hist_purchase_cat:
        prod_cls = "new_in_bought_category"
    elif p_cat and p_cat in hist_click_cat:
        prod_cls = "new_in_clicked_category"
    elif has_any_history:
        prod_cls = "new_category"
    else:
        prod_cls = "no_history"
    return item_cls, prod_cls


def main():
    t0 = time.time()
    df = pd.read_parquet(f"{SCRATCH_DIR}/sessions_enriched.parquet")
    print(f"loaded sessions_enriched={len(df)} ({time.time()-t0:.0f}s)", flush=True)

    users_with_train = set(df.loc[df["part"] == "train", "user_id"].unique().tolist())
    print(f"users_with_train={len(users_with_train)} ({time.time()-t0:.0f}s)", flush=True)

    df = df.sort_values(["user_id", "time_index"], kind="mergesort").reset_index(drop=True)
    cols = df.to_dict("list")
    n = len(df)

    sess_out = {
        "session_id": [], "user_key": [], "time_index": [], "query": [],
        "candidates": [], "clicked": [], "purchased": [],
        "part": [], "release_split": [], "in_memory": [],
        "query_category": [], "query_category_text": [], "query_category_in_history": [],
    }
    hist_out = {"session_id": [], "event_rank": [], "type": [], "item_key": [],
                "product_key": [], "time_index": [], "query": []}
    label_out = {
        "session_id": [], "part": [], "in_memory": [], "release_split": [], "row_type": [],
        "purchase_item_key": [], "purchase_product_key": [], "candidate_index": [], "n_candidates": [],
        "target_class_item": [], "target_class_product": [],
        "clicked_item_keys": [], "clicked_candidate_indices": [],
        "has_purchase": [], "has_click": [], "query_category_in_history": [],
    }

    purchases_per_session_counts = {}
    n_multi_purchase_sessions = 0
    candidate_miss = 0
    n_history_sessions = 0

    i = 0
    while i < n:
        uid = cols["user_id"][i]
        j = i
        while j < n and cols["user_id"][j] == uid:
            j += 1
        user_rows = range(i, j)

        buffer = []  # list of dict: type, item_key, product_key, l3, time_index, query
        idx_in_user = i
        while idx_in_user < j:
            t_group = cols["time_index"][idx_in_user]
            group_end = idx_in_user
            while group_end < j and cols["time_index"][group_end] == t_group:
                group_end += 1
            group_idxs = list(range(idx_in_user, group_end))

            hist_purchase_items = {e["item_key"] for e in buffer if e["type"] == "purchase"}
            hist_purchase_products = {e["product_key"] for e in buffer if e["type"] == "purchase"}
            hist_purchase_cat = {e["cat_key"] for e in buffer if e["type"] == "purchase" and e["cat_key"]}
            hist_click_items = {e["item_key"] for e in buffer if e["type"] == "click"}
            hist_click_products = {e["product_key"] for e in buffer if e["type"] == "click"}
            hist_click_cat = {e["cat_key"] for e in buffer if e["type"] == "click" and e["cat_key"]}
            has_any_history = len(buffer) > 0

            for gi in group_idxs:
                sid = cols["session_id"][gi]
                ti = cols["time_index"][gi]
                q = cols["query"][gi]
                if isinstance(q, float):
                    q = None
                cand_keys = cols["candidate_item_keys"][gi]
                clk_keys = cols["clicked_item_keys"][gi]
                clk_prod = cols["clicked_product_keys"][gi]
                clk_pos = cols["clicked_candidate_indices"][gi]
                pur_keys = cols["purchased_item_keys"][gi]
                pur_prod = cols["purchased_product_keys"][gi]
                pur_cat = cols["purchased_cat_key"][gi]
                pur_pos = cols["purchased_candidate_indices"][gi]
                # pandas round-trips an all/partially-null pyarrow string
                # column as float('nan') rather than None in some rows; pa.array
                # with type=pa.string() rejects float, so normalize here.
                qcat = cols["query_category"][gi]
                if isinstance(qcat, float):
                    qcat = None
                qcat_text = cols["query_category_text"][gi]
                if isinstance(qcat_text, float):
                    qcat_text = None
                part = cols["part"][gi]
                rsplit = cols["release_split"][gi]
                in_memory = True if part == "train" else (uid in users_with_train)

                has_purchase = len(pur_keys) > 0
                has_click = len(clk_keys) > 0

                if qcat and qcat in hist_purchase_cat:
                    qcat_hist = "purchased"
                elif qcat and qcat in hist_click_cat:
                    qcat_hist = "clicked"
                else:
                    qcat_hist = "none"

                sess_out["session_id"].append(sid)
                sess_out["user_key"].append(user_key(uid))
                sess_out["time_index"].append(ti)
                sess_out["query"].append(q)
                sess_out["candidates"].append(cand_keys)
                sess_out["clicked"].append(clk_keys)
                sess_out["purchased"].append(pur_keys)
                sess_out["part"].append(part)
                sess_out["release_split"].append(rsplit)
                sess_out["in_memory"].append(in_memory)
                sess_out["query_category"].append(qcat)
                sess_out["query_category_text"].append(qcat_text)
                sess_out["query_category_in_history"].append(qcat_hist)

                n_pur = len(pur_keys)
                purchases_per_session_counts[n_pur] = purchases_per_session_counts.get(n_pur, 0) + 1
                if n_pur > 1:
                    n_multi_purchase_sessions += 1
                for pp in pur_pos:
                    if pp == -1:
                        candidate_miss += 1

                if has_purchase or has_click:
                    n_history_sessions += 1
                    hist_slice = list(reversed(buffer[-HISTORY_CAP:]))
                    for rank, e in enumerate(hist_slice):
                        hist_out["session_id"].append(sid)
                        hist_out["event_rank"].append(rank)
                        hist_out["type"].append(e["type"])
                        hist_out["item_key"].append(e["item_key"])
                        hist_out["product_key"].append(e["product_key"])
                        hist_out["time_index"].append(e["time_index"])
                        hist_out["query"].append(e["query"])

                if has_purchase:
                    for pk, ppk, p_cat, ppos in zip(pur_keys, pur_prod, pur_cat, pur_pos):
                        item_cls, prod_cls = target_class(
                            pk, ppk, p_cat,
                            hist_purchase_items, hist_purchase_products, hist_purchase_cat,
                            hist_click_items, hist_click_products, hist_click_cat,
                            has_any_history,
                        )
                        label_out["session_id"].append(sid)
                        label_out["part"].append(part)
                        label_out["in_memory"].append(in_memory)
                        label_out["release_split"].append(rsplit)
                        label_out["row_type"].append("purchase")
                        label_out["purchase_item_key"].append(pk)
                        label_out["purchase_product_key"].append(ppk)
                        label_out["candidate_index"].append(ppos)
                        label_out["n_candidates"].append(len(cand_keys))
                        label_out["target_class_item"].append(item_cls)
                        label_out["target_class_product"].append(prod_cls)
                        label_out["clicked_item_keys"].append(None)
                        label_out["clicked_candidate_indices"].append(None)
                        label_out["has_purchase"].append(True)
                        label_out["has_click"].append(has_click)
                        label_out["query_category_in_history"].append(qcat_hist)
                elif has_click:
                    label_out["session_id"].append(sid)
                    label_out["part"].append(part)
                    label_out["in_memory"].append(in_memory)
                    label_out["release_split"].append(rsplit)
                    label_out["row_type"].append("click_only")
                    label_out["purchase_item_key"].append(None)
                    label_out["purchase_product_key"].append(None)
                    label_out["candidate_index"].append(None)
                    label_out["n_candidates"].append(len(cand_keys))
                    label_out["target_class_item"].append(None)
                    label_out["target_class_product"].append(None)
                    label_out["clicked_item_keys"].append(clk_keys)
                    label_out["clicked_candidate_indices"].append(clk_pos)
                    label_out["has_purchase"].append(False)
                    label_out["has_click"].append(True)
                    label_out["query_category_in_history"].append(qcat_hist)

            new_events = []
            for gi in group_idxs:
                sid = cols["session_id"][gi]
                ti = cols["time_index"][gi]
                q = cols["query"][gi]
                if isinstance(q, float):
                    q = None
                for pk, ppk, pl3 in zip(cols["purchased_item_keys"][gi], cols["purchased_product_keys"][gi], cols["purchased_cat_key"][gi]):
                    new_events.append({"type": "purchase", "item_key": pk, "product_key": ppk,
                                        "cat_key": pl3, "time_index": ti, "query": None})
                for ck, cpk, cl3 in zip(cols["clicked_item_keys"][gi], cols["clicked_product_keys"][gi], cols["clicked_cat_key"][gi]):
                    new_events.append({"type": "click", "item_key": ck, "product_key": cpk,
                                        "cat_key": cl3, "time_index": ti, "query": None})
                new_events.append({"type": "query", "item_key": None, "product_key": None,
                                    "cat_key": None, "time_index": ti, "query": q})
            buffer = (buffer + new_events)[-HISTORY_CAP:]

            idx_in_user = group_end

        i = j
        if i % 200_000 < (j - i) + 1:
            print(f"  processed users up to row {i}/{n} ({time.time()-t0:.0f}s)", flush=True)

    print(f"processed all users ({time.time()-t0:.0f}s)", flush=True)

    sessions_table = pa.table({
        "session_id": pa.array(sess_out["session_id"], type=pa.int64()),
        "user_key": pa.array(sess_out["user_key"], type=pa.string()),
        "time_index": pa.array(sess_out["time_index"], type=pa.int64()),
        "query": pa.array(sess_out["query"], type=pa.string()),
        "candidates": pa.array(sess_out["candidates"], type=pa.list_(pa.int64())),
        "clicked": pa.array(sess_out["clicked"], type=pa.list_(pa.int64())),
        "purchased": pa.array(sess_out["purchased"], type=pa.list_(pa.int64())),
        "part": pa.array(sess_out["part"], type=pa.string()),
        "release_split": pa.array(sess_out["release_split"], type=pa.string()),
        "in_memory": pa.array(sess_out["in_memory"], type=pa.bool_()),
        "query_category": pa.array(sess_out["query_category"], type=pa.string()),
        "query_category_text": pa.array(sess_out["query_category_text"], type=pa.string()),
        "query_category_in_history": pa.array(sess_out["query_category_in_history"], type=pa.string()),
    })
    os.makedirs(OUT_DIR, exist_ok=True)
    pq.write_table(sessions_table, f"{OUT_DIR}/sessions.parquet", compression="zstd")
    print(f"wrote sessions.parquet rows={len(sess_out['session_id'])} ({time.time()-t0:.0f}s)", flush=True)

    history_table = pa.table({
        "session_id": pa.array(hist_out["session_id"], type=pa.int64()),
        "event_rank": pa.array(hist_out["event_rank"], type=pa.int32()),
        "type": pa.array(hist_out["type"], type=pa.string()),
        "item_key": pa.array(hist_out["item_key"], type=pa.int64()),
        "product_key": pa.array(hist_out["product_key"], type=pa.int64()),
        "time_index": pa.array(hist_out["time_index"], type=pa.int64()),
        "query": pa.array(hist_out["query"], type=pa.string()),
    })
    pq.write_table(history_table, f"{OUT_DIR}/history.parquet", compression="zstd")
    print(f"wrote history.parquet rows={len(hist_out['session_id'])} ({time.time()-t0:.0f}s)", flush=True)

    labels_table = pa.table({
        "session_id": pa.array(label_out["session_id"], type=pa.int64()),
        "part": pa.array(label_out["part"], type=pa.string()),
        "in_memory": pa.array(label_out["in_memory"], type=pa.bool_()),
        "release_split": pa.array(label_out["release_split"], type=pa.string()),
        "row_type": pa.array(label_out["row_type"], type=pa.string()),
        "purchase_item_key": pa.array(label_out["purchase_item_key"], type=pa.int64()),
        "purchase_product_key": pa.array(label_out["purchase_product_key"], type=pa.int64()),
        "candidate_index": pa.array(label_out["candidate_index"], type=pa.int64()),
        "n_candidates": pa.array(label_out["n_candidates"], type=pa.int64()),
        "target_class_item": pa.array(label_out["target_class_item"], type=pa.string()),
        "target_class_product": pa.array(label_out["target_class_product"], type=pa.string()),
        "clicked_item_keys": pa.array(label_out["clicked_item_keys"], type=pa.list_(pa.int64())),
        "clicked_candidate_indices": pa.array(label_out["clicked_candidate_indices"], type=pa.list_(pa.int64())),
        "has_purchase": pa.array(label_out["has_purchase"], type=pa.bool_()),
        "has_click": pa.array(label_out["has_click"], type=pa.bool_()),
        "query_category_in_history": pa.array(label_out["query_category_in_history"], type=pa.string()),
    })
    pq.write_table(labels_table, f"{OUT_DIR}/labels.parquet", compression="zstd")
    print(f"wrote labels.parquet rows={len(label_out['session_id'])} ({time.time()-t0:.0f}s)", flush=True)

    stats = {
        "n_sessions": n,
        "n_history_sessions": n_history_sessions,
        "n_history_rows": len(hist_out["session_id"]),
        "n_label_rows": len(label_out["session_id"]),
        "n_multi_purchase_sessions": n_multi_purchase_sessions,
        "purchases_per_session_distribution": {str(k): v for k, v in sorted(purchases_per_session_counts.items())},
        "candidate_miss_count": candidate_miss,
        "wall_seconds": time.time() - t0,
    }
    os.makedirs(f"{OUT_DIR}/reports", exist_ok=True)
    with open(f"{OUT_DIR}/reports/sessions_labels_stats.json", "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, default=str)
    print(f"done phase 5 ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
