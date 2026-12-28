"""Ad hoc audit package for Benchmark review. Reads the already-built
outstage files (items/sessions/labels/history/item_key_map.parquet) plus a
fresh re-scan of recall_train.jsonl (for pre-filter click/purchase counts
per non-product rule), and writes JSON/MD audit files to
OUT_DIR/reports/audit/. Not part of the main pipeline; run once on demand.
"""
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from whh.data.kuaisearch.common import (
    OUT_DIR, SEED, NON_PRODUCT_TITLE_TERMS, NON_PRODUCT_L1, NON_PRODUCT_L23_SUBSTR,
    artifact_raw_dir, SHA256, sha256_file,
)
from whh import config as whh_config

AUDIT_DIR = f"{OUT_DIR}/reports/audit"
RAW_DIR = "/tmp/ks-build/raw"


def main():
    t0 = time.time()
    os.makedirs(AUDIT_DIR, exist_ok=True)

    print("loading items.parquet ...", flush=True)
    items = pd.read_parquet(f"{OUT_DIR}/items.parquet")
    print(f"items rows={len(items)} ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- Part 1: sessions_20.json ----------------
    labels = pd.read_parquet(f"{OUT_DIR}/labels.parquet")
    pur = labels[labels["row_type"] == "purchase"].copy()
    target_n = {"train": 8, "dev": 6, "test": 6}
    sampled_parts = []
    for part, k in target_n.items():
        pool = pur[pur["part"] == part]
        k_eff = min(k, len(pool))
        sampled_parts.append(pool.sample(n=k_eff, random_state=SEED))
    sample_labels = pd.concat(sampled_parts).reset_index(drop=True)

    sessions = pd.read_parquet(f"{OUT_DIR}/sessions.parquet")
    sessions_by_id = sessions.set_index("session_id")

    items_by_key = items.set_index("item_key")
    print(f"items indexed ({time.time()-t0:.0f}s)", flush=True)

    sample_session_ids = set(int(x) for x in sample_labels["session_id"].tolist())
    history_full = pd.read_parquet(f"{OUT_DIR}/history.parquet")
    history = history_full[history_full["session_id"].isin(sample_session_ids)]
    del history_full
    print(f"history filtered to {len(history)} rows for {len(sample_session_ids)} sampled sessions ({time.time()-t0:.0f}s)", flush=True)
    history_by_session = {sid: g.sort_values("event_rank") for sid, g in history.groupby("session_id")}

    def item_brief(item_key):
        if item_key is None or (isinstance(item_key, float) and pd.isna(item_key)):
            return None
        row = items_by_key.loc[int(item_key)]
        return {
            "item_key": int(item_key),
            "title": row["title"],
            "category_l1": row["category_l1"],
            "category_l2": row["category_l2"],
            "category_l3": row["category_l3"],
            "brand_name": row["brand_name"],
            "product_key": int(row["product_key"]),
        }

    sessions_out = []
    for _, lrow in sample_labels.iterrows():
        sid = int(lrow["session_id"])
        srow = sessions_by_id.loc[sid]
        p_key = int(lrow["purchase_item_key"])
        p_brief = item_brief(p_key)
        prod_key = p_brief["product_key"]

        same_product = items[(items["product_key"] == prod_key) & (items["item_key"] != p_key)]
        other_titles = same_product["title"].head(5).tolist()

        hist_rows = history_by_session.get(sid)
        hist_out = []
        if hist_rows is not None:
            for _, h in hist_rows.head(10).iterrows():
                if h["type"] == "query":
                    hist_out.append({"event_rank": int(h["event_rank"]), "type": "query",
                                      "title_or_query": h["query"], "category_l3": None})
                else:
                    ik = h["item_key"]
                    title = items_by_key.loc[int(ik), "title"] if pd.notna(ik) else None
                    l3 = items_by_key.loc[int(ik), "category_l3"] if pd.notna(ik) else None
                    hist_out.append({"event_rank": int(h["event_rank"]), "type": h["type"],
                                      "title_or_query": title, "category_l3": l3})

        sessions_out.append({
            "session_id": sid,
            "query": srow["query"],
            "part": srow["part"],
            "in_memory": bool(srow["in_memory"]),
            "n_candidates": len(srow["candidates"]),
            "purchased_item": p_brief,
            "other_items_same_product_key": other_titles,
            "target_class_item": lrow["target_class_item"],
            "target_class_product": lrow["target_class_product"],
            "query_category": srow["query_category"],
            "query_category_text": srow["query_category_text"],
            "query_category_in_history": lrow["query_category_in_history"],
            "history_last10": hist_out,
        })

    with open(f"{AUDIT_DIR}/sessions_20.json", "w") as f:
        json.dump({"seed": SEED, "strata": target_n, "n": len(sessions_out), "sessions": sessions_out},
                   f, ensure_ascii=False, indent=2, default=str)
    print(f"wrote sessions_20.json n={len(sessions_out)} ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- Part 2: removed_by_rule.json ----------------
    non_product = items[items["is_non_product"]].copy()

    def title_terms_hit(title):
        return [t for t in NON_PRODUCT_TITLE_TERMS if t in title]

    non_product["hit_title_terms"] = non_product["title"].map(title_terms_hit)
    non_product["hit_l1"] = non_product["category_l1"].isin(NON_PRODUCT_L1)
    non_product["hit_l23_qr"] = non_product["category_l2"].str.contains(NON_PRODUCT_L23_SUBSTR, regex=False) | \
        non_product["category_l3"].str.contains(NON_PRODUCT_L23_SUBSTR, regex=False)

    bucket_title_term = non_product[non_product["hit_title_terms"].map(len) > 0]
    bucket_l1 = non_product[non_product["hit_l1"]]
    bucket_l23_qr = non_product[non_product["hit_l23_qr"]]

    rng = random.Random(SEED)

    def sample_rows(df, cols, k=20):
        idx = list(df.index)
        rng.shuffle(idx)
        chosen = idx[:min(k, len(idx))]
        return df.loc[chosen, cols].to_dict("records")

    samples = {
        "title_term": sample_rows(bucket_title_term, ["title", "category_l1", "category_l2", "category_l3", "hit_title_terms"]),
        "l1": sample_rows(bucket_l1, ["title", "category_l1", "category_l2", "category_l3"]),
        "l23_qr": sample_rows(bucket_l23_qr, ["title", "category_l1", "category_l2", "category_l3"]),
    }
    bucket_counts_items = {
        "title_term": int(len(bucket_title_term)),
        "l1": int(len(bucket_l1)),
        "l23_qr": int(len(bucket_l23_qr)),
    }

    # pre-filter click/purchase event counts per rule term: re-download
    # recall_train.jsonl (pod-local scratch is gone) and join raw ids
    # through item_key_map.parquet against the non-product items above.
    os.makedirs(RAW_DIR, exist_ok=True)
    recall_local = f"{RAW_DIR}/{SHA256['recall_train.jsonl']}/recall_train.jsonl"
    os.makedirs(os.path.dirname(recall_local), exist_ok=True)
    print("re-downloading recall_train.jsonl for event-level rule counts ...", flush=True)
    whh_config.publish_artifact(artifact_raw_dir("recall_train.jsonl"), recall_local, check=True)
    got = sha256_file(recall_local)
    assert got == SHA256["recall_train.jsonl"], f"hash mismatch on re-download: {got}"
    print(f"re-verified recall_train.jsonl ({time.time()-t0:.0f}s)", flush=True)

    key_map = pd.read_parquet(f"{OUT_DIR}/item_key_map.parquet")
    non_product_keyed = non_product.merge(key_map, on="item_key", how="left")

    raw_to_title_terms = dict(zip(non_product_keyed["raw_item_id"], non_product_keyed["hit_title_terms"]))
    raw_to_l1_hit = set(non_product_keyed.loc[non_product_keyed["hit_l1"], "raw_item_id"])
    raw_to_l23_hit = set(non_product_keyed.loc[non_product_keyed["hit_l23_qr"], "raw_item_id"])
    raw_to_l1_value = dict(zip(non_product_keyed["raw_item_id"], non_product_keyed["category_l1"]))

    term_counts = {t: {"purchase": 0, "click": 0} for t in NON_PRODUCT_TITLE_TERMS}
    l1_counts = {l1: {"purchase": 0, "click": 0} for l1 in NON_PRODUCT_L1}
    l23_counts = {"purchase": 0, "click": 0}

    import json as _json
    n_lines = 0
    with open(recall_local, "r") as f:
        for line in f:
            n_lines += 1
            d = _json.loads(line)
            for etype, ids in (("click", d["clicked_item_ids"]), ("purchase", d["purchased_item_ids"])):
                for raw_id in ids:
                    terms = raw_to_title_terms.get(raw_id)
                    if terms:
                        for t in terms:
                            term_counts[t][etype] += 1
                    if raw_id in raw_to_l1_hit:
                        l1v = raw_to_l1_value.get(raw_id)
                        l1_counts[l1v][etype] += 1
                    if raw_id in raw_to_l23_hit:
                        l23_counts[etype] += 1
            if n_lines % 1_000_000 == 0:
                print(f"  rule-count scan {n_lines} sessions ({time.time()-t0:.0f}s)", flush=True)
    print(f"rule-count scan done, n_lines={n_lines} ({time.time()-t0:.0f}s)", flush=True)

    removed_out = {
        "samples": samples,
        "bucket_counts_items": bucket_counts_items,
        "dropped_events": {
            "by_title_term": term_counts,
            "by_l1": l1_counts,
            "by_l23_qr": l23_counts,
        },
    }
    with open(f"{AUDIT_DIR}/removed_by_rule.json", "w") as f:
        json.dump(removed_out, f, ensure_ascii=False, indent=2, default=str)
    print(f"wrote removed_by_rule.json ({time.time()-t0:.0f}s)", flush=True)

    # cleanup the re-downloaded raw file (pod-local only, not needed further)
    import shutil
    shutil.rmtree(RAW_DIR, ignore_errors=True)

    # ---------------- Part 3: clusters_30.json ----------------
    product_items = items[items["product_key"] >= 0]
    grp = product_items.groupby("product_key")
    sizes = grp.size()
    multi = sizes[sizes >= 2]
    print(f"clusters with size>=2: {len(multi)} ({time.time()-t0:.0f}s)", flush=True)

    rng2 = random.Random(SEED)
    sample_cluster_ids = rng2.sample(list(multi.index), k=min(30, len(multi)))

    clusters_out = []
    for cid in sample_cluster_ids:
        members = product_items[product_items["product_key"] == cid]
        clusters_out.append({
            "product_key": int(cid),
            "size": int(len(members)),
            "category_l3": members["category_l3"].iloc[0],
            "titles": members["title"].head(10).tolist(),
        })

    top10_ids = sizes.sort_values(ascending=False).head(10)
    top10_out = []
    for cid, sz in top10_ids.items():
        members = product_items[product_items["product_key"] == cid]
        top10_out.append({
            "product_key": int(cid),
            "size": int(sz),
            "category_l3": members["category_l3"].iloc[0],
            "titles": members["title"].head(5).tolist(),
        })

    size_dist = sizes.value_counts().sort_index()
    size_dist = {str(k): int(v) for k, v in size_dist.items()}

    with open(f"{AUDIT_DIR}/clusters_30.json", "w") as f:
        json.dump({
            "seed": SEED,
            "n_clusters_size_ge_2": int(len(multi)),
            "sampled_clusters": clusters_out,
            "size_distribution": size_dist,
            "top10_largest": top10_out,
        }, f, ensure_ascii=False, indent=2, default=str)
    print(f"wrote clusters_30.json ({time.time()-t0:.0f}s)", flush=True)

    print(f"audit report complete ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
