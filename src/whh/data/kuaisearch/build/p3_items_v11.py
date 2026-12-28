"""v1.1 phase 3: items table with the four Benchmark-decided rule fixes.

1. Non-product rule v1.1 (narrower than v1; see common.is_non_product_v1_1).
2. Cluster model guard: an edge may only form if the two items' digit-bearing
   alphanumeric token sets (common.digit_alnum_tokens) are identical, on
   top of the unchanged 0.80 Jaccard threshold.
3. Cross-category exact-same-title merge: within the clicked-or-purchased
   scope, items with an identical normalized title (len>=12) and the same
   category_l1 are linked regardless of L3, subject to the same guard.
4. category_key = L3 (if present and not 'UNKNOWN') else L2, computed here
   and carried into items.parquet for v1.1's query_category / target_class
   use (phase 4/5) to never need to compare against raw L3 again.

Reuses v1's item_key_map.parquet / seller_key_map.parquet directly (the
permutation is unchanged by any of this), rather than recomputing them.
"""
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datasketch import MinHash, MinHashLSH

from whh.data.kuaisearch.common import (
    OUT_DIR, SCRATCH_DIR, SEED, normalize_title, char_ngrams, digit_alnum_tokens,
    category_key, brand_is_null_label, NON_PRODUCT_TITLE_TERMS, NON_PRODUCT_L1,
    NON_PRODUCT_L23_SUBSTR, is_non_product_v1_1, NON_PRODUCT_TITLE_TERMS_V1_1,
    artifact_v1_build_dir,
)
from whh import config as whh_config

CLUSTER_CAP = 500
NUM_PERM = 128
JACCARD_THRESHOLD = 0.80
BRUTE_FORCE_MAX_N = 40
MAX_WORKERS = min(32, os.cpu_count() or 1)
MIN_CROSS_CAT_LEN = 12


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.capped = set()

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union_capped(self, a, b, cap):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] + self.size[rb] > cap:
            self.capped.add(ra)
            self.capped.add(rb)
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def jaccard(a, b):
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def cluster_one_bucket(global_idxs, ngram_sets, token_sets):
    """global_idxs: list of global positions (into the clustered-scope
    array) for this bucket. Returns (before_edges, after_edges): lists of
    (global_a, global_b) pairs. before_edges = jaccard>=0.80 only.
    after_edges = jaccard>=0.80 AND token_sets equal (the model guard)."""
    n = len(global_idxs)
    before_edges = []
    after_edges = []
    if n <= 1:
        return before_edges, after_edges

    def accept(i, j):
        if jaccard(ngram_sets[i], ngram_sets[j]) >= JACCARD_THRESHOLD:
            before_edges.append((global_idxs[i], global_idxs[j]))
            if token_sets[i] == token_sets[j]:
                after_edges.append((global_idxs[i], global_idxs[j]))

    if n <= BRUTE_FORCE_MAX_N:
        for i in range(n):
            if not ngram_sets[i]:
                continue
            for j in range(i + 1, n):
                if ngram_sets[j]:
                    accept(i, j)
    else:
        lsh = MinHashLSH(threshold=JACCARD_THRESHOLD, num_perm=NUM_PERM)
        minhashes = []
        for i, s in enumerate(ngram_sets):
            m = MinHash(num_perm=NUM_PERM, seed=SEED)
            for g in s:
                m.update(g.encode("utf-8"))
            minhashes.append(m)
            lsh.insert(str(i), m)
        seen_pairs = set()
        for i in range(n):
            if not ngram_sets[i]:
                continue
            for key in lsh.query(minhashes[i]):
                j = int(key)
                if j == i:
                    continue
                a, b = (i, j) if i < j else (j, i)
                if (a, b) in seen_pairs:
                    continue
                seen_pairs.add((a, b))
                accept(a, b)

    return before_edges, after_edges


def main():
    t0 = time.time()
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    print("loading items_raw ...", flush=True)
    df = pd.read_parquet(f"{SCRATCH_DIR}/items_raw.parquet")
    print(f"loaded {len(df)} items ({time.time()-t0:.0f}s)", flush=True)

    for c in ["brand_id", "seller_id", "category_level1_id", "category_level2_id", "category_level3_id"]:
        df[c] = df[c].astype("int32")
    for c in ["brand_name", "seller_name", "category_level1_name", "category_level2_name", "category_level3_name"]:
        df[c] = df[c].astype("category")

    titles_arr = df["item_title"].values
    l1 = df["category_level1_name"].astype(str).values
    l2 = df["category_level2_name"].astype(str).values
    l3 = df["category_level3_name"].astype(str).values

    # ---- non-product flagging: v1 rule (for comparison) + v1.1 rule ----
    n = len(df)
    non_product_v1 = np.zeros(n, dtype=bool)
    non_product_v1_1 = np.zeros(n, dtype=bool)
    reason_v1_1 = [None] * n
    v1_1_branch_hits = {"l1": 0, "l2_exact": 0, "combo_0yuan": 0}
    v1_1_term_hits = {t: 0 for t in NON_PRODUCT_TITLE_TERMS_V1_1}
    for i in range(n):
        t = titles_arr[i]
        # v1 rule
        hit_v1 = any(term in t for term in NON_PRODUCT_TITLE_TERMS)
        if l1[i] in NON_PRODUCT_L1:
            hit_v1 = True
        if NON_PRODUCT_L23_SUBSTR in l2[i] or NON_PRODUCT_L23_SUBSTR in l3[i]:
            hit_v1 = True
        non_product_v1[i] = hit_v1
        # v1.1 rule
        hit, reason = is_non_product_v1_1(t, l1[i], l2[i], l3[i])
        non_product_v1_1[i] = hit
        reason_v1_1[i] = reason
        if reason == "l1":
            v1_1_branch_hits["l1"] += 1
        elif reason == "l2_exact":
            v1_1_branch_hits["l2_exact"] += 1
        elif reason == "combo_0yuan":
            v1_1_branch_hits["combo_0yuan"] += 1
        elif reason and reason.startswith("title_term:"):
            v1_1_term_hits[reason.split(":", 1)[1]] += 1
        if i % 4_000_000 == 0:
            print(f"  non-product scan {i}/{n} ({time.time()-t0:.0f}s)", flush=True)

    n_non_product_v1 = int(non_product_v1.sum())
    n_non_product_v1_1 = int(non_product_v1_1.sum())
    print(f"non-product items: v1={n_non_product_v1} v1.1={n_non_product_v1_1} ({time.time()-t0:.0f}s)", flush=True)

    df["is_non_product"] = non_product_v1_1
    df["is_non_product_v1"] = non_product_v1

    # 20 random removed titles per v1.1 branch
    rng_sample = random.Random(SEED)
    branches = {"l1": [], "l2_exact": [], "combo_0yuan": []}
    for t in NON_PRODUCT_TITLE_TERMS_V1_1:
        branches[f"title_term:{t}"] = []
    for i in range(n):
        r = reason_v1_1[i]
        if r:
            branches[r].append(titles_arr[i])
    removed_samples_v1_1 = {k: rng_sample.sample(v, k=min(20, len(v))) for k, v in branches.items() if v}

    # ---- category_key (unified; never literal 'UNKNOWN') ----
    cat_key_arr = np.array([category_key(l2[i], l3[i]) for i in range(n)], dtype=object)
    df["category_key"] = cat_key_arr

    df["bucket_key"] = np.where(l3 == "UNKNOWN", df["category_level2_name"].astype(str), df["category_level3_name"].astype(str))

    # ---- clustering scope: clicked-or-purchased AND not non-product (v1.1) ----
    cop_ids = np.load(f"{SCRATCH_DIR}/clicked_or_purchased_item_ids.npy")
    cop_set = set(cop_ids.tolist())
    is_cop = np.fromiter((iid in cop_set for iid in df["item_id"].values), dtype=bool, count=n)

    product_item_mask = ~non_product_v1_1
    cluster_scope_mask = product_item_mask & is_cop
    singleton_mask = product_item_mask & ~is_cop

    prod_idx = np.nonzero(cluster_scope_mask)[0]
    singleton_idx = np.nonzero(singleton_mask)[0]
    print(f"clustering {len(prod_idx)} clicked-or-purchased product items "
          f"({len(singleton_idx)} impression-only get singleton product_key) ({time.time()-t0:.0f}s)", flush=True)

    norm_titles = [normalize_title(titles_arr[i]) for i in prod_idx]
    ngram_sets_all = [frozenset(char_ngrams(t, 3)) for t in norm_titles]
    token_sets_all = [digit_alnum_tokens(titles_arr[i]) for i in prod_idx]

    bucket_series = df["bucket_key"].values
    buckets = {}
    for pos, i in enumerate(prod_idx):
        buckets.setdefault(bucket_series[i], []).append(pos)
    print(f"n buckets={len(buckets)} ({time.time()-t0:.0f}s)", flush=True)

    n_scope = len(prod_idx)
    uf_before = UnionFind(n_scope)
    uf_after = UnionFind(n_scope)

    bucket_items = list(buckets.items())
    done = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {}
        for key, positions in bucket_items:
            sets_for_bucket = [ngram_sets_all[p] for p in positions]
            tokens_for_bucket = [token_sets_all[p] for p in positions]
            futures[ex.submit(cluster_one_bucket, positions, sets_for_bucket, tokens_for_bucket)] = key
        for fut in as_completed(futures):
            before_edges, after_edges = fut.result()
            for a, b in before_edges:
                uf_before.union_capped(a, b, CLUSTER_CAP)
            for a, b in after_edges:
                uf_after.union_capped(a, b, CLUSTER_CAP)
            done += 1
            if done % 500 == 0:
                print(f"  clustered {done}/{len(bucket_items)} buckets ({time.time()-t0:.0f}s)", flush=True)
    print(f"stage A (within-bucket) done ({time.time()-t0:.0f}s)", flush=True)

    # ---- before-guard stats (stage A, jaccard only, no cross-category) ----
    before_root_count = {}
    for i in range(n_scope):
        r = uf_before.find(i)
        before_root_count[r] = before_root_count.get(r, 0) + 1
    before_sizes = pd.Series(before_root_count)
    before_multi = before_sizes[before_sizes >= 2]
    before_top10 = before_sizes.sort_values(ascending=False).head(10)
    before_top10_out = []
    for r, sz in before_top10.items():
        members = [titles_arr[prod_idx[i]] for i in range(n_scope) if uf_before.find(i) == r][:5]
        before_top10_out.append({"size": int(sz), "sample_titles": members})
    print(f"before-guard: {len(before_multi)} clusters size>=2 ({time.time()-t0:.0f}s)", flush=True)

    # ---- stage B: cross-category exact-title + same L1 merge ----
    title_l1_groups = {}
    for pos in range(n_scope):
        gi = prod_idx[pos]
        nt = norm_titles[pos]
        if len(nt) >= MIN_CROSS_CAT_LEN:
            key = (l1[gi], nt)
            title_l1_groups.setdefault(key, []).append(pos)
    n_cross_links = 0
    for key, positions in title_l1_groups.items():
        if len(positions) < 2:
            continue
        first = positions[0]
        for other in positions[1:]:
            if token_sets_all[first] == token_sets_all[other]:
                uf_after.union_capped(first, other, CLUSTER_CAP)
                n_cross_links += 1
    print(f"stage B (cross-category exact title) linked {n_cross_links} pairs across "
          f"{sum(1 for v in title_l1_groups.values() if len(v) >= 2)} groups ({time.time()-t0:.0f}s)", flush=True)

    # ---- finalize v1.1 product_key ----
    root_to_cluster = {}
    product_key = np.full(n, -1, dtype=np.int64)
    capped_roots = set()
    for i in range(n_scope):
        r = uf_after.find(i)
        if r not in root_to_cluster:
            root_to_cluster[r] = len(root_to_cluster)
        product_key[prod_idx[i]] = root_to_cluster[r]
    for r in uf_after.capped:
        rr = uf_after.find(r)
        if rr in root_to_cluster:
            capped_roots.add(root_to_cluster[rr])
    n_clusters_real = len(root_to_cluster)

    after_sizes = pd.Series(product_key[prod_idx]).value_counts()
    after_multi = after_sizes[after_sizes >= 2]
    after_top10 = after_sizes.sort_values(ascending=False).head(10)
    after_top10_out = []
    for cid, sz in after_top10.items():
        members = df.loc[product_key == cid, "item_title"].head(5).tolist()
        after_top10_out.append({"product_key": int(cid), "size": int(sz), "sample_titles": members})
    print(f"after-guard: {len(after_multi)} clusters size>=2, {n_clusters_real} total real clusters "
          f"({time.time()-t0:.0f}s)", flush=True)

    for offset, global_idx in enumerate(singleton_idx):
        product_key[global_idx] = n_clusters_real + offset
    global_cluster_counter = n_clusters_real + len(singleton_idx)
    df["product_key"] = product_key

    # ---- keys: reuse v1's item_key_map / seller_key_map directly ----
    v1_key_map_path = f"{SCRATCH_DIR}/v1_item_key_map.parquet"
    v1_seller_map_path = f"{SCRATCH_DIR}/v1_seller_key_map.parquet"
    whh_config.publish_artifact(f"{artifact_v1_build_dir()}item_key_map.parquet", v1_key_map_path, check=True)
    whh_config.publish_artifact(f"{artifact_v1_build_dir()}seller_key_map.parquet", v1_seller_map_path, check=True)
    v1_key_map = pd.read_parquet(v1_key_map_path)
    v1_seller_map = pd.read_parquet(v1_seller_map_path)
    print(f"reused v1 key maps: items={len(v1_key_map)} sellers={len(v1_seller_map)} ({time.time()-t0:.0f}s)", flush=True)

    item_key_lu_df = v1_key_map.set_index("raw_item_id")["item_key"]
    df["item_key"] = df["item_id"].map(item_key_lu_df)
    assert df["item_key"].isna().sum() == 0, "some items missing from v1 item_key_map"
    df["item_key"] = df["item_key"].astype("int64")

    seller_key_lu_df = v1_seller_map.set_index("raw_seller_id")["seller_key"]
    df["seller_key"] = df["seller_id"].map(seller_key_lu_df)
    assert df["seller_key"].isna().sum() == 0, "some sellers missing from v1 seller_key_map"
    df["seller_key"] = df["seller_key"].astype("int64")

    df["brand_is_null"] = df["brand_name"].astype(str).map(brand_is_null_label)

    # ---- internal map for later phases (pod-local scratch only) ----
    internal = df[[
        "item_id", "item_key", "product_key", "is_non_product",
        "category_level1_name", "category_level2_name", "category_level3_name", "category_key",
    ]].rename(columns={
        "category_level1_name": "category_l1",
        "category_level2_name": "category_l2",
        "category_level3_name": "category_l3",
    })
    for c in ("category_l1", "category_l2", "category_l3", "category_key"):
        internal[c] = internal[c].astype(str)
    pq.write_table(pa.Table.from_pandas(internal, preserve_index=False), f"{SCRATCH_DIR}/item_internal.parquet", compression="zstd")

    # ---- final items.parquet ----
    out = pd.DataFrame({
        "item_key": df["item_key"].astype("int64"),
        "product_key": df["product_key"].astype("int64"),
        "title": df["item_title"].astype(str),
        "category_l1": df["category_level1_name"].astype(str),
        "category_l2": df["category_level2_name"].astype(str),
        "category_l3": df["category_level3_name"].astype(str),
        "category_key": df["category_key"].astype(str),
        "brand_name": df["brand_name"].astype(str),
        "brand_is_null": df["brand_is_null"],
        "seller_key": df["seller_key"].astype("int64"),
        "is_non_product": df["is_non_product"],
    })
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), f"{OUT_DIR}/items.parquet", compression="zstd")
    print(f"wrote items.parquet rows={len(out)} ({time.time()-t0:.0f}s)", flush=True)

    # item_key_map / seller_key_map are identical to v1 (same seed, same
    # referenced-id domain) -- reuse the already-downloaded v1 copies as-is.
    import shutil as _shutil
    _shutil.copy(v1_key_map_path, f"{OUT_DIR}/item_key_map.parquet")
    _shutil.copy(v1_seller_map_path, f"{OUT_DIR}/seller_key_map.parquet")
    print(f"copied item_key_map.parquet / seller_key_map.parquet from v1 ({time.time()-t0:.0f}s)", flush=True)

    # ---- comparison counts vs v1 (items) ----
    v1_only_removed = int((non_product_v1 & ~non_product_v1_1).sum())
    v1_1_only_removed = int((~non_product_v1 & non_product_v1_1).sum())
    both_removed = int((non_product_v1 & non_product_v1_1).sum())

    # ---- purchase-label / click event counts affected, v1 vs v1.1 rule ----
    # recall_train.jsonl is still pod-local (phase 0/1 downloaded it and
    # raw/ isn't cleaned up until the whole pipeline finishes), so reuse it
    # directly rather than re-downloading.
    from whh.data.kuaisearch.common import RECALL_PATH
    raw_id_arr = df["item_id"].values
    v1_only_set = set(raw_id_arr[non_product_v1 & ~non_product_v1_1].tolist())
    v1_1_only_set = set(raw_id_arr[~non_product_v1 & non_product_v1_1].tolist())
    both_set = set(raw_id_arr[non_product_v1 & non_product_v1_1].tolist())

    event_counts = {
        "v1_only": {"purchase": 0, "click": 0},
        "v1_1_only": {"purchase": 0, "click": 0},
        "both": {"purchase": 0, "click": 0},
    }
    with open(RECALL_PATH, "r") as f:
        for line in f:
            d = json.loads(line)
            for etype, ids in (("click", d["clicked_item_ids"]), ("purchase", d["purchased_item_ids"])):
                for raw_id in ids:
                    if raw_id in v1_only_set:
                        event_counts["v1_only"][etype] += 1
                    elif raw_id in v1_1_only_set:
                        event_counts["v1_1_only"][etype] += 1
                    elif raw_id in both_set:
                        event_counts["both"][etype] += 1
    print(f"event counts affected by rule diff: {event_counts} ({time.time()-t0:.0f}s)", flush=True)

    stats = {
        "n_items_total": n,
        "n_non_product_v1": n_non_product_v1,
        "n_non_product_v1_1": n_non_product_v1_1,
        "removed_by_v1_only": v1_only_removed,
        "removed_by_v1_1_only": v1_1_only_removed,
        "removed_by_both": both_removed,
        "event_counts_affected": event_counts,
        "v1_1_branch_hits": v1_1_branch_hits,
        "v1_1_title_term_hits": v1_1_term_hits,
        "removed_titles_sample_v1_1": removed_samples_v1_1,
        "n_product_items": int(len(prod_idx) + len(singleton_idx)),
        "n_items_clustered_scope_clicked_or_purchased": int(len(prod_idx)),
        "n_items_singleton_impression_only": int(len(singleton_idx)),
        "before_guard_n_clusters_size_ge2": int(len(before_multi)),
        "before_guard_top10": before_top10_out,
        "after_guard_n_clusters_size_ge2": int(len(after_multi)),
        "after_guard_top10": after_top10_out,
        "n_cross_category_links": n_cross_links,
        "n_clusters_real": int(n_clusters_real),
        "n_product_key_values_total": int(global_cluster_counter),
        "wall_seconds": time.time() - t0,
    }
    os.makedirs(f"{OUT_DIR}/reports", exist_ok=True)
    with open(f"{OUT_DIR}/reports/items_stats_v11.json", "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, default=str)
    print(f"done items phase v1.1 ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
