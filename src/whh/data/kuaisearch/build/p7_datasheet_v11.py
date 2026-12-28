"""v1.1 phase 7: aggregate stats, write DATASHEET.md and SHA256SUMS.

Pulls v1's final_summary.json / early_handoff.json from S3 for the
v1 -> v1.1 comparison tables.
"""
import json
import os
import subprocess
import sys
import time

import pandas as pd
import pyarrow.parquet as pq

from whh.data.kuaisearch.common import OUT_DIR, SCRATCH_DIR, EARLY_DIR, SHA256, sha256_file, SEED, TRAIN_MAX, DEV_MAX, artifact_v1_build_dir
from whh import config as whh_config


def load_json(path, default=None):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default if default is not None else {}


def main():
    t0 = time.time()
    reports_dir = f"{OUT_DIR}/reports"
    items_stats = load_json(f"{reports_dir}/items_stats_v11.json")
    sess_stats = load_json(f"{reports_dir}/sessions_labels_stats.json")
    checks = load_json(f"{reports_dir}/checks.json")
    early = load_json(f"{reports_dir}/early_handoff.json")
    agreement = load_json(f"{SCRATCH_DIR}/p4_agreement.json")

    # pull v1's summary for the changelog comparison
    v1_summary_path = f"{SCRATCH_DIR}/v1_final_summary.json"
    v1_items_stats_path = f"{SCRATCH_DIR}/v1_items_stats.json"
    whh_config.publish_artifact(f"{artifact_v1_build_dir()}reports/final_summary.json", v1_summary_path, check=True)
    whh_config.publish_artifact(f"{artifact_v1_build_dir()}reports/items_stats.json", v1_items_stats_path, check=True)
    v1_summary = load_json(v1_summary_path)
    v1_items_stats = load_json(v1_items_stats_path)

    labels = pd.read_parquet(f"{OUT_DIR}/labels.parquet")
    sessions = pd.read_parquet(f"{OUT_DIR}/sessions.parquet", columns=["session_id", "part", "in_memory", "release_split", "query_category"])

    sizes_part = sessions.groupby("part")["session_id"].count().to_dict()
    sizes_regime = sessions.groupby(["part", "in_memory"]).size().to_dict()

    n_qcat_empty = int(sessions["query_category"].isna().sum())
    qcat_empty_rate = n_qcat_empty / len(sessions)

    pur = labels[labels["row_type"] == "purchase"]
    class_item = pur.groupby(["part", "target_class_item"]).size().unstack(fill_value=0)
    class_product = pur.groupby(["part", "target_class_product"]).size().unstack(fill_value=0)
    qcat_hist_by_class = pur.groupby(["target_class_item", "query_category_in_history"]).size().unstack(fill_value=0)

    with open(f"{reports_dir}/final_summary.json", "w") as f:
        json.dump({
            "sizes_part": {str(k): int(v) for k, v in sizes_part.items()},
            "sizes_regime": {str(k): int(v) for k, v in sizes_regime.items()},
            "class_item_by_part": class_item.to_dict(),
            "class_product_by_part": class_product.to_dict(),
            "qcat_in_history_by_class": qcat_hist_by_class.to_dict(),
            "n_query_category_empty": n_qcat_empty,
            "query_category_empty_rate": qcat_empty_rate,
        }, f, ensure_ascii=False, indent=2, default=str)

    # v1 vs v1.1 target_class comparison (item + product level)
    v1_class_item = v1_summary.get("class_item_by_part", {})
    v1_class_product = v1_summary.get("class_product_by_part", {})

    # per-file row/column/size table
    file_table_rows = []
    for fname in ["sessions.parquet", "labels.parquet", "history.parquet", "items.parquet",
                  "item_key_map.parquet", "seller_key_map.parquet",
                  "embed_items_delta.parquet", "embed_items_dropped.parquet"]:
        path = f"{OUT_DIR}/{fname}"
        if not os.path.exists(path):
            continue
        pf = pq.ParquetFile(path)
        schema = pf.schema_arrow
        cols = ", ".join(f"{n}:{t}" for n, t in zip(schema.names, schema.types))
        size_bytes = os.path.getsize(path)
        file_table_rows.append(
            f"| {fname} | {pf.metadata.num_rows:,} | {cols} | {size_bytes:,} | zstd |"
        )
    file_table = "\n".join(file_table_rows)

    datasheet = f"""# KuaiSearch v1.1 — DATASHEET

v1.1 is a separate, additive release: v1 is untouched at build/v1/. This
build lives at build/v1.1/. phase 0-2 outputs (raw scan, item extraction)
are unchanged from v1; phase 3 onward were re-run with four Benchmark-
decided rule fixes (see "v1 -> v1.1 changes" below). item_key / seller_key
are byte-identical to v1 (same seed, same permutation, same referenced-id
domain) — item_key_map.parquet / seller_key_map.parquet are reused from v1
verbatim, not recomputed.

## Sources

| file | sha256 |
|---|---|
| recall_train.jsonl | {SHA256['recall_train.jsonl']} |
| items_train.jsonl | {SHA256['items_train.jsonl']} |
| users_train.jsonl | {SHA256['users_train.jsonl']} |

License: the GitHub README (github.com/benchen4395/KuaiSearch) badge is
marked CC BY 4.0; the Hugging Face dataset card's metadata says
`license: mit`. Both permit research use and attributed redistribution.
This dataset follows the stricter of the two, CC BY 4.0, with attribution,
pending the author's confirmation before any public release.

## Definitions (carried over from v1, unchanged unless noted below)

- **Keys.** `user_key` = first 16 hex chars of sha256("ks-v1:" + user_id).
  `item_key` / `seller_key`: unchanged from v1 (see above). Raw ids are
  never emitted in sessions/labels/history/items;
  `item_key_map.parquet` / `seller_key_map.parquet` exist only for joining
  raw-recall-derived quantities into item_key space — **raw_item_id /
  raw_seller_id must never be used as a feature**, since ids are assigned
  in file order and leak popularity.
- **History.** Same user's click/purchase/query events from *other*
  sessions with a strictly smaller time_index, same-session events
  excluded, capped at the 200 most recent.
- **Split.** By time_index: train < {TRAIN_MAX:,}, dev in
  [{TRAIN_MAX:,}, {DEV_MAX:,}), test >= {DEV_MAX:,}. `in_memory` = true for
  train sessions, and for dev/test sessions whose user has >=1 train
  session.
- **Candidates.** Shuffled per-session (seed {SEED} + session_id);
  `candidate_index` is meaningless as a display rank (see v1 DATASHEET for
  the position-uniformity finding that motivated this).
- **category_key (new in v1.1).** Unified category identifier used
  everywhere a "category" is needed — `query_category`,
  `query_category_text`, `query_category_in_history`, and both
  `target_class_item` / `target_class_product` — defined as L3 when L3 is
  present and not the literal string 'UNKNOWN', else L2. The literal value
  'UNKNOWN' never appears as a category anywhere downstream.
  `query_category` is empty (no candidates survive non-product filtering)
  for {n_qcat_empty:,} / {len(sessions):,} sessions ({qcat_empty_rate:.4%}).
- **Non-product rule v1.1** (replaces v1's rule; see "v1 -> v1.1 changes").
- **Product clusters v1.1** (replaces v1's; see "v1 -> v1.1 changes").
- **Labels.** Unchanged structurally from v1: one row per (session_id,
  purchased item), plus one row per click-only session.

## v1 -> v1.1 changes (Benchmark decision, after audit review; thresholds unchanged)

### 1. Non-product rule narrowed

v1's rule over-removed real products on review (Casio watches, Sony
cameras, diapers, fans, acrylic payment plaques). v1.1 drops an item only if:
- category_l1 in {{虚拟卡/会员/游戏, 运营商业务}} (v1 also included
  个性定制/设计服务, 教育培训/影音 — removed in v1.1);
- category_l2 == 运费补差 (exact match; new in v1.1);
- title contains 补差价 / 运费补差 / 邮费专用 / 邮费补拍 / 运费补拍 /
  拍下不发货 / 非实物 (v1's list also had 先用后付(alone) / 补运费 / 定金 /
  虚拟 / 专拍链接 / 补拍 / 差价 / 收款码 — removed in v1.1, these mostly
  matched real products);
- title contains both 0元下单 and (先用后付 or 专区) (new combo rule in v1.1).

v1's L2/L3 "收款二维码" substring rule is also dropped in v1.1.

Item-level comparison: v1 removed {v1_items_stats.get('n_non_product')}
items; v1.1 removes {items_stats.get('n_non_product_v1_1')}. Of those,
{items_stats.get('removed_by_both')} are removed by both rules,
{items_stats.get('removed_by_v1_only')} were removed only by v1 (now kept
as real products in v1.1), and {items_stats.get('removed_by_v1_1_only')}
are newly removed only by v1.1 (the L2 运费补差 / 非实物 / combo-0元下单
branches, which v1 didn't have).
v1.1 branch hits: {json.dumps(items_stats.get('v1_1_branch_hits'), ensure_ascii=False)}.
v1.1 title-term hits: {json.dumps(items_stats.get('v1_1_title_term_hits'), ensure_ascii=False)}.
20 sampled removed titles per v1.1 branch: see `reports/items_stats_v11.json`
-> `removed_titles_sample_v1_1`. Purchase-label and click event counts affected by the rule change
(v1-only / v1.1-only / both) are in `reports/items_stats_v11.json` ->
`event_counts_affected`.

### 2. Cluster model guard

Two items may only be linked by the clustering step if their sets of
digit-bearing alphanumeric tokens (regex `[a-z]*\\d+[a-z0-9]*` on the
lowercased, bracket-stripped title) are identical — on top of the
unchanged 0.80 Jaccard threshold. This separates different phone models
sharing a generic case description (e.g. vivo y52s vs oppo r17, 华为 p40
vs nova14pro) that the title 3-gram similarity alone couldn't tell apart.
Before the guard (0.80 Jaccard only, same v1.1 item population):
{items_stats.get('before_guard_n_clusters_size_ge2')} clusters of size>=2;
largest 10: see `reports/items_stats_v11.json` -> `before_guard_top10`.
After the guard (+ the cross-category merge in #3):
{items_stats.get('after_guard_n_clusters_size_ge2')} clusters of size>=2;
largest 10: see `reports/items_stats_v11.json` -> `after_guard_top10`.

### 3. Cross-category exact-same-title merge

Within the clicked-or-purchased scope, items with an identical normalized
title (len >= 12 chars) and the same category_l1 are linked even across
different L3s (subject to the same model guard) — this fixes cases like
the same product listed under different L3s, which previously caused a
missed product-level repurchase. {items_stats.get('n_cross_category_links')}
cross-category links were added.

### 4. Unified category_key

See the category_key definition above. v1 used raw L3 directly for
query_category / target_class, which could literally be 'UNKNOWN'; v1.1
never surfaces that literal value.

### target_class_item / target_class_product: v1 vs v1.1

v1 (by part): {json.dumps(v1_class_item, ensure_ascii=False)}
v1.1 (by part): {json.dumps(class_item.to_dict(), ensure_ascii=False, default=str)}

v1 product-level (by part): {json.dumps(v1_class_product, ensure_ascii=False)}
v1.1 product-level (by part): {json.dumps(class_product.to_dict(), ensure_ascii=False, default=str)}

### embed_items delta for Modeling

Modeling is already embedding v1's embed_items.parquet; v1.1 only changes
the non-product rule and clustering, not which sessions exist, so
`embed_items_delta.parquet` ({early.get('n_embed_items_delta', 'n/a')} rows)
holds the newly-added items (v1.1's embed_items minus v1's — mostly the
items v1 wrongly removed as non-product) and `embed_items_dropped.parquet`
({early.get('n_embed_items_dropped', 'n/a')} rows, item_key only) holds the
items v1 included that v1.1 newly removes (e.g. the new 非实物 / L2
运费补差 branches) — Modeling should drop these from its v1 embedding index.

## Funnel

{json.dumps({
    'sessions_total': sess_stats.get('n_sessions'),
    'items_total_referenced': items_stats.get('n_items_total'),
    'non_product_items_v1_1': items_stats.get('n_non_product_v1_1'),
    'non_product_items_v1': items_stats.get('n_non_product_v1'),
    'product_items': items_stats.get('n_product_items'),
    'items_clustered_scope_clicked_or_purchased': items_stats.get('n_items_clustered_scope_clicked_or_purchased'),
    'items_singleton_impression_only': items_stats.get('n_items_singleton_impression_only'),
    'product_clusters_real': items_stats.get('n_clusters_real'),
    'product_key_values_total': items_stats.get('n_product_key_values_total'),
    'sessions_with_history_rows': sess_stats.get('n_history_sessions'),
    'history_rows_total': sess_stats.get('n_history_rows'),
    'label_rows_total': sess_stats.get('n_label_rows'),
    'multi_purchase_sessions': sess_stats.get('n_multi_purchase_sessions'),
    'purchase_candidate_miss_count': checks.get('purchase_candidate_miss_count'),
    'query_category_empty_rate': qcat_empty_rate,
}, indent=2, ensure_ascii=False)}

## Sizes per part / regime / class

See `reports/final_summary.json` for the full breakdown.

## Checks

{json.dumps({
    'history_time_check': checks.get('history_time_check'),
    'purchase_candidate_miss_count': checks.get('purchase_candidate_miss_count'),
    'purchase_candidate_miss_rate': checks.get('purchase_candidate_miss_rate'),
    'no_raw_id_columns': checks.get('no_raw_id_columns'),
    'item_key_fixed_points': checks.get('item_key_fixed_points'),
    'split_boundaries': checks.get('split_boundaries'),
}, indent=2, ensure_ascii=False)}

## File inventory

| file | rows | columns:type | size (bytes, zstd) | compression |
|---|---|---|---|---|
{file_table}

Raw source JSONL files are kept only under `raw/` as provenance (and are
deleted from pod-local scratch after each build; they are not part of this
build's deliverable). All downstream consumers should read the Parquet
files above, never the raw JSONL.

## What this dataset cannot test

- No timestamps/dates, only an ordinal time_index.
- No within-session order; candidates are shuffled on release.
- No price.
- Brand is missing on roughly half of items.
- Consumer e-commerce platform; not representative of B2B/MRO search.
- Any MRO-like subset of this catalog is tiny.
- The 0.80 Jaccard threshold is fixed by instruction, not tuned against
  outcomes, in both v1 and v1.1.
"""

    with open(f"{OUT_DIR}/DATASHEET.md", "w") as f:
        f.write(datasheet)
    print(f"wrote DATASHEET.md ({time.time()-t0:.0f}s)", flush=True)

    files = [
        "sessions.parquet", "labels.parquet", "history.parquet", "items.parquet",
        "item_key_map.parquet", "seller_key_map.parquet",
        "embed_items_delta.parquet", "embed_items_dropped.parquet", "DATASHEET.md",
    ]
    with open(f"{OUT_DIR}/SHA256SUMS", "w") as f:
        for fname in files:
            path = f"{OUT_DIR}/{fname}"
            if os.path.exists(path):
                h = sha256_file(path)
                f.write(f"{h}  {fname}\n")
    print(f"wrote SHA256SUMS ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
