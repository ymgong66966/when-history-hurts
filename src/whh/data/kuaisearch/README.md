# KuaiSearch v1 dataset build — moved to cluster

The local laptop build was stopped by owner decision (no heavy compute on the
laptop). The build moves to a cluster CPU pod and will read and write only
under `/s3-data/public-paper/` — not under
`$WHH_DATA_DIR/kuaisearch/`, which is the local
staging path used below.

## What's here

- `common.py` — shared constants (seed, split boundaries, non-product rule
  terms, key/normalization helpers).
- `build/p1_scan_sessions.py` — phase 1: streams `recall_train.jsonl` once,
  builds a per-session table and a bitmap of every item id referenced by any
  session (impressed/clicked/purchased). Completed locally; ran in ~65s,
  2,574,949 sessions, 16,026,370 distinct referenced item ids.
- `build/p2_extract_items.py` — phase 2: streams `items_train.jsonl` (7.8GB)
  once, keeping only the 16,026,370 referenced items without ever loading the
  file whole. Completed locally; ran in ~137s, all referenced ids found (zero
  missing).
- `build/p3_items.py` — phase 3: non-product flagging, product clustering
  (MinHash + LSH banding, 128 hash functions, seed 20261221, verified by exact
  3-gram Jaccard >= 0.80, capped at 500 per cluster), item_key/seller_key as a
  seeded permutation over referenced raw ids, and the final `items.parquet`.
  Was mid-run (non-product flagging finished: 55,303 / 16,026,370 items
  flagged non-product; had started the clustering pass over the remaining
  15,971,067 product items) when stopped. Not completed — killed by owner
  instruction before producing output.

Phases not yet written: sessions.parquet construction (candidate shuffling,
query_category / query_category_text, part/split assignment), the per-user
chronological history build (history.parquet), labels.parquet (one row per
(session_id, purchased item) plus click-only rows, per the Modeling interface
addendum), the assertion checks, and DATASHEET.md / SHA256SUMS.

## Spec changes agreed before the stop (apply these on the cluster build)

1. Modeling addendum: `labels.parquet` is one row per (session_id, purchased
   item), not one per session (columns: purchase_item_key,
   purchase_product_key, candidate_index, n_candidates, both class columns).
   Click-only sessions get a separate row (clicked_item_keys +
   their candidate_index list). `history.parquet` stays as originally
   specified (every session with a purchase or a click). No raw-id remap
   file is written — the item_key permutation is reproducible from seed
   20261221 if it ever needs regenerating.
2. Benchmark's position-uniformity check
   (`work/c2-kuaisearch/position_check.json`) showed the released
   `impressed_item_ids` order carries no display signal (purchased/clicked
   item position is uniform, not front- or back-loaded beyond a small, likely
   incidental, first/last bump). So: candidates are shuffled per-session with
   a seeded RNG (seed 20261221 + a hash of session_id) before being written;
   `display_position` is renamed `candidate_index` and documented as
   meaningless as a rank; `query_category` is the majority L3 over **all**
   candidates in the session (ties broken by smallest L3 name), not just the
   first 5; and a label-free `query_category_text` is added — the L3 (among
   the session's candidate L3s) whose category name (L1+L2+L3 joined) shares
   the most character bigrams with the query text, ties broken by name. The
   agreement rate between `query_category` and `query_category_text` should
   be reported.

All other definitions (keys, history rule, split boundaries, non-product
rule, clustering threshold of 0.80, target-class logic) are unchanged from
the original task spec.
