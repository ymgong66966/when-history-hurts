# JDsearch ingestion — DATASHEET

## Source

- github.com/rucliujn/JDsearch, `main` branch.
- Sample files downloaded to
  `$WHH_DATA_DIR/jdsearch/samples/`:
  - `user_behavior_data_sample.txt`
    sha256 `e4db3bf978387355ea2abc7e9be4e790d00b8927b31570d42a46d30723e3cdc8`
  - `product_meta_data_sample.txt`
    sha256 `c2b6296d604fd2af71df80652adfc2ab15bd51914dd000d37e702d511ba82eae`
- Full dataset (~173,831 users, ~12.9M items, ~26.7M interactions per the
  upstream README) is obtained separately via JD Cloud Disk; this code does
  not download it. Paths are CLI arguments to `jdsearch.build`, so the same
  parser runs unchanged once the full files land at
  `public-research/jdsearch/raw/`.

## License

The JDsearch dataset is licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(Attribution, NonCommercial, ShareAlike). This repository's own code is
Apache-2.0, matching the upstream repo, but that does **not** relicense the
data. Consequences:
- No commercial use of the data or of anything derived from it.
- Any redistribution of the data, or of a derivative dataset built from it
  (e.g. these Parquet tables), must carry the same CC BY-NC-SA 4.0 terms and
  attribution — it cannot be relicensed or folded into a differently
  licensed release.

## Splits

JDsearch carries no absolute timestamps, only, per user, a sequence of
relative intervals between consecutive behaviors (`history_time_list`).
There is therefore **no global out-of-time split across users** — only a
per-user ordering of "history → next query" exists within each row.

- **Primary split — release-as-is, per-user out-of-time.** Every row of the
  raw file already *is* one user's held-out test query together with the
  full history that preceded it; there is no separate train partition to
  recover from the file at this granularity. All sessions are marked
  `release_split = "test"`: a user's own history always strictly precedes
  that same user's own test query, which is the per-user analogue of an
  out-of-time split. There is no "earlier users train, later users test"
  split possible, since users have no shared global clock.
- **Supplementary split — `user_hash_split`.** Deterministic 80/10/10
  train/dev/test assignment by sha256 hash of `user_key`, for an
  out-of-user evaluation protocol (how well a model generalizes to unseen
  users, as opposed to unseen time). This is secondary to the release-as-is
  split above.

## Tables (counts below are on the GitHub sample; see "Source" for how the
full dataset will be ingested)

Parser: `jdsearch/parsing.py`. Target-class logic: `jdsearch/target_class.py`.
Build: `jdsearch/build.py`
(`python3 -m jdsearch.build --input-dir <dir> --output-dir <dir>`).

### `sessions.parquet` — 3 rows

One row per test query, i.e. one row per user (the JDsearch release format
is already one test sample per user).

| column | type | meaning |
| --- | --- | --- |
| `session_id` | int64 | row number in the source file |
| `user_key` | string | `"user_{session_id}"`, derived from line number |
| `query_terms` | list<int32> | anonymized term ids of the test query |
| `candidates` | list<int64> | candidate product `wid`s shown for the test query |
| `candidate_labels` | list<float32> | 0.0 none / 1.0 click / 2.0 cart / 3.0 purchase, aligned with `candidates` |
| `purchased` | list<int64> | candidate `wid`s with label 3.0 |
| `clicked` | list<int64> | candidate `wid`s with label 1.0 |
| `carted` | list<int64> | candidate `wid`s with label 2.0 |
| `has_purchase` | bool | `len(purchased) > 0` |
| `has_click` | bool | `len(clicked) > 0` |
| `has_cart` | bool | `len(carted) > 0` |
| `target_class` | list<string> | one of `no_history`/`repurchase`/`reclick`/`unknown_category`/`new_in_bought_category`/`new_in_clicked_category`/`new_category`, one entry per entry of `purchased` (see below) |
| `history_cart_same_wid` | list<bool> | per purchased wid, whether that same wid was ever carted in this user's history |
| `history_follow_same_wid` | list<bool> | per purchased wid, whether that same wid was ever followed in this user's history |
| `user_hash_split` | string | `train`/`dev`/`test`, supplementary split |
| `release_split` | string | always `"test"`, primary split (see Splits) |

On the 3-row sample, none of the test queries have a purchase-labeled
candidate (only clicks), so `purchased`, `target_class`,
`history_cart_same_wid` and `history_follow_same_wid` are empty lists for
all 3 sample rows. The classification logic itself is covered directly by
unit tests in `jdsearch/tests/test_target_class.py`, including cases drawn
from the README's own worked example, since the tiny sample has no purchase
events to exercise it end to end.

### `history.parquet` — 230 rows

| column | type | meaning |
| --- | --- | --- |
| `session_id` | int64 | FK to `sessions.session_id` |
| `event_rank` | int32 | 0-based chronological order within the user's history, as given in the source row |
| `type` | string | `purchase`/`click`/`cart`/`follow` (mapped from `ORD`/`CLICK`/`CART`/`FLW`) |
| `item_wid` | int64 | product id interacted with |
| `query_terms` | list<int32> | term ids of the query under which this interaction happened, or null if the source has `-1` (query-less behavior) |
| `rel_time` | int64 | cumulative sum of `history_time_list` up to this event; first event is 0. Units are whatever JD's original interval unit is — undocumented upstream, not independently verified here |

### `items.parquet` — 409 rows

| column | type | meaning |
| --- | --- | --- |
| `wid` | int64 | product id |
| `name_terms` | list<int32> | anonymized term ids of the product name |
| `brand_id` | int64 | brand id |
| `brand_terms` | list<int32> | anonymized term ids of the brand name |
| `cate_id_1..4` | int64 | category ids, level 1 (coarsest) to 4 (finest) |
| `cate_terms_1..4` | list<int32> | anonymized term ids of each category's name |
| `shop_id` | int64 | shop id |

Note: the upstream README states some products referenced in
`user_behavior_data.txt` (history items and candidates) are missing from
`product_meta_data.txt`. `target_class` records this as `unknown_category`
and the build prints a running count (`unknown_category_count` in the
stats dict returned by `jdsearch.build.run`); on the sample this count is 0
only because the sample happens to have no purchase events at all, not
because every wid has metadata.

## `target_class` definition

For each purchased `wid` (candidate with label 3.0), classified against
that same user's `ORD` (purchase) and `CLICK` history only — `CART` and
`FLW` history events never participate in this classification, and whether
the purchased wid itself was previously carted/followed is tracked
separately in `history_cart_same_wid` / `history_follow_same_wid` so it is
never mixed into the categories below:

1. `no_history` — the user has no `ORD` or `CLICK` events at all.
2. `repurchase` — the purchased wid itself was previously `ORD`'d.
3. `reclick` — the purchased wid itself was previously `CLICK`'d (and never
   `ORD`'d).
4. `unknown_category` — none of the above, and the purchased wid has no
   entry in `product_meta_data`, so its category can't be resolved.
5. `new_in_bought_category` — same category as some previously `ORD`'d
   item (different wid).
6. `new_in_clicked_category` — same category as some previously `CLICK`'d
   item (different wid, and not already in a bought category).
7. `new_category` — none of the above.

Category is `cate_id_3`, falling back to `cate_id_2` when `cate_id_3` is
empty/0; history items whose own metadata is missing are simply excluded
from the "bought categories" / "clicked categories" sets (they can't
confirm a category match either way).

## Cannot test

- **No language understanding.** Query terms, product names, brand names,
  and category names are all anonymized term ids, not real tokens — no
  tokenizer, embedding, or language model trained on real vocabulary can be
  validated against this data.
- **No cross-user out-of-time evaluation.** Only relative, per-user
  intervals exist (`history_time_list`), not absolute timestamps; any
  evaluation protocol that assumes a shared global clock across users (e.g.
  "train on everything before date X") cannot be built from this dataset.
- **No category-name-based analysis.** Category names (`cate_name_1..4`,
  stored as `cate_terms_1..4`) are anonymized term ids like everything
  else, so categories cannot be identified by name (e.g. there is no way to
  tell which category corresponds to "industrial parts" versus any other
  category — only opaque numeric ids are available).
