"""Column names, split boundaries, and slice definitions for KuaiSearch build/v1.1.

Aligned with kuaisearch/build/v1.1/DATASHEET.md and the main-table 19,790
out-of-time purchase-session evaluation protocol:
  - Release root: ``$WHH_DATA_DIR/kuaisearch/build/v1.1/``
  - Test population: labels.parquet filtered by part == "test" & row_type == "purchase",
    deduplicated by session_id (19,790 distinct sessions; multi-purchase sessions take
    the union of purchase_item_key values; candidates come from sessions.parquet).
  - Slices: ALL, TRAP (n=3503 on test), and the 6 v1.1 target classes.
  - Statistics: 1,000x user_key-clustered bootstrap 95% CI (seed=0).
"""
from __future__ import annotations

from whh import config as whh_config

SEED = 20261221
BOOTSTRAP_SEED = 0
N_BOOTSTRAP = 1000

TRAIN = "train"
DEV = "dev"
TEST = "test"

ROW_TYPE_PURCHASE = "purchase"
ROW_TYPE_CLICK_ONLY = "click_only"

# Part split boundaries by time_index (kuaisearch/build/v1.1/DATASHEET.md).
TRAIN_CUTOFF = 1_546_477  # train < 1,546,477 (train_max = 1,546,476)
TEST_CUTOFF = 1_738_470   # dev in [1,546,477, 1,738,470); test >= 1,738,470

# Default release/output locations, resolved from the environment (see whh.config).
DEFAULT_V11_DIR = str(whh_config.data_path("kuaisearch", "build", "v1.1"))

DEFAULT_OUTPUT_DIR = str(whh_config.output_path("runs", "tifu_knn"))

DEFAULT_V7_TEST_RANKS = str(
    whh_config.output_path("runs", "v7_rich_kuaisearch", "v7_alwayson_test_ranks.jsonl")
)

# Frozen v1.1 population invariants (hard assertions on real data).
EXPECTED_TEST_PURCHASE_SESSIONS = 19_790
EXPECTED_DEV_PURCHASE_SESSIONS = 20_738
EXPECTED_TEST_TRAP_SESSIONS = 3_503

# Six v1.1 target classes in priority order (repurchase highest -> no_history lowest).
TARGET_CLASSES = (
    "repurchase",
    "reclick",
    "new_in_bought_category",
    "new_in_clicked_category",
    "new_category",
    "no_history",
)
TARGET_CLASS_PRIORITY = {cls: idx for idx, cls in enumerate(TARGET_CLASSES)}

ALL_SLICE = "ALL"
TRAP_SLICE = "TRAP"
REPORT_SLICES = (ALL_SLICE, TRAP_SLICE) + TARGET_CLASSES

EXPECTED_TEST_CLASS_COUNTS = {
    "repurchase": 505,
    "reclick": 1999,
    "new_in_bought_category": 1272,
    "new_in_clicked_category": 3006,
    "new_category": 11377,
    "no_history": 1631,
}

# sessions.parquet (2,574,949 rows in v1.1)
SESSIONS_COLS = (
    "session_id",
    "user_key",
    "time_index",
    "query",
    "candidates",       # list[int64], shuffled per session, order is meaningless
    "clicked",
    "purchased",
    "part",
    "release_split",
    "in_memory",
    "query_category",
    "query_category_text",
    "query_category_in_history",
)

# labels.parquet (1,326,224 rows in v1.1): one row per (session_id, purchased item),
# plus one row_type == "click_only" row per click-only session.
LABELS_COLS = (
    "session_id",
    "part",
    "in_memory",
    "release_split",
    "row_type",                   # "purchase" or "click_only"
    "purchase_item_key",
    "purchase_product_key",
    "candidate_index",            # meaningless as a rank; never used as a feature
    "n_candidates",
    "target_class_item",
    "target_class_product",
    "clicked_item_keys",
    "clicked_candidate_indices",
    "has_purchase",
    "has_click",
    "query_category_in_history",
)

# history.parquet (39,348,676 rows in v1.1): 200-most-recent prior events per labelled session
HISTORY_COLS = (
    "session_id",
    "event_rank",
    "type",          # click, purchase, query
    "item_key",
    "product_key",
    "time_index",
    "query",         # only set for type == "query"
)

# user_events.parquet (3,260,956 rows in v1.1): uncapped strictly-earlier click/purchase ground truth
USER_EVENTS_COLS = (
    "user_key",
    "session_id",
    "time_index",
    "part",
    "type",          # click, purchase
    "item_key",
    "product_key",
)

# items.parquet (16,026,370 rows in v1.1)
ITEMS_COLS = (
    "item_key",
    "product_key",
    "title",
    "category_l1",
    "category_l2",
    "category_l3",
    "category_key",
    "brand_name",
    "brand_is_null",
    "seller_key",
    "is_non_product",
)

# Columns never to be read as a feature, a tie-break key, or a rank. item_key /
# product_key / seller_key / user_key are random remaps; TIFU-KNN uses them
# only as dict keys, never as a numeric feature or sort key.
FORBIDDEN_AS_RANK = (
    "candidate_index",
    "display_position",
    "item_key",
    "product_key",
    "seller_key",
    "user_key",
    "raw_item_id",
    "raw_seller_id",
)
