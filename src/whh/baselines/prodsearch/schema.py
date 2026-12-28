"""JDsearch build/v1 schema, CONFIRMED against the real parquet files on
2026-12-21 (the coordinator `head`-ed them on the data pod at /tmp/jd).
This replaces the earlier possible/unconfirmed guesses this loader
shipped with before any real data was available.

Two important real-data quirks this module exists to document (see
`data.py`'s parser for the actual code):

1. The list-valued columns below (`query_terms`, `candidates`,
   `candidate_labels` in sessions; `query_terms` in history;
   `name_terms`/`brand_terms`/`cate_terms_*` in items) are stored as
   **stringified numpy arrays**, e.g. `"[63995226 60257419]"` or
   `"[1. 0. 0.]"` -- the output of `str(np.array(...))`, which is
   whitespace-separated with no commas. `ast.literal_eval` does NOT
   parse this (it expects comma-separated Python list syntax); `data.py`
   has a dedicated whitespace-splitting parser for it instead.
2. `history.parquet` is keyed by `session_id`, not by user. A session's
   history is already the correct, pre-sliced window of prior events
   for that session (ordered by `event_rank`) -- there is no separate
   cross-session, cross-user time join to do; see `data.py`'s
   `build_examples()`.
"""
from __future__ import annotations

# Confirmed (2026-12-21): the task spec's history cap, applied on top
# of the already-session-scoped history.parquet rows.
RELEASE_HISTORY_LIMIT = 50

# sessions.parquet, confirmed columns this loader reads. Present but
# NOT read (out of scope for this baseline, or purchase-row-only
# stratification not to be used as the positive definition):
# purchased, clicked, carted (per-candidate boolean arrays, redundant
# with candidate_labels), has_purchase, has_click, has_cart
# (session-level booleans), target_class (purchase-row-only
# stratification -- must not be used to define positives),
# history_cart_same_wid, history_follow_same_wid (engineered features,
# not part of this baseline).
SESSIONS_COLUMNS = {
    "session_id": "str/int, unique session id; joins history.parquet",
    "user_key": "str/int, user id",
    "query_terms": "stringified numpy int array, e.g. '[63995226 60257419]' -- anonymized term ids",
    "candidates": "stringified numpy int array of wids -- the query's candidate set",
    "candidate_labels": "stringified numpy float array, e.g. '[1. 0. 0.]' -- one label per "
                         "`candidates` entry, same order; 0.0/1.0/2.0/3.0 -- see LABEL_SCALE",
    "user_hash_split": "str, one of 'train'/'dev'/'test' -- user-level split for the "
                        "out_of_user supplementary eval",
    "release_split": "str, 'test' for this build's rows -- filters the 'full' eval set",
}

# Confirmed: label>0 means click, cart, OR purchase -- not
# purchase-only. `target_class` is a separate, purchase-row-only
# stratification field and must NOT be used to define positives.
LABEL_SCALE = {
    "none": 0.0,
    "click": 1.0,
    "cart": 2.0,
    "purchase": 3.0,
}

# history.parquet, confirmed columns. Keyed by session_id, NOT by
# user -- a session's history rows are that session's own, already
# correctly time-ordered, pre-query event window (see module docstring
# point 2). "query-bearing" events (query_terms is not null) are the
# only ones used, per the task spec's "只用带 query 的 history"; event
# ordering/recency is `event_rank` (and `rel_time`), both strictly
# within the same session_id.
HISTORY_COLUMNS = {
    "session_id": "str/int, joins sessions.session_id",
    "event_rank": "int, ordering of this event within its session (ascending = more recent)",
    "type": "str, one of purchase/click/cart/follow",
    "item_wid": "int, the item this history event is about; joins items.wid",
    "query_terms": "stringified numpy int array, OR null/None if this event has no associated "
                   "query (such events are excluded: 只用带 query 的 history)",
    "rel_time": "numeric, time of this event relative to the session's query",
}

# items.parquet, confirmed columns. Only name_terms is the item's model
# representation (商品表示 = name_terms 平均); brand_terms/cate_terms_1..4
# are additional term ids attached to the item, used only to build
# word2vec training sentences (a richer vocabulary signal), never as
# part of the item's representation fed into ZAM/TEM. brand_id,
# cate_id_1..4, shop_id are plain categorical ids (not term lists) and
# are not used by this baseline.
ITEMS_COLUMNS = {
    "wid": "int, unique item id; joins sessions.candidates / history.item_wid",
    "name_terms": "stringified numpy int array -- THE item representation (mean of these)",
    "brand_terms": "stringified numpy int array (possibly empty) -- vocab-building only",
    "cate_terms_1": "stringified numpy int array (possibly empty) -- vocab-building only",
    "cate_terms_2": "stringified numpy int array (possibly empty) -- vocab-building only",
    "cate_terms_3": "stringified numpy int array (possibly empty) -- vocab-building only",
    "cate_terms_4": "stringified numpy int array (possibly empty) -- vocab-building only",
}

# Columns in items.parquet that exist but are not term lists and are
# not read by this loader (plain categorical ids).
ITEMS_NON_TERM_COLUMNS = ("brand_id", "cate_id_1", "cate_id_2", "cate_id_3", "cate_id_4", "shop_id")

REQUIRED_COLUMNS = {
    "sessions": tuple(SESSIONS_COLUMNS),
    "history": tuple(HISTORY_COLUMNS),
    "items": tuple(ITEMS_COLUMNS),
}

# List-valued columns that are stored as stringified numpy arrays and
# must be parsed by data.py's parser before use. Maps table -> {column:
# element caster}. "int" casters go through float() first (some wid/
# term-id columns get stringified from a float numpy array, e.g.
# "[63995226.]"), "float" casters do not.
STRINGIFIED_LIST_COLUMNS = {
    "sessions": {
        "query_terms": "int",
        "candidates": "int",
        "candidate_labels": "float",
    },
    "history": {
        "query_terms": "int",  # nullable: None/NaN means "no query" for this event
    },
    "items": {
        "name_terms": "int",
        "brand_terms": "int",
        "cate_terms_1": "int",
        "cate_terms_2": "int",
        "cate_terms_3": "int",
        "cate_terms_4": "int",
    },
}

USER_SPLIT_COLUMN = "user_hash_split"
USER_SPLIT_VALUES = ("train", "dev", "test")

RELEASE_SPLIT_COLUMN = "release_split"
RELEASE_SPLIT_TEST_VALUE = "test"
