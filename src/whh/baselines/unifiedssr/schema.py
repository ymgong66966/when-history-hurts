"""JDsearch build/v1 schema -- same release as `baselines/prodsearch`
(the memory+popularity / ZAM+TEM baseline in this project), confirmed
2026-12-21 off the real parquet files on the data pod. See
`baselines/prodsearch/prodsearch/schema.py` for the original
confirmation note; this module carries the same facts so this baseline
does not depend on importing across baseline packages.

Two real-data quirks (see `data.py`'s parser for the actual code):

1. List-valued columns (`query_terms`, `candidates`, `candidate_labels`
   in sessions; `query_terms` in history) are stored as **stringified
   numpy arrays**, e.g. `"[63995226 60257419]"` or `"[1. 0. 0.]"` --
   `str(np.array(...))`, whitespace-separated, no commas.
   `ast.literal_eval` does NOT parse this.
2. `history.parquet` is keyed by `session_id`, not by user. A
   session's history is already the correct, pre-sliced window of
   prior events for that session (ordered by `event_rank`).
"""
from __future__ import annotations

# Confirmed (2026-12-21): the task spec's history cap.
RELEASE_HISTORY_LIMIT = 50

SESSIONS_COLUMNS = {
    "session_id": "str/int, unique session id; joins history.parquet",
    "user_key": "str/int, user id",
    "query_terms": "stringified numpy int array -- anonymized term ids",
    "candidates": "stringified numpy int array of wids -- the query's candidate set",
    "candidate_labels": "stringified numpy float array, one label per `candidates` entry, "
                         "same order; 0.0/1.0/2.0/3.0 -- see LABEL_SCALE",
    "user_hash_split": "str, one of 'train'/'dev'/'test' -- user-level split for out_of_user eval",
    "release_split": "str, 'test' for this build's rows -- filters the 'full' eval set",
}

LABEL_SCALE = {
    "none": 0.0,
    "click": 1.0,
    "cart": 2.0,
    "purchase": 3.0,
}

HISTORY_COLUMNS = {
    "session_id": "str/int, joins sessions.session_id",
    "event_rank": "int, ordering of this event within its session (ascending = more recent)",
    "type": "str, one of purchase/click/cart/follow",
    "item_wid": "int, the item this history event is about; joins items.wid",
    "query_terms": "stringified numpy int array, OR null/None if this event has no associated query",
    "rel_time": "numeric, time of this event relative to the session's query",
}

ITEMS_COLUMNS = {
    "wid": "int, unique item id; joins sessions.candidates / history.item_wid",
    "name_terms": "stringified numpy int array -- the item representation (mean of these)",
    "brand_terms": "stringified numpy int array (possibly empty) -- vocab-building only",
    "cate_terms_1": "stringified numpy int array (possibly empty) -- vocab-building only",
    "cate_terms_2": "stringified numpy int array (possibly empty) -- vocab-building only",
    "cate_terms_3": "stringified numpy int array (possibly empty) -- vocab-building only",
    "cate_terms_4": "stringified numpy int array (possibly empty) -- vocab-building only",
}

ITEMS_NON_TERM_COLUMNS = ("brand_id", "cate_id_1", "cate_id_2", "cate_id_3", "cate_id_4", "shop_id")

REQUIRED_COLUMNS = {
    "sessions": tuple(SESSIONS_COLUMNS),
    "history": tuple(HISTORY_COLUMNS),
    "items": tuple(ITEMS_COLUMNS),
}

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
