"""Reference implementation: rebuild H_true / H_foreign for a counterfactual
pair from user_events.parquet (v1.1), matching exactly what pairs_builder.py
used to construct pairs_{group}_{part}.parquet.

History itself is not copied into the pairs files — only
(session_id, user_key, foreign_user_key) plus the derived hist_bucket /
h_true_len / h_foreign_len are stored. Call rebuild_foreign_history() (or
rebuild_true_history(), the same user_key case) with user_events.parquet
loaded once, to reconstruct the actual event sequence for scoring.

Usage:
    ue = load_user_events("user_events.parquet")
    h_true = rebuild_history(ue, pair.user_key, session_time_index)
    h_foreign = rebuild_foreign_history(ue, pair.foreign_user_key, session_time_index)
    # both are (item_key_array, product_key_array) in ascending time order,
    # length <= 200, matching history.parquet's convention.
"""
import numpy as np
import pandas as pd

HIST_CAP = 200


def load_user_events(path: str):
    """Load user_events.parquet and build a (user_key -> (start, end))
    index into the sorted (user_key, time_index) arrays. Returns a dict
    with the arrays and the index, to pass into rebuild_history()."""
    ue = pd.read_parquet(path)
    uk_arr = ue["user_key"].values
    ti_arr = ue["time_index"].values
    item_arr = ue["item_key"].values
    prod_arr = ue["product_key"].values
    n = len(ue)
    bounds = {}
    start = 0
    for i in range(1, n + 1):
        if i == n or uk_arr[i] != uk_arr[start]:
            bounds[uk_arr[start]] = (start, i)
            start = i
    return {"uk": uk_arr, "ti": ti_arr, "item": item_arr, "prod": prod_arr, "bounds": bounds}


def rebuild_history(ue_index: dict, user_key: str, cutoff_time_index: int):
    """The given user's events with time_index < cutoff_time_index, most
    recent HIST_CAP (200) kept, ascending time order. Works identically for
    H_true (user_key = the pair's own user_key) and H_foreign (user_key =
    the pair's foreign_user_key) — the cutoff is always the ORIGINAL
    session's time_index in both cases, never the other user's own
    session time."""
    b = ue_index["bounds"].get(user_key)
    if b is None:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    s, e = b
    ti = ue_index["ti"]
    cut = s + np.searchsorted(ti[s:e], cutoff_time_index, side="left")
    lo = max(s, cut - HIST_CAP)
    return ue_index["item"][lo:cut], ue_index["prod"][lo:cut]


# Alias: identical mechanics, kept as a distinct name per the pairs spec's
# explicit request for a rebuild_foreign_history() entry point.
def rebuild_foreign_history(ue_index: dict, foreign_user_key: str, session_time_index: int):
    return rebuild_history(ue_index, foreign_user_key, session_time_index)
