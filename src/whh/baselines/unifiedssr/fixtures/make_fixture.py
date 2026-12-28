"""Generate a tiny SYNTHETIC JDsearch-schema fixture for --smoke runs.

Not real data; must never be used to report a number. Matches the real
JDsearch build/v1 schema (same release `baselines/prodsearch` uses, see
`../unifiedssr/schema.py`), including the real files' "stringified
numpy array" encoding for list-valued columns, so --smoke exercises the
same string parser the real run uses.

Usage:
    python make_fixture.py /tmp/unifiedssr_fixture
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_USERS = 20
# Must stay comfortably above test_num_neg (99, both vendored parsers): since
# sequence.remap_item_ids now sizes product_vocab by the actual distinct item
# count (not the old inflated max(raw wid)+1), the vendored batch.py:neg_sampling
# rejection loop for Protocol A's test_neg=True path needs at least test_num_neg+1
# distinct items to even be solvable, or it spins forever.
N_ITEMS = 150
VOCAB_SIZE = 200
SESSIONS_PER_USER = 6
HISTORY_EVENTS_PER_SESSION = 8
CANDIDATES_PER_SESSION = 8


def _arr_str(values, dtype) -> str:
    """Mimics the real files' encoding: str(np.array(values, dtype=...))."""
    return str(np.array(values, dtype=dtype))


def make(out_dir: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    wids = [1000 + i for i in range(N_ITEMS)]
    items = pd.DataFrame(
        {
            "wid": wids,
            "name_terms": [
                _arr_str(rng.integers(1, VOCAB_SIZE, size=rng.integers(3, 8)), int) for _ in wids
            ],
            "brand_id": rng.integers(1, 20, size=N_ITEMS),
            "brand_terms": [
                _arr_str(rng.integers(1, VOCAB_SIZE, size=rng.integers(0, 2)), int) for _ in wids
            ],
            "cate_id_1": rng.integers(1, 10, size=N_ITEMS),
            "cate_id_2": rng.integers(1, 10, size=N_ITEMS),
            "cate_id_3": rng.integers(1, 10, size=N_ITEMS),
            "cate_id_4": rng.integers(1, 10, size=N_ITEMS),
            "cate_terms_1": [_arr_str(rng.integers(1, VOCAB_SIZE, size=1), int) for _ in wids],
            "cate_terms_2": [_arr_str(rng.integers(1, VOCAB_SIZE, size=1), int) for _ in wids],
            "cate_terms_3": [_arr_str([], int) for _ in wids],
            "cate_terms_4": [_arr_str([], int) for _ in wids],
            "shop_id": rng.integers(1, 5, size=N_ITEMS),
        }
    )

    user_keys = [f"user_{u}" for u in range(N_USERS)]
    user_hash_split = {}
    for i, u in enumerate(user_keys):
        if i < int(N_USERS * 0.7):
            user_hash_split[u] = "train"
        elif i < int(N_USERS * 0.85):
            user_hash_split[u] = "dev"
        else:
            user_hash_split[u] = "test"

    session_rows = []
    history_rows = []
    sid = 0
    for u in user_keys:
        for _ in range(SESSIONS_PER_USER):
            session_id = sid  # int64, matching the real build's own convention (schema.py/build.py)

            # history.parquet rows for this session: a handful of prior
            # events, ordered by event_rank; some query-bearing, some not
            # (only the query-bearing ones are used).
            n_hist = int(rng.integers(0, HISTORY_EVENTS_PER_SESSION + 1))
            for rank in range(n_hist):
                has_query = rng.random() < 0.7
                query_terms_str = (
                    _arr_str(rng.integers(1, VOCAB_SIZE, size=rng.integers(1, 4)), int)
                    if has_query
                    else None
                )
                history_rows.append(
                    {
                        "session_id": session_id,
                        "event_rank": rank,
                        "type": rng.choice(["purchase", "click", "cart", "follow"]),
                        "item_wid": int(rng.choice(wids)),
                        "query_terms": query_terms_str,
                        "rel_time": -(n_hist - rank) * 100,
                    }
                )

            candidates = list(rng.choice(wids, size=CANDIDATES_PER_SESSION, replace=False))
            labels = rng.choice(
                [0.0, 1.0, 2.0, 3.0], size=CANDIDATES_PER_SESSION, p=[0.6, 0.2, 0.1, 0.1]
            )
            if not (labels > 0).any():
                labels[0] = 3.0  # guarantee at least one positive per session
            purchased = (labels == 3.0).astype(float)
            clicked = (labels == 1.0).astype(float)
            carted = (labels == 2.0).astype(float)

            session_rows.append(
                {
                    "session_id": session_id,
                    "user_key": u,
                    "query_terms": _arr_str(rng.integers(1, VOCAB_SIZE, size=rng.integers(1, 4)), int),
                    "candidates": _arr_str(candidates, int),
                    "candidate_labels": _arr_str(labels, float),
                    "purchased": _arr_str(purchased, float),
                    "clicked": _arr_str(clicked, float),
                    "carted": _arr_str(carted, float),
                    "has_purchase": bool(purchased.any()),
                    "has_click": bool(clicked.any()),
                    "has_cart": bool(carted.any()),
                    "target_class": int(candidates[int(np.argmax(labels))]) if (labels == 3.0).any() else -1,
                    "history_cart_same_wid": 0,
                    "history_follow_same_wid": 0,
                    "user_hash_split": user_hash_split[u],
                    "release_split": "test",
                }
            )
            sid += 1

    sessions = pd.DataFrame(session_rows)
    history = pd.DataFrame(history_rows)

    items.to_parquet(out_dir / "items.parquet")
    history.to_parquet(out_dir / "history.parquet")
    sessions.to_parquet(out_dir / "sessions.parquet")

    (out_dir / "SYNTHETIC.txt").write_text(
        "This directory is a SYNTHETIC fixture generated by "
        "baselines/unifiedssr/fixtures/make_fixture.py. It matches the real "
        "JDsearch build/v1 schema, including the stringified-numpy-array "
        "column encoding, but contains no real data. Do not report numbers "
        "from it.\n"
    )


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/unifiedssr_fixture"))
