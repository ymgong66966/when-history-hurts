"""Generate a tiny SYNTHETIC KuaiSearch build/v1.1-schema fixture for
--smoke runs.

This is not real data and must never be used to report a number. It
exists only so kuaisearch_cli.py's code path can be exercised end to
end without S3 access or a GPU. Matches the real schema confirmed
2026-12-22 (see kuaisearch_data.py's module docstring): sessions.parquet
(session_id, user_key, time_index, query, candidates, clicked,
purchased, part), labels.parquet (session_id, part, row_type,
purchase_item_key, clicked_item_keys), history.parquet (session_id,
event_rank, type, item_key, time_index, query), items.parquet
(item_key, title, category_l1/l2/l3).

Query/title text uses plain ASCII tokens (not Chinese) -- jieba
tokenizes ASCII as whole words, which is fine for exercising the code
path; nothing here is meant to resemble real KuaiSearch content.

Usage:
    python make_kuaisearch_fixture.py /tmp/kuaisearch_fixture
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_USERS = 20
N_ITEMS = 60
VOCAB_WORDS = [f"word{i}" for i in range(40)]
SESSIONS_PER_USER = 10
CANDIDATES_PER_SESSION = 8


def _text(rng, n_words) -> str:
    return " ".join(rng.choice(VOCAB_WORDS, size=n_words))


def make(out_dir: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    item_keys = list(range(1000, 1000 + N_ITEMS))
    items = pd.DataFrame(
        {
            "item_key": item_keys,
            "product_key": item_keys,
            "title": [_text(rng, rng.integers(2, 6)) for _ in item_keys],
            "category_l1": [_text(rng, 1) for _ in item_keys],
            "category_l2": [_text(rng, 1) for _ in item_keys],
            "category_l3": [_text(rng, 1) for _ in item_keys],
        }
    )

    user_keys = [f"user_{u}" for u in range(N_USERS)]

    session_rows, history_rows, label_rows = [], [], []
    sid = 0
    time_index = 0
    for u in user_keys:
        for _ in range(SESSIONS_PER_USER):
            session_id = sid
            # a few prior click/purchase/query events for this session's history window
            n_hist = int(rng.integers(0, 6))
            for rank in range(n_hist):
                etype = rng.choice(["click", "purchase", "query"])
                history_rows.append(
                    {
                        "session_id": session_id,
                        "event_rank": rank,
                        "type": etype,
                        "item_key": int(rng.choice(item_keys)) if etype != "query" else None,
                        "time_index": time_index - (n_hist - rank) * 10,
                        "query": _text(rng, 2) if etype == "query" else None,
                    }
                )

            candidates = list(rng.choice(item_keys, size=CANDIDATES_PER_SESSION, replace=False))
            purchased_idx = int(rng.integers(0, CANDIDATES_PER_SESSION)) if rng.random() < 0.5 else None
            clicked_idx = [i for i in range(CANDIDATES_PER_SESSION) if rng.random() < 0.3]

            part = "test" if sid % 5 == 0 else "train"  # ~20% held out as test

            session_rows.append(
                {
                    "session_id": session_id,
                    "user_key": u,
                    "time_index": time_index,
                    "query": _text(rng, rng.integers(1, 4)),
                    "candidates": [int(c) for c in candidates],
                    "clicked": [int(candidates[i]) for i in clicked_idx],
                    "purchased": [int(candidates[purchased_idx])] if purchased_idx is not None else [],
                    "part": part,
                }
            )

            if purchased_idx is not None:
                label_rows.append(
                    {
                        "session_id": session_id,
                        "part": part,
                        "row_type": "purchase",
                        "purchase_item_key": int(candidates[purchased_idx]),
                        "clicked_item_keys": [int(candidates[i]) for i in clicked_idx],
                    }
                )
            else:
                label_rows.append(
                    {
                        "session_id": session_id,
                        "part": part,
                        "row_type": "click_only",
                        "purchase_item_key": None,
                        "clicked_item_keys": [int(candidates[i]) for i in clicked_idx],
                    }
                )

            sid += 1
            time_index += 100

    sessions = pd.DataFrame(session_rows)
    history = pd.DataFrame(history_rows)
    labels = pd.DataFrame(label_rows)

    items.to_parquet(out_dir / "items.parquet")
    history.to_parquet(out_dir / "history.parquet")
    sessions.to_parquet(out_dir / "sessions.parquet")
    labels.to_parquet(out_dir / "labels.parquet")

    (out_dir / "SYNTHETIC.txt").write_text(
        "This directory is a SYNTHETIC fixture generated by "
        "baselines/prodsearch/fixtures/make_kuaisearch_fixture.py. It matches "
        "the KuaiSearch build/v1.1 schema confirmed on 2026-12-22, but "
        "contains no real data. Do not report numbers from it.\n"
    )


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/kuaisearch_fixture"))
