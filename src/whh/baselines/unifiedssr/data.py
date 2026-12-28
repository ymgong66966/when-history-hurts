"""Loader for JDsearch build/v1 (sessions/history/items parquet).

Same loading logic as `baselines/prodsearch/prodsearch/data.py` (kept as
a separate copy so this baseline package has no cross-package import),
confirmed against the real files on 2026-12-21: see `schema.py`.

`build_examples()` produces one `Example` per query-bearing session,
exactly like prodsearch's. `sequence.py` (this package) turns a list of
`Example`s into the per-session, per-step sequence records UnifiedSSR /
UnifiedSSR+'s vendored `batch.py` collate functions expect (`pid_list`,
`qry_list` or `qry_ids`, `length`, `flag`) -- see that module's
docstring for how a JDsearch session maps onto UnifiedSSR's "sequence of
(query, next product)" formulation, and ARMS.md section 1 for which
parts of that mapping are confirmed vs. this worker's own adaptation.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import (
    RELEASE_SPLIT_COLUMN,
    RELEASE_SPLIT_TEST_VALUE,
    REQUIRED_COLUMNS,
    STRINGIFIED_LIST_COLUMNS,
    USER_SPLIT_COLUMN,
)


def verify_sha256sums(data_dir: Path, sums_file: str = "SHA256SUMS") -> None:
    """Check every file listed in SHA256SUMS against what's on disk.

    Raises on any mismatch or missing file; raises FileNotFoundError if
    the sums file itself is absent (e.g. the synthetic fixture, which
    has none -- callers must pass verify=False for it explicitly).
    """
    sums_path = data_dir / sums_file
    if not sums_path.exists():
        raise FileNotFoundError(
            f"{sums_path} not found -- refusing to load unverified data. "
            "Pass verify=False explicitly if this is the synthetic fixture."
        )
    bad = []
    for line in sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition("  ")
        name = name.strip()
        target = data_dir / name
        if not target.exists():
            bad.append(f"{name}: missing")
            continue
        h = hashlib.sha256()
        with target.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            bad.append(f"{name}: sha256 mismatch")
    if bad:
        raise ValueError("SHA256SUMS check failed: " + "; ".join(bad))


def _check_columns(df: pd.DataFrame, table_name: str) -> None:
    required = REQUIRED_COLUMNS[table_name]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{table_name} is missing columns {missing} -- the real schema "
            "disagrees with schema.py's assumption."
        )


def _is_missing_scalar(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def parse_numpy_str_list(value, element_type: str = "int"):
    """Parses a stringified-numpy-array cell, e.g. "[63995226 60257419]"
    or "[1. 0. 0.]" (whitespace-separated, no commas -- NOT
    ast.literal_eval-able). Returns None for a missing scalar, [] for an
    explicit empty list. Raises on anything else that doesn't fit,
    including a numpy-truncated array (contains "...").
    """
    if element_type == "int":
        caster = lambda t: int(float(t))
    elif element_type == "float":
        caster = float
    else:
        raise ValueError(f"unknown element_type {element_type!r}, expected 'int' or 'float'")

    if _is_missing_scalar(value):
        return None

    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return [caster(v) for v in value]

    if not isinstance(value, str):
        raise TypeError(f"expected a string, list, or missing value; got {type(value)}: {value!r}")

    s = value.strip()
    if s in ("", "[]"):
        return []
    if not (s.startswith("[") and s.endswith("]")):
        raise ValueError(f"expected a bracketed numpy-array string, got {s!r}")
    inner = s[1:-1].strip()
    if not inner:
        return []
    if "..." in inner:
        raise ValueError(
            f"numpy array string looks truncated by numpy's own repr (contains '...'): {s!r}."
        )
    tokens = inner.split()
    try:
        return [caster(t) for t in tokens]
    except ValueError as e:
        raise ValueError(f"failed to parse token in array string {s!r}: {e}") from e


def _parse_list_columns(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    spec = STRINGIFIED_LIST_COLUMNS.get(table_name, {})
    for col, element_type in spec.items():
        if col not in df.columns:
            continue
        df[col] = df[col].map(lambda v: parse_numpy_str_list(v, element_type))
    return df


@dataclass
class JDsearchTables:
    sessions: pd.DataFrame
    history: pd.DataFrame
    items: pd.DataFrame


def load_tables(data_dir: Path, verify: bool = True) -> JDsearchTables:
    data_dir = Path(data_dir)
    if verify:
        verify_sha256sums(data_dir)
    sessions = pd.read_parquet(data_dir / "sessions.parquet")
    history = pd.read_parquet(data_dir / "history.parquet")
    items = pd.read_parquet(data_dir / "items.parquet")

    for name, df in (("sessions", sessions), ("history", history), ("items", items)):
        _check_columns(df, name)

    sessions = _parse_list_columns(sessions, "sessions")
    history = _parse_list_columns(history, "history")
    # items' stringified list columns (name_terms/brand_terms/cate_terms_1-4) are never
    # read by build_examples or anything downstream in this package -- parsing them into
    # one Python list object per cell, across a real-scale item catalog, is what drove host
    # RSS to 63GB and triggered the cgroup OOM kill during data construction. Keep the raw
    # dataframe (and its "wid" column, which IS required) but skip parsing those 6 columns.

    return JDsearchTables(sessions=sessions, history=history, items=items)


def user_split_groups(sessions: pd.DataFrame, seed: int = 0) -> dict[str, set]:
    """{"train": {...}, "dev": {...}, "test": {...}} user_key sets, read
    from `schema.USER_SPLIT_COLUMN`. Falls back to a deterministic
    80/10/10 hash split only if that column is absent (degenerate
    fixtures / unit tests); never for a real number.
    """
    if USER_SPLIT_COLUMN in sessions.columns:
        groups: dict[str, set] = {"train": set(), "dev": set(), "test": set()}
        for user_key, split in sessions[["user_key", USER_SPLIT_COLUMN]].drop_duplicates().itertuples(index=False):
            groups.setdefault(split, set()).add(user_key)
        return groups

    users = sorted(sessions["user_key"].unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(users))
    n = len(users)
    n_train = int(round(n * 0.8))
    n_dev = int(round(n * 0.1))
    return {
        "train": {users[i] for i in perm[:n_train]},
        "dev": {users[i] for i in perm[n_train : n_train + n_dev]},
        "test": {users[i] for i in perm[n_train + n_dev :]},
    }


@dataclass
class Example:
    session_id: str
    user_key: str
    query_terms: list[int]
    history_item_ids: list[int]  # chronological, oldest first, len <= history_limit
    history_query_terms: list[list[int]]  # same length/order as history_item_ids
    candidate_item_ids: list[int]
    labels: list[float]  # raw label scale (0.0/1.0/2.0/3.0), same order as candidate_item_ids


def build_examples(
    tables: JDsearchTables,
    history_limit: int = 50,
    release_split_only_test: bool = True,
) -> list[Example]:
    """One Example per sessions.parquet row with a non-empty query.

    History for a session is that session's own history.parquet rows
    (joined by session_id): rows with non-null query_terms (only
    query-bearing history is used, task spec: "只用带 query 的
    history"), sorted by event_rank ascending, most-recent
    `history_limit` kept, **oldest first** (unlike prodsearch's
    most-recent-first convention) -- UnifiedSSR's sequence models read
    history chronologically forward, ending at the session's own query
    (see `sequence.py`).
    """
    hist_by_session: dict = {
        sid: g.sort_values("event_rank") for sid, g in tables.history.groupby("session_id")
    }

    sessions = tables.sessions
    if release_split_only_test:
        sessions = sessions[sessions[RELEASE_SPLIT_COLUMN] == RELEASE_SPLIT_TEST_VALUE]

    examples: list[Example] = []
    for row in sessions.itertuples(index=False):
        query_terms = list(row.query_terms or [])
        if not query_terms:
            continue

        hist_df = hist_by_session.get(row.session_id)
        past_items: list[int] = []
        past_queries: list[list[int]] = []
        if hist_df is not None:
            query_bearing = hist_df[hist_df["query_terms"].map(bool)]
            items_oldest_first = list(query_bearing["item_wid"])
            queries_oldest_first = list(query_bearing["query_terms"])
            if history_limit and len(items_oldest_first) > history_limit:
                items_oldest_first = items_oldest_first[-history_limit:]
                queries_oldest_first = queries_oldest_first[-history_limit:]
            past_items = items_oldest_first
            past_queries = queries_oldest_first

        examples.append(
            Example(
                session_id=row.session_id,
                user_key=row.user_key,
                query_terms=query_terms,
                history_item_ids=past_items,
                history_query_terms=past_queries,
                candidate_item_ids=list(row.candidates or []),
                labels=list(row.candidate_labels or []),
            )
        )
    return examples


def is_positive(label: float, threshold: float = 0.0) -> bool:
    """label > 0: click (1.0), cart (2.0), or purchase (3.0) -- not
    purchase-only (confirmed by the benchmark for this release, see
    `baselines/prodsearch`'s ARMS.md section 3; same release, same rule).
    """
    return label > threshold


def session_positive_item(example: Example) -> int | None:
    """The single positive item this session's sequence step predicts
    (UnifiedSSR's formulation is next-*single*-item prediction, not
    ranking a labeled set): the highest-label candidate with label>0,
    ties broken by candidate order. Returns None if the session has no
    positive candidate (such sessions are not usable as a UnifiedSSR
    training/eval step; see `sequence.py`).
    """
    best_item, best_label = None, 0.0
    for item_id, label in zip(example.candidate_item_ids, example.labels):
        if is_positive(label) and label > best_label:
            best_item, best_label = item_id, label
    return best_item
