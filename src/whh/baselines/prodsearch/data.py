"""Loader for JDsearch build/v1 (sessions/history/items parquet).

Schema is confirmed against the real files as of 2026-12-21; see
`schema.py` for column documentation and the two real-data quirks
(stringified-numpy-array columns, session-keyed history) this module
handles.

Two evaluation sets (confirmed, ARMS.md section 2):
  - "full" (primary, comparable to the published MAI/TEM numbers):
    sessions with `release_split == "test"` (confirmed to be the whole
    build, i.e. "即全量"), further restricted by `evaluate.py` to
    sessions with >=1 label>0 candidate.
  - "out_of_user" (supplementary): train only on sessions whose
    `user_hash_split == "train"`, evaluate on sessions whose
    `user_hash_split` is `dev` or `test`. See `user_split_groups()`.

Only sessions whose query_terms is non-empty are used (the task spec:
"只用带 query 的 history" -- a session with no query cannot be scored the
same way as one with a query).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .schema import (
    RELEASE_SPLIT_COLUMN,
    RELEASE_SPLIT_TEST_VALUE,
    REQUIRED_COLUMNS,
    STRINGIFIED_LIST_COLUMNS,
    USER_SPLIT_COLUMN,
)


def verify_sha256sums(data_dir: Path, sums_file: str = "SHA256SUMS") -> None:
    """Check every file listed in SHA256SUMS against what's on disk.

    Raises ValueError on any mismatch or missing file. No-ops with a
    clear message if the sums file itself is absent (e.g. on the
    synthetic fixture, which has no SHA256SUMS).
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
            "disagrees with schema.py's assumption; update schema.py and "
            "REQUIRED_COLUMNS to match the actual parquet file."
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
    or "[1. 0. 0.]" (numpy's `str(array)`: whitespace-separated, no
    commas -- `ast.literal_eval` does NOT parse this format).

    Returns None if `value` is itself missing (None/NaN) -- used by
    history.query_terms, where a missing value means "this event has
    no associated query". Returns [] for an explicit empty-list string
    ("[]"). Already-list-like values (e.g. if a future parquet write
    stores a real list column instead of a stringified one) are passed
    through with just the element cast applied, so this function is
    idempotent and safe to call speculatively.

    Raises ValueError on anything that doesn't fit the expected
    bracketed, whitespace-separated numeric format, including a
    numpy-truncated array (contains "..."), rather than silently
    returning a wrong or partial list.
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
            f"numpy array string looks truncated by numpy's own repr (contains '...'): {s!r}. "
            "This parser cannot recover the missing elements -- re-export without truncation "
            "(e.g. via np.array2string(arr, threshold=arr.size) or np.savetxt)."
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


ITEM_TERM_COLUMNS = ("name_terms", "brand_terms", "cate_terms_1", "cate_terms_2", "cate_terms_3", "cate_terms_4")


@dataclass
class JDsearchTables:
    sessions: pd.DataFrame
    history: pd.DataFrame
    items: pd.DataFrame
    term_vocab_size: int = field(init=False)

    def __post_init__(self) -> None:
        for name, df in (
            ("sessions", self.sessions),
            ("history", self.history),
            ("items", self.items),
        ):
            _check_columns(df, name)
        max_term = 0

        def update_max(terms) -> None:
            nonlocal max_term
            if terms:
                max_term = max(max_term, max(terms))

        for col in ITEM_TERM_COLUMNS:
            if col in self.items.columns:
                for terms in self.items[col]:
                    update_max(terms)
        for terms in self.sessions["query_terms"]:
            update_max(terms)
        if "query_terms" in self.history.columns:
            for terms in self.history["query_terms"]:
                update_max(terms)
        # Raw term ids are a sparse hash space (confirmed on real data:
        # max id ~99,999,789), NOT a contiguous 0..N-1 range -- this is
        # only the raw max+1, deliberately NOT what a dense embedding
        # table should be sized to. See `remap_term_ids`, which must run
        # before anything builds an embedding table, and which replaces
        # this value with the actual distinct-term count (confirmed on
        # real data: 424,517 -- three orders of magnitude smaller).
        self.term_vocab_size = max_term + 1


def remap_term_ids(tables: JDsearchTables) -> JDsearchTables:
    """Continuous 1..V remap of every term id used anywhere (item
    name/brand/category terms, session and history query_terms),
    reserving 0 strictly for padding (`model.py` uses `padding_idx=0`),
    mutating `tables` in place and updating `tables.term_vocab_size` to
    `V + 1` (the embedding table row count including row 0).
    """
    distinct: set[int] = set()
    for col in ITEM_TERM_COLUMNS:
        if col in tables.items.columns:
            for terms in tables.items[col]:
                if terms:
                    distinct.update(terms)
    for terms in tables.sessions["query_terms"]:
        if terms:
            distinct.update(terms)
    if "query_terms" in tables.history.columns:
        for terms in tables.history["query_terms"]:
            if terms:
                distinct.update(terms)

    old_to_new = {old: new for new, old in enumerate(sorted(distinct), start=1)}
    if old_to_new:
        assert min(old_to_new.values()) == 1, "remap_term_ids must reserve 0 strictly for padding"

    def remap(terms):
        if not terms:
            return terms
        return [old_to_new[t] for t in terms]

    for col in ITEM_TERM_COLUMNS:
        if col in tables.items.columns:
            tables.items[col] = tables.items[col].map(remap)
    tables.sessions["query_terms"] = tables.sessions["query_terms"].map(remap)
    if "query_terms" in tables.history.columns:
        tables.history["query_terms"] = tables.history["query_terms"].map(remap)

    tables.term_vocab_size = len(old_to_new) + 1
    return tables


def load_tables(data_dir: Path, verify: bool = True) -> JDsearchTables:
    data_dir = Path(data_dir)
    if verify:
        verify_sha256sums(data_dir)
    sessions = pd.read_parquet(data_dir / "sessions.parquet")
    history = pd.read_parquet(data_dir / "history.parquet")
    items = pd.read_parquet(data_dir / "items.parquet")

    sessions = _parse_list_columns(sessions, "sessions")
    history = _parse_list_columns(history, "history")
    items = _parse_list_columns(items, "items")

    return JDsearchTables(sessions=sessions, history=history, items=items)


def item_representation_terms(items_row: pd.Series) -> list[int]:
    """The item's model representation: its name_terms only (confirmed:
    商品表示 = name_terms 平均). Does NOT include brand/category terms --
    those are vocab-building-only, see `item_vocab_terms`.
    """
    return list(items_row["name_terms"] or [])


def item_vocab_terms(items_row: pd.Series) -> list[int]:
    """All term ids attached to an item (name + brand + category), used
    only to build word2vec training sentences -- never as the item's
    representation fed into ZAM/TEM (see `item_representation_terms`).
    """
    out: list[int] = list(items_row["name_terms"] or [])
    for col in ("brand_terms", "cate_terms_1", "cate_terms_2", "cate_terms_3", "cate_terms_4"):
        if col in items_row and items_row[col]:
            out.extend(items_row[col])
    return out



def user_split_groups(sessions: pd.DataFrame, seed: int = 0) -> dict[str, set]:
    """Returns {"train": {...}, "dev": {...}, "test": {...}} user_key
    sets for the out-of-user supplementary eval, read from
    `schema.USER_SPLIT_COLUMN` ("user_hash_split", confirmed).

    Falls back to a deterministic 80/10/10 hash-based split over
    user_key only if that column is absent -- this exists solely so
    degenerate/older fixtures and unit tests can exercise the
    out-of-user code path; it must NOT be used to produce a real
    number (the real sessions.parquet always has user_hash_split).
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
    history_item_ids: list[int]  # most recent first, len <= history_limit
    candidate_item_ids: list[int]
    labels: list[float]  # raw label scale (0.0/1.0/2.0/3.0), same order as candidate_item_ids
    # 0-based position in sessions.parquet (header excluded) -- build.py's
    # own row numbering of the full release, NOT this dataclass's
    # `session_id`. Used only for the rank-export's "session_id" column
    # (Benchmark's requested schema keys on that row number, not on the
    # sessions.parquet `session_id` string column).
    row_index: int = -1


def build_examples(
    tables: JDsearchTables,
    history_limit: int = 50,
    release_split_only_test: bool = True,
) -> list[Example]:
    """One Example per sessions.parquet row with a non-empty query.

    History for a session is that session's own history.parquet rows
    (joined by session_id, NOT by user/time -- the release already
    pre-slices each session's history window): rows with a non-null
    query_terms (只用带 query 的 history), sorted by event_rank ascending
    (strictly earlier within the same session), most-recent `history_limit`
    kept, most-recent-first.

    If `release_split_only_test` (default True), only sessions.parquet
    rows with `release_split == "test"` are used -- confirmed to be the
    "full" eval set's definition (and, per the benchmark, the entirety
    of this build: "即全量").
    """
    hist_by_session: dict = {
        sid: g.sort_values("event_rank") for sid, g in tables.history.groupby("session_id")
    }

    sessions = tables.sessions
    if release_split_only_test:
        sessions = sessions[sessions[RELEASE_SPLIT_COLUMN] == RELEASE_SPLIT_TEST_VALUE]

    examples: list[Example] = []
    for row in sessions.itertuples(index=True):
        # `row.Index` is the pandas label pandas kept from the unfiltered
        # `tables.sessions` read (pd.read_parquet gives a plain 0..N-1
        # RangeIndex in file order; boolean filtering above preserves the
        # original labels on the surviving rows) -- i.e. the row's 0-based
        # position in sessions.parquet, header excluded. This is Example's
        # `row_index`, not its `session_id`.
        query_terms = list(row.query_terms or [])
        if not query_terms:
            continue

        hist_df = hist_by_session.get(row.session_id)
        if hist_df is None:
            past_items: list[int] = []
        else:
            # bool(q): excludes both None (no query column value) and an
            # explicit empty list "[]" (a query with zero terms is not a
            # usable query-bearing event either).
            query_bearing = hist_df[hist_df["query_terms"].map(bool)]
            past_items = list(query_bearing["item_wid"])[::-1][:history_limit]

        examples.append(
            Example(
                session_id=row.session_id,
                user_key=row.user_key,
                query_terms=query_terms,
                history_item_ids=past_items,
                candidate_item_ids=list(row.candidates or []),
                labels=list(row.candidate_labels or []),
                row_index=row.Index,
            )
        )
    return examples


def build_training_examples_from_history(
    history: pd.DataFrame,
    history_limit: int = 50,
) -> list[Example]:
    """Self-supervised training set for the "full" regime, built
    ENTIRELY from `history.parquet` -- this function's signature takes
    only `history`, never `tables.sessions`, which makes it structurally
    impossible for a training example's query/label to come from a
    session's sessions.parquet test step (fixes the leakage the
    benchmark found 2026-12-22: the old "full" regime trained 5 epochs
    directly on each session's own test-step candidates/labels, then
    evaluated on the same sessions -- train==test).

    For each session's own pre-sliced history (confirmed: already
    strictly earlier than that session's sessions.parquet test step),
    sorted by `event_rank` ascending, keep only query-bearing rows
    (same "只用带 query 的 history" convention `build_examples` uses) --
    call this ordered list h_1..h_{T-1} (T-1 = however many
    query-bearing rows this session's history has; the actual T-th,
    test-step event lives only in sessions.parquet and is never read
    here). From the 2nd query-bearing row onward, each h_i (i>=2)
    becomes one training Example: query_terms = h_i's own query_terms;
    history_item_ids = item_wid from h_1..h_{i-1} (strictly earlier,
    most-recent-first, capped at `history_limit`); single positive
    candidate = h_i's own item_wid ("query行为序列 -> 当前历史里的交互商品").

    The time-ordering invariant (every context row's event_rank < the
    target row's event_rank) this construction depends on is guaranteed
    by the single global sort below (within each session, event_rank is
    monotonically increasing by construction) and spot-checked in O(1)
    per step rather than assumed -- this is the "train_target_time <
    eval_session_time" check the benchmark asked for, made concrete:
    sessions.parquet's test step has no event_rank at all (it is a
    different table, with no time column), so by never reading
    sessions.parquet here at all, every training target is, by
    construction, strictly earlier than it.

    Vectorized 2026-12-22 (RL direction, after a real run's
    build_training_examples_from_history step took 30+ minutes of CPU
    with no progress output): the original version called
    `history.groupby("session_id")` and `sort_values`/`itertuples` per
    group, materializing one pandas sub-DataFrame per session -- at real
    scale (hundreds of thousands of sessions) that per-group object
    overhead dominates. This version sorts the whole table ONCE
    (`[session_id, event_rank]`, a single vectorized operation), pulls
    the needed columns to flat Python lists once, and does a single
    linear scan with a session-boundary check -- no per-session
    DataFrame construction at all.
    """
    df = history[["session_id", "event_rank", "item_wid", "query_terms"]].sort_values(
        ["session_id", "event_rank"], kind="mergesort"
    )
    session_ids = df["session_id"].tolist()
    event_ranks = df["event_rank"].tolist()
    item_wids = df["item_wid"].tolist()
    query_terms_col = df["query_terms"].tolist()

    examples: list[Example] = []
    cur_sid = object()  # sentinel, never equal to a real session_id
    qrows: list[tuple] = []  # (event_rank, item_wid, query_terms) for this session's query-bearing rows so far
    for sid, rank, item_wid, terms in zip(session_ids, event_ranks, item_wids, query_terms_col):
        if sid != cur_sid:
            cur_sid = sid
            qrows = []
        if not terms:
            continue
        if qrows:
            last_rank = qrows[-1][0]
            if last_rank >= rank:
                raise AssertionError(
                    f"time-ordering violation building training example for session "
                    f"{sid!r}: a context row's event_rank ({last_rank!r}) is >= the "
                    f"target row's event_rank ({rank!r}) -- refusing to train on a "
                    "context that isn't strictly earlier than its own target."
                )
            context_items = [r[1] for r in qrows][::-1][:history_limit]
            examples.append(
                Example(
                    session_id=sid,
                    user_key="",  # history.parquet carries no user_key column
                    query_terms=list(terms),
                    history_item_ids=context_items,
                    candidate_item_ids=[item_wid],
                    labels=[1.0],
                )
            )
        qrows.append((rank, item_wid, terms))
    return examples


def assert_no_test_step_leakage(train_examples: list[Example], history: pd.DataFrame) -> None:
    """Hard check, per the benchmark's 2026-12-22 sign-off on "方案A":
    "train_target_time < eval_session_time" -- every training example's
    positive target must come from that session's own history.parquet
    rows (which are, by the release's own design, strictly earlier than
    its sessions.parquet test step; that table has no event_rank/time
    column for its test step at all, so there is nothing to literally
    compare against). This re-derives item_wid-by-session straight from
    `history` and checks each training target is grounded there, rather
    than trusting `build_training_examples_from_history`'s own
    construction blindly.

    Deliberately NOT a (session_id, item) tuple-disjointness check
    against the eval population: the benchmark flagged that an earlier
    version of this check over-triggered on legitimate repeat-item
    history (the same item can honestly appear both as an early history
    event and as a correct candidate at test time; that is not leakage).
    Checking "is this training target actually in history.parquet for
    this session" instead of "is this training target absent from
    sessions.parquet's eval positives" avoids that false-positive
    entirely, while still catching the only way a target could NOT have
    come from the pre-test-step prefix: a construction bug feeding it
    something other than a real history.parquet row.
    """
    item_wids_by_session: dict[str, set] = {
        sid: set(g["item_wid"]) for sid, g in history.groupby("session_id")
    }
    bad = [
        (ex.session_id, ex.candidate_item_ids[0])
        for ex in train_examples
        if ex.candidate_item_ids[0] not in item_wids_by_session.get(ex.session_id, set())
    ]
    if bad:
        raise AssertionError(
            f"test-step leakage: {len(bad)} training examples' positive target item is not "
            f"present in that session's own history.parquet rows at all (e.g. {bad[:5]}) -- "
            "it could not have come from the pre-test-step history prefix."
        )


def is_positive(label: float, threshold: float = 0.0) -> bool:
    """label > 0, i.e. click (1.0), cart (2.0), OR purchase (3.0).

    Confirmed by the benchmark: label>0 is not purchase-only.
    `target_class` (a separate, purchase-row-only stratification
    field) must not be used here. See ARMS.md section 3.
    """
    return label > threshold


def is_purchase(label: float) -> bool:
    """Purchase-only positive, for the supplementary purchase-only
    report requested alongside the main label>0 numbers (ARMS.md
    section 3/5).
    """
    return label == 3.0


QUERY_MAX_TERMS = 32
ITEM_MAX_TERMS = 32


class JDsearchTorchDataset(Dataset):
    """Wraps Examples for training: one positive item per sample, with
    `num_negatives` uniformly-sampled negative items from the full item
    catalog (the task spec: "5 个均匀负样本").

    Vectorized 2026-12-22 (RL direction, after the np.ndarray fix above
    still left CPU batch construction as the bottleneck at real scale):
    everything -- the item catalog's term ids, every sample's query
    terms and history item ids -- is packed ONCE into flat int32/float32
    numpy matrices at construction time (item ids remapped to compact
    0..N-1 "rows"; a reserved last row is the zero/padding row for
    missing items). `get_batch(indices)` then builds a whole batch via
    pure numpy fancy-indexing -- no per-sample Python dict lookups, list
    padding, or `torch.tensor(nested_list)` calls. `__getitem__` still
    works (same per-sample dict as before, kept for existing callers/
    tests) by slicing these same matrices for a single index -- it is
    not itself vectorized across samples, `get_batch` is what `train.py`
    actually uses in its loop.
    """

    def __init__(
        self,
        examples: list[Example],
        item_term_ids: dict[int, list[int]] | None,
        term_vocab_size: int,
        history_limit: int = 50,
        num_negatives: int = 5,
        seed: int = 0,
        prepacked_items: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.term_vocab_size = term_vocab_size
        self.history_limit = history_limit
        self.num_negatives = num_negatives
        self.rng = np.random.default_rng(seed)

        if prepacked_items is not None:
            item_keys, title_indptr, title_indices = prepacked_items
            n_items = len(item_keys)
            item_id_to_row = dict(zip(item_keys.tolist(), range(n_items)))
            self.missing_row = n_items
            self.item_term_matrix = np.zeros((n_items + 1, ITEM_MAX_TERMS), dtype=np.int64)
            self.item_mask_matrix = np.zeros((n_items + 1, ITEM_MAX_TERMS), dtype=np.float32)
            lengths = np.minimum(title_indptr[1:] - title_indptr[:-1], ITEM_MAX_TERMS)
            for row in range(n_items):
                ln = int(lengths[row])
                if ln:
                    s = int(title_indptr[row])
                    self.item_term_matrix[row, :ln] = title_indices[s : s + ln]
                    self.item_mask_matrix[row, :ln] = 1.0
        else:
            assert item_term_ids is not None
            catalog_item_ids = list(item_term_ids)
            n_items = len(catalog_item_ids)
            item_id_to_row = {item_id: row for row, item_id in enumerate(catalog_item_ids)}
            self.missing_row = n_items  # reserved all-zero row, for any item id not in item_term_ids

            self.item_term_matrix = np.zeros((n_items + 1, ITEM_MAX_TERMS), dtype=np.int64)
            self.item_mask_matrix = np.zeros((n_items + 1, ITEM_MAX_TERMS), dtype=np.float32)
            for row, item_id in enumerate(catalog_item_ids):
                terms = item_term_ids[item_id][:ITEM_MAX_TERMS]
                self.item_term_matrix[row, : len(terms)] = terms
                self.item_mask_matrix[row, : len(terms)] = 1.0

        self.all_item_rows = np.arange(n_items, dtype=np.int64)  # uniform negative sampling pool

        samples_query: list[list[int]] = []
        samples_pos_row: list[int] = []
        samples_hist_rows: list[list[int]] = []
        for ex in examples:
            for item_id, label in zip(ex.candidate_item_ids, ex.labels):
                if is_positive(label):
                    samples_query.append(ex.query_terms[:QUERY_MAX_TERMS])
                    samples_pos_row.append(item_id_to_row.get(item_id, self.missing_row))
                    samples_hist_rows.append(
                        [item_id_to_row.get(h, self.missing_row) for h in ex.history_item_ids[:history_limit]]
                    )

        n_samples = len(samples_query)
        self.query_terms = np.zeros((n_samples, QUERY_MAX_TERMS), dtype=np.int64)
        self.query_mask = np.zeros((n_samples, QUERY_MAX_TERMS), dtype=np.float32)
        for i, q in enumerate(samples_query):
            self.query_terms[i, : len(q)] = q
            self.query_mask[i, : len(q)] = 1.0

        self.pos_item_row = np.array(samples_pos_row, dtype=np.int64)

        self.hist_item_rows = np.full((n_samples, history_limit), self.missing_row, dtype=np.int64)
        self.hist_valid = np.zeros((n_samples, history_limit), dtype=np.float32)
        for i, hist_rows in enumerate(samples_hist_rows):
            n_hist = len(hist_rows)
            if n_hist:
                self.hist_item_rows[i, :n_hist] = hist_rows
                self.hist_valid[i, :n_hist] = 1.0

        self.n_samples = n_samples

    def __len__(self) -> int:
        return self.n_samples

    def get_batch(self, indices: np.ndarray) -> dict:
        """Vectorized batch construction for `indices` (any 1-D int
        array/list of sample indices) -- one torch tensor per field, no
        Python-level per-sample loop. This is what `train.py`'s loop
        calls; `__getitem__` below is the single-sample equivalent.
        """
        indices = np.asarray(indices)
        batch_size = len(indices)
        neg_rows = self.all_item_rows[
            self.rng.integers(0, len(self.all_item_rows), size=(batch_size, self.num_negatives))
        ]
        item_rows = np.concatenate([self.pos_item_row[indices, None], neg_rows], axis=1)  # [B, 1+neg]

        hist_rows = self.hist_item_rows[indices]  # [B, history_limit]

        return {
            "query_terms": torch.from_numpy(self.query_terms[indices]),
            "query_mask": torch.from_numpy(self.query_mask[indices]),
            "item_terms": torch.from_numpy(self.item_term_matrix[item_rows]),
            "item_mask": torch.from_numpy(self.item_mask_matrix[item_rows]),
            "hist_terms": torch.from_numpy(self.item_term_matrix[hist_rows]),
            "hist_mask": torch.from_numpy(self.item_mask_matrix[hist_rows]),
            "hist_valid": torch.from_numpy(self.hist_valid[indices]),
        }

    def __getitem__(self, idx: int) -> dict:
        batch = self.get_batch(np.array([idx]))
        return {
            "query_terms": batch["query_terms"][0],
            "query_mask": batch["query_mask"][0],
            "item_terms": batch["item_terms"][0],
            "item_mask": batch["item_mask"][0],
            "hist_terms": batch["hist_terms"][0],
            "hist_mask": batch["hist_mask"][0],
            "n_hist": torch.tensor(int(self.hist_valid[idx].sum()), dtype=torch.long),
            "hist_valid": batch["hist_valid"][0],
        }
