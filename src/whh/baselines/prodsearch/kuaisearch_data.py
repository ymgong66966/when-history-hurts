"""Loader/adapter for KuaiSearch build/v1.1 (sessions/history/labels/items
parquet), real schema confirmed 2026-12-22 by reading the real
build/v1.1/DATASHEET.md and labels.parquet directly:

  sessions.parquet: session_id(int64), user_key(string), time_index(int64),
    query(string), candidates(list<int64>), clicked(list<int64>),
    purchased(list<int64>), part, release_split, in_memory,
    query_category, query_category_text, query_category_in_history
  labels.parquet: one row per (session_id, purchased item) plus one row
    per click-only session -- session_id, part, in_memory, release_split,
    row_type ("purchase" or "click_only"), purchase_item_key,
    purchase_product_key, candidate_index, n_candidates,
    target_class_item/product, clicked_item_keys, clicked_candidate_indices,
    has_purchase, has_click, query_category_in_history
  history.parquet: session_id, event_rank(int32), type ("click"/"purchase"/
    "query"), item_key, product_key, time_index, query (only set for
    type=="query"). Per the DATASHEET: these are the SAME USER's events
    from *other* sessions with strictly smaller time_index (cross-session,
    unlike JDsearch's same-session pre-slice), capped at 200 most recent.
  items.parquet: item_key, product_key, title, category_l1/l2/l3,
    category_key, brand_name, brand_is_null, seller_key, is_non_product

Confirmed test-set definition (2026-12-22, by directly counting real
labels.parquet rather than guessing): `part == "test" & row_type ==
"purchase"` gives 20,531 ROWS but 19,790 DISTINCT session_id values (a
session with multiple purchases gets one row per purchased item) -- the
task's "19,790条out-of-time购买测试集" is the distinct-session count.
`eval_sessions()` below returns exactly these 19,790 sessions, joined to
their sessions.parquet candidate list and the union of their purchased
item_keys (their positive set -- analogous to JDsearch's label>0 multiple
candidates).

Training (RL decision 2026-12-22, simpler than JDsearch): unlike JDsearch
(build/v1 has no separate train-query set, which is why its "full" regime
had to be rebuilt from history.parquet's self-supervised prefix),
KuaiSearch build/v1.1 ships its own strictly time-isolated `part=="train"`
split in sessions.parquet/labels.parquet, disjoint from the 19,790
`part=="test"` purchase sessions by construction. `build_train_examples`
trains directly on `part=="train"` sessions' own (query, history,
purchased/clicked positives) -- no from-history self-supervised
reconstruction needed. `assert_no_session_overlap` is the hard check that
this disjointness actually holds on the real data rather than just being
assumed from the DATASHEET's prose.

Unlike JDsearch (pre-anonymized integer term ids, no tokenization needed),
KuaiSearch's query/title/category are raw Chinese text. PI decision
2026-12-22: tokenize with jieba (word-level segmentation; a character
n-gram scheme was rejected as producing noisy/oversized vocabs), keep only
terms with corpus frequency >= `min_freq` (default 5), then remap
survivors to a contiguous 0..N-1 vocab -- the same pattern as
`data.remap_term_ids`, just starting from raw text instead of
already-integer ids.
"""
from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import dataclass
import multiprocessing as mp
import os
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .data import Example

TRAIN_PART = "train"
TEST_PART = "test"
PURCHASE_ROW_TYPE = "purchase"
PURCHASE_LABEL = 3.0
CLICK_LABEL = 1.0

ITEMS_FILTER_BATCH_SIZE = 200_000


@dataclass
class KuaiSearchTables:
    sessions: pd.DataFrame
    history: pd.DataFrame
    labels: pd.DataFrame
    items: pd.DataFrame


def _collect_needed_item_keys(sessions: pd.DataFrame, history: pd.DataFrame) -> set:
    """Every item_key this run could ever need: a session's candidates
    (and, redundantly, its clicked/purchased lists) and any history row's
    item_key. items.parquet has ~16M rows (real scale) but only ~2.4M of
    them are ever referenced by sessions/history -- the rest are
    impression-only items never read by this loader at all.
    """
    needed: set = set()
    for col in ("candidates", "clicked", "purchased"):
        if col in sessions.columns:
            for lst in sessions[col]:
                if lst is not None and len(lst):
                    needed.update(lst)
    if "item_key" in history.columns:
        needed.update(int(v) for v in history["item_key"].dropna())
    return needed


def _load_items_filtered(items_path: Path, needed_item_keys: set, batch_size: int = ITEMS_FILTER_BATCH_SIZE) -> pd.DataFrame:
    """Streams items.parquet in batches via pyarrow, keeping only rows
    whose item_key is in `needed_item_keys` -- never materializes the
    full (real scale: ~16M row, ~1GB) table in memory at once, and never
    tokenizes a title nobody will use.
    """
    pf = pq.ParquetFile(items_path)
    chunks = []
    for batch in pf.iter_batches(batch_size=batch_size):
        df = batch.to_pandas()
        df = df[df["item_key"].isin(needed_item_keys)]
        if len(df):
            chunks.append(df)
    if not chunks:
        return pf.schema_arrow.empty_table().to_pandas()
    return pd.concat(chunks, ignore_index=True)


def load_kuaisearch_tables(data_dir: Path) -> KuaiSearchTables:
    data_dir = Path(data_dir)
    sessions = pd.read_parquet(data_dir / "sessions.parquet")
    history = pd.read_parquet(data_dir / "history.parquet")
    labels = pd.read_parquet(data_dir / "labels.parquet")
    needed_item_keys = _collect_needed_item_keys(sessions, history)
    items = _load_items_filtered(data_dir / "items.parquet", needed_item_keys)
    return KuaiSearchTables(sessions=sessions, history=history, labels=labels, items=items)


def tokenize(text) -> list[str]:
    """jieba word-level segmentation. Empty/missing text -> []."""
    if text is None:
        return []
    if isinstance(text, float) and text != text:  # NaN, without importing math
        return []
    return [t for t in jieba.cut(str(text)) if t.strip()]


class TermVocab:
    """Word-level jieba vocab: tokenize -> frequency-filter (>= min_freq)
    -> contiguous 0..N-1 remap. Caches each unique text's tokenization so
    repeated titles/queries are only segmented once. Built from items'
    title+category text and ALL sessions' query text (train AND test --
    this is about which tokens the model can represent as input, not
    about label leakage; JDsearch's own term-id vocab likewise spans the
    whole release, not just the training split, else eval queries using
    an unseen token would be unencodable).

    The `_cache` dict stays bounded in practice because `tables.items`
    is already filtered to `_collect_needed_item_keys`'s ~2.4M
    referenced items (not the full ~16M-row catalog, see
    `load_kuaisearch_tables`) before this class ever sees a title --
    this class itself does not do any additional filtering.
    """

    def __init__(self, texts: list | None = None, min_freq: int = 5, word_to_id: dict | None = None):
        self._cache: dict[str, list[str]] = {}
        if word_to_id is not None:
            # Rehydration path: 1-indexed real terms (1..V), 0 reserved strictly for padding.
            self.word_to_id = dict(word_to_id)
            if self.word_to_id:
                min_id = min(self.word_to_id.values())
                max_id = max(self.word_to_id.values())
                if min_id != 1:
                    raise AssertionError(
                        f"TermVocab expects 1-indexed term ids (min_real_term_id==1, 0 reserved for padding), got min={min_id}"
                    )
                self.vocab_size = max_id + 1
            else:
                self.vocab_size = 1
            return
        counts: Counter = Counter()
        for text in texts:
            key = "" if text is None else str(text)
            if key not in self._cache:
                self._cache[key] = tokenize(key)
            counts.update(self._cache[key])
        survivors = sorted(w for w, c in counts.items() if c >= min_freq)
        self.word_to_id: dict[str, int] = {w: i for i, w in enumerate(survivors, start=1)}
        self.vocab_size = len(self.word_to_id) + 1

    def terms_for(self, text) -> list[int]:
        key = "" if text is None else str(text)
        toks = self._cache.get(key)
        if toks is None:
            toks = tokenize(key)
        return [self.word_to_id[t] for t in toks if t in self.word_to_id]


_FORK_WORD_TO_ID: dict[str, int] | None = None


def _count_tokens_chunk(pairs: list[tuple[str, int]]) -> Counter:
    jieba.initialize()
    local_counts: Counter = Counter()
    for s, mult in pairs:
        for t in jieba.cut(s):
            if t.strip():
                local_counts[t] += mult
    return local_counts


def _encode_texts_chunk(texts: list[str]) -> list[tuple[str, tuple[int, ...]]]:
    jieba.initialize()
    w2id = _FORK_WORD_TO_ID
    assert w2id is not None
    out: list[tuple[str, tuple[int, ...]]] = []
    for s in texts:
        ids = tuple(w2id[t] for t in jieba.cut(s) if t.strip() and t in w2id)
        if ids:
            out.append((s, ids))
    return out


def build_vocab(tables: KuaiSearchTables, min_freq: int = 5, workers: int = 8) -> TermVocab:
    text_mult: Counter = Counter()
    for col_series in (
        tables.sessions["query"],
        *(tables.items[c] for c in ("title", "category_l1", "category_l2", "category_l3") if c in tables.items.columns),
    ):
        for val in col_series:
            if val is None or (isinstance(val, float) and val != val):
                continue
            s = str(val)
            if s:
                text_mult[s] += 1

    if len(text_mult) >= 20_000 and workers > 1 and "fork" in mp.get_all_start_methods():
        jieba.initialize()
        items_list = list(text_mult.items())
        n_workers = min(workers, os.cpu_count() or 1)
        chunk_size = max(1, (len(items_list) + n_workers * 4 - 1) // (n_workers * 4))
        chunks = [items_list[i : i + chunk_size] for i in range(0, len(items_list), chunk_size)]
        counts: Counter = Counter()
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_workers) as pool:
            for c in pool.imap_unordered(_count_tokens_chunk, chunks):
                counts.update(c)
        survivors = sorted(w for w, cnt in counts.items() if cnt >= min_freq)
        return TermVocab(word_to_id={w: i for i, w in enumerate(survivors, start=1)})

    counts = Counter()
    for s, mult in text_mult.items():
        for t in tokenize(s):
            counts[t] += mult
    survivors = sorted(w for w, cnt in counts.items() if cnt >= min_freq)
    return TermVocab(word_to_id={w: i for i, w in enumerate(survivors, start=1)})


def pretokenize_tables_csr(tables: KuaiSearchTables, vocab: TermVocab, workers: int = 8) -> dict[str, np.ndarray]:
    """Tokenize all unique query/title/category strings once (in parallel on
    Linux fork workers at real scale) and pack flat CSR int32/int64 arrays so
    16M-row items never create 16M Python list/dict objects in RAM and cache
    hits skip jieba completely.
    """
    global _FORK_WORD_TO_ID
    cat_cols = [c for c in ("category_l1", "category_l2", "category_l3") if c in tables.items.columns]

    unique_strs_set: set[str] = set()
    for col_series in (
        tables.sessions["query"],
        tables.items["title"],
        *(tables.items[c] for c in cat_cols),
    ):
        for val in col_series:
            if val is not None and not (isinstance(val, float) and val != val):
                s = str(val)
                if s:
                    unique_strs_set.add(s)

    unique_strs = list(unique_strs_set)
    del unique_strs_set

    mapped: dict[str, tuple[int, ...]] = {}
    if len(unique_strs) >= 20_000 and workers > 1 and "fork" in mp.get_all_start_methods():
        jieba.initialize()
        _FORK_WORD_TO_ID = vocab.word_to_id
        try:
            n_workers = min(workers, os.cpu_count() or 1)
            chunk_size = max(1, (len(unique_strs) + n_workers * 4 - 1) // (n_workers * 4))
            chunks = [unique_strs[i : i + chunk_size] for i in range(0, len(unique_strs), chunk_size)]
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=n_workers) as pool:
                for pairs in pool.imap_unordered(_encode_texts_chunk, chunks):
                    mapped.update(pairs)
        finally:
            _FORK_WORD_TO_ID = None
    else:
        w2id = vocab.word_to_id
        for s in unique_strs:
            ids = tuple(w2id[t] for t in tokenize(s) if t in w2id)
            if ids:
                mapped[s] = ids
    del unique_strs

    empty_tup: tuple[int, ...] = ()

    def lookup(val) -> tuple[int, ...]:
        if val is None or (isinstance(val, float) and val != val):
            return empty_tup
        return mapped.get(str(val), empty_tup)

    item_keys = tables.items["item_key"].to_numpy(dtype=np.int64, copy=True)
    n_items = len(item_keys)
    title_indptr = np.zeros(n_items + 1, dtype=np.int64)
    vocab_indptr = np.zeros(n_items + 1, dtype=np.int64)
    title_buf = array("i")
    vocab_buf = array("i")

    titles_col = tables.items["title"]
    cat_series = [tables.items[c] for c in cat_cols]
    t_pos = 0
    v_pos = 0
    for i, (t_val, *c_vals) in enumerate(zip(titles_col, *cat_series)):
        t_ids = lookup(t_val)
        if t_ids:
            title_buf.extend(t_ids)
            vocab_buf.extend(t_ids)
            t_pos += len(t_ids)
            v_pos += len(t_ids)
        for c_val in c_vals:
            c_ids = lookup(c_val)
            if c_ids:
                vocab_buf.extend(c_ids)
                v_pos += len(c_ids)
        title_indptr[i + 1] = t_pos
        vocab_indptr[i + 1] = v_pos

    session_ids = tables.sessions["session_id"].to_numpy(dtype=np.int64, copy=True)
    n_sess = len(session_ids)
    query_indptr = np.zeros(n_sess + 1, dtype=np.int64)
    query_buf = array("i")
    q_pos = 0
    for i, q_val in enumerate(tables.sessions["query"]):
        q_ids = lookup(q_val)
        if q_ids:
            query_buf.extend(q_ids)
            q_pos += len(q_ids)
        query_indptr[i + 1] = q_pos

    del mapped
    return {
        "item_keys": item_keys,
        "title_indptr": title_indptr,
        "title_indices": np.frombuffer(title_buf, dtype=np.int32).copy(),
        "vocab_indptr": vocab_indptr,
        "vocab_indices": np.frombuffer(vocab_buf, dtype=np.int32).copy(),
        "session_ids": session_ids,
        "query_indptr": query_indptr,
        "query_indices": np.frombuffer(query_buf, dtype=np.int32).copy(),
    }


class CSRWord2VecSentences:
    """Streams word2vec sentences (>=2 terms) directly from CSR item-vocab
    arrays plus training query term lists, matching `build_sentences`'s exact
    sequence without materializing 16M Python lists in memory.
    """

    def __init__(self, vocab_indptr: np.ndarray, vocab_indices: np.ndarray, query_sentences: list[list[int]]) -> None:
        self._indptr = vocab_indptr
        self._indices = vocab_indices
        self._valid_item_rows = np.flatnonzero((vocab_indptr[1:] - vocab_indptr[:-1]) >= 2)
        self._valid_queries = [q for q in query_sentences if len(q) >= 2]

    def __len__(self) -> int:
        return int(len(self._valid_item_rows)) + len(self._valid_queries)

    def __iter__(self):
        indptr = self._indptr
        indices = self._indices
        for row in self._valid_item_rows:
            s = int(indptr[row])
            e = int(indptr[row + 1])
            yield indices[s:e].tolist()
        for q in self._valid_queries:
            yield q


def build_eval_item_term_ids_from_csr(
    eval_examples: list[Example],
    item_keys: np.ndarray,
    title_indptr: np.ndarray,
    title_indices: np.ndarray,
    history_limit: int = 50,
) -> dict[int, list[int]]:
    needed: set[int] = set()
    for ex in eval_examples:
        needed.update(ex.candidate_item_ids)
        needed.update(ex.history_item_ids[:history_limit])
    out: dict[int, list[int]] = {}
    for row, ik in enumerate(item_keys.tolist()):
        if ik in needed:
            s = int(title_indptr[row])
            e = int(title_indptr[row + 1])
            out[ik] = title_indices[s:e].tolist()
    return out


def item_representation_terms(title, vocab: TermVocab) -> list[int]:
    """KuaiSearch's analogue of `data.item_representation_terms`: the
    item's model representation is its (tokenized) title only -- mirrors
    JDsearch's "name_terms only" convention."""
    return vocab.terms_for(title)


def build_item_term_ids(tables: KuaiSearchTables, vocab: TermVocab) -> dict[int, list[int]]:
    return {
        row.item_key: item_representation_terms(row.title, vocab)
        for row in tables.items.itertuples(index=False)
    }


def build_item_vocab_ids(tables: KuaiSearchTables, vocab: TermVocab) -> dict[int, list[int]]:
    """Richer per-item term-id list (title + category_l1/l2/l3), for
    word2vec sentence-building only -- mirrors `data.item_vocab_terms`
    (never fed to ZAM/TEM as the item's own representation, see
    `item_representation_terms`/`build_item_term_ids`)."""
    cat_cols = [c for c in ("category_l1", "category_l2", "category_l3") if c in tables.items.columns]
    out: dict[int, list[int]] = {}
    for row in tables.items.itertuples(index=False):
        terms = list(vocab.terms_for(row.title))
        for col in cat_cols:
            terms.extend(vocab.terms_for(getattr(row, col)))
        out[row.item_key] = terms
    return out


def _history_item_rows_by_session(history: pd.DataFrame, history_limit: int) -> dict:
    """{session_id: [item_key, ...]} (most-recent-first, capped at
    `history_limit`), for every session with >=1 click/purchase history
    row -- via one global sort + boundary slicing, not
    `history.groupby("session_id")` (confirmed 2026-12-22: that builds
    one sub-DataFrame per session, hundreds of thousands of them at real
    scale -- a real memory/time risk on its own, independent of the
    items.parquet fix above; this function replaces BOTH of this
    module's groupby call sites).
    """
    mask = history["type"].isin(("click", "purchase")).to_numpy()
    sid_arr = history["session_id"].to_numpy()[mask]
    rank_arr = history["event_rank"].to_numpy()[mask]
    item_arr = history["item_key"].to_numpy()[mask]

    order = np.lexsort((rank_arr, sid_arr))  # primary key sid_arr, secondary rank_arr, ascending
    sid_sorted = sid_arr[order]
    item_sorted = item_arr[order]

    # Vectorized boundary-finding (no per-row Python loop): since
    # sid_sorted is already sorted, np.unique's return_index/return_counts
    # gives each session's [start, start+count) slice directly.
    unique_sids, start_idx, counts = np.unique(sid_sorted, return_index=True, return_counts=True)
    result: dict = {}
    for sid, start, count in zip(unique_sids, start_idx, counts):
        result[sid] = item_sorted[start : start + count][::-1][:history_limit].tolist()
    return result


def build_train_examples(
    tables: KuaiSearchTables,
    vocab: TermVocab,
    history_limit: int = 50,
    train_positives: str = "purchase_and_click",
    query_csr: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[Example]:
    """Trains directly on `part=="train"` sessions' own query/history/
    positives (RL decision 2026-12-22) -- no from-history self-supervised
    reconstruction, since this split is already strictly time-isolated
    from the 19,790 `part=="test"` purchase sessions by the release's own
    construction (see module docstring).

    `train_positives`: "purchase_and_click" (default) counts both
    purchased (label 3.0) and clicked-only (label 1.0) candidates as
    training positives; "purchase_only" drops clicks entirely (treats
    them as label 0.0, same as an unclicked candidate) -- for comparing
    against a stricter positive definition without re-deriving anything
    else (eval, which only ever uses purchases, is unaffected either way).
    """
    if train_positives not in ("purchase_and_click", "purchase_only"):
        raise ValueError(f"train_positives must be 'purchase_and_click' or 'purchase_only', got {train_positives!r}")
    use_clicks = train_positives == "purchase_and_click"

    train_sessions = tables.sessions[tables.sessions["part"] == TRAIN_PART]
    train_labels = tables.labels[tables.labels["part"] == TRAIN_PART]

    purchases_by_session: dict = {}
    clicks_by_session: dict = {}
    for row in train_labels.itertuples(index=False):
        if row.row_type == PURCHASE_ROW_TYPE:
            purchases_by_session.setdefault(row.session_id, set()).add(row.purchase_item_key)
        clicked = row.clicked_item_keys
        if use_clicks and clicked is not None and len(clicked) > 0:
            clicks_by_session.setdefault(row.session_id, set()).update(clicked)

    hist_by_session = _history_item_rows_by_session(tables.history, history_limit)

    sid_to_qrow: dict[int, int] | None = None
    if query_csr is not None:
        q_sids, q_indptr, q_indices = query_csr
        sid_to_qrow = dict(zip(q_sids.tolist(), range(len(q_sids))))

    examples: list[Example] = []
    for row in train_sessions.itertuples(index=False):
        sid = row.session_id
        purchases = purchases_by_session.get(sid, set())
        clicks = clicks_by_session.get(sid, set())
        if not purchases and not clicks:
            continue  # no positive signal at all in this session -- nothing to train on

        if sid_to_qrow is not None:
            qrow = sid_to_qrow[int(sid)]
            query_terms = q_indices[int(q_indptr[qrow]) : int(q_indptr[qrow + 1])].tolist()
        else:
            query_terms = vocab.terms_for(row.query)
        if not query_terms:
            continue

        candidates = list(row.candidates)
        labels_list = [
            PURCHASE_LABEL if c in purchases else (CLICK_LABEL if c in clicks else 0.0)
            for c in candidates
        ]

        past_items = hist_by_session.get(sid, [])

        examples.append(
            Example(
                session_id=str(sid),
                user_key=row.user_key,
                query_terms=query_terms,
                history_item_ids=past_items,
                candidate_item_ids=candidates,
                labels=labels_list,
                row_index=int(sid),
            )
        )
    return examples


def eval_sessions(
    tables: KuaiSearchTables,
    vocab: TermVocab,
    history_limit: int = 50,
    query_csr: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[Example]:
    """The 19,790-distinct-session "out-of-time purchase" eval set,
    confirmed 2026-12-22: labels.parquet rows with `part == "test"` and
    `row_type == "purchase"`, grouped by session_id (a session with
    multiple purchases has multiple label rows; its positive set is the
    union of all of them). Candidates come from sessions.parquet's
    `candidates` column for that session_id -- NEVER from labels.parquet
    alone, which only lists the purchased item(s), not the full candidate
    set to rank against.
    """
    test_labels = tables.labels[
        (tables.labels["part"] == TEST_PART) & (tables.labels["row_type"] == PURCHASE_ROW_TYPE)
    ]
    positives_by_session: dict = {}
    for row in test_labels.itertuples(index=False):
        positives_by_session.setdefault(row.session_id, set()).add(row.purchase_item_key)

    sessions_by_id = tables.sessions.set_index("session_id")
    hist_by_session = _history_item_rows_by_session(tables.history, history_limit)

    sid_to_qrow: dict[int, int] | None = None
    if query_csr is not None:
        q_sids, q_indptr, q_indices = query_csr
        sid_to_qrow = dict(zip(q_sids.tolist(), range(len(q_sids))))

    examples: list[Example] = []
    for sid, positive_items in positives_by_session.items():
        if sid not in sessions_by_id.index:
            raise ValueError(f"test session_id {sid!r} from labels.parquet not found in sessions.parquet")
        srow = sessions_by_id.loc[sid]
        candidates = list(srow["candidates"])
        labels_list = [PURCHASE_LABEL if c in positive_items else 0.0 for c in candidates]

        past_items = hist_by_session.get(sid, [])
        if sid_to_qrow is not None:
            qrow = sid_to_qrow[int(sid)]
            q_terms = q_indices[int(q_indptr[qrow]) : int(q_indptr[qrow + 1])].tolist()
        else:
            q_terms = vocab.terms_for(srow["query"])

        examples.append(
            Example(
                session_id=str(sid),
                user_key=srow["user_key"],
                query_terms=q_terms,
                history_item_ids=past_items,
                candidate_item_ids=candidates,
                labels=labels_list,
                row_index=int(sid),
            )
        )
    return examples


def assert_no_session_overlap(train_examples: list[Example], eval_examples: list[Example]) -> None:
    """Hard check (RL decision 2026-12-22): train_session_ids &
    test_session_ids must be empty. Expected to hold trivially given
    `part=="train"` vs `part=="test"` are disjoint by the release's own
    time-based split construction; this re-verifies it on the real data
    rather than just trusting the DATASHEET's prose.
    """
    train_ids = {ex.session_id for ex in train_examples}
    eval_ids = {ex.session_id for ex in eval_examples}
    overlap = train_ids & eval_ids
    if overlap:
        raise AssertionError(
            f"KuaiSearch train/test session leakage: {len(overlap)} session_ids appear in "
            f"both the train and eval population, e.g. {list(overlap)[:5]}."
        )
