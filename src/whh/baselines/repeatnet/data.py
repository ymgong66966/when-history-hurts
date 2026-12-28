"""Leakage-free KuaiSearch v1.1 data loader, train-only Word2Vec builder, and tensor packer for RepeatNet.

Hard protocol & benchmark-audit audit remediation guarantees:
  1. Never opens or touches `item_key_map.parquet` or `seller_key_map.parquet`.
  2. Never touches, loads, or evaluates `dev_holdout` (15,738 sessions in `dev_split_sids.json["dev_holdout"]`).
  3. Removes ALL use of `product_key` everywhere (`items.parquet`, `user_events.parquet`, `history.parquet`,
     `labels.parquet`, model copy pointer, and causal priors); uses ONLY `item_key`.
  4. Uses canonical `first_positive_rank` (`first_pos_by_sid[sid]`, first `purchase` row per session in
     `labels.parquet`) exclusively across training, `dev5000` selection, `test_19790` evaluation, and
     every exported `ranks*.parquet`.
  5. Fits ALL vocabularies (`jieba` word vocab, 128d skip-gram Word2Vec, `category_key`, `brand_name`,
     `seller_key`, BM25 char-bigram IDF) and behavioral funnel counters strictly on `time_index < TRAIN_CUT = 1,546,477`
     (with zero scan of dev or test item/title/query text).
  6. Hard-asserts pairwise zero overlap among `train`, `dev5000`, `dev_holdout`, `test_19790` and strict
     `< T` causality (`ev_time < session.time_index` and `ev_sid != session_id`) on every history sequence.
"""
from __future__ import annotations

from array import array
import bisect
import collections
import gc
import json
import math
import multiprocessing as mp
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from gensim.models import Word2Vec
import jieba
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
N_BUCKETS = 10
WARMUP_BUCKETS = 2
PRIOR_DIM = 32
POOL_GATE_DIM = 14

BANNED_FILENAMES = frozenset({"item_key_map.parquet", "seller_key_map.parquet"})
BANNED_W2V_CACHE_SUBSTRINGS = ("prodsearch_v1", "prodsearch_v2", "v420887", "v420888")
BAD_BRAND_STR = frozenset(
    {
        "null",
        "none",
        "其他",
        "无",
        "无品牌",
        "others",
        "other",
        "品牌",
        "暂无",
        "不详",
        "-",
        "unknown",
        "",
    }
)


def assert_not_banned_file(path: str | Path) -> Path:
    p = Path(path)
    if p.name in BANNED_FILENAMES:
        raise PermissionError(f"Attempted to access banned key-map file: {p}")
    return p


def assert_no_banned_files_loaded(data_dir: str | Path) -> None:
    """Verifies loader only accesses permitted KuaiSearch v1.1 tables."""
    allowed = {
        "sessions.parquet",
        "labels.parquet",
        "history.parquet",
        "user_events.parquet",
        "items.parquet",
    }
    for fname in allowed:
        assert_not_banned_file(Path(data_dir) / fname)


def assert_split_disjointness(
    train_sids: set[int],
    dev5000_sids: set[int],
    dev_holdout_sids: set[int],
    test_sids: set[int],
) -> None:
    """Hard assertion that train, dev5000, dev_holdout, and test_19790 have zero overlap."""
    named = [
        ("train", train_sids),
        ("dev5000", dev5000_sids),
        ("dev_holdout", dev_holdout_sids),
        ("test_19790", test_sids),
    ]
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            na, sa = named[i]
            nb, sb = named[j]
            inter = sa & sb
            if inter:
                sample = sorted(list(inter))[:5]
                raise AssertionError(
                    f"Split leakage detected between {na} and {nb}: {len(inter)} overlapping sids (e.g. {sample})"
                )


def assert_strict_causal_history(
    session_id: int,
    session_time_index: int,
    events: list[tuple[int, int, int, int, str]],
) -> None:
    """Verifies every event `(ev_time, ev_sid, type_id, item_key, query_str)`
    satisfies `ev_time < session_time_index`, `ev_sid != session_id`, and chronological order.
    """
    prev_t = -1
    for ev_t, ev_sid, _, _, _ in events:
        if ev_t >= session_time_index:
            raise AssertionError(
                f"Causal violation in session {session_id} (T={session_time_index}): history event at t={ev_t}"
            )
        if ev_sid == session_id:
            raise AssertionError(f"Same-session leakage in session {session_id}: event from sid={ev_sid}")
        if ev_t < prev_t:
            raise AssertionError(
                f"Non-chronological history sequence in session {session_id}: {ev_t} < {prev_t}"
            )
        prev_t = ev_t


def _char_bigrams(text: str) -> list[str]:
    s = "".join(ch for ch in text.lower() if not ch.isspace())
    if not s:
        return []
    return [s[k : k + 2] for k in range(len(s) - 1)] or [s]


def _clean_brand(br: str | None, brand_is_null: str | None = None) -> str:
    if brand_is_null and str(brand_is_null).lower() == "true":
        return ""
    s = " ".join((br or "").split())
    return "" if s.lower() in BAD_BRAND_STR else s


def _jieba_tokens(text: str | None) -> list[str]:
    if not text:
        return []
    return [t for t in jieba.cut(str(text)) if t.strip()]


_FORK_W2ID: dict[str, int] | None = None


def _count_jieba_chunk(pairs: list[tuple[str, int]]) -> collections.Counter[str]:
    jieba.initialize()
    cnt: collections.Counter[str] = collections.Counter()
    for s, mult in pairs:
        for t in jieba.cut(s):
            if t.strip():
                cnt[t] += mult
    return cnt


def _encode_jieba_chunk(texts: list[str]) -> list[tuple[str, tuple[int, ...]]]:
    jieba.initialize()
    w2id = _FORK_W2ID
    assert w2id is not None
    out: list[tuple[str, tuple[int, ...]]] = []
    for s in texts:
        ids = tuple(w2id[t] for t in jieba.cut(s) if t.strip() and t in w2id)
        if ids:
            out.append((s, ids))
    return out


class _CSRStrSentences:
    """Streams integer token-id sentences as `list[str]` for gensim Cython Word2Vec without RAM bloat."""

    def __init__(
        self,
        item_indptr: np.ndarray,
        item_indices: np.ndarray,
        query_indptr: np.ndarray,
        query_indices: np.ndarray,
        query_mults: np.ndarray,
        vocab_size: int,
    ) -> None:
        self._i_ptr = item_indptr
        self._i_idx = item_indices
        self._valid_items = np.flatnonzero((item_indptr[1:] - item_indptr[:-1]) >= 2)
        self._q_ptr = query_indptr
        self._q_idx = query_indices
        self._q_mults = query_mults
        self._valid_qs = np.flatnonzero((query_indptr[1:] - query_indptr[:-1]) >= 2)
        self._str_tab = [str(i) for i in range(max(vocab_size, 1))]
        self._total = int(len(self._valid_items)) + int(query_mults[self._valid_qs].sum())

    def __len__(self) -> int:
        return self._total

    def __iter__(self):
        tab = self._str_tab
        i_ptr = self._i_ptr
        i_idx = self._i_idx
        for row in self._valid_items:
            s = int(i_ptr[row])
            e = int(i_ptr[row + 1])
            yield [tab[int(t)] for t in i_idx[s:e]]
        q_ptr = self._q_ptr
        q_idx = self._q_idx
        q_mults = self._q_mults
        for qrow in self._valid_qs:
            s = int(q_ptr[qrow])
            e = int(q_ptr[qrow + 1])
            sent = [tab[int(t)] for t in q_idx[s:e]]
            for _ in range(int(q_mults[qrow])):
                yield sent


def _encode_unique_strings_with_vocab(
    unique_strings: list[str],
    word_to_id: dict[str, int],
    workers: int = 8,
) -> dict[str, tuple[int, ...]]:
    global _FORK_W2ID
    mapped: dict[str, tuple[int, ...]] = {}
    if not unique_strings or not word_to_id:
        return mapped
    if len(unique_strings) >= 20_000 and workers > 1 and "fork" in mp.get_all_start_methods():
        jieba.initialize()
        _FORK_W2ID = word_to_id
        try:
            n_w = min(workers, os.cpu_count() or 1)
            chunk_sz = max(1, (len(unique_strings) + n_w * 4 - 1) // (n_w * 4))
            chunks = [unique_strings[i : i + chunk_sz] for i in range(0, len(unique_strings), chunk_sz)]
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=n_w) as pool:
                for pairs in pool.imap_unordered(_encode_jieba_chunk, chunks):
                    mapped.update(pairs)
        finally:
            _FORK_W2ID = None
    else:
        for s in unique_strings:
            ids = tuple(word_to_id[t] for t in _jieba_tokens(s) if t in word_to_id)
            if ids:
                mapped[s] = ids
    return mapped


def fit_or_load_train_only_w2v(
    data_dir: Path,
    train_cut: int = TRAIN_CUT,
    w2v_dim: int = 128,
    vocab_min_freq: int = 5,
    w2v_min_count: int = 5,
    w2v_epochs: int = 3,
    w2v_seed: int = 0,
    workers: int = 8,
    cache_dir: Path | None = None,
    log_fn: Callable[[str], None] = print,
) -> tuple[dict[str, int], np.ndarray, dict[str, Any]]:
    """Fits (or loads cached) 1-indexed jieba word vocabulary and skip-gram Word2Vec
    STRICTLY on rows with `time_index < train_cut` (train only; zero dev/test scan).

    Corpus definition (100% determined by `< train_cut` data):
      - All queries from `sessions.parquet` rows with `time_index < train_cut`.
      - All items appearing in `< train_cut` interacted events (`clicked`, `purchased`,
        or `user_events.parquet` `< train_cut`) or `< train_cut` `part == "train"` purchase-session
        candidate pools. Zero rows with `time_index >= train_cut` are ever inspected.
    """
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        for bad_sub in BANNED_W2V_CACHE_SUBSTRINGS:
            if bad_sub in str(cache_dir):
                raise PermissionError(f"Contaminated full-corpus w2v cache path is banned: {cache_dir}")
        manifest_p = cache_dir / "w2v_train_only_manifest.json"
        vocab_p = cache_dir / "word_to_id_train_only.json"
        mat_p = cache_dir / "w2v_train_only.npy"
        if manifest_p.exists() and vocab_p.exists() and mat_p.exists():
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            if (
                manifest.get("strict_train_only") is True
                and int(manifest.get("train_cut", -1)) == int(train_cut)
                and int(manifest.get("w2v_dim", -1)) == int(w2v_dim)
                and int(manifest.get("vocab_min_freq", -1)) == int(vocab_min_freq)
                and int(manifest.get("w2v_min_count", -1)) == int(w2v_min_count)
                and int(manifest.get("w2v_epochs", -1)) == int(w2v_epochs)
            ):
                word_to_id = {str(k): int(v) for k, v in json.loads(vocab_p.read_text(encoding="utf-8")).items()}
                w2v_mat = np.load(mat_p).astype(np.float32, copy=False)
                assert np.all(w2v_mat[0] == 0.0), "Cached train-only w2v row 0 must be all zeros"
                assert w2v_mat.shape == (len(word_to_id) + 1, w2v_dim)
                log_fn(
                    f"[w2v-train-only] Loaded verified < {train_cut} train-only w2v cache from {cache_dir} "
                    f"(vocab_size={w2v_mat.shape[0]}, dim={w2v_dim})"
                )
                return word_to_id, w2v_mat, manifest

    t_w0 = time.time()
    log_fn(f"[w2v-train-only] Fitting jieba vocab + {w2v_dim}d Word2Vec STRICTLY on time_index < {train_cut}...")

    # 1. Identify `part == 'train'` purchase session IDs from labels.parquet
    tr_lab_tbl = pq.read_table(
        assert_not_banned_file(data_dir / "labels.parquet"),
        columns=["session_id"],
        filters=[("part", "=", "train"), ("row_type", "=", "purchase")],
    )
    train_purch_sids = set(int(x) for x in tr_lab_tbl.column("session_id").to_pylist())
    del tr_lab_tbl

    # 2. Scan sessions.parquet STRICTLY for `time_index < train_cut`
    w2v_item_bmp = np.zeros(18_000_000, dtype=np.bool_)
    w2v_item_overflow: set[int] = set()
    train_q_counts: collections.Counter[str] = collections.Counter()
    n_train_sessions_scanned = 0

    def _mark_items_np(arr: np.ndarray) -> None:
        if arr.size == 0:
            return
        in_b = (arr >= 0) & (arr < len(w2v_item_bmp))
        w2v_item_bmp[arr[in_b]] = True
        if not np.all(in_b):
            w2v_item_overflow.update(int(x) for x in arr[~in_b])

    for batch in pq.ParquetFile(assert_not_banned_file(data_dir / "sessions.parquet")).iter_batches(
        columns=["session_id", "time_index", "query", "candidates", "clicked", "purchased"],
        batch_size=500_000,
    ):
        t_np = batch.column("time_index").to_numpy()
        tr_mask = t_np < train_cut
        if not np.any(tr_mask):
            continue
        sub = batch.filter(pa.array(tr_mask))
        n_train_sessions_scanned += sub.num_rows

        for q_r in sub.column("query").to_pylist():
            if q_r:
                q_s = str(q_r).strip()
                if q_s:
                    train_q_counts[q_s] += 1

        _mark_items_np(pc.list_flatten(sub.column("clicked")).to_numpy())
        _mark_items_np(pc.list_flatten(sub.column("purchased")).to_numpy())

        sids_sub = sub.column("session_id").to_pylist()
        purch_row_idx = [i for i, s_r in enumerate(sids_sub) if int(s_r) in train_purch_sids]
        if purch_row_idx:
            p_cands = sub.column("candidates").take(pa.array(purch_row_idx, type=pa.int32()))
            _mark_items_np(pc.list_flatten(p_cands).to_numpy())

    # 3. Also include `< train_cut` interacted items from user_events.parquet (`time_index < train_cut`)
    for batch in pq.ParquetFile(assert_not_banned_file(data_dir / "user_events.parquet")).iter_batches(
        columns=["time_index", "item_key"],
        batch_size=1_000_000,
    ):
        t_np = batch.column("time_index").to_numpy()
        tr_mask = t_np < train_cut
        if not np.any(tr_mask):
            continue
        sub_ik = batch.column("item_key").filter(pa.array(tr_mask)).drop_null()
        if len(sub_ik) > 0:
            _mark_items_np(sub_ik.to_numpy())

    del train_purch_sids

    # 4. Stream items.parquet keeping ONLY `< train_cut` items (zero dev-only or test-only items!)
    text_mult: collections.Counter[str] = collections.Counter(train_q_counts)
    train_item_texts: list[tuple[str, str, str, str]] = []

    items_pf = pq.ParquetFile(assert_not_banned_file(data_dir / "items.parquet"))
    avail_cols = set(items_pf.schema_arrow.names)
    cat_lvl_cols = [c for c in ("category_l1", "category_l2", "category_l3") if c in avail_cols]
    read_cols = ["item_key", "title"] + cat_lvl_cols

    for batch in items_pf.iter_batches(columns=read_cols, batch_size=500_000):
        ik_np = batch.column("item_key").to_numpy()
        in_range = (ik_np >= 0) & (ik_np < len(w2v_item_bmp))
        keep_m = np.zeros(len(ik_np), dtype=np.bool_)
        keep_m[in_range] = w2v_item_bmp[ik_np[in_range]]
        if w2v_item_overflow and not np.all(in_range):
            out_idx = np.flatnonzero(~in_range)
            for oi in out_idx:
                if int(ik_np[oi]) in w2v_item_overflow:
                    keep_m[oi] = True
        if not np.any(keep_m):
            continue
        sub = batch.filter(pa.array(keep_m))
        ti_list = sub.column("title").to_pylist()
        c1_list = sub.column("category_l1").to_pylist() if "category_l1" in cat_lvl_cols else [None] * sub.num_rows
        c2_list = sub.column("category_l2").to_pylist() if "category_l2" in cat_lvl_cols else [None] * sub.num_rows
        c3_list = sub.column("category_l3").to_pylist() if "category_l3" in cat_lvl_cols else [None] * sub.num_rows
        for ti_r, c1_r, c2_r, c3_r in zip(ti_list, c1_list, c2_list, c3_list):
            ti_s = " ".join((ti_r or "").split())
            c1_s = " ".join((c1_r or "").split())
            c2_s = " ".join((c2_r or "").split())
            c3_s = " ".join((c3_r or "").split())
            if ti_s:
                text_mult[ti_s] += 1
            if c1_s:
                text_mult[c1_s] += 1
            if c2_s:
                text_mult[c2_s] += 1
            if c3_s:
                text_mult[c3_s] += 1
            train_item_texts.append((ti_s, c1_s, c2_s, c3_s))

    n_train_w2v_items = len(train_item_texts)
    del w2v_item_bmp, w2v_item_overflow

    # 5. Build 1-indexed jieba word vocabulary strictly from `< train_cut` `text_mult`
    t_v0 = time.time()
    token_counts: collections.Counter[str] = collections.Counter()
    if len(text_mult) >= 20_000 and workers > 1 and "fork" in mp.get_all_start_methods():
        jieba.initialize()
        pairs_list = list(text_mult.items())
        n_w = min(workers, os.cpu_count() or 1)
        chunk_sz = max(1, (len(pairs_list) + n_w * 4 - 1) // (n_w * 4))
        chunks = [pairs_list[i : i + chunk_sz] for i in range(0, len(pairs_list), chunk_sz)]
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_w) as pool:
            for c_part in pool.imap_unordered(_count_jieba_chunk, chunks):
                token_counts.update(c_part)
        del pairs_list, chunks
    else:
        for s_txt, mult in text_mult.items():
            for tok in _jieba_tokens(s_txt):
                token_counts[tok] += mult

    survivors = sorted(w for w, cnt in token_counts.items() if cnt >= vocab_min_freq)
    word_to_id = {w: idx for idx, w in enumerate(survivors, start=1)}
    vocab_size = len(word_to_id) + 1
    del token_counts
    log_fn(
        f"[w2v-train-only] Built train-only jieba vocab in {time.time() - t_v0:.1f}s: "
        f"vocab_size={vocab_size} (min_freq={vocab_min_freq}, train_items={n_train_w2v_items}, "
        f"train_sessions={n_train_sessions_scanned})"
    )

    # 6. Encode `< train_cut` item & query sentences into compact CSR arrays and train gensim Word2Vec
    unique_train_strs = list(text_mult.keys())
    del text_mult
    mapped_train = _encode_unique_strings_with_vocab(unique_train_strs, word_to_id, workers=workers)
    del unique_train_strs

    empty_t: tuple[int, ...] = ()
    item_indptr = np.zeros(n_train_w2v_items + 1, dtype=np.int64)
    item_buf = array("i")
    ipos = 0
    for idx_i, (ti_s, c1_s, c2_s, c3_s) in enumerate(train_item_texts):
        for seg_s in (ti_s, c1_s, c2_s, c3_s):
            if seg_s:
                tids = mapped_train.get(seg_s, empty_t)
                if tids:
                    item_buf.extend(tids)
                    ipos += len(tids)
        item_indptr[idx_i + 1] = ipos
    del train_item_texts
    item_indices = np.frombuffer(item_buf, dtype=np.int32).copy()
    del item_buf

    q_items = list(train_q_counts.items())
    del train_q_counts
    q_indptr = np.zeros(len(q_items) + 1, dtype=np.int64)
    q_mults = np.zeros(len(q_items), dtype=np.int64)
    q_buf = array("i")
    qpos = 0
    for idx_q, (q_s, mult_q) in enumerate(q_items):
        tids = mapped_train.get(q_s, empty_t)
        if tids:
            q_buf.extend(tids)
            qpos += len(tids)
        q_indptr[idx_q + 1] = qpos
        q_mults[idx_q] = int(mult_q)
    del q_items, mapped_train
    q_indices = np.frombuffer(q_buf, dtype=np.int32).copy()
    del q_buf
    gc.collect()

    rng_init = np.random.default_rng(w2v_seed)
    w2v_mat = rng_init.normal(scale=0.1, size=(vocab_size, w2v_dim)).astype(np.float32)
    w2v_mat[0] = 0.0

    sentences = _CSRStrSentences(
        item_indptr=item_indptr,
        item_indices=item_indices,
        query_indptr=q_indptr,
        query_indices=q_indices,
        query_mults=q_mults,
        vocab_size=vocab_size,
    )
    n_trained_terms = 0
    if len(sentences) > 0 and vocab_size > 1:
        t_g0 = time.time()
        w2v_workers = max(1, min(workers, os.cpu_count() or 1))
        w2v_model = Word2Vec(
            vector_size=w2v_dim,
            window=2,
            sg=1,
            negative=5,
            min_count=w2v_min_count,
            workers=w2v_workers,
            epochs=w2v_epochs,
            seed=w2v_seed,
        )
        w2v_model.build_vocab(sentences)
        if len(w2v_model.wv) > 0:
            w2v_model.train(sentences, total_examples=w2v_model.corpus_count, epochs=w2v_epochs)
            for tid in range(1, vocab_size):
                k_str = str(tid)
                if k_str in w2v_model.wv:
                    w2v_mat[tid] = w2v_model.wv[k_str]
                    n_trained_terms += 1
        del w2v_model
        log_fn(
            f"[w2v-train-only] Trained {w2v_dim}d skip-gram Word2Vec on {len(sentences)} train-only sentences "
            f"in {time.time() - t_g0:.1f}s (filled {n_trained_terms}/{max(0, vocab_size - 1)} terms)"
        )
    w2v_mat[0] = 0.0
    del sentences, item_indptr, item_indices, q_indptr, q_indices, q_mults
    gc.collect()

    manifest = {
        "strict_train_only": True,
        "train_cut": int(train_cut),
        "w2v_dim": int(w2v_dim),
        "vocab_min_freq": int(vocab_min_freq),
        "w2v_min_count": int(w2v_min_count),
        "w2v_epochs": int(w2v_epochs),
        "w2v_seed": int(w2v_seed),
        "vocab_size": int(vocab_size),
        "n_train_sessions_scanned": int(n_train_sessions_scanned),
        "n_train_w2v_items": int(n_train_w2v_items),
        "n_trained_terms": int(n_trained_terms),
        "fit_elapsed_sec": round(time.time() - t_w0, 2),
    }

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "word_to_id_train_only.json").write_text(
            json.dumps(word_to_id, ensure_ascii=False), encoding="utf-8"
        )
        np.save(cache_dir / "w2v_train_only.npy", w2v_mat)
        (cache_dir / "w2v_train_only_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        log_fn(f"[w2v-train-only] Saved train-only w2v cache to {cache_dir}")

    return word_to_id, w2v_mat, manifest


def _pool_texts_from_frozen_train_w2v(
    item_titles: list[str],
    unique_q_strings: dict[str, int],
    word_to_id: dict[str, int],
    w2v_mat: np.ndarray,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Pools `item_w2v` and `query_w2v_bank` using ONLY frozen `< TRAIN_CUT` `word_to_id` and `w2v_mat`."""
    w2v_dim = int(w2v_mat.shape[1])
    item_w2v = np.zeros((len(item_titles), w2v_dim), dtype=np.float16)
    query_w2v_bank = np.zeros((len(unique_q_strings), w2v_dim), dtype=np.float16)

    uniq_set: set[str] = set()
    for t_s in item_titles:
        if t_s:
            uniq_set.add(t_s)
    for q_s in unique_q_strings:
        if q_s:
            uniq_set.add(q_s)

    mapped = _encode_unique_strings_with_vocab(list(uniq_set), word_to_id, workers=workers)
    del uniq_set

    # Compute mean pooled float16 vector once per unique encoded string
    pooled_by_str: dict[str, np.ndarray] = {}
    for s_txt, tids in mapped.items():
        arr_ids = np.fromiter(tids, dtype=np.int64, count=len(tids))
        pooled_by_str[s_txt] = w2v_mat[arr_ids].mean(axis=0).astype(np.float16)
    del mapped

    for lid, t_s in enumerate(item_titles):
        if lid > 0 and t_s:
            vec = pooled_by_str.get(t_s)
            if vec is not None:
                item_w2v[lid] = vec

    for q_s, q_bid in unique_q_strings.items():
        if q_bid > 0 and q_s:
            vec = pooled_by_str.get(q_s)
            if vec is not None:
                query_w2v_bank[q_bid] = vec

    del pooled_by_str
    return item_w2v, query_w2v_bank


@dataclass
class SharedCatalogTables:
    """Compact `item_key` & query lookup tables shared across splits (zero `product_key`)."""

    # Index 0 is reserved for PAD / query-only history events.
    item_w2v: np.ndarray        # [N_items + 1, 128] float16
    item_cat_id: np.ndarray     # [N_items + 1] int32
    item_brand_id: np.ndarray   # [N_items + 1] int32
    item_seller_id: np.ndarray  # [N_items + 1] int32
    item_raw_key: np.ndarray    # [N_items + 1] int64 (-1 at index 0)
    query_w2v_bank: np.ndarray  # [N_queries, 128] float16 (0 = empty query)
    num_categories: int
    num_brands: int
    num_sellers: int


@dataclass
class PackedSplit:
    """CSR-packed split for high-throughput GPU batching with zero candidate truncation."""

    name: str
    session_ids: np.ndarray       # [N] int64
    user_keys: list[str]          # len N
    cls_list: list[str]           # len N
    trap: np.ndarray              # [N] bool
    first_pos_idx: np.ndarray     # [N] int32 (canonical 0-indexed first_positive position in session candidates)
    mp_rk: np.ndarray             # [N] int32 (mem_pop baseline first_positive_rank)
    mp_rr: np.ndarray             # [N] float64
    v7_rr: np.ndarray | None      # [N] float64 (available on test_19790)

    query_bank_idx: np.ndarray    # [N] int32 -> index into SharedCatalogTables.query_w2v_bank
    pool_gate_feats: np.ndarray   # [N, POOL_GATE_DIM] float32

    hist_indptr: np.ndarray       # [N + 1] int64
    hist_local_item: np.ndarray   # [H_tot] int32 (0 for query event)
    hist_query_idx: np.ndarray    # [H_tot] int32 (query_w2v_bank index for type==3, else 0)
    hist_type_id: np.ndarray      # [H_tot] uint8 (1=click, 2=purchase, 3=query)
    hist_recency: np.ndarray      # [H_tot] float16 (log1p(T - t_h) / 14.0)

    cand_indptr: np.ndarray       # [N + 1] int64
    cand_local_item: np.ndarray   # [C_tot] int32 (1..N_items)
    cand_priors: np.ndarray       # [C_tot, PRIOR_DIM] float16
    cand_base_prior: np.ndarray   # [C_tot] float16

    def __len__(self) -> int:
        return int(len(self.session_ids))

    @property
    def cand_counts(self) -> np.ndarray:
        return self.cand_indptr[1:] - self.cand_indptr[:-1]


class GPUCollator:
    """Slices PackedSplit rows and constructs padded GPU batches on the fly."""

    def __init__(
        self,
        catalog: SharedCatalogTables,
        history_limit: int = 50,
        device: str = "cpu",
    ):
        self.history_limit = history_limit
        self.device = torch.device(device)
        self.item_w2v = torch.from_numpy(catalog.item_w2v).to(self.device)
        self.item_cat_id = torch.from_numpy(catalog.item_cat_id).to(self.device, dtype=torch.long)
        self.item_brand_id = torch.from_numpy(catalog.item_brand_id).to(self.device, dtype=torch.long)
        self.item_seller_id = torch.from_numpy(catalog.item_seller_id).to(self.device, dtype=torch.long)
        self.item_raw_key = torch.from_numpy(catalog.item_raw_key).to(self.device)
        self.query_w2v_bank = torch.from_numpy(catalog.query_w2v_bank).to(self.device)

    def collate(self, split: PackedSplit, indices: np.ndarray) -> dict[str, torch.Tensor]:
        bsz = len(indices)
        L = self.history_limit

        h_starts = split.hist_indptr[indices]
        h_ends = split.hist_indptr[indices + 1]
        h_lens = np.minimum(h_ends - h_starts, L)

        c_starts = split.cand_indptr[indices]
        c_ends = split.cand_indptr[indices + 1]
        c_lens = c_ends - c_starts
        max_c = int(c_lens.max()) if bsz > 0 else 1

        h_item_mat = np.zeros((bsz, L), dtype=np.int32)
        h_qidx_mat = np.zeros((bsz, L), dtype=np.int32)
        h_type_mat = np.zeros((bsz, L), dtype=np.int64)
        h_rec_mat = np.zeros((bsz, L), dtype=np.float32)
        h_valid_mat = np.zeros((bsz, L), dtype=np.bool_)

        c_item_mat = np.zeros((bsz, max_c), dtype=np.int32)
        c_priors_mat = np.zeros((bsz, max_c, PRIOR_DIM), dtype=np.float32)
        c_base_mat = np.zeros((bsz, max_c), dtype=np.float32)
        c_valid_mat = np.zeros((bsz, max_c), dtype=np.bool_)

        for b in range(bsz):
            hl = int(h_lens[b])
            if hl > 0:
                he = int(h_ends[b])
                hs = he - hl  # most recent L chronological events
                h_item_mat[b, :hl] = split.hist_local_item[hs:he]
                h_qidx_mat[b, :hl] = split.hist_query_idx[hs:he]
                h_type_mat[b, :hl] = split.hist_type_id[hs:he]
                h_rec_mat[b, :hl] = split.hist_recency[hs:he]
                h_valid_mat[b, :hl] = True

            cl = int(c_lens[b])
            cs, ce = int(c_starts[b]), int(c_ends[b])
            c_item_mat[b, :cl] = split.cand_local_item[cs:ce]
            c_priors_mat[b, :cl] = split.cand_priors[cs:ce]
            c_base_mat[b, :cl] = split.cand_base_prior[cs:ce]
            c_valid_mat[b, :cl] = True

        dev = self.device
        h_item_t = torch.from_numpy(h_item_mat).to(dev, dtype=torch.long)
        h_qidx_t = torch.from_numpy(h_qidx_mat).to(dev, dtype=torch.long)
        h_type_t = torch.from_numpy(h_type_mat).to(dev, dtype=torch.long)
        h_valid_t = torch.from_numpy(h_valid_mat).to(dev)

        c_item_t = torch.from_numpy(c_item_mat).to(dev, dtype=torch.long)
        c_valid_t = torch.from_numpy(c_valid_mat).to(dev)

        hist_item_w2v = self.item_w2v[h_item_t]
        hist_q_w2v = self.query_w2v_bank[h_qidx_t]
        hist_w2v = torch.where((h_type_t == 3).unsqueeze(-1), hist_q_w2v, hist_item_w2v).float()

        hist_item_key = torch.where(
            h_valid_t & (h_type_t != 3),
            self.item_raw_key[h_item_t],
            torch.full_like(h_item_t, -1),
        )
        cand_item_key = torch.where(c_valid_t, self.item_raw_key[c_item_t], torch.full_like(c_item_t, -3))

        q_bank_t = torch.from_numpy(split.query_bank_idx[indices]).to(dev, dtype=torch.long)
        query_w2v = self.query_w2v_bank[q_bank_t].float()

        return {
            "hist_w2v": hist_w2v,
            "hist_cat_id": self.item_cat_id[h_item_t],
            "hist_brand_id": self.item_brand_id[h_item_t],
            "hist_seller_id": self.item_seller_id[h_item_t],
            "hist_type_id": h_type_t,
            "hist_recency": torch.from_numpy(h_rec_mat).to(dev),
            "hist_valid": h_valid_t,
            "hist_lengths": torch.from_numpy(h_lens).to(dev, dtype=torch.long),
            "hist_item_key": hist_item_key,
            "query_w2v": query_w2v,
            "pool_gate_feats": torch.from_numpy(split.pool_gate_feats[indices]).to(dev),
            "cand_w2v": self.item_w2v[c_item_t].float(),
            "cand_cat_id": self.item_cat_id[c_item_t],
            "cand_brand_id": self.item_brand_id[c_item_t],
            "cand_seller_id": self.item_seller_id[c_item_t],
            "cand_priors": torch.from_numpy(c_priors_mat).to(dev),
            "cand_base_prior": torch.from_numpy(c_base_mat).to(dev),
            "cand_valid": c_valid_t,
            "cand_item_key": cand_item_key,
            "first_pos_idx": torch.from_numpy(split.first_pos_idx[indices]).to(dev, dtype=torch.long),
        }


def _zscore_cols_inplace(mat: np.ndarray, cols: tuple[int, ...], out_offset: int) -> None:
    for k, col in enumerate(cols):
        v = mat[:, col]
        mu = float(v.mean())
        sd = float(v.std()) + 1e-6
        mat[:, out_offset + k] = (v - mu) / sd


def load_and_pack_kuaisearch(
    data_dir: str | Path,
    dev_split_json_path: str | Path,
    v7_test_ranks_jsonl_path: str | Path,
    train_w2v_cache_dir: str | Path | None = None,
    w2v_dim: int = 128,
    vocab_min_freq: int = 5,
    w2v_min_count: int = 5,
    w2v_epochs: int = 3,
    w2v_workers: int = 8,
    history_limit: int = 50,
    train_cut: int = TRAIN_CUT,
    test_cut: int = TEST_CUT,
    strict_v11_counts: bool = True,
    pure_sequence: bool = False,
    log_fn: Callable[[str], None] = print,
) -> tuple[SharedCatalogTables, PackedSplit, PackedSplit, PackedSplit, dict[str, Any]]:
    """Loads KuaiSearch v1.1 with strictly `< train_cut` train-only Word2Vec/vocabs and zero `product_key`."""
    t0 = time.time()
    data_dir = Path(data_dir)
    assert_no_banned_files_loaded(data_dir)

    # 1. Load locked split definitions & v7 canonical test session order
    with open(dev_split_json_path, "r", encoding="utf-8") as fh:
        dev_splits = json.load(fh)
    dev5000_set = {int(x) for x in dev_splits["dev5000"]}
    dev_holdout_set = {int(x) for x in dev_splits["dev_holdout"]}
    if strict_v11_counts:
        assert len(dev5000_set) == 5000, f"Expected 5000 dev5000 sids, got {len(dev5000_set)}"
        assert len(dev_holdout_set) == 15738, f"Expected 15738 dev_holdout sids, got {len(dev_holdout_set)}"

    v7_rows: list[dict[str, Any]] = []
    with open(v7_test_ranks_jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                v7_rows.append(json.loads(line))
    if strict_v11_counts:
        assert len(v7_rows) == 19790, f"Expected 19790 v7 test rows, got {len(v7_rows)}"
    v7_ordered_sids = [int(r["sid"]) for r in v7_rows]
    v7_by_sid = {int(r["sid"]): r for r in v7_rows}
    test_set = set(v7_ordered_sids)

    # 2. Load canonical first_positive purchase label per session (matching v7_alwayson / DCN-v2 / CatBoost)
    log_fn("[data] 1/7 Reading labels.parquet (canonical first_positive purchase_item_key per session)...")
    lab_tbl = pq.read_table(
        assert_not_banned_file(data_dir / "labels.parquet"),
        columns=["session_id", "part", "row_type", "purchase_item_key", "target_class_item"],
        filters=[("row_type", "=", "purchase")],
    )
    first_pos_by_sid: dict[int, int] = {}
    first_cls_by_sid: dict[int, str] = {}
    purchase_row_cnt_by_sid: collections.Counter[int] = collections.Counter()
    sids_by_part: dict[str, set[int]] = {"train": set(), "dev": set(), "test": set()}
    for sid_r, part_r, pik_r, cls_r in zip(
        lab_tbl.column("session_id").to_pylist(),
        lab_tbl.column("part").to_pylist(),
        lab_tbl.column("purchase_item_key").to_pylist(),
        lab_tbl.column("target_class_item").to_pylist(),
    ):
        sid = int(sid_r)
        pik = int(pik_r)
        p = str(part_r)
        if p not in sids_by_part:
            continue
        sids_by_part[p].add(sid)
        purchase_row_cnt_by_sid[sid] += 1
        if sid not in first_pos_by_sid:
            first_pos_by_sid[sid] = pik
            first_cls_by_sid[sid] = str(cls_r)
    del lab_tbl

    assert sids_by_part["dev"] == (dev5000_set | dev_holdout_set), "dev split union mismatch vs labels.parquet"
    assert sids_by_part["test"] == test_set, "test split mismatch vs v7_alwayson_test_ranks.jsonl"
    assert_split_disjointness(sids_by_part["train"], dev5000_set, dev_holdout_set, test_set)
    n_test_multi_purch = sum(1 for sid in test_set if purchase_row_cnt_by_sid[sid] > 1)
    n_dev5000_multi_purch = sum(1 for sid in dev5000_set if purchase_row_cnt_by_sid[sid] > 1)
    del purchase_row_cnt_by_sid
    log_fn(
        f"[data] Verified zero split overlap: train_all={len(sids_by_part['train'])}, "
        f"dev5000={len(dev5000_set)} (multi_purch={n_dev5000_multi_purch}), "
        f"dev_holdout={len(dev_holdout_set)} (UNTOUCHED), "
        f"test={len(test_set)} (multi_purch={n_test_multi_purch}, evaluated via first_positive_rank ONLY)"
    )

    # 3. Scan sessions.parquet: load ONLY train_purch + dev5000 + test_19790 (NEVER dev_holdout!)
    log_fn("[data] 2/7 Scanning sessions.parquet for temporal cutoffs & permitted sessions...")
    permitted_load_sids = sids_by_part["train"] | dev5000_set | test_set
    assert len(permitted_load_sids & dev_holdout_set) == 0

    ses_meta: dict[int, tuple[str, int, str, list[int]]] = {}
    train_seen_bmp = np.zeros(18_000_000, dtype=np.bool_)
    train_seen_overflow: set[int] = set()
    total_train_all_sessions = 0

    for batch in pq.ParquetFile(assert_not_banned_file(data_dir / "sessions.parquet")).iter_batches(
        columns=["session_id", "user_key", "time_index", "query", "candidates"],
        batch_size=500_000,
    ):
        t_np = batch.column("time_index").to_numpy()
        tr_mask_np = t_np < train_cut
        total_train_all_sessions += int(tr_mask_np.sum())
        if np.any(tr_mask_np):
            flat_tr_cands = pc.list_flatten(
                batch.column("candidates").filter(pa.array(tr_mask_np))
            ).to_numpy()
            if flat_tr_cands.size > 0:
                in_bmp = (flat_tr_cands >= 0) & (flat_tr_cands < len(train_seen_bmp))
                train_seen_bmp[flat_tr_cands[in_bmp]] = True
                if not np.all(in_bmp):
                    train_seen_overflow.update(int(x) for x in flat_tr_cands[~in_bmp])

        sids_col = batch.column("session_id").to_pylist()
        keep_idx = [i for i, sid_r in enumerate(sids_col) if int(sid_r) in permitted_load_sids]
        if keep_idx:
            sub_b = batch.take(pa.array(keep_idx, type=pa.int32()))
            for sid_r, u_r, t_r, q_r, c_r in zip(
                sub_b.column("session_id").to_pylist(),
                sub_b.column("user_key").to_pylist(),
                sub_b.column("time_index").to_pylist(),
                sub_b.column("query").to_pylist(),
                sub_b.column("candidates").to_pylist(),
            ):
                sid = int(sid_r)
                assert sid not in dev_holdout_set
                ses_meta[sid] = (str(u_r), int(t_r), q_r or "", list(c_r))

    valid_tr = [
        sid
        for sid in sids_by_part["train"]
        if sid in ses_meta and first_pos_by_sid[sid] in ses_meta[sid][3]
    ]
    valid_tr.sort(key=lambda sid: (ses_meta[sid][1], sid))
    sel_dv = sorted(dev5000_set, key=lambda sid: (ses_meta[sid][1], sid))
    sel_te = v7_ordered_sids

    max_tr_t = ses_meta[valid_tr[-1]][1]
    min_dv_t = ses_meta[sel_dv[0]][1]
    max_dv_t = ses_meta[sel_dv[-1]][1]
    min_te_t = min(ses_meta[s][1] for s in sel_te)
    assert max_tr_t < train_cut <= min_dv_t and max_dv_t < test_cut <= min_te_t, (
        f"Temporal boundary violation: max_tr={max_tr_t}, dv=[{min_dv_t},{max_dv_t}], min_te={min_te_t}"
    )

    bucket_edges = [ses_meta[valid_tr[int(i * len(valid_tr) / N_BUCKETS)]][1] for i in range(N_BUCKETS)]
    bucket_edges.append(train_cut)
    warmup_cut = bucket_edges[WARMUP_BUCKETS]
    sel_tr = [sid for sid in valid_tr if ses_meta[sid][1] >= warmup_cut]

    def get_train_bucket(t_val: int) -> int:
        if t_val < warmup_cut:
            return 0
        for k in range(WARMUP_BUCKETS, N_BUCKETS):
            if t_val < bucket_edges[k + 1]:
                return k
        return N_BUCKETS - 1

    target_sids = set(sel_tr) | set(sel_dv) | set(sel_te)
    assert len(target_sids & dev_holdout_set) == 0

    # 4. Build strictly < T user history using ONLY `item_key` (NEVER `product_key`!)
    log_fn("[data] 3/7 Loading user_events.parquet (item_key ONLY) & history.parquet (query events)...")
    needed_users = {ses_meta[sid][0] for sid in target_sids}
    ue_by_user: dict[str, list[tuple[int, int, int, int]]] = collections.defaultdict(list)
    for batch in pq.ParquetFile(assert_not_banned_file(data_dir / "user_events.parquet")).iter_batches(
        columns=["user_key", "session_id", "time_index", "type", "item_key"],
        batch_size=1_000_000,
    ):
        for u_r, esid_r, t_r, ty_r, ik_r in zip(
            batch.column("user_key").to_pylist(),
            batch.column("session_id").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("type").to_pylist(),
            batch.column("item_key").to_pylist(),
        ):
            if ik_r is None:
                continue
            ik_i = int(ik_r)
            t_i = int(t_r)
            if t_i < train_cut:
                if 0 <= ik_i < len(train_seen_bmp):
                    train_seen_bmp[ik_i] = True
                else:
                    train_seen_overflow.add(ik_i)
            if u_r in needed_users:
                type_id = 2 if ty_r == "purchase" else 1
                ue_by_user[str(u_r)].append((t_i, int(esid_r), type_id, ik_i))
    for u in ue_by_user:
        ue_by_user[u].sort(key=lambda x: x[0])

    n_train_seen = int(train_seen_bmp.sum()) + len(train_seen_overflow)
    log_fn(
        f"[data] Active sessions: train={len(sel_tr)} (t>={warmup_cut}), dev5000={len(sel_dv)}, "
        f"test={len(sel_te)}; train_seen_items (<{train_cut})={n_train_seen}"
    )

    hist_queries_by_sid: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
    hist_path = assert_not_banned_file(data_dir / "history.parquet")
    if hist_path.exists():
        for batch in pq.ParquetFile(hist_path).iter_batches(
            columns=["session_id", "event_rank", "type", "time_index", "query"],
            batch_size=2_000_000,
        ):
            for sid_r, er_r, ty_r, t_r, q_r in zip(
                batch.column("session_id").to_pylist(),
                batch.column("event_rank").to_pylist(),
                batch.column("type").to_pylist(),
                batch.column("time_index").to_pylist(),
                batch.column("query").to_pylist(),
            ):
                if ty_r == "query" and er_r is not None and int(er_r) < 40:
                    sid_i = int(sid_r)
                    if sid_i in target_sids and q_r:
                        if len(hist_queries_by_sid[sid_i]) < 10:
                            hist_queries_by_sid[sid_i].append((int(t_r), str(q_r)))

    # Assemble chronological L=50 history & collect referenced items + unique queries
    needed_items: set[int] = set()
    unique_q_strings: dict[str, int] = {"": 0}
    hist_seq_by_sid: dict[int, list[tuple[int, int, int, int, str]]] = {}

    for sid in target_sids:
        u, T, q_s, cands = ses_meta[sid]
        needed_items.update(cands)
        if q_s and q_s not in unique_q_strings:
            unique_q_strings[q_s] = len(unique_q_strings)

        hu = ue_by_user.get(u)
        recent_items_ev: list[tuple[int, int, int, int, str]] = []
        if hu:
            cut_idx = bisect.bisect_left(hu, (T, -1, -1, -1))
            start_idx = max(0, cut_idx - history_limit)
            for j in range(start_idx, cut_idx):
                ev_t, ev_sid, ty_id, ik = hu[j]
                if ev_sid != sid:
                    recent_items_ev.append((ev_t, ev_sid, ty_id, ik, ""))

        q_evs = hist_queries_by_sid.get(sid, [])
        merged_ev = list(recent_items_ev)
        for qt, qs in q_evs:
            if qt < T:
                if qs not in unique_q_strings:
                    unique_q_strings[qs] = len(unique_q_strings)
                merged_ev.append((qt, -1, 3, -1, qs))

        merged_ev.sort(key=lambda x: x[0])
        if len(merged_ev) > history_limit:
            if len(recent_items_ev) >= history_limit - 10 and q_evs:
                kept_items = recent_items_ev[-(history_limit - min(8, len(q_evs))) :]
                kept_qs = sorted([(qt, -1, 3, -1, qs) for qt, qs in q_evs if qt < T], key=lambda x: x[0])[-8:]
                merged_ev = sorted(kept_items + kept_qs, key=lambda x: x[0])[-history_limit:]
            else:
                merged_ev = merged_ev[-history_limit:]

        assert_strict_causal_history(sid, T, merged_ev)
        hist_seq_by_sid[sid] = merged_ev
        for _, _, ty_id, ik, _ in merged_ev:
            if ty_id != 3 and ik >= 0:
                needed_items.add(ik)

    del hist_queries_by_sid
    gc.collect()
    log_fn(
        f"[data] Built strict < T item_key-only histories for {len(hist_seq_by_sid)} sessions; "
        f"needed_items={len(needed_items)}, unique_queries={len(unique_q_strings)}"
    )

    # 5. Stream items.parquet WITHOUT `product_key`: fit `< train_cut` vocabs & BM25 IDF ONLY on `in_train`
    log_fn("[data] 4/7 Streaming items.parquet (NO product_key) for strictly < TRAIN_CUT vocabs & BM25 IDF...")
    cat_counts: collections.Counter[str] = collections.Counter()
    brand_counts: collections.Counter[str] = collections.Counter()
    seller_counts: collections.Counter[int] = collections.Counter()
    bigram_df: collections.Counter[str] = collections.Counter()
    n_train_docs = 0
    tot_train_bigrams = 0

    # raw_item_key -> (title_clean, cat_key, brand_clean, seller_key)
    raw_item_meta: dict[int, tuple[str, str, str, int | None]] = {}

    for batch in pq.ParquetFile(assert_not_banned_file(data_dir / "items.parquet")).iter_batches(
        columns=["item_key", "title", "category_key", "brand_name", "brand_is_null", "seller_key"],
        batch_size=500_000,
    ):
        ik_np = batch.column("item_key").to_numpy()
        in_range = (ik_np >= 0) & (ik_np < len(train_seen_bmp))
        in_tr_arr = np.zeros(len(ik_np), dtype=np.bool_)
        in_tr_arr[in_range] = train_seen_bmp[ik_np[in_range]]
        if train_seen_overflow and not np.all(in_range):
            for oi in np.flatnonzero(~in_range):
                if int(ik_np[oi]) in train_seen_overflow:
                    in_tr_arr[oi] = True

        in_need_arr = np.isin(ik_np, np.fromiter(needed_items, dtype=np.int64, count=len(needed_items))) if len(needed_items) <= 200_000 else np.array([int(x) in needed_items for x in ik_np], dtype=np.bool_)
        keep_arr = in_tr_arr | in_need_arr
        if not np.any(keep_arr):
            continue

        sub = batch.filter(pa.array(keep_arr))
        sub_tr = in_tr_arr[keep_arr]
        sub_need = in_need_arr[keep_arr]

        for idx_sub, (ik_r, ti_r, ck_r, br_r, bn_r, sk_r) in enumerate(
            zip(
                sub.column("item_key").to_pylist(),
                sub.column("title").to_pylist(),
                sub.column("category_key").to_pylist(),
                sub.column("brand_name").to_pylist(),
                sub.column("brand_is_null").to_pylist(),
                sub.column("seller_key").to_pylist(),
            )
        ):
            ik = int(ik_r)
            ti_c = " ".join((ti_r or "").split())
            ck_c = " ".join((ck_r or "").split())
            br_c = _clean_brand(br_r, bn_r)
            sk_i = int(sk_r) if sk_r is not None else None

            if bool(sub_tr[idx_sub]):
                if ck_c:
                    cat_counts[ck_c] += 1
                if br_c:
                    brand_counts[br_c] += 1
                if sk_i is not None:
                    seller_counts[sk_i] += 1
                g = _char_bigrams(ti_c)
                n_train_docs += 1
                tot_train_bigrams += len(g)
                if g:
                    bigram_df.update(set(g))

            if bool(sub_need[idx_sub]):
                raw_item_meta[ik] = (ti_c, ck_c, br_c, sk_i)

    del train_seen_bmp, train_seen_overflow
    gc.collect()

    # Vocab mappings strictly from `< train_cut` (0=PAD, 1=UNK; for brand 2=NULL)
    cat_to_id = {c: idx for idx, c in enumerate(sorted(cat_counts.keys()), start=2)}
    min_brand_f = 3 if strict_v11_counts else 1
    min_seller_f = 10 if strict_v11_counts else 1
    brand_survivors = sorted(b for b, cnt in brand_counts.items() if cnt >= min_brand_f)
    brand_to_id = {b: idx for idx, b in enumerate(brand_survivors, start=3)}
    seller_survivors = sorted(s for s, cnt in seller_counts.items() if cnt >= min_seller_f)
    seller_to_id = {s: idx for idx, s in enumerate(seller_survivors, start=2)}

    n_docs_safe = max(1, n_train_docs)
    avg_doc_len = max(1.0, tot_train_bigrams / n_docs_safe)
    bigram_idf = {
        g: math.log(1.0 + (n_docs_safe - df_c + 0.5) / (df_c + 0.5)) for g, df_c in bigram_df.items()
    }
    del cat_counts, brand_counts, seller_counts, bigram_df
    gc.collect()

    sorted_needed_items = sorted(needed_items)
    n_items = len(sorted_needed_items)
    item_to_local = {ik: lid for lid, ik in enumerate(sorted_needed_items, start=1)}

    item_cat_id = np.zeros(n_items + 1, dtype=np.int32)
    item_brand_id = np.zeros(n_items + 1, dtype=np.int32)
    item_seller_id = np.zeros(n_items + 1, dtype=np.int32)
    item_raw_key = np.full(n_items + 1, -1, dtype=np.int64)
    item_titles: list[str] = [""] * (n_items + 1)

    for ik, lid in item_to_local.items():
        item_raw_key[lid] = ik
        meta = raw_item_meta.get(ik)
        if meta is None:
            item_cat_id[lid] = 1
            item_brand_id[lid] = 2
            item_seller_id[lid] = 1
        else:
            ti_c, ck_c, br_c, sk_i = meta
            item_titles[lid] = ti_c
            item_cat_id[lid] = cat_to_id.get(ck_c, 1) if ck_c else 1
            item_brand_id[lid] = 2 if not br_c else brand_to_id.get(br_c, 1)
            item_seller_id[lid] = 1 if sk_i is None else seller_to_id.get(sk_i, 1)

    log_fn(
        f"[data] Train-only vocabs (<{train_cut}): categories={len(cat_to_id)+2}, "
        f"brands={len(brand_to_id)+3}, sellers={len(seller_to_id)+2}, bm25_bigrams={len(bigram_idf)}"
    )

    # 6. Fit (or load verified cached) strictly `< train_cut` jieba vocab + Word2Vec and pool text vectors
    log_fn(f"[data] 5/7 Fitting/loading strictly < {train_cut} train-only Word2Vec & pooling item/query vectors...")
    cache_p = Path(train_w2v_cache_dir) if train_w2v_cache_dir is not None else None
    word_to_id, w2v_mat, w2v_manifest = fit_or_load_train_only_w2v(
        data_dir=data_dir,
        train_cut=train_cut,
        w2v_dim=w2v_dim,
        vocab_min_freq=vocab_min_freq,
        w2v_min_count=w2v_min_count,
        w2v_epochs=w2v_epochs,
        w2v_seed=0,
        workers=w2v_workers,
        cache_dir=cache_p,
        log_fn=log_fn,
    )
    item_w2v, query_w2v_bank = _pool_texts_from_frozen_train_w2v(
        item_titles=item_titles,
        unique_q_strings=unique_q_strings,
        word_to_id=word_to_id,
        w2v_mat=w2v_mat,
        workers=w2v_workers,
    )
    del word_to_id, w2v_mat
    gc.collect()

    item_w2v_norm = item_w2v.astype(np.float32)
    item_norms = np.linalg.norm(item_w2v_norm, axis=1, keepdims=True)
    item_w2v_unit = item_w2v_norm / np.maximum(item_norms, 1e-6)
    del item_w2v_norm, item_norms

    q_w2v_norm = query_w2v_bank.astype(np.float32)
    q_norms = np.linalg.norm(q_w2v_norm, axis=1, keepdims=True)
    q_w2v_unit = q_w2v_norm / np.maximum(q_norms, 1e-6)
    del q_w2v_norm, q_norms

    # 7. Single causal pass over sessions.parquet STRICTLY < train_cut (ZERO `product_key` counters!)
    b_i_imp = [collections.Counter() for _ in range(N_BUCKETS)]
    b_i_clk = [collections.Counter() for _ in range(N_BUCKETS)]
    b_i_pur = [collections.Counter() for _ in range(N_BUCKETS)]
    b_c_imp = [collections.Counter() for _ in range(N_BUCKETS)]
    b_c_pur = [collections.Counter() for _ in range(N_BUCKETS)]
    b_s_imp = [collections.Counter() for _ in range(N_BUCKETS)]
    b_s_clk = [collections.Counter() for _ in range(N_BUCKETS)]
    b_s_pur = [collections.Counter() for _ in range(N_BUCKETS)]
    b_qi_imp = [collections.Counter() for _ in range(N_BUCKETS)]
    b_qi_clk = [collections.Counter() for _ in range(N_BUCKETS)]
    b_qi_pur = [collections.Counter() for _ in range(N_BUCKETS)]
    b_ses_cnt = [0] * N_BUCKETS

    if pure_sequence:
        log_fn(
            f"[data] 6/7 [pure_sequence=True] Skipping handcrafted funnel priors; "
            f"scanning < {train_cut} item_key purchases for read-only dev5000 mem_pop benchmark..."
        )
        for batch in pq.ParquetFile(assert_not_banned_file(data_dir / "sessions.parquet")).iter_batches(
            columns=["time_index", "purchased"],
            batch_size=500_000,
        ):
            for t_r, purs_r in zip(
                batch.column("time_index").to_pylist(),
                batch.column("purchased").to_pylist(),
            ):
                t = int(t_r)
                if t >= train_cut:
                    continue
                bk = get_train_bucket(t)
                b_ses_cnt[bk] += 1
                if purs_r:
                    for c in purs_r:
                        if c in item_to_local:
                            b_i_pur[bk][c] += 1
    else:
        log_fn(f"[data] 6/7 Accumulating strictly causal (< {train_cut}) item_key behavioral funnels...")
        needed_qi: set[tuple[str, int]] = set()
        for sid in target_sids:
            _, _, q_s, cands = ses_meta[sid]
            if q_s:
                for c in cands:
                    needed_qi.add((q_s, c))
        needed_sellers = {m[3] for m in raw_item_meta.values() if m[3] is not None}

        for batch in pq.ParquetFile(assert_not_banned_file(data_dir / "sessions.parquet")).iter_batches(
            columns=["time_index", "query", "candidates", "clicked", "purchased"],
            batch_size=500_000,
        ):
            for t_r, q_r, cands_r, clks_r, purs_r in zip(
                batch.column("time_index").to_pylist(),
                batch.column("query").to_pylist(),
                batch.column("candidates").to_pylist(),
                batch.column("clicked").to_pylist(),
                batch.column("purchased").to_pylist(),
            ):
                t = int(t_r)
                if t >= train_cut:
                    continue  # HARD CUTOFF: zero dev or test sessions ever enter priors!
                bk = get_train_bucket(t)
                b_ses_cnt[bk] += 1
                q_s = q_r or ""

                if cands_r:
                    for c in cands_r:
                        lid = item_to_local.get(c)
                        if lid is not None:
                            b_i_imp[bk][c] += 1
                            b_c_imp[bk][int(item_cat_id[lid])] += 1
                            meta = raw_item_meta.get(c)
                            if meta is not None and meta[3] is not None and meta[3] in needed_sellers:
                                b_s_imp[bk][meta[3]] += 1
                            if q_s and (q_s, c) in needed_qi:
                                b_qi_imp[bk][(q_s, c)] += 1
                if clks_r:
                    for c in clks_r:
                        lid = item_to_local.get(c)
                        if lid is not None:
                            b_i_clk[bk][c] += 1
                            meta = raw_item_meta.get(c)
                            if meta is not None and meta[3] is not None and meta[3] in needed_sellers:
                                b_s_clk[bk][meta[3]] += 1
                            if q_s and (q_s, c) in needed_qi:
                                b_qi_clk[bk][(q_s, c)] += 1
                if purs_r:
                    for c in purs_r:
                        lid = item_to_local.get(c)
                        if lid is not None:
                            b_i_pur[bk][c] += 1
                            b_c_pur[bk][int(item_cat_id[lid])] += 1
                            meta = raw_item_meta.get(c)
                            if meta is not None and meta[3] is not None and meta[3] in needed_sellers:
                                b_s_pur[bk][meta[3]] += 1
                            if q_s and (q_s, c) in needed_qi:
                                b_qi_pur[bk][(q_s, c)] += 1

        del needed_qi, needed_sellers
    gc.collect()

    # 8. Feature builder for a single session using ONLY `item_key` and `first_pos`
    def build_session_features(
        sid: int,
        cum_counters: list[collections.Counter],
        rate_scale: float,
        compute_priors: bool = True,
        compute_mp_ref: bool = True,
    ) -> dict[str, Any]:
        (
            i_imp,
            i_clk,
            i_pur,
            c_imp,
            c_pur,
            s_imp,
            s_clk,
            s_pur,
            qi_imp,
            qi_clk,
            qi_pur,
        ) = cum_counters

        u, T, q_s, cands_orig = ses_meta[sid]
        first_pos = first_pos_by_sid[sid]

        # Full < T user_events history (`item_key` ONLY) for exact TRAP & mem_pop definition
        hu = ue_by_user.get(u, [])
        cut_idx = bisect.bisect_left(hu, (T, -1, -1, -1))
        hb_full: set[int] = set()
        hc_full: set[int] = set()
        for j in range(cut_idx):
            ev_t, ev_sid, ty_id, ik = hu[j]
            assert ev_t < T
            if ev_sid == sid:
                continue
            if ty_id == 2:
                hb_full.add(ik)
            else:
                hc_full.add(ik)
        hk_full = hb_full | hc_full
        trap_flag = any(c in hk_full for c in cands_orig) and (first_pos not in hk_full)

        # Deterministic per-session candidate permutation matching run_v7_rich.py / DCN-v2 / CatBoost (`v7-{sid}`)
        rng = random.Random(f"v7-{sid}")
        cands = list(cands_orig)
        rng.shuffle(cands)
        n_cands = len(cands)
        c_lids = np.array([item_to_local[c] for c in cands], dtype=np.int32)
        first_pos_idx = int(cands.index(first_pos))
        q_bid = unique_q_strings.get(q_s, 0)

        h_seq = hist_seq_by_sid[sid]
        n_h = len(h_seq)
        h_lids = np.zeros(n_h, dtype=np.int32)
        h_qidxs = np.zeros(n_h, dtype=np.int32)
        h_types = np.zeros(n_h, dtype=np.uint8)
        h_recs = np.zeros(n_h, dtype=np.float16)

        if not compute_priors and not compute_mp_ref:
            for idx_h, (ev_t, _, ty_id, ik, qs) in enumerate(h_seq):
                h_types[idx_h] = ty_id
                h_recs[idx_h] = np.float16(math.log1p(max(0, T - ev_t)) / 14.0)
                if ty_id == 3:
                    h_qidxs[idx_h] = unique_q_strings.get(qs, 0)
                else:
                    h_lids[idx_h] = item_to_local[ik]
            return {
                "sid": sid,
                "user_key": u,
                "cls": first_cls_by_sid[sid],
                "trap": trap_flag,
                "first_pos_idx": first_pos_idx,
                "mp_rk": 1,
                "mp_rr": 1.0,
                "q_bid": q_bid,
                "pool_gate": np.zeros(POOL_GATE_DIM, dtype=np.float32),
                "h_lids": h_lids,
                "h_qidxs": h_qidxs,
                "h_types": h_types,
                "h_recs": h_recs,
                "c_lids": c_lids,
                "c_priors": np.zeros((n_cands, PRIOR_DIM), dtype=np.float16),
                "c_base_prior": np.zeros(n_cands, dtype=np.float16),
            }

        h_item_set: set[int] = set()
        h_purch_items: set[int] = set()
        h_cat_bought: set[int] = set()
        h_cat_clicked: set[int] = set()
        h_brands: set[int] = set()
        h_sellers: set[int] = set()
        bought_lids: list[int] = []
        clicked_lids: list[int] = []
        item_min_rec: dict[int, float] = {}
        item_cnt_in_H: collections.Counter[int] = collections.Counter()

        for idx_h, (ev_t, _, ty_id, ik, qs) in enumerate(h_seq):
            rec_val = math.log1p(max(0, T - ev_t)) / 14.0
            h_types[idx_h] = ty_id
            h_recs[idx_h] = np.float16(rec_val)
            if ty_id == 3:
                h_qidxs[idx_h] = unique_q_strings.get(qs, 0)
            else:
                lid = item_to_local[ik]
                h_lids[idx_h] = lid
                h_item_set.add(ik)
                item_cnt_in_H[ik] += 1
                if ik not in item_min_rec or rec_val < item_min_rec[ik]:
                    item_min_rec[ik] = rec_val
                cid_h = int(item_cat_id[lid])
                bid_h = int(item_brand_id[lid])
                sid_h = int(item_seller_id[lid])
                if bid_h > 2:
                    h_brands.add(bid_h)
                if sid_h > 1:
                    h_sellers.add(sid_h)
                if ty_id == 2:
                    h_purch_items.add(ik)
                    if cid_h > 1:
                        h_cat_bought.add(cid_h)
                    bought_lids.append(lid)
                else:
                    if cid_h > 1:
                        h_cat_clicked.add(cid_h)
                    clicked_lids.append(lid)

        # Lexical BM25 (strictly `< train_cut` bigram_idf ONLY) + train-only w2v similarities
        q_vec_u = q_w2v_unit[q_bid]
        q_vec_raw = query_w2v_bank[q_bid].astype(np.float32)
        c_vecs_u = item_w2v_unit[c_lids]
        c_vecs_raw = item_w2v[c_lids].astype(np.float32)
        cos_qc = c_vecs_u @ q_vec_u
        dot_qc = (c_vecs_raw @ q_vec_raw) / 10.0

        if bought_lids:
            b_u = item_w2v_unit[np.array(bought_lids[-15:], dtype=np.int32)]
            max_cos_bought = (c_vecs_u @ b_u.T).max(axis=1)
        else:
            max_cos_bought = np.zeros(n_cands, dtype=np.float32)

        if clicked_lids:
            cl_u = item_w2v_unit[np.array(clicked_lids[-20:], dtype=np.int32)]
            max_cos_clicked = (c_vecs_u @ cl_u.T).max(axis=1)
        else:
            max_cos_clicked = np.zeros(n_cands, dtype=np.float32)

        qg = set(_char_bigrams(q_s))
        bm = np.zeros(n_cands, dtype=np.float32)
        if qg:
            for idx_c, lid in enumerate(c_lids):
                ti_s = item_titles[int(lid)]
                if not ti_s:
                    continue
                gr = _char_bigrams(ti_s)
                if not gr:
                    continue
                cs = set(gr)
                hit = qg & cs
                if hit:
                    db = 1.2 * (0.25 + 0.75 * len(gr) / avg_doc_len)
                    tf = collections.Counter(gr)
                    s_val = 0.0
                    for gt in hit:
                        s_val += bigram_idf.get(gt, 0.0) * tf[gt] * 2.2 / (tf[gt] + db)
                    bm[idx_c] = s_val
        bmm = float(bm.mean())
        bms = float(bm.std()) + 1e-6
        bm_z = (bm - bmm) / bms
        bm_order = sorted(range(n_cands), key=lambda i: -float(bm[i]) - 1e-9 * rng.random())
        bm_rk = np.empty(n_cands, dtype=np.int32)
        for rk_i, ci in enumerate(bm_order, 1):
            bm_rk[ci] = rk_i

        # Baseline mem_pop `first_positive_rank` on full uncapped list
        sc_base = np.array(
            [math.log1p(rate_scale * i_pur[c]) - 0.5 * math.log(int(bm_rk[i])) for i, c in enumerate(cands)],
            dtype=np.float32,
        )
        base_prior = sc_base - float(sc_base.mean())
        conf_arr = np.array(
            [min(1.0, (3.0 * (c in hb_full) + 2.0 * (c in hc_full)) / 3.0) for c in cands],
            dtype=np.float32,
        )
        sc_mp = 10.0 * conf_arr + sc_base
        mp_rk_val = int(1 + np.sum(sc_mp > sc_mp[first_pos_idx]))

        if not compute_priors:
            return {
                "sid": sid,
                "user_key": u,
                "cls": first_cls_by_sid[sid],
                "trap": trap_flag,
                "first_pos_idx": first_pos_idx,
                "mp_rk": mp_rk_val,
                "mp_rr": 1.0 / mp_rk_val,
                "q_bid": q_bid,
                "pool_gate": np.zeros(POOL_GATE_DIM, dtype=np.float32),
                "h_lids": h_lids,
                "h_qidxs": h_qidxs,
                "h_types": h_types,
                "h_recs": h_recs,
                "c_lids": c_lids,
                "c_priors": np.zeros((n_cands, PRIOR_DIM), dtype=np.float16),
                "c_base_prior": np.zeros(n_cands, dtype=np.float16),
            }

        # Build 32-dim strictly causal `item_key` candidate priors (ZERO `product_key` columns!)
        priors = np.zeros((n_cands, PRIOR_DIM), dtype=np.float32)
        is_rep_c = np.zeros(n_cands, dtype=np.bool_)

        for i, c in enumerate(cands):
            lid = int(c_lids[i])
            cid_c = int(item_cat_id[lid])
            bid_c = int(item_brand_id[lid])
            sid_c = int(item_seller_id[lid])
            meta = raw_item_meta.get(c)
            raw_sk = meta[3] if meta is not None else None

            if c in h_item_set:
                is_rep_c[i] = True

            ii = rate_scale * i_imp[c]
            ic = rate_scale * i_clk[c]
            ip = rate_scale * i_pur[c]

            ci_cnt = rate_scale * c_imp[cid_c]
            cp_cnt = rate_scale * c_pur[cid_c]

            qii = rate_scale * qi_imp[(q_s, c)] if q_s else 0.0
            qic = rate_scale * qi_clk[(q_s, c)] if q_s else 0.0
            qip = rate_scale * qi_pur[(q_s, c)] if q_s else 0.0

            si = rate_scale * s_imp[raw_sk] if raw_sk is not None else 0.0
            sc_s = rate_scale * s_clk[raw_sk] if raw_sk is not None else 0.0
            sp = rate_scale * s_pur[raw_sk] if raw_sk is not None else 0.0

            priors[i, :26] = [
                float(cos_qc[i]),
                float(dot_qc[i]),
                float(bm_z[i]),
                -math.log(int(bm_rk[i])) / 3.0,
                math.log1p(ii) / 7.0,
                math.log1p(ic) / 6.0,
                math.log1p(ip) / 5.0,
                (ic + 1.0) / (ii + 20.0),
                (ip + 0.5) / (ic + 15.0),
                (ip + 0.5) / (ii + 50.0) * 10.0,
                math.log1p(qii) / 5.0,
                math.log1p(qic) / 4.0,
                math.log1p(qip) / 3.0,
                (qic + 0.5) / (qii + 10.0),
                (qip + 0.2) / (qii + 20.0) * 10.0,
                math.log1p(sp) / 6.0,
                (sc_s + 2.0) / (si + 40.0),
                (sp + 1.0) / (sc_s + 20.0),
                math.log1p(cp_cnt) / 8.0,
                (cp_cnt + 2.0) / (ci_cnt + 100.0) * 10.0,
                1.0 if cid_c in h_cat_bought else 0.0,
                1.0 if cid_c in h_cat_clicked else 0.0,
                1.0 if bid_c in h_brands else 0.0,
                1.0 if sid_c in h_sellers else 0.0,
                float(max_cos_bought[i]),
                float(max_cos_clicked[i]),
            ]

        # Within-session z-scores of 6 key relevance & item/query-item conversion signals -> cols 26..31
        _zscore_cols_inplace(priors, (0, 2, 6, 9, 13, 14), 26)

        # Candidate-pool exact `item_key` repeat availability & query-alignment indicators (14 dims)
        n_rep_c = int(is_rep_c.sum())
        n_nonrep_c = n_cands - n_rep_c
        n_item_ev_H = int(np.sum(h_types != 3))
        n_purch_ev_H = int(np.sum(h_types == 2))
        rep_ratio_H = (
            1.0 - (len(h_item_set) / float(n_item_ev_H)) if n_item_ev_H > 0 else 0.0
        )
        purch_ratio_H = n_purch_ev_H / float(n_item_ev_H) if n_item_ev_H > 0 else 0.0

        if n_rep_c > 0:
            rep_items_in_C = [cands[i] for i in range(n_cands) if is_rep_c[i]]
            min_rec_rep = min(item_min_rec.get(ik_c, 1.0) for ik_c in rep_items_in_C)
            max_cnt_rep = math.log1p(max(item_cnt_in_H.get(ik_c, 1) for ik_c in rep_items_in_C)) / 3.0
            max_cos_rep = float(cos_qc[is_rep_c].max())
            max_bm_rep = float(bm_z[is_rep_c].max())
            has_purch_item_C = 1.0 if any(ik_c in h_purch_items for ik_c in rep_items_in_C) else 0.0
        else:
            min_rec_rep = 1.0
            max_cnt_rep = 0.0
            max_cos_rep = 0.0
            max_bm_rep = 0.0
            has_purch_item_C = 0.0

        max_cos_nonrep = float(cos_qc[~is_rep_c].max()) if n_nonrep_c > 0 else max_cos_rep
        max_bm_nonrep = float(bm_z[~is_rep_c].max()) if n_nonrep_c > 0 else max_bm_rep

        pool_gate = np.array(
            [
                math.log1p(n_cands) / 5.0,
                math.log1p(n_rep_c) / 3.0,
                n_rep_c / float(max(1, n_cands)),
                has_purch_item_C,
                math.log1p(n_h) / 4.0,
                rep_ratio_H,
                purch_ratio_H,
                min_rec_rep,
                max_cnt_rep,
                max_cos_rep,
                max_cos_nonrep - max_cos_rep,
                max_bm_rep,
                max_bm_nonrep - max_bm_rep,
                math.log((n_nonrep_c + 1.0) / (n_rep_c + 1.0)) / 5.0,
            ],
            dtype=np.float32,
        )

        return {
            "sid": sid,
            "user_key": u,
            "cls": first_cls_by_sid[sid],
            "trap": trap_flag,
            "first_pos_idx": first_pos_idx,
            "mp_rk": mp_rk_val,
            "mp_rr": 1.0 / mp_rk_val,
            "q_bid": q_bid,
            "pool_gate": pool_gate,
            "h_lids": h_lids,
            "h_qidxs": h_qidxs,
            "h_types": h_types,
            "h_recs": h_recs,
            "c_lids": c_lids,
            "c_priors": priors.astype(np.float16),
            "c_base_prior": base_prior.astype(np.float16),
        }

    def pack_rows(name: str, rows: list[dict[str, Any]], use_v7_ref: bool = False) -> PackedSplit:
        n = len(rows)
        sids = np.array([r["sid"] for r in rows], dtype=np.int64)
        users = [r["user_key"] for r in rows]
        cls_list = [r["cls"] for r in rows]
        trap_arr = np.array([r["trap"] for r in rows], dtype=np.bool_)
        first_pos_idx_arr = np.array([r["first_pos_idx"] for r in rows], dtype=np.int32)
        mp_rk = np.array([r["mp_rk"] for r in rows], dtype=np.int32)
        mp_rr = np.array([r["mp_rr"] for r in rows], dtype=np.float64)
        v7_rr: np.ndarray | None = None

        if use_v7_ref:
            v7_rr = np.empty(n, dtype=np.float64)
            for idx_r, r in enumerate(rows):
                ref = v7_by_sid[r["sid"]]
                assert ref["user"] == r["user_key"], f"user mismatch on sid={r['sid']}"
                assert ref["cls"] == r["cls"], f"cls mismatch on sid={r['sid']}: {r['cls']} vs {ref['cls']}"
                assert bool(ref["trap"]) == bool(r["trap"]), f"trap mismatch on sid={r['sid']}"
                mp_rk[idx_r] = int(ref["mp_rk"])
                mp_rr[idx_r] = float(ref["mp_rr"])
                v7_rr[idx_r] = float(ref["rr"])

        q_bidx = np.array([r["q_bid"] for r in rows], dtype=np.int32)
        pool_gate = np.stack([r["pool_gate"] for r in rows], axis=0).astype(np.float32)

        h_lens = np.array([len(r["h_lids"]) for r in rows], dtype=np.int64)
        h_indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(h_lens, out=h_indptr[1:])
        if h_indptr[-1] > 0:
            h_local_item = np.concatenate([r["h_lids"] for r in rows if len(r["h_lids"]) > 0])
            h_query_idx = np.concatenate([r["h_qidxs"] for r in rows if len(r["h_qidxs"]) > 0])
            h_type_id = np.concatenate([r["h_types"] for r in rows if len(r["h_types"]) > 0])
            h_recency = np.concatenate([r["h_recs"] for r in rows if len(r["h_recs"]) > 0])
        else:
            h_local_item = np.zeros(0, dtype=np.int32)
            h_query_idx = np.zeros(0, dtype=np.int32)
            h_type_id = np.zeros(0, dtype=np.uint8)
            h_recency = np.zeros(0, dtype=np.float16)

        c_lens = np.array([len(r["c_lids"]) for r in rows], dtype=np.int64)
        c_indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(c_lens, out=c_indptr[1:])
        c_local_item = np.concatenate([r["c_lids"] for r in rows])
        c_priors = np.concatenate([r["c_priors"] for r in rows], axis=0)
        c_base_prior = np.concatenate([r["c_base_prior"] for r in rows])

        return PackedSplit(
            name=name,
            session_ids=sids,
            user_keys=users,
            cls_list=cls_list,
            trap=trap_arr,
            first_pos_idx=first_pos_idx_arr,
            mp_rk=mp_rk,
            mp_rr=mp_rr,
            v7_rr=v7_rr,
            query_bank_idx=q_bidx,
            pool_gate_feats=pool_gate,
            hist_indptr=h_indptr,
            hist_local_item=h_local_item,
            hist_query_idx=h_query_idx,
            hist_type_id=h_type_id,
            hist_recency=h_recency,
            cand_indptr=c_indptr,
            cand_local_item=c_local_item,
            cand_priors=c_priors,
            cand_base_prior=c_base_prior,
        )

    # 9. Chronologically build TRAIN (strictly < bucket counters with rate scaling), then DEV5000 & TEST (< TRAIN_CUT)
    log_fn("[data] 7/7 Packing uncapped CSR feature tensors for train, dev5000, and test_19790...")
    all_bucket_lists = (
        b_i_imp,
        b_i_clk,
        b_i_pur,
        b_c_imp,
        b_c_pur,
        b_s_imp,
        b_s_clk,
        b_s_pur,
        b_qi_imp,
        b_qi_clk,
        b_qi_pur,
    )
    cum = [collections.Counter() for _ in all_bucket_lists]
    cum_ses = 0
    for k in range(WARMUP_BUCKETS):
        for ci, b_src in enumerate(all_bucket_lists):
            cum[ci].update(b_src[k])
        cum_ses += b_ses_cnt[k]

    tr_by_bk: dict[int, list[int]] = collections.defaultdict(list)
    for sid in sel_tr:
        tr_by_bk[get_train_bucket(ses_meta[sid][1])].append(sid)

    tot_tr_ses_f = float(max(1, sum(b_ses_cnt)))
    want_priors = not pure_sequence
    train_rows: list[dict[str, Any]] = []
    for k in range(WARMUP_BUCKETS, N_BUCKETS):
        rate_scale_k = tot_tr_ses_f / float(max(1, cum_ses))
        for sid in tr_by_bk[k]:
            train_rows.append(
                build_session_features(
                    sid,
                    cum,
                    rate_scale=rate_scale_k,
                    compute_priors=want_priors,
                    compute_mp_ref=want_priors,
                )
            )
        for ci, b_src in enumerate(all_bucket_lists):
            cum[ci].update(b_src[k])
        cum_ses += b_ses_cnt[k]
        log_fn(f"[data]   train bucket {k}/{N_BUCKETS - 1} built: cumulative_rows={len(train_rows)}")

    train_split = pack_rows("train", train_rows, use_v7_ref=False)
    del train_rows
    gc.collect()

    assert cum_ses == total_train_all_sessions
    dev_rows = [
        build_session_features(sid, cum, rate_scale=1.0, compute_priors=want_priors, compute_mp_ref=True)
        for sid in sel_dv
    ]
    dev5000_mp_mrr = round(float(np.mean([1.0 / r["mp_rk"] for r in dev_rows])), 4)
    dev_split = pack_rows("dev5000", dev_rows, use_v7_ref=False)
    del dev_rows

    test_rows = [
        build_session_features(
            sid,
            cum,
            rate_scale=1.0,
            compute_priors=want_priors,
            compute_mp_ref=want_priors,
        )
        for sid in sel_te
    ]
    test_split = pack_rows("test_19790", test_rows, use_v7_ref=True)
    del test_rows

    if pure_sequence:
        for sp in (train_split, dev_split, test_split):
            assert float(np.abs(sp.cand_priors).max()) == 0.0
            assert float(np.abs(sp.cand_base_prior).max()) == 0.0
            assert float(np.abs(sp.pool_gate_feats).max()) == 0.0

    del cum, all_bucket_lists, raw_item_meta, item_titles, ue_by_user, hist_seq_by_sid, ses_meta
    del item_w2v_unit, q_w2v_unit
    gc.collect()

    catalog = SharedCatalogTables(
        item_w2v=item_w2v,
        item_cat_id=item_cat_id,
        item_brand_id=item_brand_id,
        item_seller_id=item_seller_id,
        item_raw_key=item_raw_key,
        query_w2v_bank=query_w2v_bank,
        num_categories=len(cat_to_id) + 2,
        num_brands=len(brand_to_id) + 3,
        num_sellers=len(seller_to_id) + 2,
    )

    data_stats = {
        "pure_sequence": pure_sequence,
        "handcrafted_priors_enabled": not pure_sequence,
        "prior_dim": 0 if pure_sequence else PRIOR_DIM,
        "pool_gate_dim": 5 if pure_sequence else POOL_GATE_DIM,
        "product_key_removed": True,
        "entity_identifier": "item_key_only",
        "evaluation_rank_definition": "first_positive_rank",
        "train_n": len(train_split),
        "dev5000_n": len(dev_split),
        "dev5000_multi_purchase_sessions": n_dev5000_multi_purch,
        "test_19790_n": len(test_split),
        "test_19790_multi_purchase_sessions": n_test_multi_purch,
        "dev_holdout_n_untouched": len(dev_holdout_set),
        "dev_holdout_touched": False,
        "train_cut": train_cut,
        "test_cut": test_cut,
        "warmup_cut": warmup_cut,
        "needed_items": n_items,
        "num_categories": catalog.num_categories,
        "num_brands": catalog.num_brands,
        "num_sellers": catalog.num_sellers,
        "train_only_w2v": w2v_manifest,
        "dev5000_train_only_idf_mem_pop_first_pos_mrr": dev5000_mp_mrr,
        "test_canonical_mem_pop_mrr": round(float(test_split.mp_rr.mean()), 4),
        "test_v7_alwayson_mrr": round(float(test_split.v7_rr.mean()), 4) if test_split.v7_rr is not None else None,
        "test_trap_n": int(test_split.trap.sum()),
        "precompute_sec": round(time.time() - t0, 2),
    }
    log_fn(f"[data] Precompute complete in {data_stats['precompute_sec']}s: {json.dumps(data_stats)}")
    return catalog, train_split, dev_split, test_split, data_stats
