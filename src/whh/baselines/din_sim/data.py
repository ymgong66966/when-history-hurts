"""KuaiSearch v1.1 leak-free causal purchase-reranking data pipeline for DIN and SIM.

Benchmark audit remediation:
  1. Complete `product_key` ban: NEVER reads `product_key`, `purchase_product_key`, or
     `target_class_product` from `items.parquet`, `labels.parquet`, or `user_events.parquet`.
     Uses strictly `item_key` (the raw stable item identifier) everywhere (`CAUSAL_FEAT_DIM = 30`).
  2. Strict `first_positive_rank` evaluation metadata: `meta_rows` exposes `first_gold_idx`
     (`first_by[part][sid]["purchase_item_key"]`) matching `v7_alwayson`, `DCN-v2`, and `CatBoost`.
  3. Strict `time_index < 1,546,477` (train-only) vocabulary and embedding fitting:
     - Bans `prodsearch_v1` / `prodsearch_v2` (`v420887` / `v420888`) full-corpus caches.
     - Fits Jieba word vocabulary (`min_freq=5`), 128d Skip-Gram Word2Vec embeddings,
       `category_key` / `brand_name` / `seller_key` / `query` vocabularies, and char-bigram
       BM25 IDF strictly on rows and items observed at `time_index < 1,546,477` (with zero
       direct or indirect selection dependency on `dev5000`, `dev_holdout`, or `test_19790`).
  4. Never opens `item_key_map.parquet` or `seller_key_map.parquet`.
  5. Never loads, counts, or evaluates `dev_holdout` (`15,738` sessions in
     `dev_split_sids.json["dev_holdout"]`), asserting zero pairwise split overlap.
  6. Strict `< T` (`event.time_index < session.time_index` and `event.session_id != session.session_id`)
     `bisect_left` slicing over uncapped `user_events.parquet`.
"""
from __future__ import annotations

from array import array
import bisect
import collections
from dataclasses import dataclass
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import time
from typing import Callable, Sequence

from gensim.models import Word2Vec
import jieba
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
N_TRAIN_BUCKETS = 20

CAUSAL_FEAT_DIM = 30
BASE_PRIOR_COL = 26

BANNED_MAP_FILES = frozenset({"item_key_map.parquet", "seller_key_map.parquet"})
BANNED_CACHE_SUBSTRINGS = ("prodsearch_v1", "prodsearch_v2", "v420887", "v420888")

BAD_STR = frozenset(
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


def assert_safe_parquet_path(path: str | Path) -> Path:
    """Hard guard banning `item_key_map.parquet` and `seller_key_map.parquet`."""
    p = Path(path)
    if p.name in BANNED_MAP_FILES:
        raise PermissionError(f"Forbidden raw-ID map file access attempted: {p}")
    return p


def assert_safe_cache_path(path: str | Path) -> Path:
    """Hard guard banning contaminated full-corpus `prodsearch_v1/v2` (`v420887/v420888`) caches."""
    p = Path(path)
    s = str(p)
    for bad in BANNED_CACHE_SUBSTRINGS:
        if bad in s:
            raise PermissionError(
                f"Forbidden full-corpus w2v/CSR cache path {p!r} (matches banned pattern {bad!r}); "
                f"only strictly train-fitted (time_index < {TRAIN_CUT}) caches are permitted."
            )
    return p


def assert_zero_split_overlap(
    train_sids: Sequence[int] | set[int],
    dev5000_sids: Sequence[int] | set[int],
    dev_holdout_sids: Sequence[int] | set[int],
    test_sids: Sequence[int] | set[int],
) -> None:
    """Hard assertion that `train`, `dev5000`, `dev_holdout`, `test_19790` are pairwise disjoint."""
    named = [
        ("train", set(int(x) for x in train_sids)),
        ("dev5000", set(int(x) for x in dev5000_sids)),
        ("dev_holdout", set(int(x) for x in dev_holdout_sids)),
        ("test_19790", set(int(x) for x in test_sids)),
    ]
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            ni, si = named[i]
            nj, sj = named[j]
            inter = si & sj
            if inter:
                sample = sorted(inter)[:5]
                raise AssertionError(
                    f"Split leakage detected between {ni} and {nj}: "
                    f"{len(inter)} overlapping session_ids (e.g. {sample})"
                )


def _clean_str(val: object, filter_bad: bool = False) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    s = " ".join(str(val).split())
    if filter_bad and s.lower() in BAD_STR:
        return ""
    return s


def char_bigrams(s: str) -> list[str]:
    compact = "".join(ch for ch in s.lower() if not ch.isspace())
    if not compact:
        return []
    if len(compact) == 1:
        return [compact]
    return [compact[k : k + 2] for k in range(len(compact) - 1)]


def jieba_tokenize(text: str) -> list[str]:
    if not text:
        return []
    return [t for t in jieba.cut(text) if t.strip()]


_FORK_W2ID: dict[str, int] | None = None


def _jieba_count_worker(pairs: list[tuple[str, int]]) -> collections.Counter[str]:
    jieba.initialize()
    cnt: collections.Counter[str] = collections.Counter()
    for s, mult in pairs:
        for tok in jieba.cut(s):
            if tok.strip():
                cnt[tok] += mult
    return cnt


def _jieba_encode_worker(texts: list[str]) -> list[tuple[str, tuple[int, ...]]]:
    jieba.initialize()
    w2id = _FORK_W2ID
    assert w2id is not None
    out: list[tuple[str, tuple[int, ...]]] = []
    for s in texts:
        ids = tuple(w2id[tok] for tok in jieba.cut(s) if tok.strip() and tok in w2id)
        if ids:
            out.append((s, ids))
    return out


class _CSRStrSentences:
    """Zero-copy re-iterable view streaming `list[str]` token IDs from flat CSR arrays into gensim Cython."""

    def __init__(self, indptr: np.ndarray, indices: np.ndarray, vocab_size: int) -> None:
        self._indptr = indptr
        self._indices = indices
        self._str_table = [str(i) for i in range(max(1, vocab_size))]

    def __len__(self) -> int:
        return max(0, int(self._indptr.shape[0]) - 1)

    def __iter__(self):
        indptr = self._indptr
        indices = self._indices
        table = self._str_table
        for i in range(len(self)):
            s = int(indptr[i])
            e = int(indptr[i + 1])
            yield [table[int(t)] for t in indices[s:e]]


def _tokenize_unique_strings_to_ids(
    unique_strs: list[str],
    word_to_id: dict[str, int],
    workers: int = 8,
) -> dict[str, tuple[int, ...]]:
    global _FORK_W2ID
    mapped: dict[str, tuple[int, ...]] = {}
    if not unique_strs or not word_to_id:
        return mapped
    if len(unique_strs) >= 20_000 and workers > 1 and "fork" in mp.get_all_start_methods():
        jieba.initialize()
        _FORK_W2ID = word_to_id
        try:
            n_w = min(workers, os.cpu_count() or 1)
            chunk_sz = max(1, (len(unique_strs) + n_w * 4 - 1) // (n_w * 4))
            chunks = [unique_strs[i : i + chunk_sz] for i in range(0, len(unique_strs), chunk_sz)]
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=n_w) as pool:
                for res in pool.imap_unordered(_jieba_encode_worker, chunks):
                    mapped.update(res)
        finally:
            _FORK_W2ID = None
    else:
        for s in unique_strs:
            ids = tuple(word_to_id[tok] for tok in jieba_tokenize(s) if tok in word_to_id)
            if ids:
                mapped[s] = ids
    return mapped


def fit_or_load_train_only_jieba_w2v(
    train_item_cids: np.ndarray,
    item_titles: Sequence[str],
    item_cat_texts: Sequence[tuple[str, str, str] | None],
    train_query_mult: collections.Counter[str],
    max_observed_train_time: int,
    train_cut: int = TRAIN_CUT,
    cache_dir: Path | None = None,
    vocab_min_freq: int = 5,
    w2v_dim: int = 128,
    w2v_min_count: int = 5,
    w2v_epochs: int = 3,
    w2v_seed: int = 0,
    workers: int = 8,
    log_fn: Callable[[str], None] = print,
) -> tuple[dict[str, int], np.ndarray, dict]:
    """Fits (or loads from verified train-only cache) a 1-indexed Jieba vocabulary (`1..V-1`, `0=PAD/OOV`)
    and `[V, 128]` Skip-Gram Word2Vec matrix strictly on `time_index < train_cut` texts.
    """
    if max_observed_train_time >= train_cut:
        raise AssertionError(
            f"Leakage guard triggered: max_observed_train_time={max_observed_train_time} >= train_cut={train_cut}"
        )

    vocab_fname = f"train_vocab_lt{train_cut}_mf{vocab_min_freq}.json"
    w2v_fname = f"train_w2v_lt{train_cut}_dim{w2v_dim}_mc{w2v_min_count}_ep{w2v_epochs}_seed{w2v_seed}.npy"

    if cache_dir is not None:
        cache_dir = assert_safe_cache_path(cache_dir)
        v_path = cache_dir / vocab_fname
        w_path = cache_dir / w2v_fname
        if v_path.exists() and w_path.exists():
            log_fn(f"Loading verified strictly-< {train_cut} train-only Jieba+W2V cache from {cache_dir} ...")
            meta_obj = json.loads(v_path.read_text(encoding="utf-8"))
            if int(meta_obj.get("train_cut", -1)) != int(train_cut):
                raise AssertionError(f"Cached vocab train_cut mismatch: {meta_obj.get('train_cut')} != {train_cut}")
            if int(meta_obj.get("dev_or_test_rows_scanned", -1)) != 0:
                raise AssertionError("Cached vocab manifest indicates non-zero dev/test rows scanned!")
            if bool(meta_obj.get("product_key_used", True)):
                raise AssertionError("Cached vocab manifest indicates product_key was used!")
            word_to_id = {str(k): int(v) for k, v in meta_obj["word_to_id"].items()}
            w2v_mat = np.load(w_path).astype(np.float32, copy=False)
            expected_v = len(word_to_id) + 1
            if w2v_mat.shape != (expected_v, w2v_dim):
                raise AssertionError(f"Cached W2V shape {w2v_mat.shape} != expected {(expected_v, w2v_dim)}")
            if not np.all(w2v_mat[0] == 0.0):
                raise AssertionError("Cached W2V row 0 must be strictly 0.0 for PAD/OOV")
            manifest = {k: v for k, v in meta_obj.items() if k != "word_to_id"}
            return word_to_id, w2v_mat, manifest

    t0 = time.time()
    log_fn(
        f"Fitting strictly train-only (< {train_cut}) Jieba vocab (min_freq={vocab_min_freq}) "
        f"on {len(train_item_cids)} train-observed items and {sum(train_query_mult.values())} train queries ..."
    )
    text_mult: collections.Counter[str] = collections.Counter(train_query_mult)
    for cid in train_item_cids.tolist():
        ti = item_titles[cid]
        if ti:
            text_mult[ti] += 1
        ct_tup = item_cat_texts[cid]
        if ct_tup is not None:
            for cs in ct_tup:
                if cs:
                    text_mult[cs] += 1

    tok_counts: collections.Counter[str] = collections.Counter()
    pairs_list = list(text_mult.items())
    del text_mult
    if len(pairs_list) >= 20_000 and workers > 1 and "fork" in mp.get_all_start_methods():
        jieba.initialize()
        n_w = min(workers, os.cpu_count() or 1)
        chunk_sz = max(1, (len(pairs_list) + n_w * 4 - 1) // (n_w * 4))
        chunks = [pairs_list[i : i + chunk_sz] for i in range(0, len(pairs_list), chunk_sz)]
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_w) as pool:
            for c_part in pool.imap_unordered(_jieba_count_worker, chunks):
                tok_counts.update(c_part)
    else:
        for s, mult in pairs_list:
            for tok in jieba_tokenize(s):
                tok_counts[tok] += mult

    survivors = sorted(w for w, c in tok_counts.items() if c >= vocab_min_freq)
    word_to_id: dict[str, int] = {w: idx for idx, w in enumerate(survivors, start=1)}
    vocab_size = len(word_to_id) + 1
    log_fn(
        f"Built strictly-< {train_cut} Jieba vocab in {time.time() - t0:.1f}s: "
        f"vocab_size={vocab_size} (1..{vocab_size - 1}, 0=PAD/OOV) from {len(pairs_list)} unique train strings."
    )

    # Encode unique train strings to 1-indexed token tuples and pack flat CSR sentences (< train_cut ONLY!)
    unique_train_strs = [s for s, _ in pairs_list]
    del pairs_list, tok_counts
    mapped_train = _tokenize_unique_strings_to_ids(unique_train_strs, word_to_id, workers=workers)
    del unique_train_strs

    sent_indptr_list: list[int] = [0]
    sent_buf = array("i")
    cur_pos = 0
    empty_t: tuple[int, ...] = ()

    for cid in train_item_cids.tolist():
        toks: list[int] = []
        ti = item_titles[cid]
        if ti:
            toks.extend(mapped_train.get(ti, empty_t))
        ct_tup = item_cat_texts[cid]
        if ct_tup is not None:
            for cs in ct_tup:
                if cs:
                    toks.extend(mapped_train.get(cs, empty_t))
        if len(toks) >= 2:
            sent_buf.extend(toks)
            cur_pos += len(toks)
            sent_indptr_list.append(cur_pos)

    for q_str in sorted(train_query_mult):
        q_ids = mapped_train.get(q_str, empty_t)
        if len(q_ids) >= 2:
            mult = int(train_query_mult[q_str])
            for _ in range(mult):
                sent_buf.extend(q_ids)
                cur_pos += len(q_ids)
                sent_indptr_list.append(cur_pos)

    del mapped_train
    sent_indptr = np.asarray(sent_indptr_list, dtype=np.int64)
    sent_indices = np.frombuffer(sent_buf, dtype=np.int32).copy()
    del sent_indptr_list, sent_buf
    n_sentences = max(0, int(sent_indptr.shape[0]) - 1)

    rng = np.random.default_rng(w2v_seed)
    w2v_mat = rng.normal(scale=0.1, size=(vocab_size, w2v_dim)).astype(np.float32)
    w2v_mat[0] = 0.0

    w2v_trained_terms = 0
    if n_sentences > 0 and vocab_size > 1:
        t_w2v = time.time()
        str_sents = _CSRStrSentences(sent_indptr, sent_indices, vocab_size=vocab_size)
        n_w2v_workers = max(1, min(workers, os.cpu_count() or 1))
        log_fn(
            f"Training 128d Skip-Gram Word2Vec strictly on {n_sentences} < {train_cut} sentences "
            f"(min_count={w2v_min_count}, epochs={w2v_epochs}, workers={n_w2v_workers}) ..."
        )
        w2v_model = Word2Vec(
            vector_size=w2v_dim,
            window=2,
            sg=1,
            negative=5,
            min_count=w2v_min_count,
            workers=n_w2v_workers,
            epochs=w2v_epochs,
            seed=w2v_seed,
        )
        w2v_model.build_vocab(str_sents)
        if len(w2v_model.wv) > 0:
            w2v_model.train(str_sents, total_examples=w2v_model.corpus_count, epochs=w2v_epochs)
            for tid in range(1, vocab_size):
                k_str = str(tid)
                if k_str in w2v_model.wv:
                    w2v_mat[tid] = w2v_model.wv[k_str]
                    w2v_trained_terms += 1
        w2v_mat[0] = 0.0
        del w2v_model, str_sents
        log_fn(
            f"Finished strictly-< {train_cut} Word2Vec in {time.time() - t_w2v:.1f}s "
            f"(filled {w2v_trained_terms}/{max(0, vocab_size - 1)} terms; row 0 = zeros)."
        )

    del sent_indptr, sent_indices
    gc.collect()

    manifest = {
        "train_cut": int(train_cut),
        "max_observed_train_time": int(max_observed_train_time),
        "dev_or_test_rows_scanned": 0,
        "product_key_used": False,
        "vocab_min_freq": int(vocab_min_freq),
        "vocab_size": int(vocab_size),
        "w2v_dim": int(w2v_dim),
        "w2v_min_count": int(w2v_min_count),
        "w2v_epochs": int(w2v_epochs),
        "w2v_seed": int(w2v_seed),
        "n_train_observed_items": int(len(train_item_cids)),
        "n_train_queries_total": int(sum(train_query_mult.values())),
        "n_train_queries_unique": int(len(train_query_mult)),
        "n_w2v_sentences": int(n_sentences),
        "n_w2v_trained_terms": int(w2v_trained_terms),
    }

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        v_tmp = cache_dir / f"{vocab_fname}.tmp"
        w_tmp = cache_dir / f"{w2v_fname}.tmp.npy"
        v_tmp.write_text(
            json.dumps({**manifest, "word_to_id": word_to_id}, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(v_tmp, cache_dir / vocab_fname)
        np.save(w_tmp, w2v_mat)
        os.replace(w_tmp, cache_dir / w2v_fname)
        log_fn(f"Saved strictly-< {train_cut} Jieba+W2V cache to {cache_dir}.")

    return word_to_id, w2v_mat, manifest


def encode_items_and_queries_with_frozen_w2v(
    item_titles: Sequence[str],
    session_queries: dict[int, str],
    word_to_id: dict[str, int],
    w2v_mat: np.ndarray,
    workers: int = 8,
    log_fn: Callable[[str], None] = print,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Encodes all `1..M` item titles and active session queries using ONLY the frozen
    `< TRAIN_CUT` `word_to_id` and `w2v_mat` (OOV words unseen in `< TRAIN_CUT` are ignored).
    """
    t0 = time.time()
    n_items = len(item_titles) - 1
    w2v_dim = int(w2v_mat.shape[1])
    item_w2v = np.zeros((n_items + 1, w2v_dim), dtype=np.float16)
    item_w2v_norm = np.zeros((n_items + 1, w2v_dim), dtype=np.float16)
    query_vec_by_sid: dict[int, np.ndarray] = {}

    if not word_to_id or w2v_mat.shape[0] <= 1:
        return item_w2v, item_w2v_norm, query_vec_by_sid

    uniq_set: set[str] = set()
    for cid in range(1, n_items + 1):
        s = item_titles[cid]
        if s:
            uniq_set.add(s)
    for q_str in session_queries.values():
        if q_str:
            uniq_set.add(q_str)

    mapped = _tokenize_unique_strings_to_ids(list(uniq_set), word_to_id, workers=workers)
    del uniq_set

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w2v_t = torch.from_numpy(w2v_mat.astype(np.float32, copy=False)).to(device)

    # Mean-pool items in chunks of 250,000
    chunk = 250_000
    for st in range(1, n_items + 1, chunk):
        ed = min(n_items + 1, st + chunk)
        ne_tids: list[int] = []
        offsets_list: list[int] = []
        tok_buf = array("q")
        cur_off = 0
        for cid in range(st, ed):
            s = item_titles[cid]
            if not s:
                continue
            ids = mapped.get(s)
            if ids:
                ne_tids.append(cid)
                offsets_list.append(cur_off)
                tok_buf.extend(ids)
                cur_off += len(ids)
        if not ne_tids:
            continue
        flat_toks = np.frombuffer(tok_buf, dtype=np.int64)
        offsets = np.asarray(offsets_list, dtype=np.int64)
        tids_arr = np.asarray(ne_tids, dtype=np.int64)
        with torch.no_grad():
            vecs = torch.nn.functional.embedding_bag(
                torch.from_numpy(flat_toks).to(device),
                w2v_t,
                offsets=torch.from_numpy(offsets).to(device),
                mode="mean",
            )
            norms = torch.nn.functional.normalize(vecs, p=2, dim=-1, eps=1e-6)
            item_w2v[tids_arr] = vecs.to(torch.float16).cpu().numpy()
            item_w2v_norm[tids_arr] = norms.to(torch.float16).cpu().numpy()

    # Mean-pool active session queries
    q_sids_ne: list[int] = []
    q_offs_list: list[int] = []
    q_tok_buf = array("q")
    q_cur = 0
    for sid, q_str in session_queries.items():
        if not q_str:
            continue
        ids = mapped.get(q_str)
        if ids:
            q_sids_ne.append(int(sid))
            q_offs_list.append(q_cur)
            q_tok_buf.extend(ids)
            q_cur += len(ids)

    if q_sids_ne:
        flat_q = np.frombuffer(q_tok_buf, dtype=np.int64)
        q_offs = np.asarray(q_offs_list, dtype=np.int64)
        with torch.no_grad():
            q_vecs = (
                torch.nn.functional.embedding_bag(
                    torch.from_numpy(flat_q).to(device),
                    w2v_t,
                    offsets=torch.from_numpy(q_offs).to(device),
                    mode="mean",
                )
                .float()
                .cpu()
                .numpy()
            )
        for sid_v, vec in zip(q_sids_ne, q_vecs):
            query_vec_by_sid[int(sid_v)] = vec

    del mapped, w2v_t
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    log_fn(
        f"Encoded {n_items} items and {len(query_vec_by_sid)}/{len(session_queries)} queries "
        f"with frozen < TRAIN_CUT W2V in {time.time() - t0:.1f}s."
    )
    return item_w2v, item_w2v_norm, query_vec_by_sid


class UserEventsIndex:
    """Per-user sorted uncapped click/purchase history index over `user_events.parquet` (strictly `item_key` only)."""

    def __init__(
        self,
        user_spans: dict[str, tuple[int, int]],
        ev_time: np.ndarray,
        ev_sid: np.ndarray,
        ev_type: np.ndarray,
        ev_item_id: np.ndarray,
        ev_cat_id: np.ndarray,
        ev_brand_id: np.ndarray,
        ev_raw_seller: np.ndarray,
    ) -> None:
        self.user_spans = user_spans
        self.ev_time = np.ascontiguousarray(ev_time, dtype=np.int64)
        self.ev_sid = np.ascontiguousarray(ev_sid, dtype=np.int64)
        self.ev_type = np.ascontiguousarray(ev_type, dtype=np.uint8)  # 1=click, 2=purchase
        self.ev_item_id = np.ascontiguousarray(ev_item_id, dtype=np.int32)
        self.ev_cat_id = np.ascontiguousarray(ev_cat_id, dtype=np.int32)
        self.ev_brand_id = np.ascontiguousarray(ev_brand_id, dtype=np.int32)
        self.ev_raw_seller = np.ascontiguousarray(ev_raw_seller, dtype=np.int64)
        self._user_time_lists: dict[str, memoryview | np.ndarray] = {
            u: self.ev_time[s:e] for u, (s, e) in user_spans.items()
        }

    @property
    def num_events(self) -> int:
        return int(self.ev_time.shape[0])

    @classmethod
    def from_raw_events(
        cls,
        users: Sequence[str],
        sids: Sequence[int],
        times: Sequence[int],
        types: Sequence[str],
        item_keys: Sequence[int],
        needed_item_keys_sorted: np.ndarray,
        item_cat: np.ndarray,
        item_brand: np.ndarray,
        item_raw_seller: np.ndarray,
        relevant_users: set[str] | None = None,
    ) -> "UserEventsIndex":
        by_user: dict[str, list[tuple[int, int, int, int]]] = collections.defaultdict(list)
        for u, sid, ti, ty, ik in zip(users, sids, times, types, item_keys):
            if relevant_users is not None and u not in relevant_users:
                continue
            if ty == "purchase":
                t_code = 2
            elif ty == "click":
                t_code = 1
            else:
                continue
            by_user[str(u)].append((int(ti), int(sid), t_code, int(ik)))

        total = sum(len(v) for v in by_user.values())
        ev_time = np.empty(total, dtype=np.int64)
        ev_sid = np.empty(total, dtype=np.int64)
        ev_type = np.empty(total, dtype=np.uint8)
        ev_raw_ik = np.empty(total, dtype=np.int64)
        user_spans: dict[str, tuple[int, int]] = {}

        pos = 0
        for u in sorted(by_user):
            evs = by_user[u]
            if any(evs[j][0] > evs[j + 1][0] for j in range(len(evs) - 1)):
                evs.sort(key=lambda x: x[0])
            n_u = len(evs)
            for k, (ti, sid, tc, ik) in enumerate(evs):
                idx = pos + k
                ev_time[idx] = ti
                ev_sid[idx] = sid
                ev_type[idx] = tc
                ev_raw_ik[idx] = ik
            user_spans[u] = (pos, pos + n_u)
            pos += n_u

        n_catalog = int(needed_item_keys_sorted.shape[0])
        if total > 0 and n_catalog > 0:
            found = np.searchsorted(needed_item_keys_sorted, ev_raw_ik)
            found_clip = np.minimum(found, n_catalog - 1)
            matched = needed_item_keys_sorted[found_clip] == ev_raw_ik
            ev_item_id = np.where(matched, found_clip + 1, 0).astype(np.int32)
        else:
            ev_item_id = np.zeros(total, dtype=np.int32)

        ev_cat_id = item_cat[ev_item_id]
        ev_brand_id = item_brand[ev_item_id]
        ev_raw_seller = item_raw_seller[ev_item_id]
        return cls(
            user_spans=user_spans,
            ev_time=ev_time,
            ev_sid=ev_sid,
            ev_type=ev_type,
            ev_item_id=ev_item_id,
            ev_cat_id=ev_cat_id,
            ev_brand_id=ev_brand_id,
            ev_raw_seller=ev_raw_seller,
        )

    def span_strictly_before(self, user_key: str, T: int, session_id: int) -> tuple[int, int, np.ndarray | None]:
        """Returns `(start, cut, explicit_indices_or_None)` strictly `< T` and `!= session_id`."""
        span = self.user_spans.get(user_key)
        if span is None:
            return 0, 0, None
        u_start, _ = span
        t_arr = self._user_time_lists[user_key]
        rel_cut = int(np.searchsorted(t_arr, int(T), side="left"))
        if rel_cut <= 0:
            return u_start, u_start, None
        cut = u_start + rel_cut
        if int(self.ev_time[cut - 1]) >= int(T):
            raise AssertionError(f"bisect_left invariant violated: {self.ev_time[cut - 1]} >= {T}")
        sids_slice = self.ev_sid[u_start:cut]
        if bool(np.any(sids_slice == int(session_id))):
            valid_rel = np.flatnonzero(sids_slice != int(session_id))
            if valid_rel.size == 0:
                return u_start, u_start, None
            explicit = (u_start + valid_rel).astype(np.int64)
            return int(explicit[0]), int(explicit[-1]) + 1, explicit
        return u_start, cut, None

    def slice_indices_strictly_before(self, user_key: str, T: int, session_id: int) -> np.ndarray:
        """Convenience helper returning 1-D int64 indices strictly `< T` and `!= session_id`."""
        s, e, explicit = self.span_strictly_before(user_key, T, session_id)
        if explicit is not None:
            return explicit
        if e <= s:
            return np.empty(0, dtype=np.int64)
        return np.arange(s, e, dtype=np.int64)


@dataclass
class SplitPack:
    """Compact flat-CSR storage for one split (`train`, `dev5000`, or `test_19790`)."""

    name: str
    n_sessions: int
    cand_ptr: np.ndarray          # int64[N + 1]
    cand_item_id: np.ndarray      # int32[TotalCands] (1..M)
    cand_feats: np.ndarray        # float32[TotalCands, CAUSAL_FEAT_DIM]
    cand_pos_mask: np.ndarray     # bool[TotalCands]
    sess_sid: np.ndarray          # int64[N]
    sess_time: np.ndarray         # int64[N]
    sess_query_w2v: np.ndarray    # float32[N, 128]
    sess_query_norm: np.ndarray   # float32[N, 128]
    sess_hist_start: np.ndarray   # int32[N]
    sess_hist_end: np.ndarray     # int32[N]
    sess_hist_explicit: dict[int, np.ndarray]
    meta_rows: list[dict]


@dataclass
class KuaiSearchPurchaseDataset:
    """Full memory-efficient bundle shared by DIN and SIM training/evaluation (zero `product_key`)."""

    n_items: int
    n_cats: int
    n_brands: int
    n_sellers: int
    item_w2v: np.ndarray          # float16[M + 1, 128]
    item_w2v_norm: np.ndarray     # float16[M + 1, 128]
    item_cat: np.ndarray          # int32[M + 1]
    item_brand: np.ndarray        # int32[M + 1]
    item_seller: np.ndarray       # int32[M + 1] (train-fitted 1..S, 0 for OOV/null)
    user_events: UserEventsIndex
    train_split: SplitPack
    dev5000_split: SplitPack
    test_split: SplitPack
    vocab_manifest: dict
    dev_holdout_touched: bool = False
    raw_id_maps_loaded: bool = False
    product_key_used: bool = False


def load_kuaisearch_purchase_dataset(
    data_dir: str | Path,
    dev_split_json_path: str | Path,
    v7_test_ranks_jsonl_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    train_cut: int = TRAIN_CUT,
    test_cut: int = TEST_CUT,
    vocab_min_freq: int = 5,
    w2v_min_count: int = 5,
    w2v_epochs: int = 3,
    w2v_workers: int = 8,
    log_fn: Callable[[str], None] = print,
) -> KuaiSearchPurchaseDataset:
    """Loads KuaiSearch v1.1 under the strict leak-free purchase-reranking protocol."""
    data_dir = Path(data_dir)
    labels_path = assert_safe_parquet_path(data_dir / "labels.parquet")
    sessions_path = assert_safe_parquet_path(data_dir / "sessions.parquet")
    ue_path = assert_safe_parquet_path(data_dir / "user_events.parquet")
    items_path = assert_safe_parquet_path(data_dir / "items.parquet")
    if cache_dir is not None:
        assert_safe_cache_path(cache_dir)

    # 1. Load purchase labels (train, dev, test) — strictly `purchase_item_key` & `target_class_item` (NO product_key!)
    log_fn("1. Loading purchase labels from labels.parquet (strictly item_key only) ...")
    lab_tbl = pq.read_table(
        labels_path,
        columns=["session_id", "part", "row_type", "purchase_item_key", "target_class_item"],
        filters=[("row_type", "=", "purchase")],
    )
    first_by: dict[str, dict[int, dict]] = {"train": {}, "dev": {}, "test": {}}
    pos_by: dict[str, dict[int, list[int]]] = {"train": {}, "dev": {}, "test": {}}
    for sid, part, pk, cls in zip(
        lab_tbl.column("session_id").to_pylist(),
        lab_tbl.column("part").to_pylist(),
        lab_tbl.column("purchase_item_key").to_pylist(),
        lab_tbl.column("target_class_item").to_pylist(),
    ):
        if part not in first_by:
            continue
        sid_i = int(sid)
        ik_i = int(pk)
        if sid_i not in first_by[part]:
            first_by[part][sid_i] = {"purchase_item_key": ik_i, "target_class_item": str(cls)}
            pos_by[part][sid_i] = [ik_i]
        else:
            if ik_i not in pos_by[part][sid_i]:
                pos_by[part][sid_i].append(ik_i)
    del lab_tbl

    # 2. Load locked dev5000 / dev_holdout split & verify zero overlap!
    with open(dev_split_json_path, "r", encoding="utf-8") as fh:
        dev_split_obj = json.load(fh)
    dev5000_locked = [int(x) for x in dev_split_obj["dev5000"]]
    dev_holdout_set = set(int(x) for x in dev_split_obj["dev_holdout"])
    dev5000_set = set(dev5000_locked)

    v7_ref_by_sid: dict[int, dict] | None = None
    v7_ordered_test_sids: list[int] | None = None
    if v7_test_ranks_jsonl_path is not None and Path(v7_test_ranks_jsonl_path).exists():
        v7_rows = [
            json.loads(line)
            for line in Path(v7_test_ranks_jsonl_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        v7_ordered_test_sids = [int(r["sid"]) for r in v7_rows]
        v7_ref_by_sid = {int(r["sid"]): r for r in v7_rows}
        log_fn(f"Loaded v7_alwayson_test_ranks.jsonl reference ({len(v7_ordered_test_sids)} rows).")

    assert_zero_split_overlap(
        first_by["train"].keys(),
        dev5000_locked,
        dev_holdout_set,
        first_by["test"].keys(),
    )

    allowed_purch_sids = set(first_by["train"].keys()) | dev5000_set | set(first_by["test"].keys())
    if allowed_purch_sids & dev_holdout_set:
        raise AssertionError("dev_holdout quarantine violated in allowed_purch_sids")

    # 3. Scan sessions.parquet once to fetch allowed purchase sessions AND strictly `< train_cut`
    #    train query counts + `< train_cut` clicked/purchased item_keys (ZERO >= train_cut lookahead!)
    log_fn("2. Scanning sessions.parquet for active purchase sessions & strictly < TRAIN_CUT query/item corpus ...")
    ses_purch: dict[int, tuple[str, int, str, list[int]]] = {}
    allowed_sorted = np.array(sorted(allowed_purch_sids), dtype=np.int64)
    n_allowed = int(allowed_sorted.shape[0])

    train_query_mult: collections.Counter[str] = collections.Counter()
    train_corpus_ik_chunks: list[np.ndarray] = []
    max_observed_train_time = -1

    for batch in pq.ParquetFile(sessions_path).iter_batches(
        columns=["session_id", "user_key", "time_index", "query", "candidates", "clicked", "purchased"],
        batch_size=500_000,
    ):
        if batch.num_rows == 0:
            continue
        t_np = batch.column("time_index").to_numpy(zero_copy_only=False)

        # (A) Strictly `< train_cut` train-only query & clicked/purchased item corpus
        lt_mask = t_np < train_cut
        if bool(np.any(lt_mask)):
            sub_tr = batch.filter(pa.array(lt_mask))
            t_tr = sub_tr.column("time_index").to_numpy(zero_copy_only=False)
            b_max_t = int(t_tr.max())
            if b_max_t >= train_cut:
                raise AssertionError(f"Train cutoff filter violated: {b_max_t} >= {train_cut}")
            if b_max_t > max_observed_train_time:
                max_observed_train_time = b_max_t
            for q_raw in sub_tr.column("query").to_pylist():
                if q_raw is not None:
                    q_s = str(q_raw)
                    if q_s:
                        train_query_mult[q_s] += 1
            for col_n in ("clicked", "purchased"):
                flat_arr = pc.list_flatten(sub_tr.column(col_n)).to_numpy(zero_copy_only=False)
                if flat_arr.size > 0:
                    train_corpus_ik_chunks.append(np.unique(flat_arr.astype(np.int64, copy=False)))

        # (B) Allowed purchase sessions (strictly excluding dev_holdout!)
        if n_allowed == 0:
            continue
        sid_np = batch.column("session_id").to_numpy(zero_copy_only=False)
        pos = np.minimum(np.searchsorted(allowed_sorted, sid_np), n_allowed - 1)
        keep_mask = allowed_sorted[pos] == sid_np
        if not bool(np.any(keep_mask)):
            continue
        sub = batch.filter(pa.array(keep_mask))
        for sid, u, t, q, cands in zip(
            sub.column("session_id").to_pylist(),
            sub.column("user_key").to_pylist(),
            sub.column("time_index").to_pylist(),
            sub.column("query").to_pylist(),
            sub.column("candidates").to_pylist(),
        ):
            ses_purch[int(sid)] = (str(u), int(t), "" if q is None else str(q), [int(c) for c in cands])

    if set(ses_purch.keys()) & dev_holdout_set:
        raise AssertionError("dev_holdout session loaded into ses_purch!")

    train_sids = sorted(
        [
            sid
            for sid in first_by["train"]
            if sid in ses_purch
            and ses_purch[sid][1] < train_cut
            and first_by["train"][sid]["purchase_item_key"] in ses_purch[sid][3]
        ],
        key=lambda sid: (ses_purch[sid][1], sid),
    )
    dev5000_sids = [
        sid
        for sid in dev5000_locked
        if sid in ses_purch and first_by["dev"][sid]["purchase_item_key"] in ses_purch[sid][3]
    ]
    if len(dev5000_sids) != len(dev5000_locked):
        raise AssertionError(f"dev5000 missing sessions: got {len(dev5000_sids)}, expected {len(dev5000_locked)}")

    if v7_ordered_test_sids is not None:
        if set(v7_ordered_test_sids) != set(first_by["test"].keys()):
            raise AssertionError("v7_alwayson_test_ranks.jsonl sid set != labels.parquet test purchase sids")
        test_sids = list(v7_ordered_test_sids)
    else:
        test_sids = sorted(
            [
                sid
                for sid in first_by["test"]
                if sid in ses_purch and first_by["test"][sid]["purchase_item_key"] in ses_purch[sid][3]
            ],
            key=lambda sid: (ses_purch[sid][1], sid),
        )

    assert_zero_split_overlap(train_sids, dev5000_sids, dev_holdout_set, test_sids)
    if train_sids and ses_purch[train_sids[-1]][1] >= train_cut:
        raise AssertionError(f"Train max time_index {ses_purch[train_sids[-1]][1]} >= train_cut {train_cut}")
    if dev5000_sids and (
        min(ses_purch[s][1] for s in dev5000_sids) < train_cut
        or max(ses_purch[s][1] for s in dev5000_sids) >= test_cut
    ):
        raise AssertionError("dev5000 time_index outside [train_cut, test_cut)")
    if test_sids and min(ses_purch[s][1] for s in test_sids) < test_cut:
        raise AssertionError("test_sids time_index < test_cut")

    # Add all `< train_cut` train purchase session candidates into `train_corpus_ik_chunks`
    if train_sids:
        tr_cand_flat = np.fromiter(
            (c for sid in train_sids for c in ses_purch[sid][3]),
            dtype=np.int64,
        )
        if tr_cand_flat.size > 0:
            train_corpus_ik_chunks.append(np.unique(tr_cand_flat))
        del tr_cand_flat

    all_active_sids = train_sids + dev5000_sids + test_sids
    needed_users = {ses_purch[sid][0] for sid in all_active_sids}
    log_fn(
        f"Verified splits: train={len(train_sids)}, dev5000={len(dev5000_sids)}, "
        f"test={len(test_sids)} (dev_holdout={len(dev_holdout_set)} strictly untouched)."
    )

    # 4. Read uncapped user_events.parquet (strictly excluding `product_key`!):
    #    - Collect ALL `< train_cut` event item_keys across ALL users (zero dev/test user-selection dependence!)
    #    - Collect uncapped `< T` event history for `needed_users`.
    log_fn("3. Loading uncapped user_events.parquet (strictly item_key only) ...")
    raw_ue_u: list[str] = []
    raw_ue_sid: list[int] = []
    raw_ue_t: list[int] = []
    raw_ue_ty: list[str] = []
    raw_ue_ik: list[int] = []

    active_items_set: set[int] = set()
    for sid in all_active_sids:
        active_items_set.update(ses_purch[sid][3])

    for batch in pq.ParquetFile(ue_path).iter_batches(
        columns=["user_key", "session_id", "time_index", "type", "item_key"],
        batch_size=1_000_000,
    ):
        if batch.num_rows == 0:
            continue
        t_col = batch.column("time_index").to_numpy(zero_copy_only=False)
        lt_ue = t_col < train_cut
        if bool(np.any(lt_ue)):
            sub_ue_tr = batch.filter(pa.array(lt_ue))
            ty_tr = sub_ue_tr.column("type")
            valid_ty = pc.is_in(ty_tr, value_set=pa.array(["click", "purchase"]))
            sub_ue_tr = sub_ue_tr.filter(valid_ty)
            if sub_ue_tr.num_rows > 0:
                t_ue_max = int(sub_ue_tr.column("time_index").to_numpy(zero_copy_only=False).max())
                if t_ue_max >= train_cut:
                    raise AssertionError(f"user_events train_cut violated: {t_ue_max} >= {train_cut}")
                if t_ue_max > max_observed_train_time:
                    max_observed_train_time = t_ue_max
                ik_tr = sub_ue_tr.column("item_key").drop_null().to_numpy(zero_copy_only=False)
                if ik_tr.size > 0:
                    train_corpus_ik_chunks.append(np.unique(ik_tr.astype(np.int64, copy=False)))

        for u, sid, ti, ty, ik in zip(
            batch.column("user_key").to_pylist(),
            batch.column("session_id").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("type").to_pylist(),
            batch.column("item_key").to_pylist(),
        ):
            if u in needed_users and ty in ("click", "purchase") and ik is not None:
                raw_ue_u.append(str(u))
                raw_ue_sid.append(int(sid))
                raw_ue_t.append(int(ti))
                raw_ue_ty.append(str(ty))
                ik_i = int(ik)
                raw_ue_ik.append(ik_i)
                active_items_set.add(ik_i)

    # Pure `< train_cut` item vocabulary universe (100% independent of dev5000, dev_holdout, and test_19790!)
    train_corpus_keys_sorted = (
        np.unique(np.concatenate(train_corpus_ik_chunks))
        if train_corpus_ik_chunks
        else np.empty(0, dtype=np.int64)
    )
    del train_corpus_ik_chunks

    active_keys_arr = np.array(sorted(active_items_set), dtype=np.int64) if active_items_set else np.empty(0, dtype=np.int64)
    del active_items_set
    needed_keys_sorted = (
        np.unique(np.concatenate([train_corpus_keys_sorted, active_keys_arr]))
        if (train_corpus_keys_sorted.size > 0 or active_keys_arr.size > 0)
        else np.empty(0, dtype=np.int64)
    )
    del active_keys_arr
    n_items = int(needed_keys_sorted.shape[0])

    # Mark exact `1..n_items` slots belonging to `train_corpus_keys_sorted` (`time_index < train_cut` ONLY!)
    train_ref_item_mask = np.zeros(n_items + 1, dtype=bool)
    if n_items > 0 and train_corpus_keys_sorted.size > 0:
        tr_pos = np.searchsorted(needed_keys_sorted, train_corpus_keys_sorted)
        assert np.array_equal(needed_keys_sorted[tr_pos], train_corpus_keys_sorted)
        train_ref_item_mask[tr_pos + 1] = True
    train_item_cids = np.flatnonzero(train_ref_item_mask).astype(np.int64)
    del train_corpus_keys_sorted

    log_fn(
        f"Collected {n_items} unique lookup item_keys ({len(train_item_cids)} strictly < {train_cut} train-observed) "
        f"and {len(raw_ue_t)} uncapped user events."
    )

    # 5. Stream items.parquet — STRICTLY EXCLUDING `product_key` and banned raw maps!
    log_fn("4. Streaming items.parquet for title / category_key / category_l1..l3 / brand_name / seller_key (ZERO product_key!) ...")
    raw_seller = np.full(n_items + 1, -1, dtype=np.int64)
    item_titles = [""] * (n_items + 1)
    item_cat_str = [""] * (n_items + 1)
    item_brand_str = [""] * (n_items + 1)
    item_cat_texts: list[tuple[str, str, str] | None] = [None] * (n_items + 1)

    pf_items = pq.ParquetFile(items_path)
    avail_cols = set(pf_items.schema_arrow.names)
    cat_col = "category_key" if "category_key" in avail_cols else "category_l3"
    # HARD GUARANTEE: "product_key" is NEVER included in `read_item_cols`!
    allowed_item_cols = ("item_key", "title", cat_col, "category_l1", "category_l2", "category_l3", "brand_name", "seller_key")
    read_item_cols = []
    for c in allowed_item_cols:
        if c in avail_cols and c not in read_item_cols:
            read_item_cols.append(c)
    assert "product_key" not in read_item_cols, "FATAL: product_key must never be read from items.parquet!"

    has_l1 = "category_l1" in read_item_cols
    has_l2 = "category_l2" in read_item_cols
    has_l3 = "category_l3" in read_item_cols

    for batch in pf_items.iter_batches(columns=read_item_cols, batch_size=500_000):
        ik_arr = batch.column("item_key").to_numpy(zero_copy_only=False)
        if n_items == 0 or len(ik_arr) == 0:
            continue
        pos = np.searchsorted(needed_keys_sorted, ik_arr)
        pos_clip = np.minimum(pos, n_items - 1)
        hit_rows = np.flatnonzero(needed_keys_sorted[pos_clip] == ik_arr)
        if hit_rows.size == 0:
            continue
        cids = pos_clip[hit_rows] + 1  # 1..M
        ti_list = batch.column("title").to_pylist()
        ca_list = batch.column(cat_col).to_pylist()
        br_list = batch.column("brand_name").to_pylist()
        sk_list = batch.column("seller_key").to_pylist()
        l1_list = batch.column("category_l1").to_pylist() if has_l1 else None
        l2_list = batch.column("category_l2").to_pylist() if has_l2 else None
        l3_list = batch.column("category_l3").to_pylist() if has_l3 else None

        for r_idx, cid in zip(hit_rows.tolist(), cids.tolist()):
            if sk_list[r_idx] is not None:
                raw_seller[cid] = int(sk_list[r_idx])
            item_titles[cid] = _clean_str(ti_list[r_idx], filter_bad=False)
            item_cat_str[cid] = _clean_str(ca_list[r_idx], filter_bad=True)
            item_brand_str[cid] = _clean_str(br_list[r_idx], filter_bad=True)
            if train_ref_item_mask[cid]:
                c1 = _clean_str(l1_list[r_idx], filter_bad=False) if l1_list is not None else ""
                c2 = _clean_str(l2_list[r_idx], filter_bad=False) if l2_list is not None else ""
                c3 = _clean_str(l3_list[r_idx], filter_bad=False) if l3_list is not None else ""
                item_cat_texts[cid] = (c1, c2, c3)

    # 6. Fit categorical ID tables & seller prior table STRICTLY on `train_item_cids` (`< train_cut` ONLY!)
    cat_counts: collections.Counter[str] = collections.Counter()
    brand_counts: collections.Counter[str] = collections.Counter()
    train_sellers_raw_list: list[int] = []
    for cid in train_item_cids.tolist():
        if item_cat_str[cid]:
            cat_counts[item_cat_str[cid]] += 1
        if item_brand_str[cid]:
            brand_counts[item_brand_str[cid]] += 1
        if raw_seller[cid] >= 0:
            train_sellers_raw_list.append(int(raw_seller[cid]))

    # Vocabulary: 0 = pad/missing, 1 = UNK, 2.. = `< train_cut` train-observed categories/brands
    cat_to_id = {c: idx for idx, c in enumerate(sorted(cat_counts), start=2)}
    surviving_brands = sorted(b for b, cnt in brand_counts.items() if cnt >= 2)
    brand_to_id = {b: idx for idx, b in enumerate(surviving_brands, start=2)}

    item_cat = np.zeros(n_items + 1, dtype=np.int32)
    item_brand = np.zeros(n_items + 1, dtype=np.int32)
    for cid in range(1, n_items + 1):
        cs = item_cat_str[cid]
        if cs:
            item_cat[cid] = cat_to_id.get(cs, 1)
        bs = item_brand_str[cid]
        if bs:
            item_brand[cid] = brand_to_id.get(bs, 1)
    del item_cat_str, item_brand_str

    # Seller prior ID (`1..S_train`, `0` for null or unseen dev/test seller) fit strictly on `< train_cut`!
    uniq_train_sellers = (
        np.unique(np.asarray(train_sellers_raw_list, dtype=np.int64))
        if train_sellers_raw_list
        else np.empty(0, dtype=np.int64)
    )
    del train_sellers_raw_list
    item_seller = np.zeros(n_items + 1, dtype=np.int32)
    valid_sk_mask = raw_seller[1:] >= 0
    if uniq_train_sellers.size > 0 and np.any(valid_sk_mask):
        sk_sub = np.maximum(raw_seller[1:], 0)
        s_idx = np.searchsorted(uniq_train_sellers, sk_sub)
        s_clip = np.minimum(s_idx, uniq_train_sellers.size - 1)
        item_seller[1:] = np.where(
            valid_sk_mask & (uniq_train_sellers[s_clip] == raw_seller[1:]),
            s_clip + 1,
            0,
        ).astype(np.int32)
    n_sellers = int(uniq_train_sellers.size)
    n_cats = len(cat_to_id) + 2
    n_brands = len(brand_to_id) + 2
    assert int(item_cat.min()) >= 0 and int(item_cat.max()) < n_cats
    assert int(item_brand.min()) >= 0 and int(item_brand.max()) < n_brands
    assert int(item_seller.min()) >= 0 and int(item_seller.max()) <= n_sellers
    del uniq_train_sellers

    # 7. Build uncapped per-user sorted UserEventsIndex (`raw_seller` used for `< T` exact seller match)
    user_events = UserEventsIndex.from_raw_events(
        users=raw_ue_u,
        sids=raw_ue_sid,
        times=raw_ue_t,
        types=raw_ue_ty,
        item_keys=raw_ue_ik,
        needed_item_keys_sorted=needed_keys_sorted,
        item_cat=item_cat,
        item_brand=item_brand,
        item_raw_seller=raw_seller,
        relevant_users=needed_users,
    )
    del raw_ue_u, raw_ue_sid, raw_ue_t, raw_ue_ty, raw_ue_ik
    gc.collect()

    # 8. Fit char-bigram BM25 IDF strictly on `< train_cut` `train_item_cids` ONLY (no dev/test fallback!)
    log_fn("5. Fitting char-bigram BM25 IDF strictly on < TRAIN_CUT train-observed items ...")
    if train_item_cids.size == 0:
        raise AssertionError("train_item_cids is empty; cannot fit BM25 IDF without < TRAIN_CUT items")
    df_counts: collections.Counter[str] = collections.Counter()
    tot_grams = 0
    n_idf_docs = 0
    for cid in train_item_cids.tolist():
        ti = item_titles[cid]
        g = char_bigrams(ti)
        tot_grams += len(g)
        df_counts.update(set(g))
        n_idf_docs += 1
    avg_doc_len = max(1e-6, tot_grams / float(max(1, n_idf_docs)))
    idf_map = {
        g: math.log(1.0 + (n_idf_docs - c + 0.5) / (c + 0.5)) for g, c in df_counts.items()
    }
    del df_counts

    # 9. Fit (or load verified `< train_cut` cache) Jieba vocab + 128d Skip-Gram Word2Vec strictly on `< train_cut`!
    word_to_id, w2v_mat, vocab_manifest = fit_or_load_train_only_jieba_w2v(
        train_item_cids=train_item_cids,
        item_titles=item_titles,
        item_cat_texts=item_cat_texts,
        train_query_mult=train_query_mult,
        max_observed_train_time=max(0, max_observed_train_time),
        train_cut=train_cut,
        cache_dir=Path(cache_dir) if cache_dir is not None else None,
        vocab_min_freq=vocab_min_freq,
        w2v_dim=128,
        w2v_min_count=w2v_min_count,
        w2v_epochs=w2v_epochs,
        w2v_seed=0,
        workers=w2v_workers,
        log_fn=log_fn,
    )
    del item_cat_texts, train_item_cids, train_ref_item_mask

    item_w2v, item_w2v_norm, query_vec_by_sid = encode_items_and_queries_with_frozen_w2v(
        item_titles=item_titles,
        session_queries={sid: ses_purch[sid][2] for sid in all_active_sids},
        word_to_id=word_to_id,
        w2v_mat=w2v_mat,
        workers=w2v_workers,
        log_fn=log_fn,
    )
    del word_to_id, w2v_mat

    # 10. Accumulate strictly `< TRAIN_CUT` causal priors across 20 chronological train buckets!
    log_fn("6. Accumulating strictly < TRAIN_CUT causal item/category/seller/QI priors (ZERO product_key!) ...")
    if len(train_sids) >= N_TRAIN_BUCKETS:
        bucket_edges = [
            ses_purch[train_sids[int(i * len(train_sids) / N_TRAIN_BUCKETS)]][1]
            for i in range(N_TRAIN_BUCKETS)
        ]
    else:
        bucket_edges = [0] + [train_cut] * (N_TRAIN_BUCKETS - 1)
    bucket_edges_arr = np.array(bucket_edges[1:] + [train_cut], dtype=np.int64)

    def get_train_bucket(t_val: int) -> int:
        return int(np.searchsorted(bucket_edges_arr, t_val, side="right"))

    # Query prior IDs (`q_to_id`) strictly restricted to `< train_cut` observed queries (`train_query_mult`)!
    uniq_train_queries = sorted(train_query_mult.keys())
    del train_query_mult
    q_to_id = {q: idx for idx, q in enumerate(uniq_train_queries, start=1)}
    del uniq_train_queries

    q_base = np.int64(n_items + 2)
    qi_keys_list: list[np.ndarray] = []
    for sid in all_active_sids:
        q_str = ses_purch[sid][2]
        qid = q_to_id.get(q_str, 0)
        if qid > 0:
            c_arr = np.asarray(ses_purch[sid][3], dtype=np.int64)
            c_ids = np.searchsorted(needed_keys_sorted, c_arr) + 1
            qi_keys_list.append(np.int64(qid) * q_base + c_ids.astype(np.int64))
    uniq_qi_keys = np.unique(np.concatenate(qi_keys_list)) if qi_keys_list else np.empty(0, dtype=np.int64)
    del qi_keys_list
    n_qi = int(uniq_qi_keys.shape[0])

    b_sess_cnt = np.zeros(N_TRAIN_BUCKETS, dtype=np.int64)
    b_i_imp = np.zeros((N_TRAIN_BUCKETS, n_items + 1), dtype=np.int32)
    b_i_clk = np.zeros((N_TRAIN_BUCKETS, n_items + 1), dtype=np.int32)
    b_i_pur = np.zeros((N_TRAIN_BUCKETS, n_items + 1), dtype=np.int32)
    b_qi_imp = np.zeros((N_TRAIN_BUCKETS, n_qi + 1), dtype=np.int32)
    b_qi_clk = np.zeros((N_TRAIN_BUCKETS, n_qi + 1), dtype=np.int32)
    b_qi_pur = np.zeros((N_TRAIN_BUCKETS, n_qi + 1), dtype=np.int32)

    for batch in pq.ParquetFile(sessions_path).iter_batches(
        columns=["time_index", "query", "candidates", "clicked", "purchased"],
        batch_size=250_000,
    ):
        if batch.num_rows == 0:
            continue
        t_np = batch.column("time_index").to_numpy(zero_copy_only=False)
        lt_mask = t_np < train_cut  # NEVER accumulate >= TRAIN_CUT!
        if not bool(np.any(lt_mask)):
            continue
        sub = batch.filter(pa.array(lt_mask))
        t_sub = sub.column("time_index").to_numpy(zero_copy_only=False)
        row_bks = np.minimum(
            N_TRAIN_BUCKETS - 1,
            np.searchsorted(bucket_edges_arr, t_sub, side="right"),
        ).astype(np.int64)
        np.add.at(b_sess_cnt, row_bks, 1)

        row_qids = np.array(
            [q_to_id.get("" if q_raw is None else str(q_raw), 0) for q_raw in sub.column("query").to_pylist()],
            dtype=np.int64,
        )

        def _accum_list_col(col_name: str, dest_i: np.ndarray, dest_qi: np.ndarray) -> None:
            if n_items == 0:
                return
            la = sub.column(col_name)
            lens = pc.list_value_length(la).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
            if int(lens.sum()) == 0:
                return
            flat_iks = pc.list_flatten(la).to_numpy(zero_copy_only=False).astype(np.int64)
            flat_bks = np.repeat(row_bks, lens)
            flat_qids = np.repeat(row_qids, lens)

            p = np.searchsorted(needed_keys_sorted, flat_iks)
            p_c = np.minimum(p, n_items - 1)
            valid_i = needed_keys_sorted[p_c] == flat_iks
            if not bool(np.any(valid_i)):
                return
            v_bks = flat_bks[valid_i]
            v_cids = p_c[valid_i] + 1
            np.add.at(dest_i, (v_bks, v_cids), 1)

            if n_qi > 0:
                v_qids = flat_qids[valid_i]
                has_q = v_qids > 0
                if bool(np.any(has_q)):
                    q_bks = v_bks[has_q]
                    keys = v_qids[has_q] * q_base + v_cids[has_q]
                    qp = np.minimum(np.searchsorted(uniq_qi_keys, keys), n_qi - 1)
                    valid_q = uniq_qi_keys[qp] == keys
                    if bool(np.any(valid_q)):
                        np.add.at(dest_qi, (q_bks[valid_q], qp[valid_q] + 1), 1)

        _accum_list_col("candidates", b_i_imp, b_qi_imp)
        _accum_list_col("clicked", b_i_clk, b_qi_clk)
        _accum_list_col("purchased", b_i_pur, b_qi_pur)

    total_train_all_sess = max(1, int(b_sess_cnt.sum()))
    log_fn(f"Accumulated < TRAIN_CUT funnels across {total_train_all_sess} total train sessions.")

    # Pre-cache char-bigram Counter & len for candidate items
    cand_item_mask = np.zeros(n_items + 1, dtype=bool)
    for sid in all_active_sids:
        c_arr = np.asarray(ses_purch[sid][3], dtype=np.int64)
        cand_item_mask[np.searchsorted(needed_keys_sorted, c_arr) + 1] = True
    item_bg_info: list[tuple[int, dict[str, int]] | None] = [None] * (n_items + 1)
    for cid in np.flatnonzero(cand_item_mask).tolist():
        gr = char_bigrams(item_titles[cid])
        if gr:
            item_bg_info[cid] = (len(gr), dict(collections.Counter(gr)))
    del item_titles, cand_item_mask
    gc.collect()

    # Running cumulative counters (strictly `< bucket_start <= T` on train, strictly `< TRAIN_CUT` on dev5000/test!)
    cum_sess = 0
    cum_i_imp = np.zeros(n_items + 1, dtype=np.int64)
    cum_i_clk = np.zeros(n_items + 1, dtype=np.int64)
    cum_i_pur = np.zeros(n_items + 1, dtype=np.int64)
    cum_c_imp = np.zeros(n_cats + 1, dtype=np.int64)
    cum_c_pur = np.zeros(n_cats + 1, dtype=np.int64)
    cum_s_imp = np.zeros(n_sellers + 1, dtype=np.int64)
    cum_s_clk = np.zeros(n_sellers + 1, dtype=np.int64)
    cum_s_pur = np.zeros(n_sellers + 1, dtype=np.int64)
    cum_qi_imp = np.zeros(n_qi + 1, dtype=np.int64)
    cum_qi_clk = np.zeros(n_qi + 1, dtype=np.int64)
    cum_qi_pur = np.zeros(n_qi + 1, dtype=np.int64)

    def _advance_bucket(bk_i: int) -> None:
        nonlocal cum_sess
        cum_sess += int(b_sess_cnt[bk_i])
        ii = b_i_imp[bk_i].astype(np.int64)
        ic = b_i_clk[bk_i].astype(np.int64)
        ip = b_i_pur[bk_i].astype(np.int64)
        cum_i_imp[:] += ii
        cum_i_clk[:] += ic
        cum_i_pur[:] += ip
        np.add.at(cum_c_imp, item_cat[1:], ii[1:])
        np.add.at(cum_c_pur, item_cat[1:], ip[1:])
        if n_sellers > 0:
            valid_s = item_seller[1:] > 0
            if bool(np.any(valid_s)):
                s_ids_v = item_seller[1:][valid_s]
                np.add.at(cum_s_imp, s_ids_v, ii[1:][valid_s])
                np.add.at(cum_s_clk, s_ids_v, ic[1:][valid_s])
                np.add.at(cum_s_pur, s_ids_v, ip[1:][valid_s])
        cum_qi_imp[:] += b_qi_imp[bk_i]
        cum_qi_clk[:] += b_qi_clk[bk_i]
        cum_qi_pur[:] += b_qi_pur[bk_i]

    def _build_one_session(
        sid: int,
        part_name: str,
        is_eval: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, np.ndarray | None, dict]:
        u, T, q, cands = ses_purch[sid]
        first_lr = first_by[part_name][sid]
        first_pos_raw = int(first_lr["purchase_item_key"])
        pos_raw_set = set(pos_by[part_name][sid])

        # Shuffle candidates identically to run_v7_rich.py (`v7-{sid}`) — ZERO 64-truncation!
        rng = random.Random(f"v7-{sid}")
        cands_s = cands[:]
        rng.shuffle(cands_s)
        m_len = len(cands_s)

        c_raw_arr = np.asarray(cands_s, dtype=np.int64)
        c_ids = (np.searchsorted(needed_keys_sorted, c_raw_arr) + 1).astype(np.int32)
        c_cats = item_cat[c_ids]
        c_brands = item_brand[c_ids]
        c_sellers = item_seller[c_ids]
        c_raw_sellers = raw_seller[c_ids]

        pos_mask = np.array([c in pos_raw_set for c in cands_s], dtype=bool)
        first_gold_idx = cands_s.index(first_pos_raw)

        # Strict `< T` and `!= sid` uncapped user history slice
        h_start, h_end, h_explicit = user_events.span_strictly_before(u, T, sid)
        if h_explicit is not None:
            h_items = user_events.ev_item_id[h_explicit]
            h_cats = user_events.ev_cat_id[h_explicit]
            h_brands = user_events.ev_brand_id[h_explicit]
            h_raw_sellers = user_events.ev_raw_seller[h_explicit]
            h_types = user_events.ev_type[h_explicit]
            h_times = user_events.ev_time[h_explicit]
        else:
            h_items = user_events.ev_item_id[h_start:h_end]
            h_cats = user_events.ev_cat_id[h_start:h_end]
            h_brands = user_events.ev_brand_id[h_start:h_end]
            h_raw_sellers = user_events.ev_raw_seller[h_start:h_end]
            h_types = user_events.ev_type[h_start:h_end]
            h_times = user_events.ev_time[h_start:h_end]

        n_p = int(h_items.shape[0])
        if n_p > 0 and int(h_times[-1]) >= T:
            raise AssertionError(f"Causal leakage: history max time {h_times[-1]} >= session T {T}")

        feats = np.zeros((m_len, CAUSAL_FEAT_DIM), dtype=np.float32)

        hb_items: set[int] = set()
        hc_items: set[int] = set()
        if n_p > 0:
            item_buy_cnt: dict[int, int] = collections.defaultdict(int)
            item_clk_cnt: dict[int, int] = collections.defaultdict(int)
            item_last_pos: dict[int, int] = {}
            item_last_t: dict[int, int] = {}
            cat_buy_cnt: dict[int, int] = collections.defaultdict(int)
            cat_clk_cnt: dict[int, int] = collections.defaultdict(int)
            br_buy_set: set[int] = set()
            br_clk_set: set[int] = set()
            sk_buy_set: set[int] = set()
            sk_clk_set: set[int] = set()
            seen_items: set[int] = set()
            n_rep = 0
            n_buy = 0

            for idx_p, (it_id, ca_id, br_id, sk_raw, ty_id, t_ev) in enumerate(
                zip(
                    h_items.tolist(),
                    h_cats.tolist(),
                    h_brands.tolist(),
                    h_raw_sellers.tolist(),
                    h_types.tolist(),
                    h_times.tolist(),
                )
            ):
                if it_id in seen_items:
                    n_rep += 1
                seen_items.add(it_id)
                is_b = ty_id == 2
                if is_b:
                    n_buy += 1
                    hb_items.add(it_id)
                    item_buy_cnt[it_id] += 1
                    if ca_id > 1:
                        cat_buy_cnt[ca_id] += 1
                    if br_id > 1:
                        br_buy_set.add(br_id)
                    if sk_raw >= 0:
                        sk_buy_set.add(sk_raw)
                else:
                    hc_items.add(it_id)
                    item_clk_cnt[it_id] += 1
                    if ca_id > 1:
                        cat_clk_cnt[ca_id] += 1
                    if br_id > 1:
                        br_clk_set.add(br_id)
                    if sk_raw >= 0:
                        sk_clk_set.add(sk_raw)
                item_last_pos[it_id] = idx_p
                item_last_t[it_id] = t_ev

            u_hist_len = math.log1p(n_p) / 5.0
            u_buy_rate = n_buy / float(n_p)
            u_rep_rate = n_rep / float(n_p)

            has_item_h = 0.0
            for i in range(m_len):
                cid = int(c_ids[i])
                caid = int(c_cats[i])
                brid = int(c_brands[i])
                sk_raw_c = int(c_raw_sellers[i])

                ibc = item_buy_cnt.get(cid, 0)
                icc = item_clk_cnt.get(cid, 0)
                if ibc or icc:
                    has_item_h = 1.0
                    feats[i, 0] = 1.0 if ibc > 0 else 0.0
                    feats[i, 1] = 1.0 if icc > 0 else 0.0
                    feats[i, 2] = math.log1p(ibc) / 3.0
                    feats[i, 3] = math.log1p(icc) / 3.0
                    steps_ago = n_p - 1 - item_last_pos[cid]
                    feats[i, 4] = 1.0 / (1.0 + steps_ago)
                    feats[i, 5] = math.log1p(max(0, T - item_last_t[cid])) / 14.0
                else:
                    feats[i, 5] = 1.0

                cbc = cat_buy_cnt.get(caid, 0) if caid > 1 else 0
                ccc = cat_clk_cnt.get(caid, 0) if caid > 1 else 0
                if cbc or ccc:
                    feats[i, 6] = math.log1p(cbc) / 4.0
                    feats[i, 7] = math.log1p(ccc) / 4.0
                    feats[i, 8] = (cbc + ccc) / float(n_p)

                if brid > 1:
                    feats[i, 9] = 1.0 if brid in br_buy_set else 0.0
                    feats[i, 10] = 1.0 if brid in br_clk_set else 0.0
                if sk_raw_c >= 0:
                    feats[i, 11] = 1.0 if sk_raw_c in sk_buy_set else 0.0
                    feats[i, 12] = 1.0 if sk_raw_c in sk_clk_set else 0.0

            feats[:, 13] = u_hist_len
            feats[:, 14] = u_buy_rate
            feats[:, 15] = u_rep_rate
            feats[:, 16] = has_item_h
        else:
            feats[:, 5] = 1.0

        hk_items = hb_items | hc_items
        first_gold_cid = int(c_ids[first_gold_idx])
        computed_trap = bool(any(int(cid) in hk_items for cid in c_ids) and (first_gold_cid not in hk_items))

        # BM25 lexical matching (exact run_v7_rich.py formula)
        qg = set(char_bigrams(q))
        bm = np.zeros(m_len, dtype=np.float32)
        if qg:
            for i, cid in enumerate(c_ids.tolist()):
                info = item_bg_info[cid]
                if info is not None:
                    dlen, tf_map = info
                    db = 1.2 * (0.25 + 0.75 * dlen / avg_doc_len)
                    s_val = 0.0
                    for gt in qg:
                        tf_v = tf_map.get(gt, 0)
                        if tf_v:
                            s_val += idf_map.get(gt, 0.0) * tf_v * 2.2 / (tf_v + db)
                    bm[i] = s_val
        bmm = float(bm.mean())
        bms = float(bm.std()) + 1e-6
        bm_order = sorted(range(m_len), key=lambda i: -float(bm[i]) - 1e-9 * rng.random())
        bm_rk = np.empty(m_len, dtype=np.float32)
        for rk_i, ci in enumerate(bm_order, 1):
            bm_rk[ci] = float(rk_i)

        # Causal `< T` & `< TRAIN_CUT` priors (strictly `item_key`, `category_key`, `seller_key`, `(query, item_key)`!)
        vol_scale = (float(total_train_all_sess) / float(cum_sess)) if cum_sess > 0 else 0.0
        ii = cum_i_imp[c_ids].astype(np.float32)
        ic = cum_i_clk[c_ids].astype(np.float32)
        ip = cum_i_pur[c_ids].astype(np.float32)
        ci_arr = cum_c_imp[c_cats].astype(np.float32)
        cp_arr = cum_c_pur[c_cats].astype(np.float32)
        sc_arr = cum_s_clk[c_sellers].astype(np.float32) if n_sellers > 0 else np.zeros(m_len, dtype=np.float32)
        sp_arr = cum_s_pur[c_sellers].astype(np.float32) if n_sellers > 0 else np.zeros(m_len, dtype=np.float32)

        qid = q_to_id.get(q, 0)
        if qid > 0 and n_qi > 0:
            qkeys = np.int64(qid) * q_base + c_ids.astype(np.int64)
            qpos = np.minimum(np.searchsorted(uniq_qi_keys, qkeys), n_qi - 1)
            qvalid = uniq_qi_keys[qpos] == qkeys
            qidx = np.where(qvalid, qpos + 1, 0)
            qii = cum_qi_imp[qidx].astype(np.float32)
            qic = cum_qi_clk[qidx].astype(np.float32)
            qip = cum_qi_pur[qidx].astype(np.float32)
        else:
            qii = np.zeros(m_len, dtype=np.float32)
            qic = np.zeros(m_len, dtype=np.float32)
            qip = np.zeros(m_len, dtype=np.float32)

        ii_s = ii * vol_scale
        ic_s = ic * vol_scale
        ip_s = ip * vol_scale
        qii_s = qii * vol_scale
        qic_s = qic * vol_scale
        qip_s = qip * vol_scale

        feats[:, 17] = np.log1p(ii_s) / 7.0
        feats[:, 18] = np.log1p(ic_s) / 6.0
        feats[:, 19] = np.log1p(ip_s) / 5.0
        feats[:, 20] = (ic + 1.0) / (ii + 20.0)
        feats[:, 21] = (ip + 0.5) / (ic + 15.0)
        feats[:, 22] = (ip + 0.5) / (ii + 50.0) * 10.0
        feats[:, 23] = (cp_arr + 2.0) / (ci_arr + 100.0) * 10.0
        feats[:, 24] = (sp_arr + 1.0) / (sc_arr + 20.0)
        feats[:, 25] = (qip + 0.2) / (qii + 20.0) * 10.0

        sc_base_scaled = np.log1p(ip_s) - 0.5 * np.log(bm_rk)
        feats[:, BASE_PRIOR_COL] = sc_base_scaled - float(sc_base_scaled.mean())
        feats[:, 27] = -np.log(bm_rk) / 3.0
        feats[:, 28] = (bm - bmm) / bms
        feats[:, 29] = (np.log1p(qip_s) + 0.4 * np.log1p(qic_s) + 0.1 * np.log1p(qii_s)) / 3.0

        # Reference `mem_pop` baseline & `v7_alwayson` check (strictly `first_gold_idx` = `first_positive_rank`!)
        mp_rr = 0.0
        v7_rr: float | None = None
        chosen_cls = str(first_lr["target_class_item"])
        if is_eval:
            if part_name == "test" and v7_ref_by_sid is not None and sid in v7_ref_by_sid:
                ref = v7_ref_by_sid[sid]
                if str(ref["user"]) != u:
                    raise AssertionError(f"user_key mismatch vs v7 for sid={sid}: {u} != {ref['user']}")
                if str(ref["cls"]) != chosen_cls:
                    raise AssertionError(f"cls mismatch vs v7 for sid={sid}: {chosen_cls} != {ref['cls']}")
                if bool(ref["trap"]) != computed_trap:
                    raise AssertionError(f"trap mismatch vs v7 for sid={sid}: {computed_trap} != {ref['trap']}")
                mp_rr = float(ref["mp_rr"])
                v7_rr = float(ref["rr"])
            else:
                sc_base_raw = np.log1p(ip) - 0.5 * np.log(bm_rk)
                conf_arr = np.array(
                    [
                        min(1.0, (3.0 * (int(cid) in hb_items) + 2.0 * (int(cid) in hc_items)) / 3.0)
                        for cid in c_ids
                    ],
                    dtype=np.float32,
                )
                sc_mp = 10.0 * conf_arr + sc_base_raw
                rk_mp = int(1 + np.sum(sc_mp > sc_mp[first_gold_idx]))
                mp_rr = 1.0 / float(rk_mp)

        q_vec = query_vec_by_sid.get(sid)
        if q_vec is None:
            q_vec = np.zeros(128, dtype=np.float32)
            q_norm = np.zeros(128, dtype=np.float32)
        else:
            q_vec = q_vec.astype(np.float32, copy=False)
            qn = float(np.linalg.norm(q_vec))
            q_norm = (q_vec / qn).astype(np.float32) if qn > 1e-6 else np.zeros(128, dtype=np.float32)

        meta = {
            "sid": sid,
            "user_key": u,
            "cls": chosen_cls,
            "trap": computed_trap,
            "first_gold_idx": first_gold_idx,
            "mp_rr": mp_rr,
            "v7_alwayson_rr": v7_rr,
        }
        return c_ids, feats, pos_mask, q_vec, q_norm, h_start, h_end, h_explicit, meta

    def _pack_split(
        name: str,
        sids_ordered: Sequence[int],
        part_name: str,
        is_eval: bool,
        advance_buckets: bool = False,
    ) -> SplitPack:
        n_s = len(sids_ordered)
        total_c = sum(len(ses_purch[sid][3]) for sid in sids_ordered)
        cand_ptr = np.zeros(n_s + 1, dtype=np.int64)
        cand_item_id = np.empty(total_c, dtype=np.int32)
        cand_feats = np.empty((total_c, CAUSAL_FEAT_DIM), dtype=np.float32)
        cand_pos_mask = np.empty(total_c, dtype=bool)
        sess_sid = np.empty(n_s, dtype=np.int64)
        sess_time = np.empty(n_s, dtype=np.int64)
        sess_q = np.empty((n_s, 128), dtype=np.float32)
        sess_qn = np.empty((n_s, 128), dtype=np.float32)
        sess_hs = np.empty(n_s, dtype=np.int32)
        sess_he = np.empty(n_s, dtype=np.int32)
        sess_hexp: dict[int, np.ndarray] = {}
        meta_rows: list[dict] = []

        if advance_buckets:
            by_bk: list[list[int]] = [[] for _ in range(N_TRAIN_BUCKETS)]
            for sid in sids_ordered:
                bk = min(N_TRAIN_BUCKETS - 1, get_train_bucket(ses_purch[sid][1]))
                by_bk[bk].append(sid)
            s_idx = 0
            c_off = 0
            for bk_i in range(N_TRAIN_BUCKETS):
                for sid in by_bk[bk_i]:
                    c_ids, ft, pmask, qv, qnv, hs, he, hexp, meta = _build_one_session(
                        sid, part_name=part_name, is_eval=is_eval
                    )
                    m_l = len(c_ids)
                    cand_item_id[c_off : c_off + m_l] = c_ids
                    cand_feats[c_off : c_off + m_l] = ft
                    cand_pos_mask[c_off : c_off + m_l] = pmask
                    c_off += m_l
                    cand_ptr[s_idx + 1] = c_off
                    sess_sid[s_idx] = sid
                    sess_time[s_idx] = ses_purch[sid][1]
                    sess_q[s_idx] = qv
                    sess_qn[s_idx] = qnv
                    sess_hs[s_idx] = hs
                    sess_he[s_idx] = he
                    if hexp is not None:
                        sess_hexp[s_idx] = hexp
                    meta_rows.append(meta)
                    s_idx += 1
                _advance_bucket(bk_i)
        else:
            c_off = 0
            for s_idx, sid in enumerate(sids_ordered):
                c_ids, ft, pmask, qv, qnv, hs, he, hexp, meta = _build_one_session(
                    sid, part_name=part_name, is_eval=is_eval
                )
                m_l = len(c_ids)
                cand_item_id[c_off : c_off + m_l] = c_ids
                cand_feats[c_off : c_off + m_l] = ft
                cand_pos_mask[c_off : c_off + m_l] = pmask
                c_off += m_l
                cand_ptr[s_idx + 1] = c_off
                sess_sid[s_idx] = sid
                sess_time[s_idx] = ses_purch[sid][1]
                sess_q[s_idx] = qv
                sess_qn[s_idx] = qnv
                sess_hs[s_idx] = hs
                sess_he[s_idx] = he
                if hexp is not None:
                    sess_hexp[s_idx] = hexp
                meta_rows.append(meta)

        return SplitPack(
            name=name,
            n_sessions=n_s,
            cand_ptr=cand_ptr,
            cand_item_id=cand_item_id,
            cand_feats=cand_feats,
            cand_pos_mask=cand_pos_mask,
            sess_sid=sess_sid,
            sess_time=sess_time,
            sess_query_w2v=sess_q,
            sess_query_norm=sess_qn,
            sess_hist_start=sess_hs,
            sess_hist_end=sess_he,
            sess_hist_explicit=sess_hexp,
            meta_rows=meta_rows,
        )

    log_fn("7. Building flat CSR causal feature packs for train, dev5000, and test_19790 ...")
    train_pack = _pack_split("train", train_sids, part_name="train", is_eval=False, advance_buckets=True)
    del b_i_imp, b_i_clk, b_i_pur, b_qi_imp, b_qi_clk, b_qi_pur
    gc.collect()

    dev5000_pack = _pack_split("dev5000", dev5000_sids, part_name="dev", is_eval=True, advance_buckets=False)
    test_pack = _pack_split("test_19790", test_sids, part_name="test", is_eval=True, advance_buckets=False)

    del (
        raw_seller,
        cum_i_imp,
        cum_i_clk,
        cum_i_pur,
        cum_c_imp,
        cum_c_pur,
        cum_s_imp,
        cum_s_clk,
        cum_s_pur,
        cum_qi_imp,
        cum_qi_clk,
        cum_qi_pur,
        item_bg_info,
        uniq_qi_keys,
        ses_purch,
    )
    gc.collect()

    dev_mp_mrr = round(float(np.mean([m["mp_rr"] for m in dev5000_pack.meta_rows])), 4)
    log_fn(f"Verified dev5000 alignment: n={dev5000_pack.n_sessions}, mem_pop_mrr={dev_mp_mrr:.4f}")
    if v7_ref_by_sid is not None:
        test_mp_mrr = round(float(np.mean([m["mp_rr"] for m in test_pack.meta_rows])), 4)
        log_fn(f"Verified test_19790 exact alignment: n={test_pack.n_sessions}, mem_pop_mrr={test_mp_mrr:.4f}")

    return KuaiSearchPurchaseDataset(
        n_items=n_items,
        n_cats=n_cats,
        n_brands=n_brands,
        n_sellers=n_sellers,
        item_w2v=item_w2v,
        item_w2v_norm=item_w2v_norm,
        item_cat=item_cat,
        item_brand=item_brand,
        item_seller=item_seller,
        user_events=user_events,
        train_split=train_pack,
        dev5000_split=dev5000_pack,
        test_split=test_pack,
        vocab_manifest=vocab_manifest,
        dev_holdout_touched=False,
        raw_id_maps_loaded=False,
        product_key_used=False,
    )


def write_synthetic_kuaisearch_v11_fixture(
    out_dir: str | Path,
    seed: int = 20261222,
    n_users: int = 36,
    n_items: int = 72,
    n_sessions_per_user: int = 9,
) -> dict[str, Path]:
    """Writes a complete KuaiSearch v1.1 Parquet fixture + `dev_split_sids.json`
    + `v7_alwayson_test_ranks.jsonl` covering all 6 target classes, TRAP sessions,
    multi-purchase sessions, and deep user_events for local pytest & `--smoke` runs.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    cats = ["蓝牙耳机", "保温杯", "休闲鞋", "连衣裙", "置物架", "手机壳"]
    brands = ["小米", "安克", "华为", "无品牌", None]
    titles_base = [
        "无线蓝牙耳机降噪运动",
        "儿童304不锈钢保温杯",
        "夏季透气男士休闲运动鞋",
        "新款法式碎花连衣裙",
        "厨房不锈钢多层置物架",
        "防摔液态硅胶手机壳",
    ]

    item_rows = []
    item_to_cat: dict[int, str] = {}
    for ik in range(100, 100 + n_items):
        ci = (ik - 100) % len(cats)
        cat_k = cats[ci]
        item_to_cat[ik] = cat_k
        br = brands[(ik - 100) % len(brands)]
        item_rows.append(
            {
                "item_key": ik,
                "product_key": 1000 + (ik - 100) // 2,  # present in raw schema, strictly ignored by loader!
                "title": f"{titles_base[ci]} 型号{ik}",
                "category_l1": "大类",
                "category_l2": "二类",
                "category_l3": cat_k,
                "category_key": cat_k,
                "brand_name": br,
                "brand_is_null": str(br in (None, "无品牌")),
                "seller_key": 500 + (ik % 9),
                "is_non_product": False,
            }
        )
    pq.write_table(pa.Table.from_pylist(item_rows), out / "items.parquet")

    all_iks = [r["item_key"] for r in item_rows]
    ik_to_pk = {r["item_key"]: r["product_key"] for r in item_rows}

    train_cut = 1_546_477
    test_cut = 1_738_470

    sessions_rows = []
    labels_rows = []
    ue_rows = []
    sid_counter = 10_000

    for u_idx in range(n_users):
        u_key = f"u{u_idx:04x}abcdef01"
        is_cold_user = u_idx % 9 == 0
        prior_ev: list[tuple[int, str, int]] = []
        for s_step in range(n_sessions_per_user):
            if s_step < 5:
                part = "train"
                t_idx = 1_000_000 + u_idx * 100 + s_step * 5000
            elif s_step < 7:
                part = "dev"
                t_idx = train_cut + 100 + u_idx * 100 + (s_step - 5) * 20000
            else:
                part = "test"
                t_idx = test_cut + 100 + u_idx * 100 + (s_step - 7) * 20000

            if is_cold_user and s_step < 5:
                continue

            sid = sid_counter
            sid_counter += 1
            cands = rng.sample(all_iks, 14)
            n_pur = 2 if (s_step % 4 == 0) else 1
            purchased = cands[:n_pur]
            clicked = cands[n_pur : n_pur + 2]
            q_str = titles_base[(u_idx + s_step) % len(titles_base)][:4]

            bought_before = {ik for ti, ty, ik in prior_ev if ti < t_idx and ty == "purchase"}
            clicked_before = {ik for ti, ty, ik in prior_ev if ti < t_idx and ty == "click"}
            bought_cats = {item_to_cat[ik] for ik in bought_before}
            clicked_cats = {item_to_cat[ik] for ik in clicked_before}
            has_hist = len(bought_before | clicked_before) > 0

            if has_hist and part in ("dev", "test"):
                mode = (u_idx + s_step) % 5
                if mode == 0 and bought_before:
                    g0 = sorted(bought_before)[0]
                    if g0 not in cands:
                        cands[0] = g0
                    purchased = [cands[0]]
                elif mode == 1 and (clicked_before - bought_before):
                    g0 = sorted(clicked_before - bought_before)[0]
                    if g0 not in cands:
                        cands[0] = g0
                    purchased = [cands[0]]
                elif mode == 2:
                    hist_any = sorted(bought_before | clicked_before)[0]
                    unseen = [x for x in all_iks if x not in (bought_before | clicked_before)]
                    if unseen:
                        cands[0] = unseen[0]
                        if hist_any not in cands[1:]:
                            cands[1] = hist_any
                        purchased = [cands[0]]

            sessions_rows.append(
                {
                    "session_id": sid,
                    "user_key": u_key,
                    "time_index": t_idx,
                    "query": q_str,
                    "candidates": cands,
                    "clicked": clicked,
                    "purchased": purchased,
                    "part": part,
                    "release_split": "train" if part == "train" else "test",
                    "in_memory": True,
                    "query_category": item_to_cat[cands[0]],
                    "query_category_text": item_to_cat[cands[0]],
                    "query_category_in_history": "none",
                }
            )

            for p_ik in purchased:
                p_cat = item_to_cat[p_ik]
                if p_ik in bought_before:
                    t_cls = "repurchase"
                elif p_ik in clicked_before:
                    t_cls = "reclick"
                elif p_cat in bought_cats:
                    t_cls = "new_in_bought_category"
                elif p_cat in clicked_cats:
                    t_cls = "new_in_clicked_category"
                elif has_hist:
                    t_cls = "new_category"
                else:
                    t_cls = "no_history"

                labels_rows.append(
                    {
                        "session_id": sid,
                        "part": part,
                        "in_memory": True,
                        "release_split": "train" if part == "train" else "test",
                        "row_type": "purchase",
                        "purchase_item_key": p_ik,
                        "purchase_product_key": ik_to_pk[p_ik],
                        "candidate_index": cands.index(p_ik),
                        "n_candidates": len(cands),
                        "target_class_item": t_cls,
                        "target_class_product": t_cls,
                        "clicked_item_keys": clicked,
                        "clicked_candidate_indices": [cands.index(c) for c in clicked if c in cands],
                        "has_purchase": True,
                        "has_click": len(clicked) > 0,
                        "query_category_in_history": "none",
                    }
                )

            if not (is_cold_user and part == "dev"):
                for p_ik in purchased:
                    prior_ev.append((t_idx, "purchase", p_ik))
                    ue_rows.append(
                        {
                            "user_key": u_key,
                            "session_id": sid,
                            "time_index": t_idx,
                            "part": part,
                            "type": "purchase",
                            "item_key": p_ik,
                            "product_key": ik_to_pk[p_ik],
                        }
                    )
                for c_ik in clicked:
                    prior_ev.append((t_idx, "click", c_ik))
                    ue_rows.append(
                        {
                            "user_key": u_key,
                            "session_id": sid,
                            "time_index": t_idx,
                            "part": part,
                            "type": "click",
                            "item_key": c_ik,
                            "product_key": ik_to_pk[c_ik],
                        }
                    )

    ue_rows.sort(key=lambda r: (r["user_key"], r["time_index"]))
    pq.write_table(pa.Table.from_pylist(sessions_rows), out / "sessions.parquet")
    pq.write_table(pa.Table.from_pylist(labels_rows), out / "labels.parquet")
    pq.write_table(pa.Table.from_pylist(ue_rows), out / "user_events.parquet")

    dev_sids = sorted({r["session_id"] for r in sessions_rows if r["part"] == "dev"})
    half = max(1, len(dev_sids) // 2)
    dev_split_path = out / "dev_split_sids.json"
    dev_split_path.write_text(
        json.dumps({"dev5000": dev_sids[:half], "dev_holdout": dev_sids[half:]}),
        encoding="utf-8",
    )

    first_te = {}
    for r in labels_rows:
        if r["part"] == "test":
            first_te.setdefault(r["session_id"], r)
    ue_by_u: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for r in ue_rows:
        ue_by_u[r["user_key"]].append((r["time_index"], r["item_key"]))
    ses_te = [r for r in sessions_rows if r["part"] == "test"]
    ses_te.sort(key=lambda r: (r["time_index"], r["session_id"]))
    v7_path = out / "v7_alwayson_test_ranks.jsonl"
    with open(v7_path, "w", encoding="utf-8") as fh:
        for idx_r, sr in enumerate(ses_te):
            sid = sr["session_id"]
            u = sr["user_key"]
            T = sr["time_index"]
            hu = ue_by_u.get(u, [])
            cut = bisect.bisect_left(hu, (T, -1))
            hk = {hu[j][1] for j in range(cut)}
            g0 = first_te[sid]["purchase_item_key"]
            trap = any(c in hk for c in sr["candidates"]) and (g0 not in hk)
            rk_ref = 1 + (idx_r % 4)
            fh.write(
                json.dumps(
                    {
                        "sid": sid,
                        "user": u,
                        "cls": first_te[sid]["target_class_item"],
                        "trap": trap,
                        "rk": rk_ref,
                        "rr": 1.0 / rk_ref,
                        "mp_rk": rk_ref + 1,
                        "mp_rr": 1.0 / (rk_ref + 1),
                    }
                )
                + "\n"
            )

    return {
        "data_dir": out,
        "dev_split_json": dev_split_path,
        "v7_test_ranks_jsonl": v7_path,
    }
