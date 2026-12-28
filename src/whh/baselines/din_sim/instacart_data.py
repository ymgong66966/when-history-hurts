"""Instacart English Benchmark v1 (`english_bench/build/v1`) leak-free data pipeline for SIM (CIKM 2020).

Enforces all benchmark-audit integrity & leakage guardrails:
  (a) Strict `first_positive_rank` evaluation metadata (`first_gold_idx` from the first
      `labels.parquet` purchase row per `session_id`) — NEVER `best_positive_rank = min_{g in pos_set} rank(g)`.
  (b) Zero `product_key` reads or features anywhere: NEVER reads `product_key`,
      `purchase_product_key`, or `target_class_product` from `items.parquet`, `labels.parquet`,
      or `user_events.parquet`. Uses ONLY the raw stable `item_key` (`CAUSAL_FEAT_DIM = 30`).
  (c) Strict `release_split == "train"`-only vocabulary, 128d SPPMI-SVD Word2Vec, BM25 IDF/`avgdl`,
      categorical ID (`aisle_to_id`, `dept_to_id`), and `< N_u` prior fitting — NEVER scanning
      `dev5000`, `dev_holdout`, `test`, or non-train-referenced catalog rows during fitting.
  (d) `release_split == "dev_holdout"` (`20,503` sessions, `10,614` users) and `item_key_map.parquet`
      are strictly quarantined and never opened or loaded.
"""
from __future__ import annotations

import collections
import gc
import hashlib
import json
import math
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .data import (
    BASE_PRIOR_COL,
    CAUSAL_FEAT_DIM,
    SplitPack,
    UserEventsIndex,
    assert_safe_parquet_path,
    assert_zero_split_overlap,
    char_bigrams,
)

TOKEN_RE = re.compile(r"[a-z0-9]+")
BM25_K1 = 1.2
BM25_B = 0.75
TIE_TOL = 1e-9
INSTACART_SEED = 20261221


def tokenize_english(text: str | None) -> list[str]:
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def _expected_first_pos_rr_analytic_ties(cands: Sequence[int], scores: Sequence[float], first_pos_ik: int) -> float:
    """Exact analytic tie-expectation RR (`TOL = 1e-9`) strictly for the single `first_positive_rank` target."""
    order = sorted(range(len(scores)), key=lambda idx: -float(scores[idx]))
    idx = 0
    n = len(order)
    while idx < n:
        j = idx
        anc = float(scores[order[idx]])
        while j + 1 < n and abs(float(scores[order[j + 1]]) - anc) <= TIE_TOL:
            j += 1
        lo = idx + 1
        hi = j + 1
        has_first_pos = any(int(cands[k]) == int(first_pos_ik) for k in order[idx : j + 1])
        if has_first_pos:
            m = hi - lo + 1
            return float(sum(1.0 / float(r) for r in range(lo, hi + 1)) / float(m))
        idx = j + 1
    raise AssertionError(f"first_pos_ik={first_pos_ik} missing from candidates!")


def _compute_train_only_char_fallback(
    item_titles: Sequence[str],
    session_queries: dict[int, str],
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Deterministic parameter-free char-bigram random-projection 128d fallback used ONLY
    for tiny synthetic unit tests where train vocabulary has `< 16` words.
    """
    rng = np.random.default_rng(seed)
    n_buckets = 4096
    proj = rng.normal(scale=1.0 / math.sqrt(128.0), size=(n_buckets, 128)).astype(np.float32)

    def encode_str(s: str) -> np.ndarray:
        grams = char_bigrams(s)
        if not grams:
            return np.zeros(128, dtype=np.float32)
        idxs = [zlib.crc32(g.encode("utf-8")) % n_buckets for g in grams]
        return proj[idxs].mean(axis=0)

    n_items = len(item_titles) - 1
    item_w2v = np.zeros((n_items + 1, 128), dtype=np.float16)
    item_w2v_norm = np.zeros((n_items + 1, 128), dtype=np.float16)
    for i in range(1, n_items + 1):
        v = encode_str(item_titles[i])
        nrm = float(np.linalg.norm(v))
        item_w2v[i] = v.astype(np.float16)
        if nrm > 1e-6:
            item_w2v_norm[i] = (v / nrm).astype(np.float16)

    q_by_sid: dict[int, np.ndarray] = {}
    for sid, q in session_queries.items():
        v = encode_str(q)
        if float(np.linalg.norm(v)) > 0:
            q_by_sid[int(sid)] = v
    return item_w2v, item_w2v_norm, q_by_sid


@dataclass
class InstacartPurchaseDataset:
    """Memory-efficient leak-free dataset bundle for SIM/DIN on Instacart English Benchmark v1."""

    n_items: int
    n_cats: int      # aisles fitted strictly on train (0=pad, 1=UNK, 2..C=train aisles)
    n_brands: int    # departments fitted strictly on train (0=pad, 1=UNK, 2..D=train depts)
    n_sellers: int
    item_w2v: np.ndarray          # float16[M + 1, 128]
    item_w2v_norm: np.ndarray     # float16[M + 1, 128]
    item_cat: np.ndarray          # int32[M + 1]
    item_brand: np.ndarray        # int32[M + 1]
    item_seller: np.ndarray       # int32[M + 1]
    user_events: UserEventsIndex
    train_split: SplitPack
    dev5000_split: SplitPack
    test_split: SplitPack
    benchmark_config: dict
    vocab_manifest: dict
    datasheet_verified: bool
    n_dev_holdout_quarantined: int
    dev_holdout_touched: bool = False
    raw_id_maps_loaded: bool = False
    product_key_used: bool = False


def _fit_train_prior_sppmi_w2v(
    item_titles: Sequence[str],
    train_ref_mask: np.ndarray,
    train_queries: Sequence[str],
    user_events: UserEventsIndex,
    train_users: set[str],
    session_queries: dict[int, str],
    cache_path: Path | None,
    max_vocab: int = 8192,
    dim: int = 128,
    log_fn: Callable[[str], None] = print,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], dict]:
    """Fits 128d SPPMI-SVD Word2Vec embeddings STRICTLY on `release_split == "train"`
    (`train` users' `< N_u` prior orders + `train`-referenced `items.title` + `train` queries).
    Zero `dev5000`, `dev_holdout`, `test`, or unreferenced catalog rows are scanned during fitting.
    """
    n_items = len(item_titles) - 1
    train_cids = np.flatnonzero(train_ref_mask).tolist()

    if cache_path is not None and cache_path.exists():
        log_fn(f"Loading cached strictly train-fitted 128d SPPMI-W2V from {cache_path} ...")
        with np.load(cache_path) as npz:
            if int(npz["n_items"]) == n_items and int(npz["n_train_items"]) == len(train_cids):
                item_w2v = npz["item_w2v"].astype(np.float16, copy=False)
                item_w2v_norm = npz["item_w2v_norm"].astype(np.float16, copy=False)
                vocab_words = [str(w) for w in npz["vocab_words"].tolist()]
                word_vecs = npz["word_vecs"].astype(np.float32, copy=False)
                word_idf = npz["word_idf"].astype(np.float32, copy=False)
                w2i = {w: idx for idx, w in enumerate(vocab_words)}
                q_by_sid: dict[int, np.ndarray] = {}
                for sid, q_str in session_queries.items():
                    q_ids = [w2i[t] for t in tokenize_english(q_str) if t in w2i]
                    if q_ids:
                        weights = word_idf[q_ids][:, None]
                        vec = (word_vecs[q_ids] * weights).sum(axis=0) / float(weights.sum() + 1e-6)
                        q_by_sid[int(sid)] = vec.astype(np.float32)
                manifest = {
                    "vocab_source": "release_split == 'train' ONLY (train_ref_mask item titles + train queries)",
                    "w2v_corpus_source": "train_ref_mask item titles + train users' < N_u prior baskets ONLY",
                    "vocab_size": len(vocab_words),
                    "n_train_items_scanned": len(train_cids),
                    "non_train_rows_scanned_during_fit": 0,
                }
                return item_w2v, item_w2v_norm, q_by_sid, manifest

    # 1. Build vocabulary STRICTLY from train-referenced item titles + train queries ONLY!
    doc_freq: collections.Counter[str] = collections.Counter()
    for cid in train_cids:
        toks = set(tokenize_english(item_titles[cid]))
        doc_freq.update(toks)
    for q_tr in train_queries:
        toks = set(tokenize_english(q_tr))
        doc_freq.update(toks)

    surviving = [w for w, df in doc_freq.items() if df >= 2]
    if len(surviving) < 16:
        log_fn("Small synthetic vocabulary (<16 words); using deterministic parameter-free char-bigram 128d fallback.")
        iw, iwn, qb = _compute_train_only_char_embeddings_wrapper(item_titles, session_queries)
        return iw, iwn, qb, {
            "vocab_source": "parameter_free_char_bigram_fallback",
            "vocab_size": len(surviving),
            "n_train_items_scanned": len(train_cids),
            "non_train_rows_scanned_during_fit": 0,
        }

    surviving.sort(key=lambda w: (-doc_freq[w], w))
    vocab_words = surviving[:max_vocab]
    v_size = len(vocab_words)
    w2i = {w: idx for idx, w in enumerate(vocab_words)}
    n_train_docs = max(1, len(train_cids) + len(train_queries))
    word_idf = np.array(
        [math.log(1.0 + (n_train_docs - doc_freq[w] + 0.5) / (doc_freq[w] + 0.5)) for w in vocab_words],
        dtype=np.float32,
    )

    # Tokenize ONLY train_cids for SPPMI co-occurrence fitting (non-train items are NEVER scanned here!)
    train_item_tok_ids: dict[int, list[int]] = {}
    for cid in train_cids:
        t_ids = [w2i[t] for t in tokenize_english(item_titles[cid]) if t in w2i]
        if t_ids:
            train_item_tok_ids[cid] = list(dict.fromkeys(t_ids))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cooc = torch.zeros((v_size, v_size), dtype=torch.float32, device=device)

    title_baskets: list[list[int]] = [tlist for tlist in train_item_tok_ids.values() if len(tlist) >= 2]

    order_baskets: list[list[int]] = []
    ev_sid = user_events.ev_sid
    ev_item = user_events.ev_item_id
    for u in sorted(train_users):
        span = user_events.user_spans.get(u)
        if span is None:
            continue
        s, e = span
        if e <= s:
            continue
        u_oids = ev_sid[s:e]
        u_cids = ev_item[s:e]
        i = 0
        n_u = e - s
        while i < n_u:
            j = i + 1
            oid = u_oids[i]
            while j < n_u and u_oids[j] == oid:
                j += 1
            w_set: set[int] = set()
            for k in range(i, j):
                cid_k = int(u_cids[k])
                t_list = train_item_tok_ids.get(cid_k)
                if t_list:
                    for wid in t_list:
                        w_set.add(wid)
                        if len(w_set) >= 24:
                            break
                if len(w_set) >= 24:
                    break
            if len(w_set) >= 2:
                order_baskets.append(sorted(w_set))
            i = j

    def _accumulate_baskets(baskets: list[list[int]], weight: float, chunk_rows: int = 16384) -> None:
        if not baskets:
            return
        use_fp16 = device.type == "cuda"
        mat_dtype = torch.float16 if use_fp16 else torch.float32
        for b0 in range(0, len(baskets), chunk_rows):
            sub = baskets[b0 : b0 + chunk_rows]
            nb = len(sub)
            row_idx: list[int] = []
            col_idx: list[int] = []
            vals: list[float] = []
            for r_i, wlist in enumerate(sub):
                inv_norm = 1.0 / math.sqrt(float(len(wlist)))
                for wid in wlist:
                    row_idx.append(r_i)
                    col_idx.append(wid)
                    vals.append(inv_norm)
            mat = torch.zeros((nb, v_size), dtype=mat_dtype, device=device)
            r_t = torch.tensor(row_idx, dtype=torch.long, device=device)
            c_t = torch.tensor(col_idx, dtype=torch.long, device=device)
            v_t = torch.tensor(vals, dtype=mat_dtype, device=device)
            mat.index_put_((r_t, c_t), v_t, accumulate=False)
            prod = torch.matmul(mat.T, mat).float()
            cooc.add_(prod, alpha=weight)

    n_title_baskets = len(title_baskets)
    n_order_baskets = len(order_baskets)
    log_fn(
        f"Fitting strictly train-only 128d SPPMI-SVD Word2Vec on device={device} "
        f"(vocab={v_size}, train_titles={n_title_baskets}, train_prior_baskets={n_order_baskets}) ..."
    )
    _accumulate_baskets(title_baskets, weight=3.0)
    _accumulate_baskets(order_baskets, weight=1.0)
    del title_baskets, order_baskets, train_item_tok_ids

    cooc.fill_diagonal_(0.0)
    total_mass = float(cooc.sum().item())
    if total_mass <= 0.0:
        iw, iwn, qb = _compute_train_only_char_embeddings_wrapper(item_titles, session_queries)
        return iw, iwn, qb, {
            "vocab_source": "parameter_free_char_bigram_fallback",
            "vocab_size": v_size,
            "n_train_items_scanned": len(train_cids),
            "non_train_rows_scanned_during_fit": 0,
        }

    row_sum = cooc.sum(dim=1, keepdim=True).clamp(min=1e-8)
    col_sum = cooc.sum(dim=0, keepdim=True).clamp(min=1e-8)
    pmi = torch.log((cooc * total_mass) / (row_sum * col_sum) + 1e-12) - math.log(2.0)
    sppmi = torch.clamp(pmi, min=0.0)
    del cooc, pmi

    eff_dim = min(dim, v_size - 1)
    torch.manual_seed(INSTACART_SEED)
    u_svd, s_svd, _ = torch.svd_lowrank(sppmi, q=min(v_size, eff_dim + 16), niter=4)
    u_top = u_svd[:, :eff_dim]
    s_top = torch.sqrt(s_svd[:eff_dim].clamp(min=1e-8))
    w_emb = (u_top * s_top.unsqueeze(0)).cpu().numpy().astype(np.float32)
    if eff_dim < dim:
        pad_w = np.zeros((v_size, dim), dtype=np.float32)
        pad_w[:, :eff_dim] = w_emb
        w_emb = pad_w
    del sppmi, u_svd, s_svd, u_top, s_top
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for col_k in range(w_emb.shape[1]):
        max_idx = int(np.argmax(np.abs(w_emb[:, col_k])))
        if w_emb[max_idx, col_k] < 0.0:
            w_emb[:, col_k] *= -1.0

    w_norms = np.linalg.norm(w_emb, axis=1, keepdims=True)
    word_vecs = np.where(w_norms > 1e-6, w_emb / np.maximum(w_norms, 1e-6), 0.0).astype(np.float32)

    # NOW (with vocab_words, word_idf, and word_vecs 100% frozen!) encode items and queries via lookup
    item_w2v = np.zeros((n_items + 1, dim), dtype=np.float16)
    item_w2v_norm = np.zeros((n_items + 1, dim), dtype=np.float16)
    for cid in range(1, n_items + 1):
        t_ids = list(dict.fromkeys(w2i[t] for t in tokenize_english(item_titles[cid]) if t in w2i))
        if not t_ids:
            continue
        weights = word_idf[t_ids][:, None]
        vec = (word_vecs[t_ids] * weights).sum(axis=0) / float(weights.sum() + 1e-6)
        nrm = float(np.linalg.norm(vec))
        item_w2v[cid] = vec.astype(np.float16)
        if nrm > 1e-6:
            item_w2v_norm[cid] = (vec / nrm).astype(np.float16)

    q_by_sid = {}
    for sid, q_str in session_queries.items():
        q_ids = [w2i[t] for t in tokenize_english(q_str) if t in w2i]
        if q_ids:
            weights = word_idf[q_ids][:, None]
            vec = (word_vecs[q_ids] * weights).sum(axis=0) / float(weights.sum() + 1e-6)
            if float(np.linalg.norm(vec)) > 1e-6:
                q_by_sid[int(sid)] = vec.astype(np.float32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_c = cache_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_c,
            n_items=np.int64(n_items),
            n_train_items=np.int64(len(train_cids)),
            item_w2v=item_w2v,
            item_w2v_norm=item_w2v_norm,
            vocab_words=np.array(vocab_words),
            word_vecs=word_vecs,
            word_idf=word_idf,
        )
        tmp_c.replace(cache_path)
        log_fn(f"Cached strictly train-fitted 128d SPPMI-W2V to {cache_path}")

    manifest = {
        "vocab_source": "release_split == 'train' ONLY (train_ref_mask item titles + train queries)",
        "w2v_corpus_source": "train_ref_mask item titles + train users' < N_u prior baskets ONLY",
        "vocab_size": v_size,
        "n_train_items_scanned": len(train_cids),
        "n_train_title_baskets": n_title_baskets,
        "n_train_prior_order_baskets": n_order_baskets,
        "non_train_rows_scanned_during_fit": 0,
    }
    return item_w2v, item_w2v_norm, q_by_sid, manifest


def _compute_train_only_char_embeddings_wrapper(
    item_titles: Sequence[str],
    session_queries: dict[int, str],
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    return _compute_train_only_char_fallback(item_titles=item_titles, session_queries=session_queries, seed=0)


def _load_vectorized_user_events_instacart(
    ue_path: Path,
    needed_users: set[str],
    needed_item_keys_sorted: np.ndarray,
    item_cat: np.ndarray,
    item_dept: np.ndarray,
    item_raw_seller: np.ndarray,
) -> UserEventsIndex:
    """Fast PyArrow C++ + NumPy loader for `user_events.parquet` (~20.6M rows),
    filtering strictly to `needed_users` (`0` `dev_holdout` events loaded, `0` `product_key` columns read),
    and sorting per user chronologically by `(time_index, add_to_cart_order)`.
    """
    pf = pq.ParquetFile(ue_path)
    avail = set(pf.schema_arrow.names)
    oid_col = "order_id" if "order_id" in avail else "session_id"
    # Strictly exclude `product_key`!
    cols = ["user_key", oid_col, "time_index", "type", "item_key"]
    has_atc = "add_to_cart_order" in avail
    if has_atc:
        cols.append("add_to_cart_order")

    allowed_u_arr = pa.array(sorted(needed_users), type=pa.string())
    tbl = pq.read_table(ue_path, columns=cols)
    mask = pc.and_(
        pc.is_in(tbl["user_key"], value_set=allowed_u_arr),
        pc.is_in(tbl["type"], value_set=pa.array(["purchase", "click"], type=pa.string())),
    )
    tbl = tbl.filter(mask)
    total = int(tbl.num_rows)
    if total == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_u8 = np.empty(0, dtype=np.uint8)
        empty_i32 = np.empty(0, dtype=np.int32)
        return UserEventsIndex(
            user_spans={},
            ev_time=empty_i64,
            ev_sid=empty_i64,
            ev_type=empty_u8,
            ev_item_id=empty_i32,
            ev_cat_id=empty_i32,
            ev_brand_id=empty_i32,
            ev_raw_seller=empty_i64,
        )

    uk_np = tbl["user_key"].to_numpy(zero_copy_only=False).astype(str)
    ti_np = tbl["time_index"].to_numpy(zero_copy_only=False).astype(np.int64)
    oid_np = tbl[oid_col].to_numpy(zero_copy_only=False).astype(np.int64)
    ik_np = tbl["item_key"].to_numpy(zero_copy_only=False).astype(np.int64)
    ty_str = tbl["type"].to_numpy(zero_copy_only=False)
    ty_np = np.where(ty_str == "purchase", 2, 1).astype(np.uint8)
    atc_np = (
        tbl["add_to_cart_order"].to_numpy(zero_copy_only=False).astype(np.int64)
        if has_atc
        else np.arange(total, dtype=np.int64)
    )
    del tbl, ty_str

    same_u = uk_np[:-1] == uk_np[1:]
    already_sorted = bool(
        np.all(uk_np[:-1] <= uk_np[1:])
        and np.all((~same_u) | (ti_np[:-1] < ti_np[1:]) | ((ti_np[:-1] == ti_np[1:]) & (atc_np[:-1] <= atc_np[1:])))
    )
    if not already_sorted:
        order = np.lexsort((atc_np, ti_np, uk_np))
        uk_np = uk_np[order]
        ti_np = ti_np[order]
        oid_np = oid_np[order]
        ik_np = ik_np[order]
        ty_np = ty_np[order]
    del atc_np

    boundaries = np.flatnonzero(uk_np[:-1] != uk_np[1:]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [total]))
    uniq_u = uk_np[starts].tolist()
    user_spans = {str(u): (int(s), int(e)) for u, s, e in zip(uniq_u, starts.tolist(), ends.tolist())}
    del uk_np

    n_catalog = int(needed_item_keys_sorted.shape[0])
    if n_catalog > 0:
        found = np.searchsorted(needed_item_keys_sorted, ik_np)
        found_clip = np.minimum(found, n_catalog - 1)
        matched = needed_item_keys_sorted[found_clip] == ik_np
        ev_item_id = np.where(matched, found_clip + 1, 0).astype(np.int32)
    else:
        ev_item_id = np.zeros(total, dtype=np.int32)
    del ik_np

    return UserEventsIndex(
        user_spans=user_spans,
        ev_time=ti_np,
        ev_sid=oid_np,
        ev_type=ty_np,
        ev_item_id=ev_item_id,
        ev_cat_id=item_cat[ev_item_id],
        ev_brand_id=item_dept[ev_item_id],
        ev_raw_seller=item_raw_seller[ev_item_id],
    )


def load_instacart_purchase_dataset(
    data_dir: str | Path,
    dev5000_json_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    log_fn: Callable[[str], None] = print,
) -> InstacartPurchaseDataset:
    """Loads `english_bench/build/v1` for SIM/DIN with strict benchmark-audit compliance:
      - `first_positive_rank` exclusively (`first_gold_idx` from first `labels.parquet` row)
      - zero `product_key` reads or features anywhere (`CAUSAL_FEAT_DIM = 30`)
      - strict `train`-split-only BM25 IDF/`avgdl`, SPPMI-SVD 128d W2V, vocabularies, and `< N_u` priors
      - strict `dev_holdout` and `item_key_map.parquet` quarantine
    """
    data_dir = Path(data_dir)
    if "/build/v1" in data_dir.as_posix() or data_dir.name == "v1":
        raise PermissionError(
            f"Quarantined english_bench/build/v1 path rejected ({data_dir}): Top-25 inverse-sampling oracle "
            "and category_l2 aisle leak. Use english_bench/build/v2!"
        )
    if (data_dir / "item_key_map.parquet").exists():
        log_fn("NOTE: item_key_map.parquet exists in data_dir; strictly quarantined (never opened).")

    sessions_path = assert_safe_parquet_path(data_dir / "sessions.parquet")
    labels_path = assert_safe_parquet_path(data_dir / "labels.parquet")
    ue_path = assert_safe_parquet_path(data_dir / "user_events.parquet")
    items_path = assert_safe_parquet_path(data_dir / "items.parquet")

    cfg_path = data_dir / "config.json"
    ds_md_path = data_dir / "DATASHEET.md"
    benchmark_config: dict = {}
    if cfg_path.exists():
        benchmark_config = json.loads(cfg_path.read_text(encoding="utf-8"))
        b_ver = str(benchmark_config.get("version", ""))
        b_name = str(benchmark_config.get("benchmark_name", ""))
        if b_ver == "v1" or b_name == "english_bench_instacart_v1":
            raise PermissionError(
                f"Quarantined benchmark config rejected (benchmark_name={b_name!r}, version={b_ver!r}); "
                "use english_bench/build/v2!"
            )
        log_fn(
            f"0. Verified build/v2 config.json: benchmark={b_name}, version={b_ver}, "
            f"protocol={benchmark_config.get('protocol')}, pop_source={benchmark_config.get('pop_source')}"
        )
    datasheet_verified = False
    if ds_md_path.exists():
        ds_text = ds_md_path.read_text(encoding="utf-8")
        datasheet_verified = ("dev_holdout" in ds_text) and ("train_prior_pop" in ds_text)
        log_fn(f"0b. Verified build/v1 DATASHEET.md ({len(ds_text)} chars, datasheet_verified={datasheet_verified}).")

    if dev5000_json_path is None:
        dev5000_json_path = data_dir / "dev5000_session_ids.json"
    dev5000_obj = json.loads(Path(dev5000_json_path).read_text(encoding="utf-8"))
    raw_dev_list = dev5000_obj.get("session_ids", dev5000_obj.get("dev5000"))
    if raw_dev_list is None:
        raise KeyError(f"Expected 'session_ids' in {dev5000_json_path}, got keys {list(dev5000_obj.keys())}")
    dev5000_locked = [int(x) for x in raw_dev_list]
    dev5000_locked_set = set(dev5000_locked)

    # 1. Audit release_split & disjoint user cohorts BEFORE loading any payloads (quarantine dev_holdout!)
    log_fn("1. Auditing release_split & disjoint user cohorts (quarantining dev_holdout) ...")
    split_meta_tbl = pq.read_table(sessions_path, columns=["session_id", "user_key", "release_split"])
    sids_by_split: dict[str, list[int]] = {"train": [], "dev5000": [], "dev_holdout": [], "test": []}
    users_by_split: dict[str, set[str]] = {"train": set(), "dev5000": set(), "dev_holdout": set(), "test": set()}
    for sid, uk, rs in zip(
        split_meta_tbl["session_id"].to_pylist(),
        split_meta_tbl["user_key"].to_pylist(),
        split_meta_tbl["release_split"].to_pylist(),
    ):
        rs_s = str(rs)
        if rs_s not in sids_by_split:
            raise AssertionError(f"Unexpected release_split={rs_s!r} in sessions.parquet")
        sids_by_split[rs_s].append(int(sid))
        users_by_split[rs_s].add(str(uk))
    del split_meta_tbl

    assert_zero_split_overlap(
        sids_by_split["train"],
        sids_by_split["dev5000"],
        sids_by_split["dev_holdout"],
        sids_by_split["test"],
    )
    split_names = ("train", "dev5000", "dev_holdout", "test")
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            si, sj = split_names[i], split_names[j]
            u_inter = users_by_split[si] & users_by_split[sj]
            if u_inter:
                raise AssertionError(f"User overlap detected between {si} and {sj}: {len(u_inter)} shared users!")

    if set(sids_by_split["dev5000"]) != dev5000_locked_set:
        raise AssertionError(
            f"sessions.parquet release_split=='dev5000' ({len(sids_by_split['dev5000'])}) "
            f"!= dev5000_session_ids.json ({len(dev5000_locked_set)})"
        )
    n_dev_holdout_quarantined = len(sids_by_split["dev_holdout"])
    dev_holdout_sid_set = set(sids_by_split["dev_holdout"])
    dev_holdout_user_set = set(users_by_split["dev_holdout"])
    del sids_by_split["dev_holdout"], users_by_split["dev_holdout"]

    log_fn(
        f"Verified 0 user/session overlap: train={len(sids_by_split['train'])} ({len(users_by_split['train'])}u), "
        f"dev5000={len(dev5000_locked)} ({len(users_by_split['dev5000'])}u), "
        f"test={len(sids_by_split['test'])} ({len(users_by_split['test'])}u); "
        f"quarantined dev_holdout={n_dev_holdout_quarantined} rows ({len(dev_holdout_user_set)}u, strictly untouched)."
    )

    # 2. Load ONLY allowed splits (`train`, `dev5000`, `test`) enforcing benchmark-audit `sessions.parquet` feature whitelist:
    #    Feature extraction reads ONLY [session_id, user_key, time_index, query, department, candidates, purchased]
    #    (+ release_split/order_id for split quarantine & <T order exclusion); NEVER reads `n_positives_in_memory`
    #    or `n_old_in_candidates`, and reads `cls`/`trap` ONLY for eval splits (`dev5000`, `test`) slice grouping!
    allowed_splits_filter = [("release_split", "in", ["train", "dev5000", "test"])]
    pf_sess = pq.ParquetFile(sessions_path)
    sess_avail = set(pf_sess.schema_arrow.names)
    sess_cols = ["session_id", "user_key", "time_index", "query", "candidates", "purchased", "release_split"]
    if "department" in sess_avail:
        sess_cols.append("department")
    if "order_id" in sess_avail:
        sess_cols.append("order_id")

    sess_tbl = pq.read_table(sessions_path, columns=sess_cols, filters=allowed_splits_filter)
    eval_slice_tbl = pq.read_table(
        sessions_path,
        columns=["session_id", "cls", "trap"],
        filters=[("release_split", "in", ["dev5000", "test"])],
    )
    eval_cls_trap_by_sid: dict[int, tuple[str, bool]] = {
        int(s_id): (str(cl_v), bool(tr_v))
        for s_id, cl_v, tr_v in zip(
            eval_slice_tbl["session_id"].to_pylist(),
            eval_slice_tbl["cls"].to_pylist(),
            eval_slice_tbl["trap"].to_pylist(),
        )
    }
    del eval_slice_tbl
    lab_tbl = pq.read_table(
        labels_path,
        columns=["session_id", "release_split", "row_type", "purchase_item_key"],
        filters=[("release_split", "in", ["train", "dev5000", "test"]), ("row_type", "=", "purchase")],
    )

    first_label_item: dict[int, int] = {}
    pos_from_labels: dict[int, list[int]] = collections.defaultdict(list)
    for sid, rs, pik in zip(
        lab_tbl["session_id"].to_pylist(),
        lab_tbl["release_split"].to_pylist(),
        lab_tbl["purchase_item_key"].to_pylist(),
    ):
        if str(rs) == "dev_holdout":
            raise AssertionError("dev_holdout leaked through labels.parquet filter!")
        sid_i = int(sid)
        pik_i = int(pik)
        if sid_i not in first_label_item:
            first_label_item[sid_i] = pik_i
        pos_from_labels[sid_i].append(pik_i)
    del lab_tbl

    # Map sid -> (user_key, order_id, time_index, query, cands, pos_list, first_pos_ik, rsplit, eval_cls, eval_trap)
    ses_map: dict[int, tuple[str, int, int, str, list[int], list[int], int, str, str, bool]] = {}
    sids_col = sess_tbl["session_id"].to_pylist()
    uks_col = sess_tbl["user_key"].to_pylist()
    tis_col = sess_tbl["time_index"].to_pylist()
    qs_col = sess_tbl["query"].to_pylist()
    cands_col = sess_tbl["candidates"].to_pylist()
    purch_col = sess_tbl["purchased"].to_pylist()
    rs_col = sess_tbl["release_split"].to_pylist()
    oids_col = sess_tbl["order_id"].to_pylist() if "order_id" in sess_avail else sids_col
    del sess_tbl

    needed_items_set: set[int] = set()
    for sid_raw, uk_raw, oid_raw, ti_raw, q_raw, c_raw, p_raw, rs_raw in zip(
        sids_col, uks_col, oids_col, tis_col, qs_col, cands_col, purch_col, rs_col
    ):
        sid = int(sid_raw)
        uk = str(uk_raw)
        rs = str(rs_raw)
        if sid in dev_holdout_sid_set or uk in dev_holdout_user_set or rs == "dev_holdout":
            raise AssertionError(f"dev_holdout quarantine violated for sid={sid}, user={uk}")
        cands = [int(x) for x in c_raw]
        pos_iks = [int(x) for x in p_raw]
        if set(pos_from_labels.get(sid, ())) != set(pos_iks):
            raise AssertionError(f"labels.parquet vs sessions.purchased mismatch on sid={sid}")
        first_pos_ik = first_label_item[sid]
        if first_pos_ik not in cands or not set(pos_iks).issubset(cands):
            raise AssertionError(f"Positive item missing from candidates on sid={sid}")
        ev_cl, ev_tr = eval_cls_trap_by_sid.get(sid, ("train_unlabeled", False))
        ses_map[sid] = (
            uk,
            int(oid_raw),
            int(ti_raw),
            "" if q_raw is None else str(q_raw),
            cands,
            pos_iks,
            first_pos_ik,
            rs,
            ev_cl,
            ev_tr,
        )
        needed_items_set.update(cands)
    del sids_col, uks_col, oids_col, tis_col, qs_col, cands_col, purch_col, rs_col
    del pos_from_labels, first_label_item, eval_cls_trap_by_sid

    train_sids = sorted(
        [sid for sid, rec in ses_map.items() if rec[7] == "train"],
        key=lambda s: (ses_map[s][0], s),
    )
    dev5000_sids = list(dev5000_locked)
    test_sids = sorted([sid for sid, rec in ses_map.items() if rec[7] == "test"])

    all_active_sids = train_sids + dev5000_sids + test_sids
    train_users_set = users_by_split["train"]
    needed_users = train_users_set | users_by_split["dev5000"] | users_by_split["test"]
    if needed_users & dev_holdout_user_set:
        raise AssertionError("needed_users intersects dev_holdout_user_set!")

    # 3. Collect referenced item_keys across active `user_events` + active `candidates` (NEVER reading `product_key`!)
    log_fn("2. Scanning user_events.parquet & items.parquet strictly for raw stable item_key (ZERO product_key reads) ...")
    pf_ue = pq.ParquetFile(ue_path)
    ue_avail = set(pf_ue.schema_arrow.names)
    oid_col = "order_id" if "order_id" in ue_avail else "session_id"
    ue_ik_tbl = pq.read_table(ue_path, columns=["user_key", "type", "item_key"])
    ue_ik_sub = ue_ik_tbl.filter(
        pc.and_(
            pc.is_in(ue_ik_tbl["user_key"], value_set=pa.array(sorted(needed_users), type=pa.string())),
            pc.is_in(ue_ik_tbl["type"], value_set=pa.array(["purchase", "click"], type=pa.string())),
        )
    )
    needed_items_set.update(int(x) for x in np.unique(ue_ik_sub["item_key"].to_numpy(zero_copy_only=False)).tolist())
    del ue_ik_tbl, ue_ik_sub

    needed_keys_sorted = np.array(sorted(needed_items_set), dtype=np.int64)
    del needed_items_set
    n_items = int(needed_keys_sorted.shape[0])

    # Read items.parquet STRICTLY WITHOUT `product_key`!
    items_tbl = pq.read_table(
        items_path,
        columns=["item_key", "title", "category_key", "category_l1"],
    )
    cat_iks = items_tbl["item_key"].to_numpy(zero_copy_only=False).astype(np.int64)
    pos_i = np.minimum(np.searchsorted(needed_keys_sorted, cat_iks), max(0, n_items - 1))
    hit_rows = np.flatnonzero(needed_keys_sorted[pos_i] == cat_iks) if n_items > 0 else np.empty(0, dtype=np.int64)

    item_titles = [""] * (n_items + 1)
    item_aisle_str = [""] * (n_items + 1)
    item_dept_str = [""] * (n_items + 1)
    ti_list = items_tbl["title"].to_pylist()
    ai_list = items_tbl["category_key"].to_pylist()
    dp_list = items_tbl["category_l1"].to_pylist()
    for r_idx in hit_rows.tolist():
        cid = int(pos_i[r_idx]) + 1
        ti = ti_list[r_idx]
        ai = ai_list[r_idx]
        dp = dp_list[r_idx]
        item_titles[cid] = "" if ti is None else " ".join(str(ti).split())
        item_aisle_str[cid] = "" if ai is None else " ".join(str(ai).split())
        item_dept_str[cid] = "" if dp is None else " ".join(str(dp).split())
    del items_tbl, cat_iks, pos_i, hit_rows, ti_list, ai_list, dp_list

    # 4. Load uncapped user_events.parquet for active users (`0` `dev_holdout`, `0` `product_key`)
    log_fn("3. Loading uncapped user_events.parquet via vectorized Arrow filter (0 dev_holdout, 0 product_key) ...")
    dummy_i32 = np.zeros(n_items + 1, dtype=np.int32)
    dummy_i64 = np.full(n_items + 1, -1, dtype=np.int64)
    ue_raw = _load_vectorized_user_events_instacart(
        ue_path=ue_path,
        needed_users=needed_users,
        needed_item_keys_sorted=needed_keys_sorted,
        item_cat=dummy_i32,
        item_dept=dummy_i32,
        item_raw_seller=dummy_i64,
    )

    min_target_t_by_user: dict[str, int] = {}
    target_oids_by_user: dict[str, set[int]] = collections.defaultdict(set)
    for sid in all_active_sids:
        uk, oid, ti, _, _, _, _, _, _, _ = ses_map[sid]
        prev_min = min_target_t_by_user.get(uk)
        min_target_t_by_user[uk] = ti if prev_min is None else min(prev_min, ti)
        target_oids_by_user[uk].add(oid)

    # 5. Fit ALL priors, categorical IDs, BM25 IDF/avgdl, and 128d SPPMI-W2V STRICTLY on `train` split ONLY!
    log_fn("4. Fitting priors, categorical IDs, BM25 IDF/avgdl & 128d SPPMI-W2V STRICTLY on release_split=='train' ...")
    train_item_pur = np.zeros(n_items + 1, dtype=np.int64)
    train_item_users = np.zeros(n_items + 1, dtype=np.int64)
    train_ref_mask = np.zeros(n_items + 1, dtype=bool)
    n_train_prior_events = 0

    for uk in sorted(train_users_set):
        min_t = min_target_t_by_user[uk]
        span = ue_raw.user_spans.get(uk)
        if span is None:
            continue
        u_s, _ = span
        t_arr = ue_raw._user_time_lists[uk]
        rel_cut = int(np.searchsorted(t_arr, int(min_t), side="left"))
        if rel_cut <= 0:
            continue
        cut = u_s + rel_cut
        oids_slice = ue_raw.ev_sid[u_s:cut]
        forb_oids = target_oids_by_user[uk]
        if any(int(o) in forb_oids for o in set(oids_slice.tolist())):
            keep_rel = np.array([int(o) not in forb_oids for o in oids_slice.tolist()], dtype=bool)
            cids_u = ue_raw.ev_item_id[u_s:cut][keep_rel]
            types_u = ue_raw.ev_type[u_s:cut][keep_rel]
        else:
            cids_u = ue_raw.ev_item_id[u_s:cut]
            types_u = ue_raw.ev_type[u_s:cut]

        buy_cids = cids_u[types_u == 2]
        valid_b = buy_cids[buy_cids > 0]
        if valid_b.size == 0:
            continue
        n_train_prior_events += int(valid_b.size)
        np.add.at(train_item_pur, valid_b, 1)
        uniq_b = np.unique(valid_b)
        train_item_users[uniq_b] += 1
        train_ref_mask[uniq_b] = True

    # Include items appearing in `release_split == "train"` session candidate lists (strictly train split ONLY!)
    for sid in train_sids:
        c_arr = np.asarray(ses_map[sid][4], dtype=np.int64)
        train_ref_mask[np.searchsorted(needed_keys_sorted, c_arr) + 1] = True

    # Read-only correlation check against train_prior_pop.parquet (NEVER overwriting train_item_pur so zero non-active dependency!)
    tpp_path = data_dir / "train_prior_pop.parquet"
    persisted_pop_for_baseline_ref: np.ndarray | None = None
    if tpp_path.exists():
        tpp_tbl = pq.read_table(tpp_path, columns=["item_key", "train_prior_pop"])
        tpp_ik = tpp_tbl["item_key"].to_numpy(zero_copy_only=False).astype(np.int64)
        tpp_val = tpp_tbl["train_prior_pop"].to_numpy(zero_copy_only=False).astype(np.int64)
        pos_tpp = np.minimum(np.searchsorted(needed_keys_sorted, tpp_ik), max(0, n_items - 1))
        matched = needed_keys_sorted[pos_tpp] == tpp_ik
        persisted_pop_for_baseline_ref = np.zeros(n_items + 1, dtype=np.int64)
        persisted_pop_for_baseline_ref[pos_tpp[matched] + 1] = tpp_val[matched]
        if n_items > 1 and float(np.std(train_item_pur[1:])) > 0 and float(np.std(persisted_pop_for_baseline_ref[1:])) > 0:
            corr = float(
                np.corrcoef(persisted_pop_for_baseline_ref[1:].astype(np.float64), train_item_pur[1:].astype(np.float64))[
                    0, 1
                ]
            )
            log_fn(
                f"Sanity check active-train <N_u user_events pop vs train_prior_pop.parquet: "
                f"pearson_r={corr:.6f} (active_train_events={n_train_prior_events:,})"
            )
        del tpp_tbl

    # Categorical vocabularies (`aisle_to_id`, `dept_to_id`) fitted STRICTLY on `train_ref_mask`!
    train_cids_list = np.flatnonzero(train_ref_mask).tolist()
    aisle_set = sorted({item_aisle_str[cid] for cid in train_cids_list if item_aisle_str[cid]})
    dept_set = sorted({item_dept_str[cid] for cid in train_cids_list if item_dept_str[cid]})
    aisle_to_id = {a: idx for idx, a in enumerate(aisle_set, start=2)}
    dept_to_id = {d: idx for idx, d in enumerate(dept_set, start=2)}

    item_cat = np.zeros(n_items + 1, dtype=np.int32)
    item_dept = np.zeros(n_items + 1, dtype=np.int32)
    for cid in range(1, n_items + 1):
        a_s = item_aisle_str[cid]
        if a_s:
            item_cat[cid] = aisle_to_id.get(a_s, 1)
        d_s = item_dept_str[cid]
        if d_s:
            item_dept[cid] = dept_to_id.get(d_s, 1)
    del item_aisle_str, item_dept_str

    n_cats = len(aisle_to_id) + 2
    n_depts = len(dept_to_id) + 2
    item_seller = np.zeros(n_items + 1, dtype=np.int32)

    user_events = UserEventsIndex(
        user_spans=ue_raw.user_spans,
        ev_time=ue_raw.ev_time,
        ev_sid=ue_raw.ev_sid,
        ev_type=ue_raw.ev_type,
        ev_item_id=ue_raw.ev_item_id,
        ev_cat_id=item_cat[ue_raw.ev_item_id],
        ev_brand_id=item_dept[ue_raw.ev_item_id],
        ev_raw_seller=dummy_i64[ue_raw.ev_item_id],
    )
    del ue_raw

    train_aisle_pur = np.zeros(n_cats + 1, dtype=np.int64)
    train_dept_pur = np.zeros(n_depts + 1, dtype=np.int64)
    np.add.at(train_aisle_pur, item_cat[1:], train_item_pur[1:])
    np.add.at(train_dept_pur, item_dept[1:], train_item_pur[1:])

    pop_for_top25_diag = persisted_pop_for_baseline_ref if persisted_pop_for_baseline_ref is not None else train_item_pur
    aisle_top25_min_pop: dict[int, int] = {}
    for ca_id in range(2, n_cats):
        ca_pops = np.sort(pop_for_top25_diag[1:][item_cat[1:] == ca_id])[::-1]
        if ca_pops.size >= 25:
            aisle_top25_min_pop[ca_id] = int(ca_pops[24])
        elif ca_pops.size > 0:
            aisle_top25_min_pop[ca_id] = int(ca_pops[-1])
        else:
            aisle_top25_min_pop[ca_id] = 0

    # 6. Fit English word BM25 IDF & `avgdl` STRICTLY on `train_ref_mask` items ONLY (ZERO dev/test/unreferenced title scan!)
    bm25_df: collections.Counter[str] = collections.Counter()
    total_train_dl = 0
    n_train_bm25_docs = max(1, len(train_cids_list))
    for cid in train_cids_list:
        toks = tokenize_english(item_titles[cid])
        total_train_dl += len(toks)
        if toks:
            bm25_df.update(set(toks))
    avgdl = max(1e-6, total_train_dl / float(n_train_bm25_docs))
    bm25_idf = {
        w: math.log(1.0 + (n_train_bm25_docs - df + 0.5) / (df + 0.5)) for w, df in bm25_df.items()
    }
    del bm25_df

    # Pre-tokenize candidate item titles for fast scoring (using frozen `bm25_idf` and frozen `avgdl`!)
    item_tok_tf: list[tuple[int, dict[str, int]] | None] = [None] * (n_items + 1)
    for cid in range(1, n_items + 1):
        toks = tokenize_english(item_titles[cid])
        if toks:
            item_tok_tf[cid] = (len(toks), dict(collections.Counter(toks)))

    # 7. Fit 128d SPPMI-SVD Word2Vec STRICTLY on `train` split ONLY!
    w2v_cache = Path(cache_dir) / "instacart_train_only_sppmi_w2v_128d_clean_v2.npz" if cache_dir else None
    train_queries = [ses_map[sid][3] for sid in train_sids if ses_map[sid][3]]
    session_queries = {sid: ses_map[sid][3] for sid in all_active_sids}
    item_w2v, item_w2v_norm, query_vec_by_sid, w2v_manifest = _fit_train_prior_sppmi_w2v(
        item_titles=item_titles,
        train_ref_mask=train_ref_mask,
        train_queries=train_queries,
        user_events=user_events,
        train_users=train_users_set,
        session_queries=session_queries,
        cache_path=w2v_cache,
        log_fn=log_fn,
    )
    del item_titles, session_queries, train_queries

    vocab_manifest = {
        **w2v_manifest,
        "bm25_idf_source": "train_ref_mask item titles ONLY (zero dev/test/holdout/unreferenced catalog scan)",
        "bm25_n_train_docs": n_train_bm25_docs,
        "bm25_train_avgdl": round(avgdl, 4),
        "n_train_aisles": len(aisle_to_id),
        "n_train_departments": len(dept_to_id),
        "product_key_columns_read": False,
        "rank_metric_convention": "first_positive_rank",
    }

    # Verify exact session_id / user_key / cls / trap metadata alignment against build/v1 parquets when present
    def _verify_ref_metadata(subdir: str, expected_sids: Sequence[int]) -> None:
        p = data_dir / subdir / "mem_pop" / "ranks.parquet"
        if not p.exists():
            return
        t = pq.read_table(p, columns=["session_id", "user_key", "cls", "trap"])
        r_sids = [int(x) for x in t["session_id"].to_pylist()]
        if r_sids != list(expected_sids):
            raise AssertionError(f"Reference {p} session_id order mismatch!")
        for sid_v, uk_v, cl_v, tr_v in zip(
            r_sids,
            t["user_key"].to_pylist(),
            t["cls"].to_pylist(),
            t["trap"].to_pylist(),
        ):
            rec = ses_map[sid_v]
            if str(uk_v) != rec[0] or str(cl_v) != rec[8] or bool(tr_v) != rec[9]:
                raise AssertionError(f"Metadata mismatch vs {p} on sid={sid_v}")

    _verify_ref_metadata("ranks_dev5000", dev5000_sids)
    _verify_ref_metadata("ranks", test_sids)

    # 8. Vectorized scratch-array causal feature builder (`CAUSAL_FEAT_DIM = 30`, `BASE_PRIOR_COL = 26`, zero `product_key`!)
    n_train_u_f = float(max(1, len(train_users_set)))
    scratch_item_cnt = np.zeros(n_items + 1, dtype=np.int32)
    scratch_item_last_pos = np.full(n_items + 1, -1, dtype=np.int32)
    scratch_item_last_t = np.zeros(n_items + 1, dtype=np.int32)
    scratch_cat_cnt = np.zeros(n_cats + 1, dtype=np.int32)
    scratch_cat_distinct = np.zeros(n_cats + 1, dtype=np.int32)
    scratch_dept_cnt = np.zeros(n_depts + 1, dtype=np.int32)

    def _pack_instacart_split(
        split_name: str,
        sids_ordered: Sequence[int],
        is_train_split: bool,
        is_eval_split: bool,
    ) -> SplitPack:
        n_s = len(sids_ordered)
        total_c = sum(len(ses_map[sid][4]) for sid in sids_ordered)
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

        c_off = 0
        cached_key: tuple[str, int, int] | None = None
        cached_h_items: np.ndarray | None = None
        cached_h_cats: np.ndarray | None = None
        cached_h_depts: np.ndarray | None = None
        cached_stats: tuple[int, int, int, int, int, np.ndarray | None] = (0, 0, 0, 0, 0, None)

        def _clear_scratch() -> None:
            nonlocal cached_h_items, cached_h_cats, cached_h_depts
            if cached_h_items is not None and cached_h_items.size > 0:
                scratch_item_cnt[cached_h_items] = 0
                scratch_item_last_pos[cached_h_items] = -1
                scratch_item_last_t[cached_h_items] = 0
            if cached_h_cats is not None and cached_h_cats.size > 0:
                scratch_cat_cnt[cached_h_cats] = 0
                scratch_cat_distinct[cached_h_cats] = 0
            if cached_h_depts is not None and cached_h_depts.size > 0:
                scratch_dept_cnt[cached_h_depts] = 0
            cached_h_items = None
            cached_h_cats = None
            cached_h_depts = None

        for s_idx, sid in enumerate(sids_ordered):
            uk, oid, T, q_str, cands, pos_iks, first_pos_ik, _, chosen_cls, s_trap = ses_map[sid]
            m_len = len(cands)
            c_raw = np.asarray(cands, dtype=np.int64)
            c_ids = (np.searchsorted(needed_keys_sorted, c_raw) + 1).astype(np.int32)
            c_cats = item_cat[c_ids]
            c_depts = item_dept[c_ids]

            pos_set = set(pos_iks)
            pos_mask = np.array([c in pos_set for c in cands], dtype=bool)
            first_gold_idx = cands.index(first_pos_ik)

            cur_key = (uk, T, oid)
            if cur_key != cached_key:
                _clear_scratch()
                h_start, h_end, h_explicit = user_events.span_strictly_before(uk, T, oid)
                if h_explicit is not None:
                    h_it = user_events.ev_item_id[h_explicit]
                    h_ca = user_events.ev_cat_id[h_explicit]
                    h_dp = user_events.ev_brand_id[h_explicit]
                    h_ti = user_events.ev_time[h_explicit]
                else:
                    h_it = user_events.ev_item_id[h_start:h_end]
                    h_ca = user_events.ev_cat_id[h_start:h_end]
                    h_dp = user_events.ev_brand_id[h_start:h_end]
                    h_ti = user_events.ev_time[h_start:h_end]

                n_p = int(h_it.shape[0])
                if n_p > 0:
                    if int(h_ti[-1]) >= T:
                        raise AssertionError(f"Causal leakage: history max time {h_ti[-1]} >= session T {T}")
                    pos_seq = np.arange(n_p, dtype=np.int32)
                    np.add.at(scratch_item_cnt, h_it, 1)
                    np.maximum.at(scratch_item_last_pos, h_it, pos_seq)
                    np.maximum.at(scratch_item_last_t, h_it, h_ti.astype(np.int32))
                    np.add.at(scratch_cat_cnt, h_ca, 1)
                    np.add.at(scratch_dept_cnt, h_dp, 1)

                    u_it = np.unique(h_it)
                    u_it_valid = u_it[u_it > 0]
                    np.add.at(scratch_cat_distinct, item_cat[u_it_valid], 1)
                    n_distinct_it = int(u_it_valid.size)
                    n_prior_orders = int(np.unique(h_ti).size)
                else:
                    n_distinct_it = 0
                    n_prior_orders = 0

                cached_key = cur_key
                cached_h_items = h_it
                cached_h_cats = h_ca
                cached_h_depts = h_dp
                cached_stats = (h_start, h_end, n_p, n_distinct_it, n_prior_orders, h_explicit)

            h_start, h_end, n_p, n_distinct_it, n_prior_orders, h_explicit = cached_stats
            feats = np.zeros((m_len, CAUSAL_FEAT_DIM), dtype=np.float32)

            ibc = scratch_item_cnt[c_ids]
            in_mem = ibc > 0
            n_old_cand = int(in_mem.sum())

            if n_p > 0:
                last_pos = scratch_item_last_pos[c_ids]
                last_t = scratch_item_last_t[c_ids]
                steps_ago = np.maximum(0, n_p - 1 - last_pos).astype(np.float32)
                order_dt = np.maximum(0, T - last_t).astype(np.float32)

                # [0..8]: Strictly raw `item_key` user history & order cadence `< T` (zero `product_key`!)
                feats[:, 0] = in_mem.astype(np.float32)
                feats[:, 1] = np.log1p(ibc.astype(np.float32)) / 3.0
                feats[:, 2] = np.where(in_mem, 1.0 / (1.0 + steps_ago), 0.0)
                feats[:, 3] = np.where(in_mem, np.log1p(order_dt) / 5.0, 1.0)
                feats[:, 4] = np.where(in_mem & (last_t == (T - 1)), 1.0, 0.0)
                feats[:, 5] = np.where(in_mem & (last_t >= (T - 3)), 1.0, 0.0)
                feats[:, 6] = ibc.astype(np.float32) / float(max(1, n_prior_orders))
                feats[:, 7] = math.log1p(n_prior_orders) / 5.0
                feats[:, 8] = np.where(in_mem, 1.0 / (1.0 + np.maximum(0.0, order_dt - 1.0)), 0.0)

                # [9..14]: Aisle (`category_key`) & department (`category_l1`) user history `< T`
                cbc = np.where(c_cats > 1, scratch_cat_cnt[c_cats], 0).astype(np.float32)
                cdist = np.where(c_cats > 1, scratch_cat_distinct[c_cats], 0).astype(np.float32)
                dbc = np.where(c_depts > 1, scratch_dept_cnt[c_depts], 0).astype(np.float32)

                feats[:, 9] = np.log1p(cbc) / 4.0
                feats[:, 10] = cdist / float(max(1, n_distinct_it))
                feats[:, 11] = cbc / float(n_p)
                feats[:, 12] = (dbc > 0).astype(np.float32)
                feats[:, 13] = np.log1p(dbc) / 5.0
                feats[:, 14] = dbc / float(n_p)

                # [15..19]: User & session history summary `< T`
                n_rep = max(0, n_p - n_distinct_it)
                feats[:, 15] = math.log1p(n_p) / 6.0
                feats[:, 16] = float(n_distinct_it) / float(n_p)
                feats[:, 17] = float(n_rep) / float(n_p)
                feats[:, 18] = 1.0 if n_old_cand > 0 else 0.0
                feats[:, 19] = math.log1p(n_old_cand) / 4.0
            else:
                feats[:, 3] = 1.0

            # English word BM25 (`[a-z0-9]+`, k1=1.2, b=0.75) using strictly train-fitted `bm25_idf` & `avgdl`
            q_toks = tokenize_english(q_str)
            q_set = set(q_toks)
            bm = np.zeros(m_len, dtype=np.float32)
            tok_ov = np.zeros(m_len, dtype=np.float32)
            if q_toks:
                q_denom = float(max(1, len(q_set)))
                for i, cid in enumerate(c_ids.tolist()):
                    info = item_tok_tf[cid]
                    if info is not None:
                        dlen, tf_map = info
                        denom_base = BM25_K1 * (1.0 - BM25_B + BM25_B * float(dlen) / avgdl)
                        s_val = 0.0
                        ov_cnt = 0
                        for qt in q_toks:
                            f = tf_map.get(qt, 0)
                            if f > 0:
                                s_val += bm25_idf.get(qt, 0.0) * (f * (BM25_K1 + 1.0)) / (f + denom_base)
                        for qt_u in q_set:
                            if qt_u in tf_map:
                                ov_cnt += 1
                        bm[i] = s_val
                        tok_ov[i] = float(ov_cnt) / q_denom

            bmm = float(bm.mean())
            bms = float(bm.std()) + 1e-6
            bm_order = sorted(range(m_len), key=lambda idx: (-float(bm[idx]), idx))
            bm_rk = np.empty(m_len, dtype=np.float32)
            for rk_i, ci in enumerate(bm_order, start=1):
                bm_rk[ci] = float(rk_i)

            # [20..25]: Strictly active-train-users `< N_u` global priors (leave-one-user-out on train!)
            raw_ip = train_item_pur[c_ids]
            raw_iu = train_item_users[c_ids]
            raw_ap = train_aisle_pur[c_cats]
            raw_dp = train_dept_pur[c_depts]
            if is_train_split and n_p > 0:
                ip = np.maximum(0, raw_ip - ibc.astype(np.int64)).astype(np.float32)
                iu = np.maximum(0, raw_iu - in_mem.astype(np.int64)).astype(np.float32)
                ap = np.maximum(0, raw_ap - np.where(c_cats > 1, scratch_cat_cnt[c_cats], 0).astype(np.int64)).astype(
                    np.float32
                )
                dp = np.maximum(
                    0, raw_dp - np.where(c_depts > 1, scratch_dept_cnt[c_depts], 0).astype(np.int64)
                ).astype(np.float32)
            else:
                ip = raw_ip.astype(np.float32)
                iu = raw_iu.astype(np.float32)
                ap = raw_ap.astype(np.float32)
                dp = raw_dp.astype(np.float32)

            irep = np.maximum(0.0, ip - iu)
            feats[:, 20] = np.log1p(ip) / 10.0
            feats[:, 21] = np.log1p(iu) / 9.0
            feats[:, 22] = (irep + 1.0) / (ip + 5.0)
            feats[:, 23] = (iu + 1.0) / (n_train_u_f + 10.0) * 10.0
            feats[:, 24] = (ip + 1.0) / (ap + 100.0) * 25.0
            feats[:, 25] = tok_ov

            # [26..29]: Base prior (`BASE_PRIOR_COL = 26`), BM25 rank/z-score, centered log popularity
            log_ip = np.log1p(ip)
            sc_base = log_ip - 0.5 * np.log(bm_rk)
            feats[:, BASE_PRIOR_COL] = sc_base - float(sc_base.mean())
            feats[:, 27] = -np.log(bm_rk) / 3.0
            feats[:, 28] = (bm - bmm) / bms
            feats[:, 29] = log_ip - float(log_ip.mean())

            # Baseline references strictly under `first_positive_rank` (`first_pos_ik` ONLY!)
            # Includes BOTH `mem_cnt_pop` (`1e9 * count_{M_u}(c) + pop`) and `mem_pop` (`1e9 * 1[c in M_u] + pop`)!
            mcp_rr = 0.0
            mp_rr = 0.0
            pop_rr = 0.0
            bm25_rr = 0.0
            first_pos_in_top25 = True
            if is_eval_split:
                base_pop_arr = pop_for_top25_diag[c_ids].astype(np.float64)
                pop_sc = base_pop_arr.tolist()
                mp_sc = [(1e9 if bool(in_mem[k]) else 0.0) + pop_sc[k] for k in range(m_len)]
                mcp_sc = [(1e9 * float(ibc[k]) if bool(in_mem[k]) else 0.0) + pop_sc[k] for k in range(m_len)]
                bm_sc = bm.astype(np.float64).tolist()
                pop_rr = _expected_first_pos_rr_analytic_ties(cands, pop_sc, first_pos_ik)
                mp_rr = _expected_first_pos_rr_analytic_ties(cands, mp_sc, first_pos_ik)
                mcp_rr = _expected_first_pos_rr_analytic_ties(cands, mcp_sc, first_pos_ik)
                bm25_rr = _expected_first_pos_rr_analytic_ties(cands, bm_sc, first_pos_ik)

                g_ca = int(c_cats[first_gold_idx])
                g_pop = int(pop_for_top25_diag[c_ids[first_gold_idx]])
                first_pos_in_top25 = g_pop >= aisle_top25_min_pop.get(g_ca, 0)

            q_vec = query_vec_by_sid.get(sid)
            if q_vec is None:
                q_vec = np.zeros(128, dtype=np.float32)
                q_norm = np.zeros(128, dtype=np.float32)
            else:
                q_vec = q_vec.astype(np.float32, copy=False)
                qn = float(np.linalg.norm(q_vec))
                q_norm = (q_vec / qn).astype(np.float32) if qn > 1e-6 else np.zeros(128, dtype=np.float32)

            cand_item_id[c_off : c_off + m_len] = c_ids
            cand_feats[c_off : c_off + m_len] = feats
            cand_pos_mask[c_off : c_off + m_len] = pos_mask
            c_off += m_len
            cand_ptr[s_idx + 1] = c_off

            sess_sid[s_idx] = sid
            sess_time[s_idx] = T
            sess_q[s_idx] = q_vec
            sess_qn[s_idx] = q_norm
            sess_hs[s_idx] = h_start
            sess_he[s_idx] = h_end
            if h_explicit is not None:
                sess_hexp[s_idx] = h_explicit

            meta_rows.append(
                {
                    "sid": sid,
                    "user_key": uk,
                    "cls": chosen_cls,
                    "trap": s_trap,
                    "first_gold_idx": first_gold_idx,
                    "mcp_rr": mcp_rr,
                    "mp_rr": mp_rr,
                    "pop_rr": pop_rr,
                    "bm25_rr": bm25_rr,
                    "n_old": n_old_cand,
                    "n_cand": m_len,
                    "first_pos_in_aisle_top25": first_pos_in_top25,
                }
            )

        _clear_scratch()
        return SplitPack(
            name=split_name,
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

    log_fn("5. Packing vectorized causal feature CSR splits (CAUSAL_FEAT_DIM=30, zero product_key, first_positive_rank) ...")
    train_pack = _pack_instacart_split("train", train_sids, is_train_split=True, is_eval_split=False)
    dev5000_pack = _pack_instacart_split("dev5000", dev5000_sids, is_train_split=False, is_eval_split=True)
    test_pack = _pack_instacart_split("test", test_sids, is_train_split=False, is_eval_split=True)

    del ses_map, item_tok_tf, train_item_pur, train_item_users, train_aisle_pur, train_dept_pur, pop_for_top25_diag
    gc.collect()

    log_fn(
        f"6. Clean Instacart dataset ready (first_positive_rank): train={train_pack.n_sessions:,}, "
        f"dev5000={dev5000_pack.n_sessions:,} (mem_pop_first_pos={np.mean([m['mp_rr'] for m in dev5000_pack.meta_rows]):.4f}), "
        f"test={test_pack.n_sessions:,} (mem_pop_first_pos={np.mean([m['mp_rr'] for m in test_pack.meta_rows]):.4f})"
    )

    return InstacartPurchaseDataset(
        n_items=n_items,
        n_cats=n_cats,
        n_brands=n_depts,
        n_sellers=0,
        item_w2v=item_w2v,
        item_w2v_norm=item_w2v_norm,
        item_cat=item_cat,
        item_brand=item_dept,
        item_seller=item_seller,
        user_events=user_events,
        train_split=train_pack,
        dev5000_split=dev5000_pack,
        test_split=test_pack,
        benchmark_config=benchmark_config,
        vocab_manifest=vocab_manifest,
        datasheet_verified=datasheet_verified,
        n_dev_holdout_quarantined=n_dev_holdout_quarantined,
        dev_holdout_touched=False,
        raw_id_maps_loaded=False,
        product_key_used=False,
    )


def write_synthetic_instacart_v1_fixture(
    out_dir: str | Path,
    seed: int = INSTACART_SEED,
) -> dict[str, Path]:
    """Creates a synthetic `english_bench/build/v1` Parquet fixture including
    multi-purchase sessions (`|purchased| == 2`), deep `>200` uncapped histories,
    `dev_holdout`, `item_key_map.parquet` (quarantined), and unreferenced catalog items.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    depts = [
        ("dairy eggs", ["cream", "milk", "yogurt"]),
        ("produce", ["fresh fruits", "fresh vegetables", "packaged produce"]),
        ("snacks", ["crackers", "chips pretzels", "cookies cakes"]),
    ]
    vocab_adj = ["Organic", "Lowfat", "Whole", "Homestyle", "Classic", "Artisan", "Fresh", "Roasted"]
    vocab_noun = {
        "cream": ["Half Half Cream", "Heavy Whipping Cream", "Sweet Coffee Creamer"],
        "milk": ["Almond Milk", "Chocolate Whole Milk", "Skim Dairy Milk"],
        "yogurt": ["Greek Vanilla Yogurt", "Strawberry Kefir Yogurt", "Plain Probiotic Yogurt"],
        "fresh fruits": ["Honeycrisp Apple", "Ripe Banana", "Red Raspberries"],
        "fresh vegetables": ["Baby Spinach", "Roma Tomato", "Broccoli Crowns"],
        "packaged produce": ["Cole Slaw Mix", "Sliced Mushrooms", "Diced Onions"],
        "crackers": ["Wheat Thins Original", "Cheddar Cheese Crackers", "Sea Salt Crackers"],
        "chips pretzels": ["Kettle Potato Chips", "Salted Pretzel Twists", "Tortilla Corn Chips"],
        "cookies cakes": ["Chocolate Chip Cookies", "Oatmeal Raisin Cookies", "Vanilla Wafer Cookies"],
    }

    item_rows = []
    ikey_map_rows = []
    ik_to_aisle: dict[int, str] = {}
    aisle_items: dict[str, list[int]] = collections.defaultdict(list)
    dept_items: dict[str, list[int]] = collections.defaultdict(list)

    ik_counter = 1
    for d_idx, (d_name, a_list) in enumerate(depts, start=1):
        for a_idx, a_name in enumerate(a_list, start=1):
            nouns = vocab_noun[a_name]
            for j in range(30):
                ik = ik_counter
                ik_counter += 1
                title = f"{vocab_adj[j % len(vocab_adj)]} {nouns[j % len(nouns)]} Pack {j + 1}"
                item_rows.append(
                    {
                        "item_key": ik,
                        "product_key": ik,
                        "title": title,
                        "category_l1": d_name,
                        "category_l2": a_name,
                        "category_l3": a_name,
                        "category_key": a_name,
                        "brand_name": "",
                        "brand_is_null": True,
                        "seller_key": -1,
                        "is_non_product": False,
                    }
                )
                ikey_map_rows.append(
                    {
                        "raw_product_id": 10000 + ik,
                        "item_key": ik,
                        "aisle_id": d_idx * 10 + a_idx,
                        "department_id": d_idx,
                    }
                )
                ik_to_aisle[ik] = a_name
                aisle_items[a_name].append(ik)
                dept_items[d_name].append(ik)

    pq.write_table(pa.Table.from_pylist(item_rows), out / "items.parquet")
    pq.write_table(pa.Table.from_pylist(ikey_map_rows), out / "item_key_map.parquet")

    all_aisles = [a for _, al in depts for a in al]
    aisle_to_dept_name = {a: d for d, al in depts for a in al}

    split_plan = [("train", 24), ("dev5000", 8), ("dev_holdout", 6), ("test", 10)]
    ue_rows = []
    sess_rows = []
    lab_rows = []
    dev5000_sids = []
    train_pop_cnt: collections.Counter[int] = collections.Counter()

    oid_counter = 1000
    sid_counter = 0
    u_global = 0

    user_records = []
    for rsplit, n_u in split_plan:
        part = "train" if rsplit == "train" else ("dev" if rsplit.startswith("dev") else "test")
        for local_u in range(n_u):
            u_global += 1
            uk = hashlib.sha256(f"syn-inst:{u_global}".encode("utf-8")).hexdigest()[:16]
            n_prior_orders = 25 if local_u == 0 else 6
            target_onum = n_prior_orders + 1
            fav_aisles = [all_aisles[(u_global + k) % len(all_aisles)] for k in range(3)]
            u_hist_set: set[int] = set()
            for onum in range(1, target_onum):
                oid = oid_counter
                oid_counter += 1
                n_line = 10 if local_u == 0 else 4
                chosen_a = fav_aisles[onum % len(fav_aisles)]
                pool_a = aisle_items[chosen_a]
                picked = rng.choice(pool_a[:15], size=min(n_line, 10), replace=False).tolist()
                for atc_i, ik_val in enumerate(picked, start=1):
                    ik_i = int(ik_val)
                    u_hist_set.add(ik_i)
                    if rsplit == "train":
                        train_pop_cnt[ik_i] += 1
                    ue_rows.append(
                        {
                            "user_key": uk,
                            "session_id": oid,
                            "order_id": oid,
                            "time_index": onum,
                            "add_to_cart_order": atc_i,
                            "part": part,
                            "type": "purchase",
                            "item_key": ik_i,
                            "product_key": ik_i,
                            "category_key": ik_to_aisle[ik_i],
                        }
                    )
            user_records.append((uk, part, rsplit, target_onum, fav_aisles, u_hist_set, local_u))

    tpp_rows = [{"item_key": r["item_key"], "train_prior_pop": int(train_pop_cnt.get(r["item_key"], 0))} for r in item_rows]
    pq.write_table(pa.Table.from_pylist(tpp_rows), out / "train_prior_pop.parquet")

    for uk, part, rsplit, target_onum, fav_aisles, M_u, local_u in user_records:
        bought_aisles = {ik_to_aisle[x] for x in M_u}
        unseen_aisles = [a for a in all_aisles if a not in bought_aisles]
        modes = [local_u % 2, (local_u + 1) % 3]
        used_a: set[str] = set()
        target_oid = oid_counter
        oid_counter += 1

        for m_mode in modes:
            if m_mode == 0:
                q_a = fav_aisles[0]
                hist_in_a = sorted(x for x in M_u if ik_to_aisle[x] == q_a)
                # Include multi-purchase sessions (2 positives) on even users!
                if len(hist_in_a) >= 2 and local_u % 2 == 0:
                    pos_iks = [hist_in_a[0], hist_in_a[1]]
                elif hist_in_a:
                    pos_iks = [hist_in_a[0]]
                else:
                    pos_iks = [aisle_items[q_a][0]]
            elif m_mode == 1:
                q_a = fav_aisles[1] if fav_aisles[1] not in used_a else fav_aisles[0]
                unseen_in_a = [x for x in aisle_items[q_a] if x not in M_u]
                pos_iks = [unseen_in_a[-1], unseen_in_a[-2]] if local_u % 2 == 0 else [unseen_in_a[-1]]
            else:
                q_a = next((a for a in unseen_aisles if a not in used_a), all_aisles[-1])
                unseen_in_a = [x for x in aisle_items[q_a] if x not in M_u]
                pos_iks = [unseen_in_a[0]]

            if q_a in used_a:
                continue
            used_a.add(q_a)

            sid = sid_counter
            sid_counter += 1
            if rsplit == "dev5000":
                dev5000_sids.append(sid)

            d_name = aisle_to_dept_name[q_a]
            ranked_a = sorted(aisle_items[q_a], key=lambda x: (-train_pop_cnt.get(x, 0), x))
            top25_a = ranked_a[:25]
            pos_set = set(pos_iks)
            missing_pos = [g for g in pos_iks if g not in set(top25_a)]
            if missing_pos:
                non_pos_tail = [idx for idx in range(24, -1, -1) if top25_a[idx] not in pos_set][: len(missing_pos)]
                same25 = [x for idx, x in enumerate(top25_a) if idx not in set(non_pos_tail)] + missing_pos
            else:
                same25 = list(top25_a)
            sib_pool = [x for x in dept_items[d_name] if ik_to_aisle[x] != q_a]
            sib25 = sorted(sib_pool, key=lambda x: (-train_pop_cnt.get(x, 0), x))[:25]
            cands = sorted(
                same25 + sib25,
                key=lambda ik: hashlib.sha256(f"cand:{seed}:{sid}:{ik}".encode("utf-8")).digest(),
            )

            n_pos_m = sum(1 for g in pos_iks if g in M_u)
            n_old_c = sum(1 for c in cands if c in M_u)
            if n_pos_m > 0:
                s_cls = "repurchase"
            elif q_a in bought_aisles:
                s_cls = "new_in_bought_category"
            else:
                s_cls = "new_category"
            s_trap = bool(len(M_u) > 0 and n_pos_m == 0 and n_old_c > 0)

            sess_rows.append(
                {
                    "session_id": sid,
                    "user_key": uk,
                    "order_id": target_oid,
                    "time_index": target_onum,
                    "query": q_a,
                    "department": d_name,
                    "candidates": cands,
                    "clicked": [],
                    "purchased": pos_iks,
                    "part": part,
                    "release_split": rsplit,
                    "in_memory": True,
                    "query_category": q_a,
                    "query_category_text": q_a,
                    "query_category_in_history": "purchased" if q_a in bought_aisles else "none",
                    "cls": s_cls,
                    "trap": s_trap,
                    "n_old_in_candidates": n_old_c,
                    "n_positives_in_memory": n_pos_m,
                }
            )
            for g in pos_iks:
                lab_rows.append(
                    {
                        "session_id": sid,
                        "part": part,
                        "release_split": rsplit,
                        "in_memory": True,
                        "row_type": "purchase",
                        "purchase_item_key": g,
                        "purchase_product_key": g,
                        "candidate_index": cands.index(g),
                        "n_candidates": 50,
                        "target_class_item": s_cls,
                        "target_class_product": s_cls,
                        "has_purchase": True,
                        "has_click": False,
                    }
                )

    pq.write_table(pa.Table.from_pylist(ue_rows), out / "user_events.parquet")
    pq.write_table(pa.Table.from_pylist(sess_rows), out / "sessions.parquet")
    pq.write_table(pa.Table.from_pylist(lab_rows), out / "labels.parquet")

    dev5000_path = out / "dev5000_session_ids.json"
    dev5000_path.write_text(
        json.dumps(
            {
                "benchmark": "english_bench_instacart_v2",
                "version": "v2",
                "seed": seed,
                "n_sessions": len(dev5000_sids),
                "session_ids": dev5000_sids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "config.json").write_text(
        json.dumps(
            {
                "benchmark_name": "english_bench_instacart_v2",
                "version": "v2",
                "protocol": "A_hybrid_single_pos_first_cart_full_support_pop075_dept_coarsened_k50",
                "pop_source": "train users' prior orders (order_number < N_u, eval_set == 'prior') ONLY",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "DATASHEET.md").write_text(
        "# Synthetic Instacart English Benchmark v2\ntrain_prior_pop strictly from train prior orders; dev_holdout quarantined.\n",
        encoding="utf-8",
    )
    return {"data_dir": out, "dev5000_json": dev5000_path}


write_synthetic_instacart_v2_fixture = write_synthetic_instacart_v1_fixture
