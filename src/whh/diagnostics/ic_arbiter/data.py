"""Zero-leakage KuaiSearch v1.1 data loader, `arm_e1_noid_jina_qwen3_8b` Stage-1 cache loader, `< T` history extractor,
and 100% blind Top-12 selector (`gold_idx` NEVER passed!).
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .compliance import assert_not_banned_file, assert_strict_train_cut_w2v_manifest

PURE_ID_FEAT_MAX_DIM = 13
PERSONA_DIM = 12
JINA_FEAT_DIM = 8


def user_key_hash_mod(user_key: str, n_folds: int = 5) -> int:
    """Deterministic cross-process `user_key` hash `% n_folds` (MD5 little-endian uint64 `% n_folds`)."""
    digest = hashlib.md5(str(user_key).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) % int(n_folds)


def assign_user_key_hash_folds(user_keys: list[str], n_folds: int = 5) -> np.ndarray:
    """Assigns sessions to `n_folds` strictly user-disjoint folds via `md5(user_key) % n_folds` + HARD ASSERT 0 overlap."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    folds = np.array([user_key_hash_mod(u, n_folds=n_folds) for u in user_keys], dtype=np.int32)
    assert_zero_user_overlap(user_keys, folds, n_folds=n_folds)
    return folds


def assert_zero_user_overlap(user_keys: list[str], folds: np.ndarray, n_folds: int = 5) -> dict[str, Any]:
    """HARD ASSERT: 0 `user_key` overlap across all `n_folds` folds."""
    if len(user_keys) != len(folds):
        raise AssertionError(f"Length mismatch: user_keys={len(user_keys)} vs folds={len(folds)}")
    fold_users: list[set[str]] = [set() for _ in range(n_folds)]
    fold_sessions = [0] * n_folds
    for u, f in zip(user_keys, folds.tolist()):
        fi = int(f)
        if not (0 <= fi < n_folds):
            raise AssertionError(f"Invalid fold index {fi} for n_folds={n_folds}")
        fold_users[fi].add(str(u))
        fold_sessions[fi] += 1

    for k in range(n_folds):
        if fold_sessions[k] == 0 or len(fold_users[k]) == 0:
            raise AssertionError(f"Empty fold {k} detected: sessions={fold_sessions[k]}")
        for j in range(k + 1, n_folds):
            overlap = fold_users[k].intersection(fold_users[j])
            if overlap:
                raise AssertionError(f"FATAL USER LEAKAGE across fold {k} and fold {j}: {len(overlap)} shared users!")

    all_users = set(str(u) for u in user_keys)
    if sum(len(s) for s in fold_users) != len(all_users):
        raise AssertionError("Disjoint fold user union count mismatch!")
    return {
        "n_folds": n_folds,
        "total_sessions": len(user_keys),
        "total_unique_users": len(all_users),
        "fold_session_counts": fold_sessions,
        "fold_user_counts": [len(s) for s in fold_users],
        "zero_user_overlap_verified": True,
    }


def compute_train_matrix_zscore(
    mat: np.ndarray,
    chunk_rows: int = 250_000,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise float64 mean & std strictly on permitted training rows."""
    n, d = mat.shape
    if n == 0:
        raise ValueError("Cannot compute zscore on empty matrix")
    s1 = np.zeros(d, dtype=np.float64)
    for st in range(0, n, chunk_rows):
        s1 += mat[st : st + chunk_rows].astype(np.float64).sum(axis=0)
    mean = s1 / float(n)
    s2 = np.zeros(d, dtype=np.float64)
    for st in range(0, n, chunk_rows):
        diff = mat[st : st + chunk_rows].astype(np.float64) - mean
        s2 += (diff * diff).sum(axis=0)
    std = np.maximum(np.sqrt(np.maximum(s2 / float(n), 0.0)), eps)
    return mean.astype(np.float32), std.astype(np.float32)


@dataclass
class SessionHistoryItem:
    """Single strictly `< T` historical item event (deduplicated by `raw_key`, newest first)."""

    local_id: int
    raw_key: int
    title: str
    is_buy: bool
    recency: float  # in [0.0, 1.0], 1.0 = most recent `< T` event


@dataclass
class CausalHistoryItemsCSR:
    """Compact CSR storing up to 20 most-recent unique `< T` prior purchases and clicks per session."""

    session_ids: np.ndarray
    buy_indptr: np.ndarray
    buy_local_item: np.ndarray
    buy_raw_key: np.ndarray
    clk_indptr: np.ndarray
    clk_local_item: np.ndarray


@dataclass
class CleanCSRSplit:
    """Sanitized uncapped CSR split (ZERO `product_key` columns or arrays)."""

    name: str
    session_ids: np.ndarray
    user_keys: list[str]
    cls_list: list[str]
    trap: np.ndarray
    gold_idx: np.ndarray
    mp_rk: np.ndarray
    pb_rk: np.ndarray
    query_bank_idx: np.ndarray
    query_cat_id: np.ndarray

    hist_indptr: np.ndarray
    hist_local_item: np.ndarray
    hist_query_idx: np.ndarray
    hist_type_id: np.ndarray
    hist_recency: np.ndarray

    cand_indptr: np.ndarray
    cand_local_item: np.ndarray
    cand_is_pos: np.ndarray
    cand_bp: np.ndarray
    cand_x37: np.ndarray
    cand_feat_id: np.ndarray
    cand_feat_w2v8: np.ndarray
    cand_feat_dense7: np.ndarray

    sess_persona12: np.ndarray | None = None
    cand_feat_jina8: np.ndarray | None = None
    cand_jina_emb: np.ndarray | None = None

    def __len__(self) -> int:
        return int(len(self.session_ids))

    @property
    def cand_counts(self) -> np.ndarray:
        return self.cand_indptr[1:] - self.cand_indptr[:-1]

    @property
    def id_feat_dim(self) -> int:
        return int(self.cand_feat_id.shape[1])


@dataclass
class CleanNormStats:
    mean_37: np.ndarray
    std_37: np.ndarray
    mean_id: np.ndarray
    std_id: np.ndarray
    mean_w2v8: np.ndarray
    std_w2v8: np.ndarray
    mean_dense7: np.ndarray
    std_dense7: np.ndarray
    mean_persona12: np.ndarray | None = None
    std_persona12: np.ndarray | None = None
    mean_jina8: np.ndarray | None = None
    std_jina8: np.ndarray | None = None


@dataclass
class CleanCatalogBanks:
    """1-indexed item & query lookup banks with ZERO `product_key` field."""

    vocab_sizes: dict[str, int]
    item_raw_key: np.ndarray
    item_w2v: np.ndarray | None = None
    query_w2v: np.ndarray | None = None


@dataclass
class TextAndHistoryBanks:
    """1-indexed item titles, query strings, raw item keys (NO `product_key`), and `< T` history CSRs."""

    item_titles: list[str]
    query_texts: list[str]
    item_raw_key: np.ndarray
    train_hist_csr: CausalHistoryItemsCSR | None = None
    dev_hist_csr: CausalHistoryItemsCSR | None = None


@dataclass
class Stage1OOFBundle:
    """5-fold user-disjoint OOF Stage-1 (`arm_e1_noid_jina_qwen3_8b`) anchor logits & gate probabilities."""

    train_oof_logits: np.ndarray
    dev5000_oof_logits: np.ndarray
    train_oof_gate_probs: np.ndarray
    dev5000_oof_gate_probs: np.ndarray
    manifest: dict[str, Any]


class _CompatBag:
    pass


class _SafeCoreUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats"):
            return _CompatBag
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:
            if module.startswith("numpy._core"):
                return super().find_class(module.replace("numpy._core", "numpy.core", 1), name)
            raise


def _sanitize_raw_split(raw: Any) -> CleanCSRSplit:
    d = raw.__dict__ if hasattr(raw, "__dict__") else dict(raw)
    for id_attr in ("cand_feat_id", "cand_feat_id13", "cand_feat_id12", "cand_feat_id18"):
        if id_attr in d and d[id_attr] is not None:
            raw_id_mat = np.asarray(d[id_attr])
            break
    else:
        raise KeyError(f"Could not find cand_feat_id* in split keys: {sorted(d.keys())}")

    clean_dim = min(int(raw_id_mat.shape[1]), PURE_ID_FEAT_MAX_DIM)
    clean_id_mat = np.ascontiguousarray(raw_id_mat[:, :clean_dim], dtype=np.float16)

    n_rows = len(d["session_ids"])
    c_tot = int(d["cand_indptr"][-1])
    query_cat_id = (
        np.asarray(d["query_cat_id"], dtype=np.int32)
        if "query_cat_id" in d and d["query_cat_id"] is not None
        else np.zeros(n_rows, dtype=np.int32)
    )
    if "cand_is_pos" in d and d["cand_is_pos"] is not None:
        cand_is_pos = np.asarray(d["cand_is_pos"], dtype=np.bool_)
    else:
        cand_is_pos = np.zeros(c_tot, dtype=np.bool_)
        for i in range(n_rows):
            cand_is_pos[int(d["cand_indptr"][i]) + int(d["gold_idx"][i])] = True

    dense_mat = d.get("cand_feat_dense7", d.get("cand_feat_e5_7"))
    return CleanCSRSplit(
        name=str(d["name"]),
        session_ids=np.asarray(d["session_ids"], dtype=np.int64),
        user_keys=list(d["user_keys"]),
        cls_list=list(d["cls_list"]),
        trap=np.asarray(d["trap"], dtype=np.bool_),
        gold_idx=np.asarray(d["gold_idx"], dtype=np.int32),
        mp_rk=np.asarray(d["mp_rk"], dtype=np.int32),
        pb_rk=np.asarray(d["pb_rk"], dtype=np.int32),
        query_bank_idx=np.asarray(d["query_bank_idx"], dtype=np.int32),
        query_cat_id=query_cat_id,
        hist_indptr=np.asarray(d["hist_indptr"], dtype=np.int64),
        hist_local_item=np.asarray(d["hist_local_item"], dtype=np.int32),
        hist_query_idx=np.asarray(d["hist_query_idx"], dtype=np.int32),
        hist_type_id=np.asarray(d["hist_type_id"], dtype=np.uint8),
        hist_recency=np.asarray(d["hist_recency"], dtype=np.float16),
        cand_indptr=np.asarray(d["cand_indptr"], dtype=np.int64),
        cand_local_item=np.asarray(d["cand_local_item"], dtype=np.int32),
        cand_is_pos=cand_is_pos,
        cand_bp=np.asarray(d["cand_bp"], dtype=np.float32),
        cand_x37=np.asarray(d["cand_x37"], dtype=np.float16),
        cand_feat_id=clean_id_mat,
        cand_feat_w2v8=np.asarray(d["cand_feat_w2v8"], dtype=np.float16),
        cand_feat_dense7=np.asarray(dense_mat, dtype=np.float16),
    )


def _sanitize_raw_norm(raw: Any, id_dim: int) -> CleanNormStats:
    d = raw.__dict__ if hasattr(raw, "__dict__") else dict(raw)
    for m_attr, s_attr in (
        ("mean_id", "std_id"),
        ("mean_id13", "std_id13"),
        ("mean_id12", "std_id12"),
        ("mean_id18", "std_id18"),
    ):
        if m_attr in d and d[m_attr] is not None:
            mean_id = np.ascontiguousarray(np.asarray(d[m_attr], dtype=np.float32)[:id_dim])
            std_id = np.ascontiguousarray(np.asarray(d[s_attr], dtype=np.float32)[:id_dim])
            break
    else:
        raise KeyError(f"Could not find mean_id* in norm keys: {sorted(d.keys())}")
    m_dense, s_dense = d.get("mean_dense7", d.get("mean_e5_7")), d.get("std_dense7", d.get("std_e5_7"))
    return CleanNormStats(
        mean_37=np.asarray(d["mean_37"], dtype=np.float32),
        std_37=np.asarray(d["std_37"], dtype=np.float32),
        mean_id=mean_id,
        std_id=std_id,
        mean_w2v8=np.asarray(d["mean_w2v8"], dtype=np.float32),
        std_w2v8=np.asarray(d["std_w2v8"], dtype=np.float32),
        mean_dense7=np.asarray(m_dense, dtype=np.float32),
        std_dense7=np.asarray(s_dense, dtype=np.float32),
    )


def load_stage1_jina_q8b_cache(
    cache_dir: str | Path,
    supplement_dir: str | Path,
    qwen8b_cache_dir: str | Path,
    jina_cache_dir: str | Path,
    use_w2v: bool = True,
    use_jina_emb: bool = True,
    require_strict_w2v: bool = True,
    expect_dev5000_len: int | None = 5000,
) -> tuple[CleanCSRSplit, CleanCSRSplit, CleanNormStats, CleanCatalogBanks, dict[str, Any]]:
    """Loads full zero-leakage caches for `arm_e1_noid_jina_qwen3_8b` Stage-1 5-fold OOF training."""
    cp = assert_not_banned_file(cache_dir)
    sp = assert_not_banned_file(supplement_dir)
    qp = assert_not_banned_file(qwen8b_cache_dir)
    jp = assert_not_banned_file(jina_cache_dir)

    manifest = json.loads((cp / "cache_manifest.json").read_text(encoding="utf-8"))
    if require_strict_w2v:
        assert_strict_train_cut_w2v_manifest(manifest)

    with open(cp / "splits_core.pkl", "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    if "item_prod_key" in raw_core:
        raise AssertionError("FATAL: item_prod_key was not removed!")

    train_split = _sanitize_raw_split(raw_core["train"])
    dev_split = _sanitize_raw_split(raw_core["dev5000"])
    if expect_dev5000_len is not None and len(dev_split) != expect_dev5000_len:
        raise AssertionError(f"Expected {expect_dev5000_len} locked dev5000 sessions, got {len(dev_split)}")

    norm = _sanitize_raw_norm(raw_core["norm"], id_dim=train_split.id_feat_dim)
    item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    vocab_sizes = {str(k): int(v) for k, v in dict(raw_core["vocab_sizes"]).items()}
    del raw_core

    with np.load(sp / "e1_e3_arrays.npz") as z:
        if not np.array_equal(z["train_session_ids"], train_split.session_ids):
            raise AssertionError("Supplement train_session_ids mismatch")
        if not np.array_equal(z["dev_session_ids"], dev_split.session_ids):
            raise AssertionError("Supplement dev_session_ids mismatch")
        train_split.sess_persona12 = z["train_persona12"].astype(np.float32)
        dev_split.sess_persona12 = z["dev_persona12"].astype(np.float32)
        norm.mean_persona12 = z["mean_persona12"].astype(np.float32)
        norm.std_persona12 = z["std_persona12"].astype(np.float32)

    with np.load(qp / "qwen3_8b_7d_features.npz") as zq:
        if not np.array_equal(zq["train_session_ids"], train_split.session_ids):
            raise AssertionError("qwen3_8b train_session_ids mismatch")
        if not np.array_equal(zq["dev_session_ids"], dev_split.session_ids):
            raise AssertionError("qwen3_8b dev_session_ids mismatch")
        train_split.cand_feat_dense7 = zq["train_dense7"].astype(np.float16)
        dev_split.cand_feat_dense7 = zq["dev_dense7"].astype(np.float16)
        norm.mean_dense7 = zq["mean_dense7"].astype(np.float32)
        norm.std_dense7 = zq["std_dense7"].astype(np.float32)

    with np.load(jp / "jina_8d_features.npz") as zj:
        if not np.array_equal(zj["train_session_ids"], train_split.session_ids):
            raise AssertionError("jina_8d train_session_ids mismatch")
        if not np.array_equal(zj["dev_session_ids"], dev_split.session_ids):
            raise AssertionError("jina_8d dev_session_ids mismatch")
        train_split.cand_feat_jina8 = zj["train_jina8"].astype(np.float16)
        dev_split.cand_feat_jina8 = zj["dev_jina8"].astype(np.float16)
        norm.mean_jina8 = zj["mean_jina8"].astype(np.float32)
        norm.std_jina8 = zj["std_jina8"].astype(np.float32)

    if use_jina_emb:
        train_split.cand_jina_emb = np.load(jp / "train_jina_cand_embs.npy", mmap_mode="r")
        dev_split.cand_jina_emb = np.load(jp / "dev5000_jina_cand_embs.npy")

    banks = CleanCatalogBanks(
        vocab_sizes=vocab_sizes,
        item_raw_key=item_raw_key,
        item_w2v=np.load(cp / "item_w2v.npy") if use_w2v else None,
        query_w2v=np.load(cp / "query_w2v.npy") if use_w2v else None,
    )
    assert not hasattr(banks, "item_prod_key")
    return train_split, dev_split, norm, banks, manifest


def subset_csr_split_by_rows(split: CleanCSRSplit, row_indices: np.ndarray, new_name: str) -> CleanCSRSplit:
    """Extracts an exact CSR sub-split for `row_indices` (including `cand_feat_jina8` & `cand_jina_emb`)."""
    rows = np.asarray(row_indices, dtype=np.int64)
    n_sub = len(rows)

    h_starts = split.hist_indptr[rows]
    h_ends = split.hist_indptr[rows + 1]
    h_lens = h_ends - h_starts
    new_h_indptr = np.zeros(n_sub + 1, dtype=np.int64)
    np.cumsum(h_lens, out=new_h_indptr[1:])
    h_tot = int(new_h_indptr[-1])

    new_h_item = np.empty(h_tot, dtype=split.hist_local_item.dtype)
    new_h_qidx = np.empty(h_tot, dtype=split.hist_query_idx.dtype)
    new_h_type = np.empty(h_tot, dtype=split.hist_type_id.dtype)
    new_h_rec = np.empty(h_tot, dtype=split.hist_recency.dtype)

    c_starts = split.cand_indptr[rows]
    c_ends = split.cand_indptr[rows + 1]
    c_lens = c_ends - c_starts
    new_c_indptr = np.zeros(n_sub + 1, dtype=np.int64)
    np.cumsum(c_lens, out=new_c_indptr[1:])
    c_tot = int(new_c_indptr[-1])

    new_c_item = np.empty(c_tot, dtype=split.cand_local_item.dtype)
    new_c_pos = np.empty(c_tot, dtype=split.cand_is_pos.dtype)
    new_c_bp = np.empty(c_tot, dtype=split.cand_bp.dtype)
    new_c_x37 = np.empty((c_tot, 37), dtype=split.cand_x37.dtype)
    new_c_id = np.empty((c_tot, split.id_feat_dim), dtype=split.cand_feat_id.dtype)
    new_c_w2v8 = np.empty((c_tot, 8), dtype=split.cand_feat_w2v8.dtype)
    new_c_dense7 = np.empty((c_tot, 7), dtype=split.cand_feat_dense7.dtype)
    new_c_jina8 = (
        np.empty((c_tot, JINA_FEAT_DIM), dtype=split.cand_feat_jina8.dtype)
        if split.cand_feat_jina8 is not None
        else None
    )
    new_c_jina_emb = (
        np.empty((c_tot, int(split.cand_jina_emb.shape[1])), dtype=np.float16)
        if split.cand_jina_emb is not None
        else None
    )

    for i in range(n_sub):
        hs, he = int(h_starts[i]), int(h_ends[i])
        nhs, nhe = int(new_h_indptr[i]), int(new_h_indptr[i + 1])
        if he > hs:
            new_h_item[nhs:nhe] = split.hist_local_item[hs:he]
            new_h_qidx[nhs:nhe] = split.hist_query_idx[hs:he]
            new_h_type[nhs:nhe] = split.hist_type_id[hs:he]
            new_h_rec[nhs:nhe] = split.hist_recency[hs:he]

        cs, ce = int(c_starts[i]), int(c_ends[i])
        ncs, nce = int(new_c_indptr[i]), int(new_c_indptr[i + 1])
        new_c_item[ncs:nce] = split.cand_local_item[cs:ce]
        new_c_pos[ncs:nce] = split.cand_is_pos[cs:ce]
        new_c_bp[ncs:nce] = split.cand_bp[cs:ce]
        new_c_x37[ncs:nce] = split.cand_x37[cs:ce]
        new_c_id[ncs:nce] = split.cand_feat_id[cs:ce]
        new_c_w2v8[ncs:nce] = split.cand_feat_w2v8[cs:ce]
        new_c_dense7[ncs:nce] = split.cand_feat_dense7[cs:ce]
        if new_c_jina8 is not None and split.cand_feat_jina8 is not None:
            new_c_jina8[ncs:nce] = split.cand_feat_jina8[cs:ce]
        if new_c_jina_emb is not None and split.cand_jina_emb is not None:
            new_c_jina_emb[ncs:nce] = split.cand_jina_emb[cs:ce]

    return CleanCSRSplit(
        name=new_name,
        session_ids=split.session_ids[rows].copy(),
        user_keys=[split.user_keys[int(r)] for r in rows],
        cls_list=[split.cls_list[int(r)] for r in rows],
        trap=split.trap[rows].copy(),
        gold_idx=split.gold_idx[rows].copy(),
        mp_rk=split.mp_rk[rows].copy(),
        pb_rk=split.pb_rk[rows].copy(),
        query_bank_idx=split.query_bank_idx[rows].copy(),
        query_cat_id=split.query_cat_id[rows].copy(),
        hist_indptr=new_h_indptr,
        hist_local_item=new_h_item,
        hist_query_idx=new_h_qidx,
        hist_type_id=new_h_type,
        hist_recency=new_h_rec,
        cand_indptr=new_c_indptr,
        cand_local_item=new_c_item,
        cand_is_pos=new_c_pos,
        cand_bp=new_c_bp,
        cand_x37=new_c_x37,
        cand_feat_id=new_c_id,
        cand_feat_w2v8=new_c_w2v8,
        cand_feat_dense7=new_c_dense7,
        sess_persona12=split.sess_persona12[rows].copy() if split.sess_persona12 is not None else None,
        cand_feat_jina8=new_c_jina8,
        cand_jina_emb=new_c_jina_emb,
    )


def recompute_fold_norm_stats(fold_train_split: CleanCSRSplit) -> CleanNormStats:
    """Recomputes feature z-scores strictly on the 4/5 fold training rows (ZERO held-out fold z-score leakage)."""
    m37, s37 = compute_train_matrix_zscore(fold_train_split.cand_x37)
    mid, sid = compute_train_matrix_zscore(fold_train_split.cand_feat_id)
    mw, sw = compute_train_matrix_zscore(fold_train_split.cand_feat_w2v8)
    md, sd = compute_train_matrix_zscore(fold_train_split.cand_feat_dense7)
    mp, sp = (
        compute_train_matrix_zscore(fold_train_split.sess_persona12)
        if fold_train_split.sess_persona12 is not None
        else (None, None)
    )
    mj, sj = (
        compute_train_matrix_zscore(fold_train_split.cand_feat_jina8)
        if fold_train_split.cand_feat_jina8 is not None
        else (None, None)
    )
    return CleanNormStats(
        mean_37=m37,
        std_37=s37,
        mean_id=mid,
        std_id=sid,
        mean_w2v8=mw,
        std_w2v8=sw,
        mean_dense7=md,
        std_dense7=sd,
        mean_persona12=mp,
        std_persona12=sp,
        mean_jina8=mj,
        std_jina8=sj,
    )


def load_clean_splits_and_text(
    cache_dir: str | Path,
    text_cache_dir: str | Path,
    supplement_dir: str | Path | None = None,
    require_strict_w2v: bool = True,
    expect_dev5000_len: int | None = 5000,
) -> tuple[CleanCSRSplit, CleanCSRSplit, TextAndHistoryBanks, dict[str, Any]]:
    """Loads sanitized `splits_core.pkl`, optional E1 `persona12`, and `< T` `text_banks.pkl` + `causal_history_items.npz`."""
    cp = assert_not_banned_file(cache_dir)
    tp = assert_not_banned_file(text_cache_dir)

    manifest = json.loads((cp / "cache_manifest.json").read_text(encoding="utf-8"))
    if require_strict_w2v:
        assert_strict_train_cut_w2v_manifest(manifest)

    with open(cp / "splits_core.pkl", "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    if "item_prod_key" in raw_core:
        raise AssertionError("FATAL: item_prod_key was not removed!")

    train_split = _sanitize_raw_split(raw_core["train"])
    dev_split = _sanitize_raw_split(raw_core["dev5000"])
    if expect_dev5000_len is not None and len(dev_split) != expect_dev5000_len:
        raise AssertionError(f"Expected {expect_dev5000_len} locked dev5000 sessions, got {len(dev_split)}")
    item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    del raw_core

    if supplement_dir is not None and (Path(supplement_dir) / "e1_e3_arrays.npz").exists():
        sp = assert_not_banned_file(supplement_dir)
        with np.load(sp / "e1_e3_arrays.npz") as z:
            if not np.array_equal(z["train_session_ids"], train_split.session_ids):
                raise AssertionError("Supplement train_session_ids mismatch")
            if not np.array_equal(z["dev_session_ids"], dev_split.session_ids):
                raise AssertionError("Supplement dev_session_ids mismatch")
            train_split.sess_persona12 = z["train_persona12"].astype(np.float32)
            dev_split.sess_persona12 = z["dev_persona12"].astype(np.float32)

    with open(tp / "text_banks.pkl", "rb") as fh:
        tb_raw = _SafeCoreUnpickler(fh).load()
    tb_raw.pop("item_prod_key", None)
    item_titles = [str(s) for s in tb_raw["item_titles"]]
    query_texts = [str(s) for s in tb_raw["query_texts"]]
    if "item_raw_key" in tb_raw:
        if not np.array_equal(np.asarray(tb_raw["item_raw_key"], dtype=np.int64), item_raw_key):
            raise AssertionError("item_raw_key mismatch between splits_core.pkl and text_banks.pkl")

    tr_hist = dv_hist = None
    hist_npz = tp / "causal_history_items.npz"
    if hist_npz.exists():
        with np.load(hist_npz) as zh:
            if not np.array_equal(zh["train_session_ids"], train_split.session_ids):
                raise AssertionError("causal_history_items.npz train_session_ids mismatch")
            if not np.array_equal(zh["dev_session_ids"], dev_split.session_ids):
                raise AssertionError("causal_history_items.npz dev_session_ids mismatch")
            tr_hist = CausalHistoryItemsCSR(
                session_ids=zh["train_session_ids"],
                buy_indptr=zh["train_buy_indptr"],
                buy_local_item=zh["train_buy_local_item"],
                buy_raw_key=zh["train_buy_raw_key"],
                clk_indptr=zh["train_clk_indptr"],
                clk_local_item=zh["train_clk_local_item"],
            )
            dv_hist = CausalHistoryItemsCSR(
                session_ids=zh["dev_session_ids"],
                buy_indptr=zh["dev_buy_indptr"],
                buy_local_item=zh["dev_buy_local_item"],
                buy_raw_key=zh["dev_buy_raw_key"],
                clk_indptr=zh["dev_clk_indptr"],
                clk_local_item=zh["dev_clk_local_item"],
            )

    banks = TextAndHistoryBanks(
        item_titles=item_titles,
        query_texts=query_texts,
        item_raw_key=item_raw_key,
        train_hist_csr=tr_hist,
        dev_hist_csr=dv_hist,
    )
    return train_split, dev_split, banks, manifest


def load_stage1_oof_bundle(
    oof_dir: str | Path,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
) -> Stage1OOFBundle:
    """Loads and validates 5-fold user-disjoint OOF Stage-1 (`arm_e1_noid_jina_qwen3_8b`) anchor."""
    op = assert_not_banned_file(oof_dir)
    manifest_p = op / "oof_manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing oof_manifest.json in {op}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    hl = manifest.get("hard_locks", {})
    if hl.get("test_19790_touched") is not False or hl.get("dev_holdout_15738_touched") is not False:
        raise AssertionError(f"HARD TEST-SET LOCK violation in oof_manifest.json: {hl}")
    if hl.get("product_key_used") is not False:
        raise AssertionError(f"product_key lock violation in oof_manifest.json: {hl}")
    if hl.get("zero_user_overlap_across_5_folds") is not True:
        raise AssertionError(f"5-fold user-disjoint lock missing in oof_manifest.json: {hl}")

    tr_oof = np.load(op / "train_oof_logits.npy").astype(np.float32)
    dv_oof = np.load(op / "dev5000_oof_logits.npy").astype(np.float32)
    tr_ptr = np.load(op / "train_indptr.npy").astype(np.int64)
    dv_ptr = np.load(op / "dev5000_indptr.npy").astype(np.int64)

    if not np.array_equal(tr_ptr, train_split.cand_indptr):
        raise AssertionError("train_indptr.npy mismatch vs train_split.cand_indptr!")
    if not np.array_equal(dv_ptr, dev_split.cand_indptr):
        raise AssertionError("dev5000_indptr.npy mismatch vs dev_split.cand_indptr!")
    if tr_oof.shape != (int(train_split.cand_indptr[-1]),) or not np.all(np.isfinite(tr_oof)):
        raise AssertionError(f"Invalid train_oof_logits shape={tr_oof.shape} or non-finite values")
    if dv_oof.shape != (int(dev_split.cand_indptr[-1]),) or not np.all(np.isfinite(dv_oof)):
        raise AssertionError(f"Invalid dev5000_oof_logits shape={dv_oof.shape} or non-finite values")

    if (op / "train_session_ids.npy").exists():
        if not np.array_equal(np.load(op / "train_session_ids.npy"), train_split.session_ids):
            raise AssertionError("train_session_ids.npy mismatch vs train_split.session_ids")
    if (op / "dev5000_session_ids.npy").exists():
        if not np.array_equal(np.load(op / "dev5000_session_ids.npy"), dev_split.session_ids):
            raise AssertionError("dev5000_session_ids.npy mismatch vs dev_split.session_ids")

    tr_gp_p = op / "train_oof_gate_probs.npy"
    dv_gp_p = op / "dev5000_oof_gate_probs.npy"
    tr_gp = np.load(tr_gp_p).astype(np.float32) if tr_gp_p.exists() else np.zeros(len(train_split), dtype=np.float32)
    dv_gp = np.load(dv_gp_p).astype(np.float32) if dv_gp_p.exists() else np.zeros(len(dev_split), dtype=np.float32)

    return Stage1OOFBundle(
        train_oof_logits=tr_oof,
        dev5000_oof_logits=dv_oof,
        train_oof_gate_probs=tr_gp,
        dev5000_oof_gate_probs=dv_gp,
        manifest=manifest,
    )


def get_pure_session_query(split: CleanCSRSplit, row_i: int, banks: TextAndHistoryBanks) -> str:
    """Returns 100% pure session query string (NEVER concatenating history!)."""
    q_bid = int(split.query_bank_idx[row_i])
    q_raw = banks.query_texts[q_bid] if 0 <= q_bid < len(banks.query_texts) else ""
    return q_raw.strip()


def extract_causal_history_top_h(
    split: CleanCSRSplit,
    row_i: int,
    banks: TextAndHistoryBanks,
    is_dev: bool,
    max_h: int = 5,
    max_title_chars: int = 120,
) -> list[SessionHistoryItem]:
    """Extracts up to `max_h <= 5` most recent unique strictly `< T` bought/clicked item titles (newest first)."""
    if max_h <= 0:
        return []
    hist_csr = banks.dev_hist_csr if is_dev else banks.train_hist_csr
    item_raw_key = banks.item_raw_key
    item_titles = banks.item_titles

    bought_raw_keys: set[int] = set()
    hs, he = int(split.hist_indptr[row_i]), int(split.hist_indptr[row_i + 1])
    for idx_h in range(hs, he):
        if int(split.hist_type_id[idx_h]) == 2:
            lid_b = int(split.hist_local_item[idx_h])
            if lid_b > 0:
                bought_raw_keys.add(int(item_raw_key[lid_b]))
    if hist_csr is not None:
        bs, be = int(hist_csr.buy_indptr[row_i]), int(hist_csr.buy_indptr[row_i + 1])
        for rk in hist_csr.buy_raw_key[bs:be].tolist():
            bought_raw_keys.add(int(rk))

    items: list[SessionHistoryItem] = []
    seen_raw: set[int] = set()

    for idx_h in range(he - 1, hs - 1, -1):
        ty = int(split.hist_type_id[idx_h])
        if ty not in (1, 2):
            continue
        lid = int(split.hist_local_item[idx_h])
        if lid <= 0 or lid >= len(item_titles):
            continue
        rk = int(item_raw_key[lid])
        if rk in seen_raw:
            continue
        seen_raw.add(rk)
        ti = (item_titles[lid] or "商品").strip()[:max_title_chars]
        rec = float(1.0 - np.clip(float(split.hist_recency[idx_h]), 0.0, 1.0))
        items.append(
            SessionHistoryItem(
                local_id=lid,
                raw_key=rk,
                title=ti if ti else "商品",
                is_buy=(ty == 2 or rk in bought_raw_keys),
                recency=rec,
            )
        )
        if len(items) >= max_h:
            return items

    if hist_csr is not None and len(items) < max_h:
        bs, be = int(hist_csr.buy_indptr[row_i]), int(hist_csr.buy_indptr[row_i + 1])
        for lid_v in hist_csr.buy_local_item[bs:be].tolist():
            lid = int(lid_v)
            if lid <= 0 or lid >= len(item_titles):
                continue
            rk = int(item_raw_key[lid])
            if rk in seen_raw:
                continue
            seen_raw.add(rk)
            ti = (item_titles[lid] or "商品").strip()[:max_title_chars]
            items.append(
                SessionHistoryItem(local_id=lid, raw_key=rk, title=ti if ti else "商品", is_buy=True, recency=0.25)
            )
            if len(items) >= max_h:
                return items

        ks, ke = int(hist_csr.clk_indptr[row_i]), int(hist_csr.clk_indptr[row_i + 1])
        for lid_v in hist_csr.clk_local_item[ks:ke].tolist():
            lid = int(lid_v)
            if lid <= 0 or lid >= len(item_titles):
                continue
            rk = int(item_raw_key[lid])
            if rk in seen_raw:
                continue
            seen_raw.add(rk)
            ti = (item_titles[lid] or "商品").strip()[:max_title_chars]
            items.append(
                SessionHistoryItem(
                    local_id=lid,
                    raw_key=rk,
                    title=ti if ti else "商品",
                    is_buy=(rk in bought_raw_keys),
                    recency=0.15,
                )
            )
            if len(items) >= max_h:
                return items

    return items


def select_blind_topk_for_split(
    cand_indptr: np.ndarray,
    stage1_flat_logits: np.ndarray,
    top_k: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Selects Top-K candidates per session 100% BLINDLY by `stage1_flat_logits`.

    CRITICAL ZERO-LEAKAGE INVARIANT:
    `gold_idx` and `cand_is_pos` are NOT arguments to this function.
    Selected local indices are sorted in ascending pool order (`np.sort(top_local)`)
    so listwise models cannot exploit Stage-1 rank-position shortcuts.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    indptr = np.asarray(cand_indptr, dtype=np.int64)
    s1 = np.asarray(stage1_flat_logits, dtype=np.float32)
    if s1.shape != (int(indptr[-1]),):
        raise ValueError(f"stage1_flat_logits shape {s1.shape} != ({int(indptr[-1])},)")
    if not np.all(np.isfinite(s1)):
        raise ValueError("Non-finite stage1_flat_logits in select_blind_topk_for_split")

    n_sess = len(indptr) - 1
    counts = np.minimum(indptr[1:] - indptr[:-1], int(top_k))
    sel_indptr = np.zeros(n_sess + 1, dtype=np.int64)
    np.cumsum(counts, out=sel_indptr[1:])
    sel_global = np.empty(int(sel_indptr[-1]), dtype=np.int64)

    for i in range(n_sess):
        cs, ce = int(indptr[i]), int(indptr[i + 1])
        k_eff = int(counts[i])
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        if (ce - cs) <= top_k:
            sel_global[ss:se] = np.arange(cs, ce, dtype=np.int64)
        else:
            top_local = np.argsort(-s1[cs:ce], kind="mergesort")[:k_eff]
            sel_global[ss:se] = cs + np.sort(top_local)
    return sel_indptr, sel_global


def build_eligible_blind_topk_train_rows(
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    stage1_train_logits: np.ndarray,
    top_k: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identifies 100% of `train` rows where `gold_idx` naturally falls inside blind `select_blind_topk_for_split`."""
    sel_indptr, sel_global = select_blind_topk_for_split(cand_indptr, stage1_train_logits, top_k=top_k)
    n_sess = len(gold_idx)
    gold_sub = np.full(n_sess, -1, dtype=np.int32)
    eligible: list[int] = []
    for i in range(n_sess):
        cs = int(cand_indptr[i])
        g_glob = cs + int(gold_idx[i])
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        hits = np.flatnonzero(sel_global[ss:se] == g_glob)
        if len(hits) == 1 and (se - ss) >= 2:
            gold_sub[i] = int(hits[0])
            eligible.append(i)
    return sel_indptr, sel_global, np.array(eligible, dtype=np.int64), gold_sub


def build_unbiased_full_epoch_schedule(
    eligible_rows: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """100% unbiased 1x natural-prior shuffle over ALL eligible training sessions (ZERO oversampling, ZERO truncation)."""
    return rng.permutation(np.asarray(eligible_rows, dtype=np.int64))
