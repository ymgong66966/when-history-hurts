"""Zero-leakage shared cache loader + modular V12 Track-1 Block A / B / C loader."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import BLOCK_A_DIM, BLOCK_B_DIM, BLOCK_C_DIM
from .paths import assert_strict_train_cut_w2v_manifest

PURE_ID_FEAT_MAX_DIM = 13
PERSONA_DIM = 12
JINA_FEAT_DIM = 8

CLS_ID_TO_NAME: tuple[str, ...] = (
    "repurchase",
    "reclick",
    "new_category",
    "new_in_bought_category",
    "new_in_clicked_category",
    "no_history",
)


def compute_train_matrix_zscore(
    mat: np.ndarray, chunk_rows: int = 250_000, eps: float = 1e-5
) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise float64 mean & std strictly on `train_138k` rows ONLY."""
    n, d = mat.shape
    if n == 0:
        raise ValueError("Cannot compute zscore on empty train matrix")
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
    cand_feat_id: np.ndarray | None
    cand_feat_w2v8: np.ndarray
    cand_feat_dense7: np.ndarray

    sess_persona12: np.ndarray | None = None
    cand_feat_jina8: np.ndarray | None = None
    cand_jina_emb: np.ndarray | None = None
    has_jina: bool = False
    teacher_log_probs: np.ndarray | None = None
    teacher_gate_probs: np.ndarray | None = None
    is_repeat_sess: np.ndarray | None = None

    # Modular V12 Track-1 Candidate Blocks
    cand_block_a: np.ndarray | None = None  # [C_tot, 16] float16
    cand_block_b: np.ndarray | None = None  # [C_tot, 18] float16
    cand_block_c: np.ndarray | None = None  # [C_tot, 12] float16

    def __len__(self) -> int:
        return int(len(self.session_ids))

    @property
    def cand_counts(self) -> np.ndarray:
        return self.cand_indptr[1:] - self.cand_indptr[:-1]

    @property
    def id_feat_dim(self) -> int:
        return int(self.cand_feat_id.shape[1]) if self.cand_feat_id is not None else 12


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
    mean_block_a: np.ndarray | None = None
    std_block_a: np.ndarray | None = None
    mean_block_b: np.ndarray | None = None
    std_block_b: np.ndarray | None = None
    mean_block_c: np.ndarray | None = None
    std_block_c: np.ndarray | None = None


@dataclass
class CleanCatalogBanks:
    """1-indexed item & query lookup banks with ZERO `product_key` field."""

    vocab_sizes: dict[str, int]
    item_raw_key: np.ndarray
    dense_tier: str = "qwen3_8b"
    dense_emb_dim: int = 4096
    item_ids6: np.ndarray | None = None
    item_w2v: np.ndarray | None = None
    query_w2v: np.ndarray | None = None


class _CompatBag:
    pass


class _SafeCoreUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats"):
            return _CompatBag
        if module.startswith("numpy._core") and int(np.__version__.split(".")[0]) < 2:
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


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
    n_rows, c_tot = len(d["session_ids"]), int(d["cand_indptr"][-1])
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

    cls_list = [str(c) for c in d["cls_list"]]
    is_rep = np.array([c in ("repurchase", "reclick") for c in cls_list], dtype=np.bool_)
    dense_mat = d.get("cand_feat_dense7", d.get("cand_feat_e5_7"))
    return CleanCSRSplit(
        name=str(d["name"]),
        session_ids=np.asarray(d["session_ids"], dtype=np.int64),
        user_keys=list(d["user_keys"]),
        cls_list=cls_list,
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
        is_repeat_sess=is_rep,
    )


def _sanitize_raw_norm(raw: Any, id_dim: int) -> CleanNormStats:
    d = raw.__dict__ if hasattr(raw, "__dict__") else dict(raw)
    for m_attr, s_attr in (("mean_id", "std_id"), ("mean_id13", "std_id13"), ("mean_id12", "std_id12")):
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


def attach_v12_track1_blocks(
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    norm: CleanNormStats,
    track1_dir: str | Path,
    use_block_a: bool = False,
    use_block_b: bool = False,
    use_block_c: bool = False,
) -> None:
    """Attaches modular zero-leakage V12 Track-1 feature blocks with strict alignment & finiteness checks."""
    tp = Path(track1_dir)
    tr_cands = int(train_split.cand_indptr[-1])
    dv_cands = int(dev_split.cand_indptr[-1])

    specs = (
        (use_block_a, "neg_fatigue.npz", BLOCK_A_DIM, "cand_block_a", "mean_block_a", "std_block_a"),
        (use_block_b, "temp_velocity.npz", BLOCK_B_DIM, "cand_block_b", "mean_block_b", "std_block_b"),
        (use_block_c, "q_reform.npz", BLOCK_C_DIM, "cand_block_c", "mean_block_c", "std_block_c"),
    )
    for enabled, fn, exp_dim, sp_attr, m_attr, s_attr in specs:
        if not enabled:
            continue
        fp = tp / fn
        if not fp.exists():
            raise FileNotFoundError(f"Missing required V12 Track-1 feature block: {fp}")
        with np.load(fp) as z:
            if not np.array_equal(z["train_session_ids"], train_split.session_ids):
                raise AssertionError(f"train_session_ids mismatch in {fn}")
            if not np.array_equal(z["dev_session_ids"], dev_split.session_ids):
                raise AssertionError(f"dev_session_ids mismatch in {fn}")
            tr_f = z["train_feat"].astype(np.float16)
            dv_f = z["dev_feat"].astype(np.float16)
            mf = z["mean_feat"].astype(np.float32)
            sf = z["std_feat"].astype(np.float32)
            if tr_f.shape != (tr_cands, exp_dim) or dv_f.shape != (dv_cands, exp_dim):
                raise AssertionError(
                    f"Shape mismatch in {fn}: got train={tr_f.shape} dev={dv_f.shape}, "
                    f"expected ({tr_cands}, {exp_dim}) and ({dv_cands}, {exp_dim})"
                )
            if not (np.all(np.isfinite(tr_f)) and np.all(np.isfinite(dv_f))):
                raise AssertionError(f"Non-finite values detected in {fn}!")
            setattr(train_split, sp_attr, tr_f)
            setattr(dev_split, sp_attr, dv_f)
            setattr(norm, m_attr, mf)
            setattr(norm, s_attr, np.maximum(sf, 1e-5))


def load_clean_shared_cache(
    cache_dir: str | Path,
    dense_tier: str = "qwen3_8b",
    dense_cache_dir: str | Path | None = None,
    supplement_dir: str | Path | None = None,
    use_e1: bool = True,
    jina_cache_dir: str | Path | None = None,
    use_jina: bool = False,
    use_jina_emb: bool = False,
    use_w2v: bool = True,
    track1_dir: str | Path | None = None,
    use_block_a: bool = False,
    use_block_b: bool = False,
    use_block_c: bool = False,
    require_strict_w2v: bool = True,
    expect_dev5000_len: int | None = 5000,
) -> tuple[CleanCSRSplit, CleanCSRSplit, CleanNormStats, CleanCatalogBanks, dict[str, Any]]:
    """Loads audited 138k purchase train + locked dev5000 cache with Qwen3-8B, Jina-v3.5, & modular V12 blocks."""
    cp = Path(cache_dir)
    manifest = json.loads((cp / "cache_manifest.json").read_text(encoding="utf-8"))
    if use_w2v and require_strict_w2v:
        assert_strict_train_cut_w2v_manifest(manifest)

    hl = manifest.get("hard_locks", {})
    if hl.get("test_19790_touched") is not False or hl.get("dev_holdout_15738_touched") is not False:
        raise AssertionError(f"HARD TEST-SET LOCK violation in cache_manifest.json: {hl}")
    with open(cp / "splits_core.pkl", "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    train_split, dev_split = _sanitize_raw_split(raw_core["train"]), _sanitize_raw_split(raw_core["dev5000"])
    if expect_dev5000_len is not None and len(dev_split) != expect_dev5000_len:
        raise AssertionError(f"Expected {expect_dev5000_len} locked dev5000 sessions, got {len(dev_split)}")
    norm = _sanitize_raw_norm(raw_core["norm"], id_dim=train_split.id_feat_dim)
    item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    vocab_sizes = {str(k): int(v) for k, v in dict(raw_core["vocab_sizes"]).items()}
    del raw_core

    if use_e1:
        if supplement_dir is None:
            raise ValueError("supplement_dir is required when use_e1=True")
        with np.load(Path(supplement_dir) / "e1_e3_arrays.npz") as z:
            assert np.array_equal(z["train_session_ids"], train_split.session_ids)
            assert np.array_equal(z["dev_session_ids"], dev_split.session_ids)
            train_split.sess_persona12 = z["train_persona12"].astype(np.float32)
            dev_split.sess_persona12 = z["dev_persona12"].astype(np.float32)
            norm.mean_persona12 = z["mean_persona12"].astype(np.float32)
            norm.std_persona12 = z["std_persona12"].astype(np.float32)

    if dense_tier in ("qwen3_4b", "qwen3_8b"):
        if dense_cache_dir is None:
            raise ValueError(f"dense_cache_dir is required for dense_tier={dense_tier!r}")
        with np.load(Path(dense_cache_dir) / f"{dense_tier}_7d_features.npz") as zf:
            assert np.array_equal(zf["train_session_ids"], train_split.session_ids)
            assert np.array_equal(zf["dev_session_ids"], dev_split.session_ids)
            train_split.cand_feat_dense7 = zf["train_dense7"].astype(np.float16)
            dev_split.cand_feat_dense7 = zf["dev_dense7"].astype(np.float16)
            norm.mean_dense7 = zf["mean_dense7"].astype(np.float32)
            norm.std_dense7 = zf["std_dense7"].astype(np.float32)

    if use_jina:
        if jina_cache_dir is None:
            raise ValueError("jina_cache_dir is required when use_jina=True")
        jp = Path(jina_cache_dir)
        with np.load(jp / "jina_8d_features.npz") as zj:
            assert np.array_equal(zj["train_session_ids"], train_split.session_ids)
            assert np.array_equal(zj["dev_session_ids"], dev_split.session_ids)
            train_split.cand_feat_jina8 = zj["train_jina8"].astype(np.float16)
            dev_split.cand_feat_jina8 = zj["dev_jina8"].astype(np.float16)
            norm.mean_jina8 = zj["mean_jina8"].astype(np.float32)
            norm.std_jina8 = zj["std_jina8"].astype(np.float32)
        train_split.has_jina = True
        dev_split.has_jina = True
        if use_jina_emb:
            train_split.cand_jina_emb = np.load(jp / "train_jina_cand_embs.npy", mmap_mode="r")
            dev_split.cand_jina_emb = np.load(jp / "dev5000_jina_cand_embs.npy")

    if use_block_a or use_block_b or use_block_c:
        if track1_dir is None:
            raise ValueError("track1_dir is required when any V12 Track-1 block is enabled")
        attach_v12_track1_blocks(
            train_split=train_split,
            dev_split=dev_split,
            norm=norm,
            track1_dir=track1_dir,
            use_block_a=use_block_a,
            use_block_b=use_block_b,
            use_block_c=use_block_c,
        )

    banks = CleanCatalogBanks(
        vocab_sizes=vocab_sizes,
        item_raw_key=item_raw_key,
        dense_tier=dense_tier,
        item_w2v=np.load(cp / "item_w2v.npy") if use_w2v else None,
        query_w2v=np.load(cp / "query_w2v.npy") if use_w2v else None,
    )
    return train_split, dev_split, norm, banks, manifest
