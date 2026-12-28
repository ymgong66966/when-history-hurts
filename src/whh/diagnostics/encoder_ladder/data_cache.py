"""Zero-leakage shared cache loader, dense tier swapper (e5 / Qwen3-4B / Qwen3-8B), and 7d causal similarity builder."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .paths import assert_strict_train_cut_w2v_manifest

PURE_ID_FEAT_MAX_DIM = 13
PERSONA_DIM = 12
JINA_FEAT_DIM = 8


def compute_train_matrix_zscore(
    mat: np.ndarray,
    chunk_rows: int = 250_000,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise float64 mean & std strictly on train rows."""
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


def compute_dense_sim_features_7d(
    q_unit: np.ndarray,
    cand_unit: np.ndarray,
    cand_raw_keys: np.ndarray,
    is_old: np.ndarray,
    buy_unit: np.ndarray | None,
    buy_raw_keys: np.ndarray | None,
    clk_unit: np.ndarray | None,
    has_query: bool,
) -> np.ndarray:
    """Computes 7 strictly causal within-session & history dense similarity features:
    [0] cos_qc, [1] cos_qc_z, [2] cos_qc_vs_old, [3] cos_pool,
    [4] max_cos_buy, [5] max_cos_clk, [6] cross_cos_buy.
    """
    n_c = cand_unit.shape[0]
    out = np.zeros((n_c, 7), dtype=np.float32)
    if has_query:
        cos_qc = cand_unit @ q_unit
        mu = float(cos_qc.mean())
        sd = float(cos_qc.std()) + 1e-6
        cos_z = (cos_qc - mu) / sd
        cos_vs_old = (cos_qc - float(cos_qc[is_old].max())) if bool(is_old.any()) else np.zeros_like(cos_qc)
        out[:, 0] = cos_qc
        out[:, 1] = cos_z
        out[:, 2] = cos_vs_old

    pool_v = cand_unit.mean(axis=0)
    pool_norm = float(np.linalg.norm(pool_v))
    if pool_norm > 1e-6:
        out[:, 3] = cand_unit @ (pool_v / pool_norm)

    if buy_unit is not None and buy_unit.shape[0] > 0 and buy_raw_keys is not None:
        sim_b = cand_unit @ buy_unit.T
        out[:, 4] = sim_b.max(axis=1)
        same_mask = cand_raw_keys[:, None] == buy_raw_keys[None, :]
        sim_b_cross = np.where(same_mask, -1.0, sim_b)
        out[:, 6] = np.maximum(0.0, sim_b_cross.max(axis=1))

    if clk_unit is not None and clk_unit.shape[0] > 0:
        out[:, 5] = (cand_unit @ clk_unit.T).max(axis=1)

    return out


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
    cand_jina_emb: np.ndarray | None = None  # optional [C_tot, 512] float16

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
    dense_tier: str = "e5_small"
    dense_emb_dim: int = 384
    item_ids6: np.ndarray | None = None
    item_w2v: np.ndarray | None = None
    query_w2v: np.ndarray | None = None
    item_dense: np.ndarray | None = None
    query_dense: np.ndarray | None = None


class _CompatBag:
    pass


class _SafeCoreUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats"):
            return _CompatBag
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
        name=str(d["name"]), session_ids=np.asarray(d["session_ids"], dtype=np.int64),
        user_keys=list(d["user_keys"]), cls_list=list(d["cls_list"]),
        trap=np.asarray(d["trap"], dtype=np.bool_), gold_idx=np.asarray(d["gold_idx"], dtype=np.int32),
        mp_rk=np.asarray(d["mp_rk"], dtype=np.int32), pb_rk=np.asarray(d["pb_rk"], dtype=np.int32),
        query_bank_idx=np.asarray(d["query_bank_idx"], dtype=np.int32), query_cat_id=query_cat_id,
        hist_indptr=np.asarray(d["hist_indptr"], dtype=np.int64),
        hist_local_item=np.asarray(d["hist_local_item"], dtype=np.int32),
        hist_query_idx=np.asarray(d["hist_query_idx"], dtype=np.int32),
        hist_type_id=np.asarray(d["hist_type_id"], dtype=np.uint8),
        hist_recency=np.asarray(d["hist_recency"], dtype=np.float16),
        cand_indptr=np.asarray(d["cand_indptr"], dtype=np.int64),
        cand_local_item=np.asarray(d["cand_local_item"], dtype=np.int32), cand_is_pos=cand_is_pos,
        cand_bp=np.asarray(d["cand_bp"], dtype=np.float32), cand_x37=np.asarray(d["cand_x37"], dtype=np.float16),
        cand_feat_id=clean_id_mat, cand_feat_w2v8=np.asarray(d["cand_feat_w2v8"], dtype=np.float16),
        cand_feat_dense7=np.asarray(dense_mat, dtype=np.float16),
    )


def _sanitize_raw_norm(raw: Any, id_dim: int) -> CleanNormStats:
    d = raw.__dict__ if hasattr(raw, "__dict__") else dict(raw)
    for m_attr, s_attr in (("mean_id", "std_id"), ("mean_id13", "std_id13"), ("mean_id12", "std_id12"), ("mean_id18", "std_id18")):
        if m_attr in d and d[m_attr] is not None:
            mean_id = np.ascontiguousarray(np.asarray(d[m_attr], dtype=np.float32)[:id_dim])
            std_id = np.ascontiguousarray(np.asarray(d[s_attr], dtype=np.float32)[:id_dim])
            break
    else:
        raise KeyError(f"Could not find mean_id* in norm keys: {sorted(d.keys())}")
    m_dense, s_dense = d.get("mean_dense7", d.get("mean_e5_7")), d.get("std_dense7", d.get("std_e5_7"))
    return CleanNormStats(
        mean_37=np.asarray(d["mean_37"], dtype=np.float32), std_37=np.asarray(d["std_37"], dtype=np.float32),
        mean_id=mean_id, std_id=std_id,
        mean_w2v8=np.asarray(d["mean_w2v8"], dtype=np.float32), std_w2v8=np.asarray(d["std_w2v8"], dtype=np.float32),
        mean_dense7=np.asarray(m_dense, dtype=np.float32), std_dense7=np.asarray(s_dense, dtype=np.float32),
    )


def load_clean_shared_cache(
    cache_dir: str | Path,
    use_id: bool = False,
    use_w2v: bool = True,
    dense_mode: str = "cos",
    dense_tier: str = "e5_small",
    dense_cache_dir: str | Path | None = None,
    supplement_dir: str | Path | None = None,
    use_e1: bool = False,
    jina_cache_dir: str | Path | None = None,
    use_jina: bool = False,
    use_jina_emb: bool = False,
    require_strict_w2v: bool = True,
) -> tuple[CleanCSRSplit, CleanCSRSplit, CleanNormStats, CleanCatalogBanks, dict[str, Any]]:
    """Loads Step 1 shared_cache with strict `product_key` sanitization, `< TRAIN_CUT` W2V lock,
    optional E1 persona supplement, swappable dense tier (`e5_small` / `qwen3_4b` / `qwen3_8b`),
    and optional Jina listwise feature/embedding injection.
    """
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
    if len(dev_split) != 5000:
        raise AssertionError(f"Expected 5000 locked dev5000 sessions, got {len(dev_split)}")
    assert train_split.id_feat_dim == dev_split.id_feat_dim <= PURE_ID_FEAT_MAX_DIM
    norm = _sanitize_raw_norm(raw_core["norm"], id_dim=train_split.id_feat_dim)
    item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    vocab_sizes = {str(k): int(v) for k, v in dict(raw_core["vocab_sizes"]).items()}
    del raw_core

    if use_e1:
        if supplement_dir is None:
            raise ValueError("supplement_dir is required when use_e1=True")
        with np.load(Path(supplement_dir) / "e1_e3_arrays.npz") as z:
            if not np.array_equal(z["train_session_ids"], train_split.session_ids):
                raise AssertionError("Supplement train_session_ids mismatch")
            if not np.array_equal(z["dev_session_ids"], dev_split.session_ids):
                raise AssertionError("Supplement dev_session_ids mismatch")
            train_split.sess_persona12 = z["train_persona12"].astype(np.float32)
            dev_split.sess_persona12 = z["dev_persona12"].astype(np.float32)
            norm.mean_persona12 = z["mean_persona12"].astype(np.float32)
            norm.std_persona12 = z["std_persona12"].astype(np.float32)

    # Swap dense tier (Qwen3-Embedding-4B / 8B vs 118M multilingual-e5-small)
    use_dense_proj = dense_mode == "proj"
    item_dense = None
    query_dense = None
    dense_emb_dim = 384
    if dense_tier == "e5_small":
        if use_dense_proj:
            item_dense = np.load(cp / "item_e5.npy")
            query_dense = np.load(cp / "query_e5.npy")
            dense_emb_dim = int(item_dense.shape[1])
    elif dense_tier in ("qwen3_4b", "qwen3_8b"):
        if dense_cache_dir is None:
            raise ValueError(f"dense_cache_dir is required for dense_tier={dense_tier!r}")
        dp = Path(dense_cache_dir)
        with np.load(dp / f"{dense_tier}_7d_features.npz") as zf:
            if not np.array_equal(zf["train_session_ids"], train_split.session_ids):
                raise AssertionError(f"{dense_tier} train_session_ids mismatch")
            if not np.array_equal(zf["dev_session_ids"], dev_split.session_ids):
                raise AssertionError(f"{dense_tier} dev_session_ids mismatch")
            train_split.cand_feat_dense7 = zf["train_dense7"].astype(np.float16)
            dev_split.cand_feat_dense7 = zf["dev_dense7"].astype(np.float16)
            norm.mean_dense7 = zf["mean_dense7"].astype(np.float32)
            norm.std_dense7 = zf["std_dense7"].astype(np.float32)
        if use_dense_proj:
            mrl_i = dp / f"item_{dense_tier}_mrl256.npy"
            i_path = mrl_i if mrl_i.exists() else (dp / f"item_{dense_tier}.npy")
            mrl_q = dp / f"query_{dense_tier}_mrl256.npy"
            q_path = mrl_q if mrl_q.exists() else (dp / f"query_{dense_tier}.npy")
            item_dense = np.load(i_path)
            query_dense = np.load(q_path)
            dense_emb_dim = int(item_dense.shape[1])
    else:
        raise ValueError(f"Unknown dense_tier={dense_tier!r}")

    if use_jina:
        if jina_cache_dir is None:
            raise ValueError("jina_cache_dir is required when use_jina=True")
        jp = Path(jina_cache_dir)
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
        dense_tier=dense_tier,
        dense_emb_dim=dense_emb_dim,
        item_ids6=np.load(cp / "item_ids6.npy") if use_id else None,
        item_w2v=np.load(cp / "item_w2v.npy") if use_w2v else None,
        query_w2v=np.load(cp / "query_w2v.npy") if use_w2v else None,
        item_dense=item_dense,
        query_dense=query_dense,
    )
    assert not hasattr(banks, "item_prod_key")
    return train_split, dev_split, norm, banks, manifest
