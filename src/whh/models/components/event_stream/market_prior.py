"""Strictly non-personalized `< bucket` market prior & frozen relevance loader (ZERO personalization leakage for S0..S3)."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    BLOCK_A_DIM,
    BLOCK_B_DIM,
    BLOCK_C_DIM,
    ORIG_N_ITEMS,
    ORIG_N_QUERIES,
    PURE_NEURAL_ARMS,
    TRAIN_CUT,
    assert_not_banned_file,
    assert_strict_train_cut_w2v_manifest,
)

# 18 strictly non-personalized `< bucket` market funnel + BM25 columns in x37
NON_PERS_X37_COLS: tuple[int, ...] = (13, 14, 15, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35)
BANNED_PERS_X37_COLS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 17, 18, 19, 20, 36)

NON_PERS_X37_NAMES: tuple[str, ...] = (
    "mkt_item_log_pur",
    "bm25_neg_log_rk",
    "bm25_slate_z",
    "mkt_item_log_imp",
    "mkt_item_log_clk",
    "mkt_item_ctr",
    "mkt_item_postclk_cvr",
    "mkt_item_imp_cvr",
    "mkt_qi_log_imp",
    "mkt_qi_log_clk",
    "mkt_qi_log_pur",
    "mkt_qi_ctr",
    "mkt_qi_imp_cvr",
    "mkt_sel_log_pur",
    "mkt_sel_ctr",
    "mkt_sel_postclk_cvr",
    "mkt_bp_centered",
    "mkt_bp_vs_max",
)

# Strictly non-personalized query-candidate & slate-pool cosines (EXCLUDING vs_old / buy / clk!)
NON_PERS_DENSE7_COLS: tuple[int, ...] = (0, 1, 3)
BANNED_PERS_DENSE7_COLS: tuple[int, ...] = (2, 4, 5, 6)
NON_PERS_DENSE7_NAMES: tuple[str, ...] = ("qwen3_8b_cos_qc", "qwen3_8b_cos_qc_z", "qwen3_8b_cos_pool")

NON_PERS_W2V8_COLS: tuple[int, ...] = (0, 1, 3, 7)
BANNED_PERS_W2V8_COLS: tuple[int, ...] = (2, 4, 5, 6)
NON_PERS_W2V8_NAMES: tuple[str, ...] = ("w2v_cos_qc", "w2v_cos_qc_z", "w2v_cos_pool", "w2v_dot_qc")

NON_PERS_JINA8_COLS: tuple[int, ...] = (0, 1, 2, 4)
BANNED_PERS_JINA8_COLS: tuple[int, ...] = (3, 5, 6, 7)
NON_PERS_JINA8_NAMES: tuple[str, ...] = ("jina_score", "jina_score_z", "jina_score_vs_max", "jina_cos_pool")

MARKET_PRIOR_NAMES: tuple[str, ...] = (
    *NON_PERS_X37_NAMES,
    *NON_PERS_DENSE7_NAMES,
    *NON_PERS_W2V8_NAMES,
    *NON_PERS_JINA8_NAMES,
)
MARKET_PRIOR_DIM = len(MARKET_PRIOR_NAMES)  # 18 + 3 + 4 + 4 = 29

# Indices inside the 29d market prior vector used for anchor & cold-item diagnostics
IDX_MKT_ITEM_LOG_PUR = 0      # x37[13] == 0.0 -> 0 purchases < TRAIN_CUT
IDX_MKT_BM25_Z = 2            # x37[15]
IDX_MKT_ITEM_LOG_IMP = 3      # x37[21] == 0.0 -> 0 impressions < TRAIN_CUT (cold/unseen!)
IDX_MKT_QI_CVR = 12           # x37[30]
IDX_QWEN_COS_Z = 19           # dense7[1]
IDX_W2V_COS_Z = 22            # w2v8[1]
IDX_JINA_SCORE_Z = 26         # jina8[1]

CLS_ID_TO_NAME: tuple[str, ...] = (
    "repurchase", "reclick", "new_category", "new_in_bought_category", "new_in_clicked_category", "no_history",
)


def verify_market_prior_whitelist_disjointness() -> dict[str, Any]:
    """Static mathematical proof that non-personalized whitelists and personalized blacklists partition 100% of columns."""
    assert len(NON_PERS_X37_COLS) == len(NON_PERS_X37_NAMES) == 18
    assert set(NON_PERS_X37_COLS).isdisjoint(BANNED_PERS_X37_COLS)
    assert sorted(set(NON_PERS_X37_COLS) | set(BANNED_PERS_X37_COLS)) == list(range(37))
    assert set(NON_PERS_DENSE7_COLS).isdisjoint(BANNED_PERS_DENSE7_COLS)
    assert sorted(set(NON_PERS_DENSE7_COLS) | set(BANNED_PERS_DENSE7_COLS)) == list(range(7))
    assert set(NON_PERS_W2V8_COLS).isdisjoint(BANNED_PERS_W2V8_COLS)
    assert sorted(set(NON_PERS_W2V8_COLS) | set(BANNED_PERS_W2V8_COLS)) == list(range(8))
    assert set(NON_PERS_JINA8_COLS).isdisjoint(BANNED_PERS_JINA8_COLS)
    assert sorted(set(NON_PERS_JINA8_COLS) | set(BANNED_PERS_JINA8_COLS)) == list(range(8))
    assert MARKET_PRIOR_DIM == 29
    return {
        "market_prior_dim": MARKET_PRIOR_DIM,
        "feature_names": list(MARKET_PRIOR_NAMES),
        "x37_kept_18": list(NON_PERS_X37_COLS),
        "x37_banned_19": list(BANNED_PERS_X37_COLS),
        "dense7_kept_3": list(NON_PERS_DENSE7_COLS),
        "w2v8_kept_4": list(NON_PERS_W2V8_COLS),
        "jina8_kept_4": list(NON_PERS_JINA8_COLS),
        "zero_personalized_columns": True,
    }


verify_market_prior_whitelist_disjointness()


def compute_train_matrix_zscore(
    mat: np.ndarray, chunk_rows: int = 250_000, eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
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


def extract_pure_market_prior_29d(
    cand_x37: np.ndarray,
    cand_dense7: np.ndarray,
    cand_w2v8: np.ndarray,
    cand_jina8: np.ndarray | None,
    chunk_rows: int = 500_000,
) -> np.ndarray:
    """Extracts `[C_tot, 29]` float16 strictly non-personalized market prior matrix."""
    n = int(cand_x37.shape[0])
    if cand_x37.shape != (n, 37) or cand_dense7.shape != (n, 7) or cand_w2v8.shape != (n, 8):
        raise ValueError(f"Unexpected shapes: x37={cand_x37.shape}, dense7={cand_dense7.shape}, w2v8={cand_w2v8.shape}")
    if cand_jina8 is not None and cand_jina8.shape != (n, 8):
        raise ValueError(f"Unexpected jina8 shape {cand_jina8.shape}")
    out = np.zeros((n, MARKET_PRIOR_DIM), dtype=np.float16)
    x_idx = np.array(NON_PERS_X37_COLS, dtype=np.int64)
    d_idx = np.array(NON_PERS_DENSE7_COLS, dtype=np.int64)
    w_idx = np.array(NON_PERS_W2V8_COLS, dtype=np.int64)
    j_idx = np.array(NON_PERS_JINA8_COLS, dtype=np.int64)
    for st in range(0, n, chunk_rows):
        en = min(n, st + chunk_rows)
        out[st:en, 0:18] = np.asarray(cand_x37[st:en], dtype=np.float16)[:, x_idx]
        out[st:en, 18:21] = np.asarray(cand_dense7[st:en], dtype=np.float16)[:, d_idx]
        out[st:en, 21:25] = np.asarray(cand_w2v8[st:en], dtype=np.float16)[:, w_idx]
        if cand_jina8 is not None:
            out[st:en, 25:29] = np.asarray(cand_jina8[st:en], dtype=np.float16)[:, j_idx]
    return out


class _CompatBag:
    pass


class _SafeCoreUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats"):
            return _CompatBag
        if module.startswith("numpy._core") and int(np.__version__.split(".")[0]) < 2:
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


@dataclass
class DPSESTSplit:
    """CSR candidate + `< T` neural event-stream split.

    When `arm in PURE_NEURAL_ARMS` (`S0..S3`), all V12 handcrafted personalized fields
    (`v12_*`) are strictly `None` so zero handcrafted personalization exists in memory.
    """

    name: str
    session_ids: np.ndarray
    user_keys: list[str]
    cls_list: list[str]
    trap: np.ndarray
    gold_idx: np.ndarray
    mp_rk: np.ndarray
    pb_rk: np.ndarray
    query_bank_idx: np.ndarray
    cand_indptr: np.ndarray
    cand_ext_lid: np.ndarray
    cand_is_pos: np.ndarray
    cand_bp: np.ndarray
    cand_market29: np.ndarray
    cand_jina_emb: np.ndarray | None
    has_jina: bool
    is_repeat_sess: np.ndarray
    is_cold_unseen_gold: np.ndarray
    is_cold_zero_pur_gold: np.ndarray

    # Raw `< T` neural event stream (`L_ev`) & query trajectory (`L_q`)
    ev_ext_lid: np.ndarray | None = None
    ev_action: np.ndarray | None = None
    ev_log_dt: np.ndarray | None = None
    ev_same_query: np.ndarray | None = None
    qtraj_q_idx: np.ndarray | None = None
    qtraj_log_dt: np.ndarray | None = None
    qtraj_flags: np.ndarray | None = None

    # Train-only V99-T repeat teacher loss targets (NEVER populated on dev5000!)
    teacher_log_probs: np.ndarray | None = None
    teacher_gate_probs: np.ndarray | None = None

    # V12 handcrafted arrays: STRICTLY None for Arms S0, S1, S2, S3! Only loaded for Arm S4 (`dp_s4_plus_v12`).
    v12_cand_x37: np.ndarray | None = None
    v12_cand_w2v8: np.ndarray | None = None
    v12_cand_dense7: np.ndarray | None = None
    v12_cand_jina8: np.ndarray | None = None
    v12_sess_persona12: np.ndarray | None = None
    v12_cand_block_a: np.ndarray | None = None
    v12_cand_block_b: np.ndarray | None = None
    v12_cand_block_c: np.ndarray | None = None
    v12_hist_indptr: np.ndarray | None = None
    v12_hist_local_item: np.ndarray | None = None
    v12_hist_type_id: np.ndarray | None = None
    v12_hist_recency: np.ndarray | None = None

    def __len__(self) -> int:
        return int(len(self.session_ids))

    @property
    def cand_counts(self) -> np.ndarray:
        return self.cand_indptr[1:] - self.cand_indptr[:-1]


@dataclass
class DPSESTNormStats:
    mean_market29: np.ndarray
    std_market29: np.ndarray
    mean_37: np.ndarray | None = None
    std_37: np.ndarray | None = None
    mean_w2v8: np.ndarray | None = None
    std_w2v8: np.ndarray | None = None
    mean_dense7: np.ndarray | None = None
    std_dense7: np.ndarray | None = None
    mean_jina8: np.ndarray | None = None
    std_jina8: np.ndarray | None = None
    mean_persona12: np.ndarray | None = None
    std_persona12: np.ndarray | None = None
    mean_block_a: np.ndarray | None = None
    std_block_a: np.ndarray | None = None
    mean_block_b: np.ndarray | None = None
    std_block_b: np.ndarray | None = None
    mean_block_c: np.ndarray | None = None
    std_block_c: np.ndarray | None = None


@dataclass
class DPSESTBanks:
    item_qwen_mrl256: np.ndarray     # [2192638, 256] float16
    query_qwen_mrl256: np.ndarray    # [282286, 256] float16
    ext_item_cat_id: np.ndarray      # [N_ext + 1] int32 (used ONLY for boolean equality in collator!)
    ext_item_brand_id: np.ndarray    # [N_ext + 1] int32 (used ONLY for boolean equality in collator!)
    ext_item_seller_id: np.ndarray   # [N_ext + 1] int32 (used ONLY for boolean equality in collator!)
    item_raw_key: np.ndarray | None = None
    item_w2v: np.ndarray | None = None
    query_w2v: np.ndarray | None = None


def attach_stream_arrays_to_split(split: DPSESTSplit, npz_path: str | Path) -> None:
    p = assert_not_banned_file(npz_path)
    with np.load(p, allow_pickle=False) as z:
        if not np.array_equal(z["session_ids"], split.session_ids):
            raise AssertionError(f"Stream cache session_ids mismatch for {split.name} at {p}")
        split.ev_ext_lid = np.asarray(z["ev_ext_lid"], dtype=np.int32)
        split.ev_action = np.asarray(z["ev_action"], dtype=np.uint8)
        split.ev_log_dt = np.asarray(z["ev_log_dt"], dtype=np.float16)
        split.ev_same_query = np.asarray(z["ev_same_query"], dtype=np.uint8)
        split.qtraj_q_idx = np.asarray(z["qtraj_q_idx"], dtype=np.int32)
        split.qtraj_log_dt = np.asarray(z["qtraj_log_dt"], dtype=np.float16)
        split.qtraj_flags = np.asarray(z["qtraj_flags"], dtype=np.uint8)
        valid_ev = split.ev_action > 0
        if bool(np.any(split.ev_log_dt[valid_ev] <= 0.0)):
            raise AssertionError(f"HARD CAUSAL VIOLATION in {split.name}: found ev_log_dt <= 0 on valid event!")
        valid_qt = (split.qtraj_flags & 8) > 0
        if bool(np.any(split.qtraj_log_dt[valid_qt] <= 0.0)):
            raise AssertionError(f"HARD CAUSAL VIOLATION in {split.name}: found qtraj_log_dt <= 0 on valid query!")


def assert_pure_neural_split_clean(split: DPSESTSplit, arm: str) -> None:
    """Hard assertion that Arms S0..S3 hold ZERO V12 handcrafted personalized arrays."""
    if arm not in PURE_NEURAL_ARMS:
        return
    for attr in (
        "v12_cand_x37", "v12_cand_w2v8", "v12_cand_dense7", "v12_cand_jina8",
        "v12_sess_persona12", "v12_cand_block_a", "v12_cand_block_b", "v12_cand_block_c",
        "v12_hist_indptr", "v12_hist_local_item", "v12_hist_type_id", "v12_hist_recency",
    ):
        if getattr(split, attr) is not None:
            raise AssertionError(f"PURE NEURAL VIOLATION on arm={arm!r}, split={split.name}: {attr} is NOT None!")
    if split.name == "dev5000" and (split.teacher_log_probs is not None or split.teacher_gate_probs is not None):
        raise AssertionError("HARD EVAL LOCK VIOLATION: teacher_log_probs attached to dev5000!")
