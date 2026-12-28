"""Exact 660-dimensional V12 feature matrix loader & row-for-row alignment verifier.

Loads precomputed S3 caches directly into contiguous float32 CSR matrices without
recomputing features or touching `dev_holdout_15738`, `test_19790`, `product_key`,
or banned key-map files.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import json
from pathlib import Path
import pickle
import time
from typing import Any, Callable, Sequence

import numpy as np

from whh.baselines.tabular.features import FEATURE_NAMES_37
from whh.baselines.parity import JINA_EMB_DIM, STRUCTURED_DIM, TOTAL_FEATURE_DIM, TRAIN_CUT

BANNED_FILENAMES = frozenset({"item_key_map.parquet", "seller_key_map.parquet"})
BANNED_FEATURE_TOKENS = frozenset(
    {"product_key", "purchase_product_key", "target_class_product", "raw_item_id", "raw_seller_id", "raw_user_id"}
)

W2V8_NAMES: tuple[str, ...] = (
    "w2v_cos_qc",
    "w2v_cos_qc_z",
    "w2v_cos_qc_vs_old",
    "w2v_cos_pool",
    "w2v_max_cos_buy",
    "w2v_max_cos_clk",
    "w2v_cross_cos_buy",
    "w2v_hist_extra",
)
PERSONA12_NAMES: tuple[str, ...] = tuple(f"persona12_{i}" for i in range(12))
QWEN3_8B_7D_NAMES: tuple[str, ...] = (
    "qwen3_8b_cos_qc",
    "qwen3_8b_cos_qc_z",
    "qwen3_8b_cos_qc_vs_old",
    "qwen3_8b_cos_pool",
    "qwen3_8b_max_cos_buy",
    "qwen3_8b_max_cos_clk",
    "qwen3_8b_cross_cos_buy",
)
JINA_8D_NAMES: tuple[str, ...] = tuple(f"jina_v35_8d_{i}" for i in range(8))
BLOCK_A_NAMES: tuple[str, ...] = (
    "u_item_imp_cnt",
    "u_item_skip_cnt",
    "u_item_clk_nobuy_cnt",
    "u_item_skip_rate",
    "u_item_clk_nobuy_rate",
    "u_item_last_imp_gap",
    "u_item_last_skip_gap",
    "u_item_consec_skips",
    "u_seller_imp_cnt",
    "u_seller_skip_rate",
    "u_cat_imp_cnt",
    "u_cat_skip_rate",
    "u_brand_skip_rate",
    "u_session_skip_fatigue_z",
    "u_session_clknobuy_fatigue_z",
    "u_item_net_fatigue",
)
BLOCK_B_NAMES: tuple[str, ...] = (
    "item_pur_short",
    "item_clk_short",
    "item_cvr_short",
    "item_ctr_short",
    "item_pur_med",
    "item_pur_long",
    "item_pur_velocity",
    "item_pur_accel",
    "item_pur_med_vel",
    "item_clk_velocity",
    "item_imp_velocity",
    "qi_pur_short",
    "qi_velocity",
    "seller_pur_short",
    "seller_velocity",
    "cat_velocity",
    "item_pur_short_sess_z",
    "item_pur_velocity_sess_z",
)
BLOCK_C_NAMES: tuple[str, ...] = (
    "has_prev_q",
    "is_same_query_prev1",
    "char_bigram_jaccard",
    "q_reform_time_gap",
    "cos_q_prev1_cand",
    "delta_q_cos",
    "delta_q_cos_sess_z",
    "delta_q_vs_old",
    "q_drift",
    "max_prev_q_cos",
    "same_session_chain_len",
    "prev1_clicked_overlap",
)
BLOCK_E_CAND_NAMES: tuple[str, ...] = (
    "gender_item_cvr",
    "gender_item_ctr",
    "gender_cat_cvr",
    "gender_seller_cvr",
    "gender_item_lift",
    "gender_cat_lift",
    "gender_brand_lift",
    "age_item_cvr",
    "age_cat_cvr",
    "age_item_lift",
    "age_cat_lift",
    "gender_age_cat_cvr",
    "gender_age_item_lift",
    "province_cat_cvr",
    "province_cat_lift",
    "province_seller_lift",
    "gender_lift_z",
    "demo_joint_lift_z",
)
BLOCK_E_SESS_NAMES: tuple[str, ...] = (
    "demo_gender_unk",
    "demo_gender_f",
    "demo_gender_m",
    "demo_age_unk",
    "demo_age_1",
    "demo_age_2",
    "demo_age_3",
    "demo_age_4",
    "demo_age_5",
    "demo_age_6",
    "demo_age_7",
    "demo_has_profile",
)
JINA_EMB_512_NAMES: tuple[str, ...] = tuple(f"jina_v35_emb_{i:03d}" for i in range(JINA_EMB_DIM))

FEATURE_BLOCK_SLICES: tuple[tuple[str, int, int], ...] = (
    ("x37_causal", 0, 37),
    ("w2v8", 37, 45),
    ("persona12", 45, 57),
    ("qwen3_8b_7d", 57, 64),
    ("jina_v35_8d", 64, 72),
    ("v12_block_a_neg_fatigue_16d", 72, 88),
    ("v12_block_b_temp_velocity_18d", 88, 106),
    ("v12_block_c_q_reform_12d", 106, 118),
    ("v12_block_e_cand_demo_18d", 118, 136),
    ("v12_block_e_sess_demo_12d", 136, 148),
    ("jina_v35_cand_emb_512d", 148, 660),
)

FEATURE_NAMES_660: tuple[str, ...] = (
    *FEATURE_NAMES_37,
    *W2V8_NAMES,
    *PERSONA12_NAMES,
    *QWEN3_8B_7D_NAMES,
    *JINA_8D_NAMES,
    *BLOCK_A_NAMES,
    *BLOCK_B_NAMES,
    *BLOCK_C_NAMES,
    *BLOCK_E_CAND_NAMES,
    *BLOCK_E_SESS_NAMES,
    *JINA_EMB_512_NAMES,
)
assert len(FEATURE_NAMES_660) == TOTAL_FEATURE_DIM
assert FEATURE_BLOCK_SLICES[-1][2] == TOTAL_FEATURE_DIM
assert FEATURE_BLOCK_SLICES[-2][2] == STRUCTURED_DIM


def assert_clean_path(path: str | Path) -> Path:
    p = Path(path)
    if p.name in BANNED_FILENAMES:
        raise PermissionError(f"HARD COMPLIANCE VIOLATION: Banned key-map file {p}")
    return p


def assert_clean_feature_names(names: Sequence[str]) -> None:
    for fn in names:
        low = str(fn).strip().lower()
        if low in BANNED_FEATURE_TOKENS or "product_key" in low or "raw_item" in low or "raw_seller" in low:
            raise AssertionError(f"Banned feature token detected in {fn!r}")


assert_clean_feature_names(FEATURE_NAMES_660)


def assert_strict_train_cut_w2v_manifest(manifest: dict[str, Any]) -> None:
    ok = (
        manifest.get("strict_train_cut_w2v") is True
        or (isinstance(manifest.get("w2v_128d_audit"), dict) and manifest["w2v_128d_audit"].get("strict_train_cut_w2v") is True)
        or (isinstance(manifest.get("hard_locks"), dict) and manifest["hard_locks"].get("strict_train_cut_w2v") is True)
    )
    if not ok:
        raise RuntimeError(f"W2V strict_train_cut_w2v lock missing in cache_manifest.json: keys={sorted(manifest)}")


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
class V12ParitySplit:
    """Flat CSR candidate split containing the exact 660d V12 feature matrix."""

    name: str
    session_ids: np.ndarray       # [N_sess] int64
    user_keys: list[str]          # len == N_sess
    cls_list: list[str]           # len == N_sess
    trap: np.ndarray              # [N_sess] bool
    gold_idx: np.ndarray          # [N_sess] int32 (canonical single first_positive_rank index)
    mp_rk: np.ndarray             # [N_sess] int32
    pb_rk: np.ndarray             # [N_sess] int32
    cand_indptr: np.ndarray       # [N_sess + 1] int64
    cand_bp: np.ndarray           # [C_tot] float32 (base_prior)
    X: np.ndarray                 # [C_tot, 660] float32

    def __len__(self) -> int:
        return int(self.session_ids.shape[0])

    @property
    def cand_counts(self) -> np.ndarray:
        return self.cand_indptr[1:] - self.cand_indptr[:-1]

    @property
    def total_candidates(self) -> int:
        return int(self.cand_indptr[-1])


def compute_train_zscore_stats_matrix(
    mat: np.ndarray,
    chunk_rows: int = 250_000,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass float64 column-wise mean & std computed strictly on `train_138k` candidates."""
    if mat.ndim != 2 or mat.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D train matrix, got {mat.shape}")
    n, d = mat.shape
    sum_x = np.zeros(d, dtype=np.float64)
    for st in range(0, n, chunk_rows):
        sum_x += mat[st : min(n, st + chunk_rows)].astype(np.float64).sum(axis=0)
    mean = sum_x / float(n)

    sum_sq = np.zeros(d, dtype=np.float64)
    for st in range(0, n, chunk_rows):
        diff = mat[st : min(n, st + chunk_rows)].astype(np.float64) - mean
        sum_sq += (diff * diff).sum(axis=0)
    std = np.maximum(np.sqrt(np.maximum(sum_sq / float(n), 0.0)), eps)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize_matrix_inplace(
    mat: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    chunk_rows: int = 250_000,
) -> None:
    """In-place z-score standardization using pre-fitted train-only `mean` & `std` (zero extra 11 GiB copy)."""
    if mat.dtype != np.float32:
        raise TypeError(f"standardize_matrix_inplace requires float32 matrix, got {mat.dtype}")
    n = mat.shape[0]
    m32 = np.asarray(mean, dtype=np.float32)
    inv_s32 = (1.0 / np.asarray(std, dtype=np.float32)).astype(np.float32)
    for st in range(0, n, chunk_rows):
        en = min(n, st + chunk_rows)
        seg = mat[st:en]
        seg -= m32
        seg *= inv_s32


def _verify_npz_session_ids(
    z: Any,
    label: str,
    train_sids: np.ndarray,
    dev_sids: np.ndarray,
) -> None:
    if "train_session_ids" not in z or "dev_session_ids" not in z:
        raise KeyError(f"{label}: missing required train_session_ids / dev_session_ids join keys!")
    if not np.array_equal(z["train_session_ids"], train_sids):
        raise AssertionError(f"{label}: train_session_ids mismatch vs splits_core.pkl!")
    if not np.array_equal(z["dev_session_ids"], dev_sids):
        raise AssertionError(f"{label}: dev_session_ids mismatch vs splits_core.pkl!")
    if "feature_names" in z:
        assert_clean_feature_names([str(x) for x in z["feature_names"].tolist()])


def _assert_finite_chunked(mat: np.ndarray, label: str, chunk_rows: int = 500_000) -> None:
    n = mat.shape[0]
    for st in range(0, n, chunk_rows):
        seg = mat[st : min(n, st + chunk_rows)]
        if not bool(np.all(np.isfinite(seg))):
            bad = int(np.sum(~np.isfinite(seg)))
            raise AssertionError(f"Non-finite values ({bad}) detected in {label} rows [{st}:{min(n, st + chunk_rows)}]!")


def load_v12_parity_splits(
    shared_cache_dir: str | Path,
    supplement_dir: str | Path | None,
    qwen3_8b_cache_dir: str | Path,
    jina_v35_cache_dir: str | Path,
    track1_dir: str | Path,
    track2_dir: str | Path,
    dev_split_sids_path: str | Path | None = None,
    verify_dev5000_anchors: bool = True,
    require_strict_w2v: bool = True,
    log_fn: Callable[[str], None] = print,
) -> tuple[V12ParitySplit, V12ParitySplit, dict[str, Any]]:
    """Loads and row-verifies the exact 660d V12 feature matrix for `train_138k` and `dev5000`."""
    t0 = time.time()
    cp = assert_clean_path(shared_cache_dir)
    qp = assert_clean_path(qwen3_8b_cache_dir)
    jp = assert_clean_path(jina_v35_cache_dir)
    t1p = assert_clean_path(track1_dir)
    t2p = assert_clean_path(track2_dir)

    manifest_path = cp / "cache_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing cache_manifest.json at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if require_strict_w2v:
        assert_strict_train_cut_w2v_manifest(manifest)

    hl = manifest.get("hard_locks", {})
    if hl.get("test_19790_touched") is not False or hl.get("dev_holdout_15738_touched") is not False:
        raise AssertionError(f"HARD SEAL LOCK violation in cache_manifest.json: {hl}")
    if hl.get("product_key_used") not in (False, None):
        raise AssertionError(f"product_key violation in cache_manifest.json: {hl}")

    splits_pkl_path = cp / "splits_core.pkl"
    if not splits_pkl_path.exists():
        raise FileNotFoundError(f"Missing splits_core.pkl at {splits_pkl_path}")

    log_fn(f"[V12-cache] 1/7 Loading splits_core.pkl from {splits_pkl_path} (stripping product_key & ID columns)...")
    with open(splits_pkl_path, "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    if "test" in raw_core or "dev_holdout" in raw_core:
        raise AssertionError("HARD SEAL LOCK violation: unexpected test/dev_holdout split present in splits_core.pkl!")

    tr_d = raw_core["train"].__dict__ if hasattr(raw_core["train"], "__dict__") else dict(raw_core["train"])
    dv_d = raw_core["dev5000"].__dict__ if hasattr(raw_core["dev5000"], "__dict__") else dict(raw_core["dev5000"])
    # Explicitly drop ID/product attributes so ZERO ID or product_key arrays remain in memory
    for k_drop in ("cand_feat_id", "cand_feat_id13", "cand_feat_id12", "cand_feat_id18", "item_prod_key"):
        tr_d.pop(k_drop, None)
        dv_d.pop(k_drop, None)

    tr_sids = np.asarray(tr_d["session_ids"], dtype=np.int64)
    dv_sids = np.asarray(dv_d["session_ids"], dtype=np.int64)
    tr_indptr = np.asarray(tr_d["cand_indptr"], dtype=np.int64)
    dv_indptr = np.asarray(dv_d["cand_indptr"], dtype=np.int64)
    tr_counts = tr_indptr[1:] - tr_indptr[:-1]
    dv_counts = dv_indptr[1:] - dv_indptr[:-1]
    c_tr = int(tr_indptr[-1])
    c_dv = int(dv_indptr[-1])
    n_tr = int(tr_sids.shape[0])
    n_dv = int(dv_sids.shape[0])

    if len(set(tr_sids.tolist())) != n_tr or len(set(dv_sids.tolist())) != n_dv:
        raise AssertionError("Duplicate session_id detected inside train or dev5000 split!")
    if not set(tr_sids.tolist()).isdisjoint(set(dv_sids.tolist())):
        raise AssertionError("Split leakage between train and dev5000 session_ids!")

    dev_split_verified = False
    n_holdout_excluded = 0
    if dev_split_sids_path is not None:
        dsp = assert_clean_path(dev_split_sids_path)
        if not dsp.exists():
            raise FileNotFoundError(f"Missing dev_split_sids.json at {dsp}")
        ds_obj = json.loads(dsp.read_text(encoding="utf-8"))
        locked_dv = [int(x) for x in ds_obj["dev5000"]]
        holdout_set = {int(x) for x in ds_obj["dev_holdout"]}
        n_holdout_excluded = len(holdout_set)
        if dv_sids.tolist() != locked_dv:
            raise AssertionError("dev5000 session_ids do NOT match locked dev_split_sids.json['dev5000']!")
        if not set(tr_sids.tolist()).isdisjoint(holdout_set):
            raise AssertionError("FATAL: dev_holdout session_ids leaked into train split!")
        if not set(dv_sids.tolist()).isdisjoint(holdout_set):
            raise AssertionError("FATAL: dev_holdout session_ids leaked into dev5000 split!")
        dev_split_verified = True

    tr_u = [str(u) for u in tr_d["user_keys"]]
    dv_u = [str(u) for u in dv_d["user_keys"]]
    tr_cls = [str(c) for c in tr_d["cls_list"]]
    dv_cls = [str(c) for c in dv_d["cls_list"]]
    tr_trap = np.asarray(tr_d["trap"], dtype=np.bool_)
    dv_trap = np.asarray(dv_d["trap"], dtype=np.bool_)
    tr_gold = np.asarray(tr_d["gold_idx"], dtype=np.int32)
    dv_gold = np.asarray(dv_d["gold_idx"], dtype=np.int32)
    tr_mp_rk = np.asarray(tr_d["mp_rk"], dtype=np.int32)
    dv_mp_rk = np.asarray(dv_d["mp_rk"], dtype=np.int32)
    tr_pb_rk = np.asarray(tr_d["pb_rk"], dtype=np.int32)
    dv_pb_rk = np.asarray(dv_d["pb_rk"], dtype=np.int32)
    tr_bp = np.asarray(tr_d["cand_bp"], dtype=np.float32)
    dv_bp = np.asarray(dv_d["cand_bp"], dtype=np.float32)

    if np.any((tr_gold < 0) | (tr_gold >= tr_counts)) or np.any((dv_gold < 0) | (dv_gold >= dv_counts)):
        raise AssertionError("gold_idx out of candidate list bounds!")

    if verify_dev5000_anchors:
        if n_dv != 5000:
            raise AssertionError(f"Expected 5,000 locked dev5000 sessions, got {n_dv}")
        all_mp = round(float(np.mean(1.0 / dv_mp_rk.astype(np.float64))), 4)
        all_pb = round(float(np.mean(1.0 / dv_pb_rk.astype(np.float64))), 4)
        nh_mp_vals = [1.0 / float(rk) for rk, c in zip(dv_mp_rk.tolist(), dv_cls) if c == "no_history"]
        nh_mp = round(float(np.mean(nh_mp_vals)), 4) if nh_mp_vals else -1.0
        if abs(all_mp - 0.3424) > 1e-4 or abs(all_pb - 0.3197) > 1e-4 or abs(nh_mp - 0.3173) > 1e-4:
            raise AssertionError(
                f"Canonical dev5000 anchor drift: mem_pop={all_mp} (exp 0.3424), "
                f"pop_bm25={all_pb} (exp 0.3197), no_history_mp={nh_mp} (exp 0.3173)"
            )

    log_fn(
        f"[V12-cache] 2/7 Allocating unified float32 feature matrices: "
        f"train=({c_tr:,}, {TOTAL_FEATURE_DIM}) [{c_tr * TOTAL_FEATURE_DIM * 4 / (1024**3):.2f} GiB], "
        f"dev5000=({c_dv:,}, {TOTAL_FEATURE_DIM}) [{c_dv * TOTAL_FEATURE_DIM * 4 / (1024**3):.2f} GiB]..."
    )
    X_tr = np.empty((c_tr, TOTAL_FEATURE_DIM), dtype=np.float32)
    X_dv = np.empty((c_dv, TOTAL_FEATURE_DIM), dtype=np.float32)

    tr_x37 = np.asarray(tr_d["cand_x37"])
    dv_x37 = np.asarray(dv_d["cand_x37"])
    tr_w2v8 = np.asarray(tr_d["cand_feat_w2v8"])
    dv_w2v8 = np.asarray(dv_d["cand_feat_w2v8"])
    if tr_x37.shape != (c_tr, 37) or dv_x37.shape != (c_dv, 37):
        raise AssertionError(f"cand_x37 shape mismatch: train={tr_x37.shape}, dev={dv_x37.shape}")
    if tr_w2v8.shape != (c_tr, 8) or dv_w2v8.shape != (c_dv, 8):
        raise AssertionError(f"cand_feat_w2v8 shape mismatch: train={tr_w2v8.shape}, dev={dv_w2v8.shape}")

    X_tr[:, 0:37] = tr_x37
    X_dv[:, 0:37] = dv_x37
    X_tr[:, 37:45] = tr_w2v8
    X_dv[:, 37:45] = dv_w2v8
    del tr_x37, dv_x37, tr_w2v8, dv_w2v8, tr_d, dv_d, raw_core
    gc.collect()

    # 3. persona12 (12d session -> candidate broadcast): check shared_cache_dir then supplement_dir
    p12_candidates: list[Path] = [cp / "e1_e3_arrays.npz"]
    if supplement_dir is not None:
        p12_candidates.append(assert_clean_path(supplement_dir) / "e1_e3_arrays.npz")
    p12_path = next((p for p in p12_candidates if p.exists()), None)
    if p12_path is None:
        raise FileNotFoundError(
            f"Missing e1_e3_arrays.npz (persona12); checked {[str(p) for p in p12_candidates]}"
        )
    log_fn(f"[V12-cache] 3/7 Loading & verifying persona12 from {p12_path}...")
    with np.load(p12_path, allow_pickle=False) as zp:
        _verify_npz_session_ids(zp, "e1_e3_arrays.npz", tr_sids, dv_sids)
        tr_p12 = np.asarray(zp["train_persona12"], dtype=np.float32)
        dv_p12 = np.asarray(zp["dev_persona12"], dtype=np.float32)
        if tr_p12.shape != (n_tr, 12) or dv_p12.shape != (n_dv, 12):
            raise AssertionError(f"persona12 shape mismatch: train={tr_p12.shape}, dev={dv_p12.shape}")
        X_tr[:, 45:57] = np.repeat(tr_p12, tr_counts, axis=0)
        X_dv[:, 45:57] = np.repeat(dv_p12, dv_counts, axis=0)
        del tr_p12, dv_p12

    # 4. Qwen3-8B 7d & Jina-v3.5 8d
    q8b_path = qp / "qwen3_8b_7d_features.npz"
    jina8_path = jp / "jina_8d_features.npz"
    if not q8b_path.exists():
        raise FileNotFoundError(f"Missing Qwen3-8B cache: {q8b_path}")
    if not jina8_path.exists():
        raise FileNotFoundError(f"Missing Jina-v3.5 8d cache: {jina8_path}")

    log_fn(f"[V12-cache] 4/7 Loading & verifying Qwen3-8B 7d ({q8b_path.name}) + Jina-v3.5 8d ({jina8_path.name})...")
    with np.load(q8b_path, allow_pickle=False) as zq:
        _verify_npz_session_ids(zq, "qwen3_8b_7d_features.npz", tr_sids, dv_sids)
        tr_q7, dv_q7 = zq["train_dense7"], zq["dev_dense7"]
        if tr_q7.shape != (c_tr, 7) or dv_q7.shape != (c_dv, 7):
            raise AssertionError(f"qwen3_8b_7d shape mismatch: train={tr_q7.shape}, dev={dv_q7.shape}")
        X_tr[:, 57:64] = tr_q7
        X_dv[:, 57:64] = dv_q7

    with np.load(jina8_path, allow_pickle=False) as zj:
        _verify_npz_session_ids(zj, "jina_8d_features.npz", tr_sids, dv_sids)
        tr_j8, dv_j8 = zj["train_jina8"], zj["dev_jina8"]
        if tr_j8.shape != (c_tr, 8) or dv_j8.shape != (c_dv, 8):
            raise AssertionError(f"jina_8d shape mismatch: train={tr_j8.shape}, dev={dv_j8.shape}")
        X_tr[:, 64:72] = tr_j8
        X_dv[:, 64:72] = dv_j8

    # 5. V12 Track-1 Blocks A (16d), B (18d), C (12d)
    log_fn("[V12-cache] 5/7 Loading & verifying V12 Track-1 Blocks A (16d), B (18d), C (12d)...")
    t1_specs = (
        ("neg_fatigue.npz", 16, 72, 88),
        ("temp_velocity.npz", 18, 88, 106),
        ("q_reform.npz", 12, 106, 118),
    )
    for fn, exp_d, col_s, col_e in t1_specs:
        fp = t1p / fn
        if not fp.exists():
            raise FileNotFoundError(f"Missing V12 Track-1 block: {fp}")
        with np.load(fp, allow_pickle=False) as zb:
            _verify_npz_session_ids(zb, fn, tr_sids, dv_sids)
            tr_b, dv_b = zb["train_feat"], zb["dev_feat"]
            if tr_b.shape != (c_tr, exp_d) or dv_b.shape != (c_dv, exp_d):
                raise AssertionError(f"{fn} shape mismatch: train={tr_b.shape}, dev={dv_b.shape}, exp_dim={exp_d}")
            X_tr[:, col_s:col_e] = tr_b
            X_dv[:, col_s:col_e] = dv_b

    # 6. V12 Track-2 Block E (`user_demo.npz`: 18d cand_demo + 12d sess_demo)
    demo_path = t2p / "user_demo.npz"
    if not demo_path.exists():
        raise FileNotFoundError(f"Missing V12 Track-2 Block E cache: {demo_path}")
    log_fn(f"[V12-cache] 6/7 Loading & verifying V12 Track-2 Block E (18d cand + 12d sess) from {demo_path.name}...")
    with np.load(demo_path, allow_pickle=False) as ze:
        _verify_npz_session_ids(ze, "user_demo.npz", tr_sids, dv_sids)
        tr_e, dv_e = ze["train_demo"], ze["dev_demo"]
        tr_se, dv_se = ze["train_sess_demo"], ze["dev_sess_demo"]
        if tr_e.shape != (c_tr, 18) or dv_e.shape != (c_dv, 18):
            raise AssertionError(f"user_demo cand shape mismatch: train={tr_e.shape}, dev={dv_e.shape}")
        if tr_se.shape != (n_tr, 12) or dv_se.shape != (n_dv, 12):
            raise AssertionError(f"user_demo sess shape mismatch: train={tr_se.shape}, dev={dv_se.shape}")
        X_tr[:, 118:136] = tr_e
        X_dv[:, 118:136] = dv_e
        X_tr[:, 136:148] = np.repeat(np.asarray(tr_se, dtype=np.float32), tr_counts, axis=0)
        X_dv[:, 136:148] = np.repeat(np.asarray(dv_se, dtype=np.float32), dv_counts, axis=0)

    # Check Track-1 & Track-2 stats.json causal locks if present
    for st_p, key_name in ((t1p / "stats.json", "hard_locks_and_assertions"), (t2p / "stats.json", "hard_locks")):
        if st_p.exists():
            st_obj = json.loads(st_p.read_text(encoding="utf-8")).get(key_name, {})
            if st_obj:
                if st_obj.get("train_cut") != TRAIN_CUT:
                    raise AssertionError(f"{st_p}: train_cut {st_obj.get('train_cut')} != {TRAIN_CUT}")
                if st_obj.get("dev_holdout_15738_touched") is not False or st_obj.get("test_19790_touched") is not False:
                    raise AssertionError(f"{st_p}: holdout/test seal lock violated: {st_obj}")
                if st_obj.get("product_key_used") is not False:
                    raise AssertionError(f"{st_p}: product_key lock violated: {st_obj}")

    # 7. Jina-v3.5 512d contextual candidate embeddings (`train_jina_cand_embs.npy` via chunked mmap)
    tr_jemb_path = jp / "train_jina_cand_embs.npy"
    dv_jemb_path = jp / "dev5000_jina_cand_embs.npy"
    if not tr_jemb_path.exists() or not dv_jemb_path.exists():
        raise FileNotFoundError(f"Missing Jina-v3.5 512d embeddings: {tr_jemb_path} or {dv_jemb_path}")

    log_fn("[V12-cache] 7/7 Streaming Jina-v3.5 512d candidate embeddings via chunked memmap & auditing finiteness...")
    tr_jemb_mm = np.load(tr_jemb_path, mmap_mode="r")
    dv_jemb_mm = np.load(dv_jemb_path, mmap_mode="r")
    if tr_jemb_mm.shape != (c_tr, JINA_EMB_DIM) or dv_jemb_mm.shape != (c_dv, JINA_EMB_DIM):
        raise AssertionError(
            f"Jina-v3.5 512d embedding shape mismatch: train={tr_jemb_mm.shape} (exp {(c_tr, JINA_EMB_DIM)}), "
            f"dev={dv_jemb_mm.shape} (exp {(c_dv, JINA_EMB_DIM)})"
        )

    chunk = 250_000
    for st in range(0, c_tr, chunk):
        en = min(c_tr, st + chunk)
        X_tr[st:en, 148:660] = tr_jemb_mm[st:en]
    X_dv[:, 148:660] = dv_jemb_mm[:]
    del tr_jemb_mm, dv_jemb_mm
    gc.collect()

    # Audit Jina embedding L2 norms (confirming non-zero aligned rows) & global finiteness
    sample_norms_tr = np.linalg.norm(X_tr[: min(10_000, c_tr), 148:660], axis=1)
    sample_norms_dv = np.linalg.norm(X_dv[: min(10_000, c_dv), 148:660], axis=1)
    tr_jemb_nonzero_rate = float(np.mean(sample_norms_tr > 0.5))
    dv_jemb_nonzero_rate = float(np.mean(sample_norms_dv > 0.5))
    if tr_jemb_nonzero_rate < 0.99 or dv_jemb_nonzero_rate < 0.99:
        raise AssertionError(
            f"Unexpected zero/degenerate rows in Jina-v3.5 512d embeddings: "
            f"train_unit_rate={tr_jemb_nonzero_rate:.4f}, dev_unit_rate={dv_jemb_nonzero_rate:.4f}"
        )

    _assert_finite_chunked(X_tr, "X_train_660")
    _assert_finite_chunked(X_dv, "X_dev5000_660")
    _assert_finite_chunked(tr_bp[:, None], "train_cand_bp")
    _assert_finite_chunked(dv_bp[:, None], "dev5000_cand_bp")

    train_split = V12ParitySplit(
        name="train",
        session_ids=tr_sids,
        user_keys=tr_u,
        cls_list=tr_cls,
        trap=tr_trap,
        gold_idx=tr_gold,
        mp_rk=tr_mp_rk,
        pb_rk=tr_pb_rk,
        cand_indptr=tr_indptr,
        cand_bp=tr_bp,
        X=X_tr,
    )
    dev_split = V12ParitySplit(
        name="dev5000",
        session_ids=dv_sids,
        user_keys=dv_u,
        cls_list=dv_cls,
        trap=dv_trap,
        gold_idx=dv_gold,
        mp_rk=dv_mp_rk,
        pb_rk=dv_pb_rk,
        cand_indptr=dv_indptr,
        cand_bp=dv_bp,
        X=X_dv,
    )

    elapsed = round(time.time() - t0, 2)
    audit_meta = dict(
        load_wall_sec=elapsed,
        n_train_sessions=n_tr,
        n_train_candidates=c_tr,
        n_dev5000_sessions=n_dv,
        n_dev5000_candidates=c_dv,
        n_dev_holdout_excluded=n_holdout_excluded,
        dev_split_sids_verified=dev_split_verified,
        dev_holdout_15738_touched=False,
        test_19790_touched=False,
        product_key_used=False,
        banned_key_maps_loaded=False,
        strict_train_cut_w2v_verified=bool(require_strict_w2v),
        persona12_resolved_path=str(p12_path),
        all_cache_join_keys_aligned=True,
        all_values_finite=True,
        jina_emb_unit_norm_rate_sample10k=dict(
            train=round(tr_jemb_nonzero_rate, 6),
            dev5000=round(dv_jemb_nonzero_rate, 6),
        ),
        dev5000_mem_pop_mrr=round(float(np.mean(1.0 / dv_mp_rk.astype(np.float64))), 4),
        dev5000_pop_bm25_mrr=round(float(np.mean(1.0 / dv_pb_rk.astype(np.float64))), 4),
        max_candidates=dict(train=int(tr_counts.max()), dev5000=int(dv_counts.max())),
        feature_dim=TOTAL_FEATURE_DIM,
        structured_dim=STRUCTURED_DIM,
        jina_emb_dim=JINA_EMB_DIM,
        feature_blocks=[
            dict(name=b_name, start_col=s_c, end_col=e_c, dim=e_c - s_c)
            for b_name, s_c, e_c in FEATURE_BLOCK_SLICES
        ],
        feature_names=list(FEATURE_NAMES_660),
    )
    log_fn(
        f"[V12-cache] Loaded & verified 660d V12 parity matrices in {elapsed:.1f}s "
        f"(train={n_tr:,} sess / {c_tr:,} cands, dev5000={n_dv:,} sess / {c_dv:,} cands, "
        f"mem_pop={audit_meta['dev5000_mem_pop_mrr']:.4f}, pop_bm25={audit_meta['dev5000_pop_bm25_mrr']:.4f})"
    )
    return train_split, dev_split, audit_meta
