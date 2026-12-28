"""Zero-leakage shared cache loader + modular V12 Track 2 (Blocks D/E/F) & Track 1 (Blocks A/B/C) block loader."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .paths import assert_feature_names_clean, assert_strict_train_cut_w2v_manifest

PURE_ID_FEAT_MAX_DIM = 13
PERSONA_DIM = 12
JINA_FEAT_DIM = 8


def compute_train_matrix_zscore(
    mat: np.ndarray,
    chunk_rows: int = 250_000,
    eps: float = 1e-5,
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


@dataclass
class CleanCSRSplit:
    """Sanitized uncapped CSR split (ZERO `product_key` or raw numeric IDs)."""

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

    # V12 Track 2 & Track 1 modular blocks
    cand_block_d: np.ndarray | None = None
    cand_block_e: np.ndarray | None = None
    sess_block_e: np.ndarray | None = None
    cand_block_f: np.ndarray | None = None
    cand_track1: np.ndarray | None = None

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

    mean_block_d: np.ndarray | None = None
    std_block_d: np.ndarray | None = None
    mean_block_e: np.ndarray | None = None
    std_block_e: np.ndarray | None = None
    mean_sess_e: np.ndarray | None = None
    std_sess_e: np.ndarray | None = None
    mean_block_f: np.ndarray | None = None
    std_block_f: np.ndarray | None = None
    mean_track1: np.ndarray | None = None
    std_track1: np.ndarray | None = None


@dataclass
class CleanCatalogBanks:
    vocab_sizes: dict[str, int]
    item_raw_key: np.ndarray
    dense_tier: str = "qwen3_8b"
    dense_emb_dim: int = 256
    item_w2v: np.ndarray | None = None
    query_w2v: np.ndarray | None = None


class _CompatBag:
    pass


class _SafeCoreUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats"):
            return _CompatBag
        if module.startswith("numpy._core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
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
    for m_attr, s_attr in (("mean_id", "std_id"), ("mean_id13", "std_id13"), ("mean_id12", "std_id12"), ("mean_id18", "std_id18")):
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


def _load_modular_npz_cand_pair(
    npz_path: Path,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    train_key: str,
    dev_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads a candidate-aligned `.npz` feature block, verifies `session_ids` & shape, & returns train z-score stats."""
    with np.load(npz_path, allow_pickle=False) as z:
        if "train_session_ids" in z and not np.array_equal(z["train_session_ids"], train_split.session_ids):
            raise AssertionError(f"{npz_path.name}: train_session_ids mismatch")
        if "dev_session_ids" in z and not np.array_equal(z["dev_session_ids"], dev_split.session_ids):
            raise AssertionError(f"{npz_path.name}: dev_session_ids mismatch")
        if "feature_names" in z:
            assert_feature_names_clean([str(x) for x in z["feature_names"].tolist()])
        tr_arr = np.asarray(z[train_key], dtype=np.float16)
        dv_arr = np.asarray(z[dev_key], dtype=np.float16)
        if tr_arr.ndim == 1:
            tr_arr = tr_arr[:, None]
            dv_arr = dv_arr[:, None]
        c_tr = int(train_split.cand_indptr[-1])
        c_dv = int(dev_split.cand_indptr[-1])
        if tr_arr.shape[0] != c_tr or dv_arr.shape[0] != c_dv or tr_arr.shape[1] != dv_arr.shape[1]:
            raise AssertionError(
                f"{npz_path.name} candidate shape mismatch: got train={tr_arr.shape} (exp {c_tr}), dev={dv_arr.shape} (exp {c_dv})"
            )
        if "mean" in z and "std" in z and len(z["mean"]) == tr_arr.shape[1]:
            mu = np.asarray(z["mean"], dtype=np.float32)
            sd = np.maximum(np.asarray(z["std"], dtype=np.float32), 1e-5)
        else:
            mu, sd = compute_train_matrix_zscore(tr_arr)
    return tr_arr, dv_arr, mu, sd


def discover_and_load_track1_blocks(
    track1_dir: str | Path,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]] | None:
    """Auto-discovers any Track 1 `.npz` blocks (Blocks A/B/C) aligned to `train_split` & `dev_split` candidates."""
    t1_p = Path(track1_dir)
    if not t1_p.exists():
        return None
    c_tr = int(train_split.cand_indptr[-1])
    c_dv = int(dev_split.cand_indptr[-1])
    n_tr = len(train_split)
    n_dv = len(dev_split)
    tr_counts = train_split.cand_counts
    dv_counts = dev_split.cand_counts

    tr_parts: list[np.ndarray] = []
    dv_parts: list[np.ndarray] = []
    loaded_names: list[str] = []

    for npz_f in sorted(t1_p.glob("*.npz")):
        with np.load(npz_f, allow_pickle=False) as z:
            keys = list(z.keys())
            if "train_session_ids" in z and not np.array_equal(z["train_session_ids"], train_split.session_ids):
                continue
            if "dev_session_ids" in z and not np.array_equal(z["dev_session_ids"], dev_split.session_ids):
                continue
            if "feature_names" in z:
                assert_feature_names_clean([str(x) for x in z["feature_names"].tolist()])

            tr_k_list = [k for k in keys if k.startswith("train") and "session_id" not in k and "indptr" not in k]
            dv_k_list = [k for k in keys if k.startswith("dev") and "session_id" not in k and "indptr" not in k]
            for tk in sorted(tr_k_list):
                suffix = tk[len("train") :]
                dk_cands = [f"dev5000{suffix}", f"dev{suffix}"]
                dk = next((c for c in dk_cands if c in dv_k_list), None)
                if dk is None and len(tr_k_list) == 1 and len(dv_k_list) == 1:
                    dk = dv_k_list[0]
                if dk is None:
                    continue
                ta = np.asarray(z[tk])
                da = np.asarray(z[dk])
                if not np.issubdtype(ta.dtype, np.number):
                    continue
                if ta.ndim == 1:
                    ta = ta[:, None]
                    da = da[:, None]
                if ta.shape[1] != da.shape[1] or ta.shape[1] > 128:
                    continue
                if ta.shape[0] == c_tr and da.shape[0] == c_dv:
                    tr_parts.append(np.nan_to_num(ta, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16))
                    dv_parts.append(np.nan_to_num(da, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16))
                    loaded_names.append(f"{npz_f.name}:{tk}({ta.shape[1]}d)")
                elif ta.shape[0] == n_tr and da.shape[0] == n_dv:
                    # Broadcast session-level feature block cleanly to candidate rows
                    tr_b = np.repeat(np.nan_to_num(ta, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16), tr_counts, axis=0)
                    dv_b = np.repeat(np.nan_to_num(da, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16), dv_counts, axis=0)
                    tr_parts.append(tr_b)
                    dv_parts.append(dv_b)
                    loaded_names.append(f"{npz_f.name}:{tk}[sess->cand]({ta.shape[1]}d)")

    if not tr_parts:
        return None
    tr_cat = np.concatenate(tr_parts, axis=1)
    dv_cat = np.concatenate(dv_parts, axis=1)
    mu, sd = compute_train_matrix_zscore(tr_cat)
    return tr_cat, dv_cat, mu, sd, loaded_names


def load_clean_shared_cache(
    cache_dir: str | Path,
    dense_tier: str = "qwen3_8b",
    dense_cache_dir: str | Path | None = None,
    supplement_dir: str | Path | None = None,
    use_e1: bool = True,
    jina_cache_dir: str | Path | None = None,
    use_jina: bool = True,
    use_jina_emb: bool = True,
    use_w2v: bool = True,
    track2_dir: str | Path | None = None,
    use_block_d: bool = False,
    use_block_e: bool = False,
    use_block_f: bool = False,
    track1_dir: str | Path | None = None,
    use_track1: bool = False,
    require_strict_w2v: bool = True,
    expect_dev5000_len: int | None = 5000,
) -> tuple[CleanCSRSplit, CleanCSRSplit, CleanNormStats, CleanCatalogBanks, dict[str, Any]]:
    """Loads audited `arm_e1_noid_jina_qwen3_8b` shared caches + modular V12 Track 2 (D/E/F) & Track 1 blocks."""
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
    train_split = _sanitize_raw_split(raw_core["train"])
    dev_split = _sanitize_raw_split(raw_core["dev5000"])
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
            if not np.array_equal(z["train_session_ids"], train_split.session_ids):
                raise AssertionError("Supplement train_session_ids mismatch")
            if not np.array_equal(z["dev_session_ids"], dev_split.session_ids):
                raise AssertionError("Supplement dev_session_ids mismatch")
            train_split.sess_persona12 = z["train_persona12"].astype(np.float32)
            dev_split.sess_persona12 = z["dev_persona12"].astype(np.float32)
            norm.mean_persona12 = z["mean_persona12"].astype(np.float32)
            norm.std_persona12 = z["std_persona12"].astype(np.float32)

    if dense_tier in ("qwen3_4b", "qwen3_8b"):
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
    elif dense_tier != "e5_small":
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

    if use_block_d or use_block_e or use_block_f:
        if track2_dir is None:
            raise ValueError("track2_dir is required when enabling Block D, E, or F")
        t2p = Path(track2_dir)
        if use_block_d:
            tr_d, dv_d, mu_d, sd_d = _load_modular_npz_cand_pair(
                t2p / "behav_graph.npz", train_split, dev_split, "train_behav", "dev_behav"
            )
            train_split.cand_block_d = tr_d
            dev_split.cand_block_d = dv_d
            norm.mean_block_d, norm.std_block_d = mu_d, sd_d

        if use_block_e:
            tr_e, dv_e, mu_e, sd_e = _load_modular_npz_cand_pair(
                t2p / "user_demo.npz", train_split, dev_split, "train_demo", "dev_demo"
            )
            train_split.cand_block_e = tr_e
            dev_split.cand_block_e = dv_e
            norm.mean_block_e, norm.std_block_e = mu_e, sd_e
            with np.load(t2p / "user_demo.npz", allow_pickle=False) as ze:
                train_split.sess_block_e = np.asarray(ze["train_sess_demo"], dtype=np.float32)
                dev_split.sess_block_e = np.asarray(ze["dev_sess_demo"], dtype=np.float32)
                norm.mean_sess_e, norm.std_sess_e = compute_train_matrix_zscore(train_split.sess_block_e)

        if use_block_f:
            tr_f, dv_f, mu_f, sd_f = _load_modular_npz_cand_pair(
                t2p / "seller_sem.npz", train_split, dev_split, "train_seller", "dev_seller"
            )
            train_split.cand_block_f = tr_f
            dev_split.cand_block_f = dv_f
            norm.mean_block_f, norm.std_block_f = mu_f, sd_f

    manifest["loaded_track1_blocks"] = []
    if use_track1 and track1_dir is not None:
        t1_res = discover_and_load_track1_blocks(track1_dir, train_split, dev_split)
        if t1_res is not None:
            tr_1, dv_1, mu_1, sd_1, names_1 = t1_res
            train_split.cand_track1 = tr_1
            dev_split.cand_track1 = dv_1
            norm.mean_track1, norm.std_track1 = mu_1, sd_1
            manifest["loaded_track1_blocks"] = names_1

    banks = CleanCatalogBanks(
        vocab_sizes=vocab_sizes,
        item_raw_key=item_raw_key,
        dense_tier=dense_tier,
        item_w2v=np.load(cp / "item_w2v.npy") if use_w2v else None,
        query_w2v=np.load(cp / "query_w2v.npy") if use_w2v else None,
    )
    assert not hasattr(banks, "item_prod_key")
    return train_split, dev_split, norm, banks, manifest
