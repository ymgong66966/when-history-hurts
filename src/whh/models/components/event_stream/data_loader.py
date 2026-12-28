"""Zero-leakage loader for `train_138k`, locked `dev5000`, `click_650k`, and `shared_stream_cache`."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    BLOCK_A_DIM,
    BLOCK_B_DIM,
    BLOCK_C_DIM,
    CLOSED_DPSEST_ARMS,
    ORIG_N_ITEMS,
    ORIG_N_QUERIES,
    PURE_NEURAL_ARMS,
    TRAIN_CUT,
    assert_not_banned_file,
    assert_strict_train_cut_w2v_manifest,
)
from .market_prior import (
    CLS_ID_TO_NAME,
    DPSESTBanks,
    DPSESTNormStats,
    DPSESTSplit,
    IDX_MKT_ITEM_LOG_IMP,
    IDX_MKT_ITEM_LOG_PUR,
    _SafeCoreUnpickler,
    assert_pure_neural_split_clean,
    attach_stream_arrays_to_split,
    compute_train_matrix_zscore,
    extract_pure_market_prior_29d,
)


def _compute_cold_gold_flags(cand_indptr: np.ndarray, gold_idx: np.ndarray, mkt29: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(gold_idx)
    g_flat = cand_indptr[:-1] + gold_idx.astype(np.int64)
    if n == 0:
        return np.zeros(0, dtype=np.bool_), np.zeros(0, dtype=np.bool_)
    cold_unseen = np.asarray(mkt29[g_flat, IDX_MKT_ITEM_LOG_IMP], dtype=np.float32) <= 1e-6
    cold_zero_pur = np.asarray(mkt29[g_flat, IDX_MKT_ITEM_LOG_PUR], dtype=np.float32) <= 1e-6
    return cold_unseen.astype(np.bool_), cold_zero_pur.astype(np.bool_)


def _build_split_from_raw_dict(
    d: dict[str, Any],
    cand_dense7: np.ndarray,
    cand_jina8: np.ndarray | None,
    cand_jina_emb: np.ndarray | None,
    has_jina: bool,
    keep_v12: bool,
) -> DPSESTSplit:
    sids = np.asarray(d["session_ids"], dtype=np.int64)
    n_rows = len(sids)
    indptr = np.asarray(d["cand_indptr"], dtype=np.int64)
    c_tot = int(indptr[-1])
    gold = np.asarray(d["gold_idx"], dtype=np.int32)
    if d.get("cand_is_pos") is not None:
        is_pos = np.asarray(d["cand_is_pos"], dtype=np.bool_)
    else:
        is_pos = np.zeros(c_tot, dtype=np.bool_)
        is_pos[indptr[:-1] + gold.astype(np.int64)] = True
    cls_list = [str(c) for c in d["cls_list"]]
    is_rep = np.array([c in ("repurchase", "reclick") for c in cls_list], dtype=np.bool_)

    raw_x37 = np.asarray(d["cand_x37"], dtype=np.float16)
    raw_w2v8 = np.asarray(d["cand_feat_w2v8"], dtype=np.float16)
    raw_d7 = np.asarray(cand_dense7, dtype=np.float16)
    mkt29 = extract_pure_market_prior_29d(raw_x37, raw_d7, raw_w2v8, cand_jina8)
    cold_unseen, cold_zero_pur = _compute_cold_gold_flags(indptr, gold, mkt29)

    sp = DPSESTSplit(
        name=str(d["name"]),
        session_ids=sids,
        user_keys=[str(u) for u in d["user_keys"]],
        cls_list=cls_list,
        trap=np.asarray(d["trap"], dtype=np.bool_),
        gold_idx=gold,
        mp_rk=np.asarray(d["mp_rk"], dtype=np.int32),
        pb_rk=np.asarray(d["pb_rk"], dtype=np.int32),
        query_bank_idx=np.asarray(d["query_bank_idx"], dtype=np.int32),
        cand_indptr=indptr,
        cand_ext_lid=np.asarray(d["cand_local_item"], dtype=np.int32),
        cand_is_pos=is_pos,
        cand_bp=np.asarray(d["cand_bp"], dtype=np.float32),
        cand_market29=mkt29,
        cand_jina_emb=cand_jina_emb,
        has_jina=has_jina,
        is_repeat_sess=is_rep,
        is_cold_unseen_gold=cold_unseen,
        is_cold_zero_pur_gold=cold_zero_pur,
    )
    if keep_v12:
        sp.v12_cand_x37 = raw_x37
        sp.v12_cand_w2v8 = raw_w2v8
        sp.v12_cand_dense7 = raw_d7
        sp.v12_cand_jina8 = np.asarray(cand_jina8, dtype=np.float16) if cand_jina8 is not None else None
        sp.v12_hist_indptr = np.asarray(d["hist_indptr"], dtype=np.int64)
        sp.v12_hist_local_item = np.asarray(d["hist_local_item"], dtype=np.int32)
        sp.v12_hist_type_id = np.asarray(d["hist_type_id"], dtype=np.uint8)
        sp.v12_hist_recency = np.asarray(d["hist_recency"], dtype=np.float16)
    return sp


def load_dpsest_splits(
    arm: str,
    cache_dir: str | Path,
    qwen3_cache_dir: str | Path,
    jina_cache_dir: str | Path,
    stream_cache_dir: str | Path,
    click_cache_dir: str | Path | None = None,
    supplement_dir: str | Path | None = None,
    track1_dir: str | Path | None = None,
    load_click_split: bool = False,
    load_v99t_teacher: bool = False,
    expect_dev5000_len: int | None = 5000,
) -> tuple[DPSESTSplit, DPSESTSplit, DPSESTSplit | None, DPSESTNormStats, DPSESTBanks, dict[str, Any]]:
    """Loads `train_138k` + locked `dev5000` (+ optional `click_650k`) with strict arm-level isolation."""
    if arm not in CLOSED_DPSEST_ARMS:
        raise ValueError(f"Unknown arm={arm!r}; expected one of {CLOSED_DPSEST_ARMS}")
    keep_v12 = arm == "dp_s4_plus_v12"

    cp = assert_not_banned_file(cache_dir)
    qp = assert_not_banned_file(qwen3_cache_dir)
    jp = assert_not_banned_file(jina_cache_dir)
    stp = assert_not_banned_file(stream_cache_dir)

    manifest = json.loads((cp / "cache_manifest.json").read_text(encoding="utf-8"))
    assert_strict_train_cut_w2v_manifest(manifest)
    hl = manifest.get("hard_locks", {})
    if hl.get("test_19790_touched") is not False or hl.get("dev_holdout_15738_touched") is not False:
        raise AssertionError(f"HARD SEAL LOCK violation in cache_manifest.json: {hl}")

    with open(cp / "splits_core.pkl", "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    if "test" in raw_core or "dev_holdout" in raw_core:
        raise AssertionError("HARD SEAL LOCK violation: test/dev_holdout found in splits_core.pkl!")

    tr_d = raw_core["train"].__dict__ if hasattr(raw_core["train"], "__dict__") else dict(raw_core["train"])
    dv_d = raw_core["dev5000"].__dict__ if hasattr(raw_core["dev5000"], "__dict__") else dict(raw_core["dev5000"])
    for k_drop in ("cand_feat_id", "cand_feat_id13", "cand_feat_id12", "cand_feat_id18", "item_prod_key"):
        tr_d.pop(k_drop, None)
        dv_d.pop(k_drop, None)
    raw_norm = raw_core["norm"].__dict__ if hasattr(raw_core["norm"], "__dict__") else dict(raw_core["norm"])
    item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    del raw_core

    with np.load(qp / "qwen3_8b_7d_features.npz", allow_pickle=False) as zq:
        assert np.array_equal(zq["train_session_ids"], tr_d["session_ids"])
        assert np.array_equal(zq["dev_session_ids"], dv_d["session_ids"])
        tr_d7 = zq["train_dense7"].astype(np.float16)
        dv_d7 = zq["dev_dense7"].astype(np.float16)
        m_d7, s_d7 = zq["mean_dense7"].astype(np.float32), zq["std_dense7"].astype(np.float32)

    with np.load(jp / "jina_8d_features.npz", allow_pickle=False) as zj:
        assert np.array_equal(zj["train_session_ids"], tr_d["session_ids"])
        assert np.array_equal(zj["dev_session_ids"], dv_d["session_ids"])
        tr_j8 = zj["train_jina8"].astype(np.float16)
        dv_j8 = zj["dev_jina8"].astype(np.float16)
        m_j8, s_j8 = zj["mean_jina8"].astype(np.float32), zj["std_jina8"].astype(np.float32)

    tr_jemb = np.load(jp / "train_jina_cand_embs.npy", mmap_mode="r")
    dv_jemb = np.load(jp / "dev5000_jina_cand_embs.npy")

    train_split = _build_split_from_raw_dict(tr_d, tr_d7, tr_j8, tr_jemb, has_jina=True, keep_v12=keep_v12)
    dev_split = _build_split_from_raw_dict(dv_d, dv_j8 if False else dv_d7, dv_j8, dv_jemb, has_jina=True, keep_v12=keep_v12)
    if expect_dev5000_len is not None and len(dev_split) != expect_dev5000_len:
        raise AssertionError(f"Expected {expect_dev5000_len} locked dev5000 sessions, got {len(dev_split)}")
    del tr_d, dv_d, tr_d7, dv_d7, tr_j8, dv_j8
    gc.collect()

    mean_m29, std_m29 = compute_train_matrix_zscore(train_split.cand_market29)
    norm = DPSESTNormStats(mean_market29=mean_m29, std_market29=std_m29)

    if keep_v12:
        if supplement_dir is None or track1_dir is None:
            raise ValueError("supplement_dir and track1_dir are required for Arm S4 (dp_s4_plus_v12)")
        norm.mean_37 = np.asarray(raw_norm["mean_37"], dtype=np.float32)
        norm.std_37 = np.asarray(raw_norm["std_37"], dtype=np.float32)
        norm.mean_w2v8 = np.asarray(raw_norm["mean_w2v8"], dtype=np.float32)
        norm.std_w2v8 = np.asarray(raw_norm["std_w2v8"], dtype=np.float32)
        norm.mean_dense7, norm.std_dense7 = m_d7, s_d7
        norm.mean_jina8, norm.std_jina8 = m_j8, s_j8
        with np.load(assert_not_banned_file(supplement_dir) / "e1_e3_arrays.npz", allow_pickle=False) as zp:
            assert np.array_equal(zp["train_session_ids"], train_split.session_ids)
            assert np.array_equal(zp["dev_session_ids"], dev_split.session_ids)
            train_split.v12_sess_persona12 = zp["train_persona12"].astype(np.float32)
            dev_split.v12_sess_persona12 = zp["dev_persona12"].astype(np.float32)
            norm.mean_persona12 = zp["mean_persona12"].astype(np.float32)
            norm.std_persona12 = zp["std_persona12"].astype(np.float32)
        for fn, exp_d, sp_a, m_a, s_a in (
            ("neg_fatigue.npz", BLOCK_A_DIM, "v12_cand_block_a", "mean_block_a", "std_block_a"),
            ("temp_velocity.npz", BLOCK_B_DIM, "v12_cand_block_b", "mean_block_b", "std_block_b"),
            ("q_reform.npz", BLOCK_C_DIM, "v12_cand_block_c", "mean_block_c", "std_block_c"),
        ):
            with np.load(assert_not_banned_file(track1_dir) / fn, allow_pickle=False) as zb:
                assert np.array_equal(zb["train_session_ids"], train_split.session_ids)
                assert np.array_equal(zb["dev_session_ids"], dev_split.session_ids)
                tr_f, dv_f = zb["train_feat"].astype(np.float16), zb["dev_feat"].astype(np.float16)
                assert tr_f.shape[1] == exp_d and dv_f.shape[1] == exp_d
                setattr(train_split, sp_a, tr_f)
                setattr(dev_split, sp_a, dv_f)
                setattr(norm, m_a, zb["mean_feat"].astype(np.float32))
                setattr(norm, s_a, np.maximum(zb["std_feat"].astype(np.float32), 1e-5))

    st_manifest = json.loads((stp / "stream_cache_manifest.json").read_text(encoding="utf-8"))
    st_hl = st_manifest.get("hard_locks", {})
    if (
        st_hl.get("dev_holdout_15738_touched") is not False
        or st_hl.get("test_19790_touched") is not False
        or st_hl.get("product_key_used") is not False
        or int(st_hl.get("causal_violations", 1)) != 0
    ):
        raise AssertionError(f"HARD STREAM LOCK violation in stream_cache_manifest.json: {st_hl}")

    attach_stream_arrays_to_split(train_split, stp / "train_138k_stream.npz")
    attach_stream_arrays_to_split(dev_split, stp / "dev5000_stream.npz")

    if load_v99t_teacher and (stp / "v99t_train138k_teacher.npz").exists():
        with np.load(stp / "v99t_train138k_teacher.npz", allow_pickle=False) as zt:
            assert np.array_equal(zt["train_session_ids"], train_split.session_ids)
            train_split.teacher_log_probs = zt["train_teacher_log_probs"].astype(np.float32)
            train_split.teacher_gate_probs = zt["train_teacher_gate_probs"].astype(np.float32)

    click_split: DPSESTSplit | None = None
    if load_click_split:
        if click_cache_dir is None:
            raise ValueError("click_cache_dir required when load_click_split=True")
        click_split = _load_click_split_for_dpsest(click_cache_dir, stp / "click_650k_stream.npz")

    with np.load(stp / "catalog_relations.npz", allow_pickle=False) as zr:
        ext_cat = np.asarray(zr["ext_item_cat_id"], dtype=np.int32)
        ext_br = np.asarray(zr["ext_item_brand_id"], dtype=np.int32)
        ext_sel = np.asarray(zr["ext_item_seller_id"], dtype=np.int32)

    i_mrl = np.load(qp / "item_qwen3_8b_mrl256.npy")
    q_mrl = np.load(qp / "query_qwen3_8b_mrl256.npy")
    assert i_mrl.shape[1] == 256 and q_mrl.shape[1] == 256

    banks = DPSESTBanks(
        item_qwen_mrl256=i_mrl,
        query_qwen_mrl256=q_mrl,
        ext_item_cat_id=ext_cat,
        ext_item_brand_id=ext_br,
        ext_item_seller_id=ext_sel,
        item_raw_key=(item_raw_key if keep_v12 else None),
        item_w2v=(np.load(cp / "item_w2v.npy") if keep_v12 else None),
        query_w2v=(np.load(cp / "query_w2v.npy") if keep_v12 else None),
    )

    assert_pure_neural_split_clean(train_split, arm)
    assert_pure_neural_split_clean(dev_split, arm)
    if click_split is not None:
        assert_pure_neural_split_clean(click_split, arm)
    return train_split, dev_split, click_split, norm, banks, manifest


def _load_click_split_for_dpsest(click_cache_dir: str | Path, click_stream_npz: str | Path) -> DPSESTSplit:
    kp = assert_not_banned_file(click_cache_dir)
    cm = json.loads((kp / "click_cache_manifest.json").read_text(encoding="utf-8"))
    hl = cm.get("hard_locks", {})
    if hl.get("test_19790_touched") is not False or hl.get("dev_holdout_15738_touched") is not False:
        raise AssertionError(f"Click cache seal violation: {hl}")
    if int(hl.get("max_click_time_index", 10**9)) >= TRAIN_CUT:
        raise AssertionError(f"Click cache time_index >= TRAIN_CUT: {hl}")

    sids = np.load(kp / "session_ids.npy")
    n = len(sids)
    cls_ids = np.load(kp / "cls_id.npy")
    cls_list = [CLS_ID_TO_NAME[int(c)] for c in cls_ids.tolist()]
    indptr = np.load(kp / "cand_indptr.npy")
    gold = np.load(kp / "gold_idx.npy")
    x37_mm = np.load(kp / "cand_x37.npy", mmap_mode="r")
    d7_mm = np.load(kp / "cand_feat_dense7.npy", mmap_mode="r")
    w2v8_mm = np.load(kp / "cand_feat_w2v8.npy", mmap_mode="r")
    mkt29 = extract_pure_market_prior_29d(x37_mm, d7_mm, w2v8_mm, cand_jina8=None)
    del x37_mm, d7_mm, w2v8_mm
    cold_unseen, cold_zero_pur = _compute_cold_gold_flags(indptr, gold, mkt29)

    sp = DPSESTSplit(
        name="click_650k",
        session_ids=sids,
        user_keys=[""] * n,
        cls_list=cls_list,
        trap=np.load(kp / "trap.npy"),
        gold_idx=gold,
        mp_rk=np.ones(n, dtype=np.int32),
        pb_rk=np.ones(n, dtype=np.int32),
        query_bank_idx=np.load(kp / "query_bank_idx.npy"),
        cand_indptr=indptr,
        cand_ext_lid=np.load(kp / "cand_local_item.npy"),
        cand_is_pos=np.load(kp / "cand_is_pos.npy"),
        cand_bp=np.load(kp / "cand_bp.npy", mmap_mode="r"),
        cand_market29=mkt29,
        cand_jina_emb=None,
        has_jina=False,
        is_repeat_sess=np.isin(cls_ids, [0, 1]),
        is_cold_unseen_gold=cold_unseen,
        is_cold_zero_pur_gold=cold_zero_pur,
    )
    attach_stream_arrays_to_split(sp, click_stream_npz)
    return sp
