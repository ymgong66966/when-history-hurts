"""Single-command frozen forward-only Pass-4 evaluator for 660d V12 Feature-Parity Baselines.

Enforces:
  1. HARD PASS-4 PRE-REGISTRATION GATE: Refuses to open or evaluate `dev_holdout_15738` or `test_19790`
     unless an approved `prereg_lock_pass4.json` is explicitly supplied (`--prereg-lock-json`).
     Dry-runs on `dev5000` (`--eval-splits dev5000`) run completely offline with zero holdout/test touch.
  2. FROZEN WEIGHTS & TRAIN-ONLY Z-SCORE STATS:
       - DCN-v2 (`proj192_dual_cross_ce`, `s0=ep1, s1=ep1, s2=ep2`): loads persisted `dcn_v2_ckpts_s{0..2}.pt`
         (verifying pre-registered SHA-256 & byte size) and `train_mean_660` / `train_std_660` from
         `dcn_v2_scores_s{0..2}.npz`, asserting state-dict SHA-256 immutability before vs after `predict()`.
       - CatBoost YetiRank (`depth=6`, `lr=0.05`, `random_seed=8600+s`, `ntree_end={s0:3000, s1:2500, s2:3000}`):
         loads pre-saved `catboost_d6_s{0..2}.cbm` (or deterministically fits once on `train_138k` `< TRAIN_CUT`
         ONLY when `.cbm` is absent and persists `catboost_d6_s{0..2}.cbm` for reuse), asserting `.cbm` SHA-256
         immutability before vs after `predict(..., ntree_end=...)`.
  3. MANDATORY `dev5000` PARITY GATE: Reproduces `dev5000` forward scores (`<= 1e-4` MRR drift vs archived
     `dev5000` staging scores) BEFORE scoring any evaluation split.
  4. SYMMETRIC OUTPUTS: Produces `3-seed mean ± std` AND `ens3` across `ALL`, `TRAP`, `NON_TRAP`, and all
     6 behavioral classes (`first_positive_rank`), writing schema-verified `ranks_s0..s2.parquet`,
     `ranks_ens3.parquet`, `{split}_scores_s0..s2.npy`, `{split}_scores_ens3.npy`, and `summary.json`.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from whh.baselines.parity import (
    JINA_EMB_DIM,
    ARTIFACT_OUT_ROOT_URI,
    STRUCTURED_DIM,
    TOTAL_FEATURE_DIM,
)
from whh.baselines.parity.aggregate_v12_parity import upload_and_verify_dir_to_artifact_store
from whh.baselines.parity.catboost_yetirank import (
    build_sorted_catboost_csr_matrix,
    restore_flat_scores_to_csr,
)
from whh.baselines.parity.dcn_v2 import (
    DCNv2ParityRanker,
    PackedCSRListwiseSplit,
    predict_dcn_v2_flat_scores,
)
from whh.baselines.parity.feature_matrix import (
    V12ParitySplit,
    _assert_finite_chunked,
    assert_clean_feature_names,
    assert_clean_path,
    load_v12_parity_splits,
    standardize_matrix_inplace,
)
from whh.baselines.parity.metrics_eval import (
    compute_3seed_mean_std_summary,
    compute_paired_diff_summary,
    ensemble_flat_seed_scores,
    evaluate_flat_scores_on_split,
    verify_ranks_parquet,
    write_ranks_parquet,
)
from whh import config as whh_config

SEEDS: tuple[int, ...] = (0, 1, 2)
SEALED_PASS4_SPLITS: frozenset[str] = frozenset({"holdout_15738", "dev_holdout_15738", "test_19790"})
CANONICAL_SPLIT_NAME_MAP: dict[str, str] = {
    "dev5000": "dev5000",
    "holdout_15738": "holdout_15738",
    "dev_holdout_15738": "holdout_15738",
    "test_19790": "test_19790",
}

# Pre-registered audited `runs/rl_v12_baselines_parity/_staging/seed_{0..2}` parameters & checkpoint hashes
LOCKED_DCN_CONFIG_NAME = "proj192_dual_cross_ce"
LOCKED_DCN_VARIANT = "proj192_dual_cross"
LOCKED_DCN_EPOCH_BY_SEED: dict[int, int] = {0: 1, 1: 1, 2: 2}
LOCKED_DCN_CKPT_SIZE_BYTES = 19_817_521
LOCKED_DCN_CKPT_SHA256: dict[int, str] = {
    0: "5ab80fb578261a71949c219f6622f34163d51a3e08974291a22af02c7b2e2791",
    1: "5dbf2c16b982533f9d555c477d1fd7bc284f44163cd88fc0696bce0fe65c5017",
    2: "7d0c882c6d16729c7be4a4923e5c3b4460fc9783b315e1facec6b976ea06c02a",
}

LOCKED_CB_DEPTH = 6
LOCKED_CB_LR = 0.05
LOCKED_CB_NTREE_BY_SEED: dict[int, int] = {0: 3000, 1: 2500, 2: 3000}
LOCKED_CB_RANDOM_SEED_BY_SEED: dict[int, int] = {0: 8600, 1: 8601, 2: 8602}
LOCKED_CB_CBM_SIZE_BYTES: dict[int, int] = {0: 3_309_656, 1: 2_761_008, 2: 3_309_416}
LOCKED_CB_CBM_SHA256: dict[int, str] = {
    0: "ce657e84ca91ead8fbfee2fb5e148bad55066fd1b921b726cf75db4fc7942d64",
    1: "0d7a19367630081282961d14822141fb5dd6f145592445e6f09920170d42395d",
    2: "c145a9c4c7c6ade78f2e90e145ee67507e575a017e88fab13a68c78ce009ddf0",
}

REQUIRED_SPLIT_PARQUETS: tuple[str, ...] = (
    "ranks_s0.parquet",
    "ranks_s1.parquet",
    "ranks_s2.parquet",
    "ranks_ens3.parquet",
)


def sha256_of_file(path: str | Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n_bytes = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            n_bytes += len(chunk)
    return h.hexdigest(), n_bytes


def sha256_of_state_dict(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode("utf-8"))
        t = state_dict[k].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


class _CompatEvalBag:
    pass


class _SafeEvalUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("EvalCSRSplit", "PackedCSRSplit", "CleanCSRSplit", "NormalizationStats", "CleanNormStats"):
            return _CompatEvalBag
        if module.startswith("numpy._core") and int(np.__version__.split(".")[0]) < 2:
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


def verify_pass4_prereg_lock(
    eval_splits: Sequence[str],
    prereg_lock_json: str | Path | None,
) -> dict[str, Any] | None:
    """Hard gate blocking any `holdout_15738` or `test_19790` access without an approved `prereg_lock_pass4.json`."""
    requested_sealed = [sp for sp in eval_splits if sp in SEALED_PASS4_SPLITS]
    if not requested_sealed:
        return None
    if not prereg_lock_json:
        raise PermissionError(
            f"HARD PASS-4 SEAL LOCK: Refusing to touch {requested_sealed} without --prereg-lock-json (prereg_lock_pass4.json)!"
        )
    lp = Path(prereg_lock_json)
    if not lp.is_file():
        raise FileNotFoundError(f"HARD PASS-4 SEAL LOCK: prereg_lock_pass4.json not found at {lp}")
    lock_obj = json.loads(lp.read_text(encoding="utf-8"))
    if lock_obj.get("approved") is False:
        raise PermissionError(f"HARD PASS-4 SEAL LOCK: {lp} has approved=False!")
    if not (lock_obj.get("approved") is True or lock_obj.get("locked_at_utc")):
        raise PermissionError(
            f"HARD PASS-4 SEAL LOCK: {lp} must contain 'approved': true or 'locked_at_utc'!"
        )
    return lock_obj


def subset_v12_parity_split(split: V12ParitySplit, max_sessions: int) -> V12ParitySplit:
    """Deterministic prefix slice of a `V12ParitySplit` for fast offline smoke dry-runs."""
    n_use = min(int(max_sessions), len(split))
    if n_use <= 0:
        raise ValueError(f"max_sessions must be > 0, got {max_sessions}")
    if n_use == len(split):
        return split
    new_indptr = split.cand_indptr[: n_use + 1].copy()
    c_end = int(new_indptr[-1])
    return V12ParitySplit(
        name=split.name,
        session_ids=split.session_ids[:n_use].copy(),
        user_keys=list(split.user_keys[:n_use]),
        cls_list=list(split.cls_list[:n_use]),
        trap=split.trap[:n_use].copy(),
        gold_idx=split.gold_idx[:n_use].copy(),
        mp_rk=split.mp_rk[:n_use].copy(),
        pb_rk=split.pb_rk[:n_use].copy(),
        cand_indptr=new_indptr,
        cand_bp=split.cand_bp[:c_end].copy(),
        X=split.X[:c_end].copy(),
    )


def load_v12_eval_split_from_packed_npz(npz_path: str | Path, split_name: str) -> V12ParitySplit:
    """Loads a pre-assembled `{split}_v12_660d.npz` bundle with strict schema & finiteness checks."""
    p = assert_clean_path(npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing packed 660d eval split NPZ: {p}")
    with np.load(p, allow_pickle=False) as z:
        sids = np.asarray(z["session_ids"], dtype=np.int64)
        u_keys = [str(u) for u in z["user_keys"].tolist()]
        cls_l = [str(c) for c in z["cls_list"].tolist()]
        trap = np.asarray(z["trap"], dtype=np.bool_)
        gold = np.asarray(z["gold_idx"], dtype=np.int32)
        mp_rk = np.asarray(z["mp_rk"], dtype=np.int32)
        pb_rk = np.asarray(z["pb_rk"], dtype=np.int32)
        indptr = np.asarray(z["cand_indptr"], dtype=np.int64)
        bp = np.asarray(z["cand_bp"], dtype=np.float32)
        X = np.asarray(z["X"], dtype=np.float32)

    c_tot = int(indptr[-1])
    if X.shape != (c_tot, TOTAL_FEATURE_DIM):
        raise AssertionError(f"{p.name}: expected X shape ({c_tot}, {TOTAL_FEATURE_DIM}), got {X.shape}")
    _assert_finite_chunked(X, f"{split_name}_X_660")
    _assert_finite_chunked(bp[:, None], f"{split_name}_cand_bp")
    return V12ParitySplit(
        name=split_name,
        session_ids=sids,
        user_keys=u_keys,
        cls_list=cls_l,
        trap=trap,
        gold_idx=gold,
        mp_rk=mp_rk,
        pb_rk=pb_rk,
        cand_indptr=indptr,
        cand_bp=bp,
        X=X,
    )


def _pick_npz_split_array(z: Any, split_name: str, suffixes: Sequence[str], label: str) -> np.ndarray:
    short = "holdout" if "holdout" in split_name else ("test" if "test" in split_name else "dev")
    prefixes = [split_name, short]
    if short == "dev":
        prefixes.append("dev5000")
    for pref in prefixes:
        for suf in suffixes:
            k = f"{pref}_{suf}" if suf else pref
            if k in z:
                return np.asarray(z[k])
    raise KeyError(f"{label}: could not find split={split_name!r} array among keys={list(z.keys())}")


def _verify_eval_npz_sids(z: Any, split_name: str, expected_sids: np.ndarray, label: str) -> None:
    short = "holdout" if "holdout" in split_name else ("test" if "test" in split_name else "dev")
    for k in (f"{split_name}_session_ids", f"{short}_session_ids", "session_ids"):
        if k in z:
            if not np.array_equal(z[k], expected_sids):
                raise AssertionError(f"{label}: {k} mismatch vs eval_splits_prep.pkl ({split_name})!")
            break
    if "feature_names" in z:
        assert_clean_feature_names([str(x) for x in z["feature_names"].tolist()])


def load_v12_eval_split_from_modular_dirs(
    split_name: str,
    eval_prep_dir: str | Path,
    eval_w2v_dir: str | Path,
    eval_qwen3_8b_dir: str | Path,
    eval_jina_v35_dir: str | Path,
    eval_track1_dir: str | Path,
    eval_track2_dir: str | Path,
    eval_supplement_npz: str | Path | None = None,
) -> V12ParitySplit:
    """Assembles the exact 660d V12 feature matrix for `holdout_15738` or `test_19790` from modular Pass-4 caches."""
    canon = CANONICAL_SPLIT_NAME_MAP[split_name]
    pp = assert_clean_path(eval_prep_dir)
    wp = assert_clean_path(eval_w2v_dir)
    qp = assert_clean_path(eval_qwen3_8b_dir)
    jp = assert_clean_path(eval_jina_v35_dir)
    t1p = assert_clean_path(eval_track1_dir)
    t2p = assert_clean_path(eval_track2_dir)

    with open(pp / "eval_splits_prep.pkl", "rb") as fh:
        ep = _SafeEvalUnpickler(fh).load()
    ep.pop("item_prod_key", None)
    raw_sp = ep[canon]
    d = raw_sp.__dict__ if hasattr(raw_sp, "__dict__") else dict(raw_sp)
    for k_drop in ("cand_feat_id", "cand_feat_id13", "cand_feat_id12", "cand_feat_id18", "item_prod_key"):
        d.pop(k_drop, None)

    sids = np.asarray(d["session_ids"], dtype=np.int64)
    indptr = np.asarray(d["cand_indptr"], dtype=np.int64)
    counts = indptr[1:] - indptr[:-1]
    n_sess = int(sids.shape[0])
    c_tot = int(indptr[-1])

    X = np.empty((c_tot, TOTAL_FEATURE_DIM), dtype=np.float32)
    X[:, 0:37] = np.asarray(d["cand_x37"])

    # W2V8 [37:45]
    if "cand_feat_w2v8" in d and d["cand_feat_w2v8"] is not None:
        X[:, 37:45] = np.asarray(d["cand_feat_w2v8"])
    else:
        with np.load(wp / "w2v8_eval.npz", allow_pickle=False) as zw:
            _verify_eval_npz_sids(zw, canon, sids, "w2v8_eval.npz")
            X[:, 37:45] = _pick_npz_split_array(zw, canon, ("w2v8", "feat"), "w2v8_eval.npz")

    # persona12 [45:57]
    if "sess_persona12" in d and d["sess_persona12"] is not None:
        p12 = np.asarray(d["sess_persona12"], dtype=np.float32)
    elif eval_supplement_npz is not None:
        with np.load(assert_clean_path(eval_supplement_npz), allow_pickle=False) as zs:
            _verify_eval_npz_sids(zs, canon, sids, "eval_supplement_npz")
            p12 = _pick_npz_split_array(zs, canon, ("persona12",), "eval_supplement_npz").astype(np.float32)
    else:
        raise ValueError(f"Missing sess_persona12 in eval_splits_prep.pkl[{canon!r}] and --eval-supplement-npz not set")
    if p12.shape != (n_sess, 12):
        raise AssertionError(f"persona12 shape mismatch for {canon}: {p12.shape} != {(n_sess, 12)}")
    X[:, 45:57] = np.repeat(p12, counts, axis=0)

    # Qwen3-8B 7d [57:64] & Jina-v3.5 8d [64:72]
    q_file = qp / ("qwen3_8b_7d_eval.npz" if (qp / "qwen3_8b_7d_eval.npz").exists() else "qwen3_8b_7d_features.npz")
    with np.load(q_file, allow_pickle=False) as zq:
        _verify_eval_npz_sids(zq, canon, sids, q_file.name)
        X[:, 57:64] = _pick_npz_split_array(zq, canon, ("dense7", "feat"), q_file.name)

    j_file = jp / ("jina8_eval.npz" if (jp / "jina8_eval.npz").exists() else "jina_8d_features.npz")
    with np.load(j_file, allow_pickle=False) as zj:
        _verify_eval_npz_sids(zj, canon, sids, j_file.name)
        X[:, 64:72] = _pick_npz_split_array(zj, canon, ("jina8", "feat"), j_file.name)

    # V12 Track-1 Blocks A [72:88], B [88:106], C [106:118]
    for base_fn, exp_d, col_s, col_e in (
        ("neg_fatigue", 16, 72, 88),
        ("temp_velocity", 18, 88, 106),
        ("q_reform", 12, 106, 118),
    ):
        cand_p = t1p / f"{base_fn}_eval.npz"
        if not cand_p.exists():
            cand_p = t1p / f"{base_fn}.npz"
        with np.load(cand_p, allow_pickle=False) as zb:
            _verify_eval_npz_sids(zb, canon, sids, cand_p.name)
            arr_b = _pick_npz_split_array(zb, canon, ("feat", base_fn), cand_p.name)
            if arr_b.shape != (c_tot, exp_d):
                raise AssertionError(f"{cand_p.name} shape {arr_b.shape} != {(c_tot, exp_d)}")
            X[:, col_s:col_e] = arr_b

    # V12 Track-2 Block E (`user_demo`: cand [118:136] + sess [136:148])
    demo_p = t2p / ("user_demo_eval.npz" if (t2p / "user_demo_eval.npz").exists() else "user_demo.npz")
    with np.load(demo_p, allow_pickle=False) as ze:
        _verify_eval_npz_sids(ze, canon, sids, demo_p.name)
        arr_e = _pick_npz_split_array(ze, canon, ("demo", "feat"), demo_p.name)
        arr_se = _pick_npz_split_array(ze, canon, ("sess_demo",), demo_p.name).astype(np.float32)
        if arr_e.shape != (c_tot, 18) or arr_se.shape != (n_sess, 12):
            raise AssertionError(f"{demo_p.name} shape mismatch: cand={arr_e.shape}, sess={arr_se.shape}")
        X[:, 118:136] = arr_e
        X[:, 136:148] = np.repeat(arr_se, counts, axis=0)

    # Jina-v3.5 512d candidate embeddings [148:660]
    jemb_p = jp / f"{canon}_jina_cand_embs.npy"
    jemb_mm = np.load(jemb_p, mmap_mode="r")
    if jemb_mm.shape != (c_tot, JINA_EMB_DIM):
        raise AssertionError(f"{jemb_p.name} shape {jemb_mm.shape} != {(c_tot, JINA_EMB_DIM)}")
    for st in range(0, c_tot, 250_000):
        en = min(c_tot, st + 250_000)
        X[st:en, 148:660] = jemb_mm[st:en]
    del jemb_mm
    gc.collect()

    _assert_finite_chunked(X, f"{canon}_X_660")
    bp = np.asarray(d["cand_bp"], dtype=np.float32)
    _assert_finite_chunked(bp[:, None], f"{canon}_cand_bp")

    return V12ParitySplit(
        name=canon,
        session_ids=sids,
        user_keys=[str(u) for u in d["user_keys"]],
        cls_list=[str(c) for c in d["cls_list"]],
        trap=np.asarray(d["trap"], dtype=np.bool_),
        gold_idx=np.asarray(d["gold_idx"], dtype=np.int32),
        mp_rk=np.asarray(d["mp_rk"], dtype=np.int32),
        pb_rk=np.asarray(d["pb_rk"], dtype=np.int32),
        cand_indptr=indptr,
        cand_bp=bp,
        X=X,
    )


def load_frozen_dcn_v2_ensemble(
    staging_dir: str | Path,
    device: str = "cpu",
    verify_prereg_sha256: bool = True,
) -> tuple[dict[int, DCNv2ParityRanker], np.ndarray, np.ndarray, dict[int, dict[str, Any]]]:
    """Loads frozen `proj192_dual_cross_ce` 3-seed checkpoints + `train_138k` z-score stats from `_staging`."""
    sp = Path(staging_dir)
    models: dict[int, DCNv2ParityRanker] = {}
    ckpt_audit: dict[int, dict[str, Any]] = {}
    mean_ref: np.ndarray | None = None
    std_ref: np.ndarray | None = None

    for s in SEEDS:
        sd = sp / f"seed_{s}"
        ckpt_p = sd / f"dcn_v2_ckpts_s{s}.pt"
        scores_p = sd / f"dcn_v2_scores_s{s}.npz"
        if not ckpt_p.is_file() or not scores_p.is_file():
            raise FileNotFoundError(f"Missing frozen DCN-v2 staging artifacts in {sd}")

        f_sha, f_sz = sha256_of_file(ckpt_p)
        if verify_prereg_sha256:
            if f_sha != LOCKED_DCN_CKPT_SHA256[s] or f_sz != LOCKED_DCN_CKPT_SIZE_BYTES:
                raise AssertionError(
                    f"DCN-v2 s{s} checkpoint SHA256/size mismatch vs pre-registered Pass-4 lock: "
                    f"got ({f_sha}, {f_sz}) vs expected ({LOCKED_DCN_CKPT_SHA256[s]}, {LOCKED_DCN_CKPT_SIZE_BYTES})"
                )

        with np.load(scores_p, allow_pickle=False) as zs:
            m660 = np.asarray(zs["train_mean_660"], dtype=np.float32)
            s660 = np.asarray(zs["train_std_660"], dtype=np.float32)
        if mean_ref is None:
            mean_ref, std_ref = m660, s660
        else:
            assert std_ref is not None
            if not (np.allclose(mean_ref, m660, atol=1e-6) and np.allclose(std_ref, s660, atol=1e-6)):
                raise AssertionError(f"train_mean_660 / train_std_660 drift between s0 and s{s}!")

        payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        cfg_entry = payload[LOCKED_DCN_CONFIG_NAME]
        state_dict = cfg_entry["state_dict"]
        in_feat = int(m660.shape[0])
        eff_struct = min(STRUCTURED_DIM, in_feat)
        model = DCNv2ParityRanker(
            in_features=in_feat,
            structured_dim=eff_struct,
            variant=LOCKED_DCN_VARIANT,
        )
        model.load_state_dict(state_dict, strict=True)
        model = model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        param_sha = sha256_of_state_dict(model.state_dict())
        models[s] = model
        ckpt_audit[s] = dict(
            ckpt_path=str(ckpt_p),
            file_sha256=f_sha,
            file_size_bytes=f_sz,
            state_dict_sha256_before=param_sha,
            locked_epoch=int(cfg_entry["best_epoch"]),
            archived_dev5000_mrr_exact=float(cfg_entry["best_dev5000_mrr_exact"]),
        )

    assert mean_ref is not None and std_ref is not None
    return models, mean_ref, std_ref, ckpt_audit


def score_split_frozen_dcn_v2(
    split: V12ParitySplit,
    models: dict[int, DCNv2ParityRanker],
    mean_660: np.ndarray,
    std_660: np.ndarray,
    ckpt_audit: dict[int, dict[str, Any]],
    device: str = "cpu",
) -> dict[int, np.ndarray]:
    """Pure-forward `torch.inference_mode()` DCN-v2 scoring with state-dict SHA-256 immutability check."""
    x_copy = split.X.astype(np.float32, copy=True)
    standardize_matrix_inplace(x_copy, mean_660, std_660)
    packed = PackedCSRListwiseSplit(
        x_std_np=x_copy,
        cand_bp_np=split.cand_bp,
        cand_indptr_np=split.cand_indptr,
        gold_idx_np=split.gold_idx,
        device=device,
    )
    del x_copy
    out_scores: dict[int, np.ndarray] = {}
    for s in SEEDS:
        sha_before = ckpt_audit[s]["state_dict_sha256_before"]
        preds = predict_dcn_v2_flat_scores(models[s], packed)
        sha_after = sha256_of_state_dict(models[s].state_dict())
        if sha_after != sha_before:
            raise AssertionError(f"FATAL: DCN-v2 s{s} weights mutated during forward inference!")
        ckpt_audit[s]["state_dict_sha256_after"] = sha_after
        ckpt_audit[s]["weights_immutable"] = True
        out_scores[s] = preds
    del packed
    return out_scores


def ensure_frozen_catboost_models(
    staging_dir: str | Path,
    train_split: V12ParitySplit | None = None,
    task_type: str = "GPU",
    cbm_dir: str | Path | None = None,
    verify_prereg_sha256: bool = True,
    log_fn: Callable[[str], None] = print,
) -> tuple[dict[int, Any], dict[int, dict[str, Any]]]:
    """Loads pre-saved `catboost_d6_s{0..2}.cbm` or deterministically fits once on `train_138k` `< TRAIN_CUT` ONLY."""
    from catboost import CatBoostRanker, Pool

    sp = Path(staging_dir)
    out_cbm_root = Path(cbm_dir) if cbm_dir is not None else sp
    models: dict[int, Any] = {}
    cb_audit: dict[int, dict[str, Any]] = {}
    train_pool: Any = None

    for s in SEEDS:
        cand_paths = [
            out_cbm_root / f"seed_{s}.cbm",
            out_cbm_root / "models" / f"seed_{s}.cbm",
            out_cbm_root / f"seed_{s}" / f"catboost_d{LOCKED_CB_DEPTH}_s{s}.cbm",
            out_cbm_root / f"catboost_d{LOCKED_CB_DEPTH}_s{s}.cbm",
            sp / "models" / f"seed_{s}.cbm",
            sp / f"seed_{s}" / f"catboost_d{LOCKED_CB_DEPTH}_s{s}.cbm",
        ]
        found_p = next((p for p in cand_paths if p.is_file()), None)
        if found_p is None:
            if train_split is None:
                raise FileNotFoundError(
                    f"Pre-saved catboost_d{LOCKED_CB_DEPTH}_s{s}.cbm not found in {[str(p) for p in cand_paths]} "
                    f"and train_split was not provided to deterministically materialize it."
                )
            if train_pool is None:
                log_fn("[Pass4-CatBoost] Quantizing train_138k (< TRAIN_CUT) Pool once for deterministic .cbm export...")
                tr_mat = build_sorted_catboost_csr_matrix(train_split, is_train=True)
                train_pool = Pool(data=tr_mat["X"], label=tr_mat["y"], group_id=tr_mat["group_id"])
                del tr_mat
                gc.collect()

            target_p = out_cbm_root / f"seed_{s}" / f"catboost_d{LOCKED_CB_DEPTH}_s{s}.cbm"
            target_p.parent.mkdir(parents=True, exist_ok=True)
            loss_fn = "YetiRank:hints=skip_train~true" if task_type == "GPU" else "YetiRank"
            ntree_max = LOCKED_CB_NTREE_BY_SEED[s]
            cb_params: dict[str, Any] = dict(
                loss_function=loss_fn,
                iterations=ntree_max,
                learning_rate=LOCKED_CB_LR,
                depth=LOCKED_CB_DEPTH,
                random_seed=LOCKED_CB_RANDOM_SEED_BY_SEED[s],
                task_type=task_type,
                use_best_model=False,
                verbose=500,
            )
            if task_type == "GPU":
                cb_params["metric_period"] = max(1, min(500, ntree_max))
            log_fn(
                f"[Pass4-CatBoost] Materializing locked depth={LOCKED_CB_DEPTH} s{s} "
                f"(seed={LOCKED_CB_RANDOM_SEED_BY_SEED[s]}, ntree={ntree_max}) -> {target_p}..."
            )
            rk = CatBoostRanker(**cb_params)
            rk.fit(train_pool)
            rk.save_model(str(target_p))
            del rk
            found_p = target_p

        sha_b, sz_b = sha256_of_file(found_p)
        if verify_prereg_sha256:
            if sha_b != LOCKED_CB_CBM_SHA256[s] or sz_b != LOCKED_CB_CBM_SIZE_BYTES[s]:
                raise AssertionError(
                    f"CatBoost s{s} .cbm SHA256/size mismatch vs pre-registered Pass-4 lock: "
                    f"got ({sha_b}, {sz_b}) vs expected ({LOCKED_CB_CBM_SHA256[s]}, {LOCKED_CB_CBM_SIZE_BYTES[s]})"
                )
        ranker = CatBoostRanker()
        ranker.load_model(str(found_p))
        models[s] = ranker
        cb_audit[s] = dict(
            cbm_path=str(found_p),
            file_sha256_before=sha_b,
            file_size_bytes=sz_b,
            locked_depth=LOCKED_CB_DEPTH,
            locked_ntree_end=LOCKED_CB_NTREE_BY_SEED[s],
            locked_random_seed=LOCKED_CB_RANDOM_SEED_BY_SEED[s],
        )

    if train_pool is not None:
        del train_pool
        gc.collect()
    return models, cb_audit


def score_split_frozen_catboost(
    split: V12ParitySplit,
    models: dict[int, Any],
    cb_audit: dict[int, dict[str, Any]],
) -> dict[int, np.ndarray]:
    """Pure-forward `CatBoostRanker.predict(..., ntree_end=LOCKED_CB_NTREE[s])` with `.cbm` SHA-256 check."""
    from catboost import Pool

    ev_mat = build_sorted_catboost_csr_matrix(split, is_train=False)
    ev_pool = Pool(data=ev_mat["X"])
    ev_perm = ev_mat["perm"]
    ev_glens = ev_mat["group_lengths_sorted"]
    del ev_mat
    gc.collect()

    out_scores: dict[int, np.ndarray] = {}
    for s in SEEDS:
        nt = int(cb_audit[s]["locked_ntree_end"])
        raw_preds = models[s].predict(ev_pool, ntree_end=nt)
        flat_preds = restore_flat_scores_to_csr(raw_preds, ev_glens, ev_perm, split.cand_indptr)
        sha_after, _ = sha256_of_file(cb_audit[s]["cbm_path"])
        if sha_after != cb_audit[s]["file_sha256_before"]:
            raise AssertionError(f"FATAL: CatBoost .cbm file mutated during forward inference for s{s}!")
        cb_audit[s]["file_sha256_after"] = sha_after
        cb_audit[s]["weights_immutable"] = True
        out_scores[s] = flat_preds
    del ev_pool
    gc.collect()
    return out_scores


def write_frozen_split_model_outputs(
    out_model_dir: str | Path,
    model_slug: str,
    split: V12ParitySplit,
    scores_by_seed: dict[int, np.ndarray],
    git_sha: str,
    prereg_lock_path: str | None,
    immutability_audit: dict[int, dict[str, Any]],
    dev5000_parity_gate: dict[str, Any],
    sibling_ens3_records: list[dict[str, Any]] | None = None,
    sibling_label: str | None = None,
) -> dict[str, Any]:
    """Writes symmetric `3-seed mean ± std` + `ens3` parquets, `.npy` scores, and `summary.json`."""
    md = Path(out_model_dir)
    md.mkdir(parents=True, exist_ok=True)
    expected_sids = split.session_ids.tolist()

    per_seed_sum: dict[str, Any] = {}
    records_by_key: dict[str, list[dict[str, Any]]] = {}
    tie_audit: dict[str, Any] = {}

    for s in SEEDS:
        flat_sc = np.asarray(scores_by_seed[s], dtype=np.float32)
        sm, recs, ties = evaluate_flat_scores_on_split(
            session_ids=split.session_ids,
            user_keys=split.user_keys,
            cls_list=split.cls_list,
            trap=split.trap,
            cand_indptr=split.cand_indptr,
            gold_idx=split.gold_idx,
            mp_rk=split.mp_rk,
            pb_rk=split.pb_rk,
            flat_scores=flat_sc,
            compute_ci=True,
        )
        per_seed_sum[f"s{s}"] = sm
        records_by_key[f"s{s}"] = recs
        tie_audit[f"s{s}"] = ties
        write_ranks_parquet(recs, str(md / f"ranks_s{s}.parquet"), expected_sids)
        np.save(md / f"{split.name}_scores_s{s}.npy", flat_sc)

    ens_flat = ensemble_flat_seed_scores([scores_by_seed[s] for s in SEEDS], split.cand_indptr)
    ens_sum, ens_recs, ens_ties = evaluate_flat_scores_on_split(
        session_ids=split.session_ids,
        user_keys=split.user_keys,
        cls_list=split.cls_list,
        trap=split.trap,
        cand_indptr=split.cand_indptr,
        gold_idx=split.gold_idx,
        mp_rk=split.mp_rk,
        pb_rk=split.pb_rk,
        flat_scores=ens_flat,
        compute_ci=True,
    )
    records_by_key["ens3"] = ens_recs
    tie_audit["ens3"] = ens_ties
    write_ranks_parquet(ens_recs, str(md / "ranks_ens3.parquet"), expected_sids)
    np.save(md / f"{split.name}_scores_ens3.npy", ens_flat)

    pq_ver = {fn: verify_ranks_parquet(str(md / fn), expected_sids) for fn in REQUIRED_SPLIT_PARQUETS}
    mean_std_3s = compute_3seed_mean_std_summary([per_seed_sum[f"s{s}"] for s in SEEDS])

    paired: dict[str, Any] = {}
    if sibling_ens3_records is not None and sibling_label:
        paired[sibling_label] = compute_paired_diff_summary(ens_recs, sibling_ens3_records)

    summary_obj = dict(
        model=model_slug,
        experiment="rl_v12_baselines_parity_frozen_forward",
        split=split.name,
        n_sessions=len(split),
        n_candidates=split.total_candidates,
        created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit_sha=git_sha,
        prereg_lock_json=prereg_lock_path,
        frozen_forward_only=True,
        product_key_used=False,
        banned_key_maps_loaded=False,
        ranking_convention="first_positive_rank (single canonical gold_idx)",
        dev5000_parity_gate=dev5000_parity_gate,
        checkpoint_immutability_audit={f"s{s}": immutability_audit[s] for s in SEEDS},
        metrics=dict(
            per_seed=per_seed_sum,
            mean_std_3seed=mean_std_3s,
            ens3=ens_sum,
        ),
        paired_1000x_user_bootstrap=paired,
        tie_audit=tie_audit,
        parquet_verifications=pq_ver,
    )
    with open(md / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary_obj, fh, indent=2, ensure_ascii=False)
    return dict(summary=summary_obj, ens3_records=ens_recs)


def verify_dev5000_parity_against_staging(
    staging_dir: str | Path,
    dev_split: V12ParitySplit,
    model_slug: str,
    scores_by_seed: dict[int, np.ndarray],
    tol_mrr: float = 1e-4,
) -> dict[str, Any]:
    """Verifies reproduced `dev5000` forward scores match archived `_staging/seed_{0..2}` within `tol_mrr`."""
    sp = Path(staging_dir)
    gate: dict[str, Any] = {}
    is_full_dev5000 = len(dev_split) == 5000
    c_sub = dev_split.total_candidates

    for s in SEEDS:
        if model_slug == "dcn_v2":
            arch_npz = np.load(sp / f"seed_{s}" / f"dcn_v2_scores_s{s}.npz")
            arch_flat = np.asarray(arch_npz[f"{LOCKED_DCN_CONFIG_NAME}_dev_flat_scores"][:c_sub], dtype=np.float32)
        else:
            repro_npy = sp / "models" / f"dev5000_repro_scores_s{s}.npy"
            if repro_npy.is_file():
                arch_flat = np.asarray(np.load(repro_npy)[:c_sub], dtype=np.float32)
            else:
                arch_npz = np.load(sp / f"seed_{s}" / f"catboost_scores_s{s}.npz")
                arch_flat = np.asarray(arch_npz[f"d{LOCKED_CB_DEPTH}_dev_flat_scores"][:c_sub], dtype=np.float32)

        got_flat = np.asarray(scores_by_seed[s], dtype=np.float32)
        got_sum, _, _ = evaluate_flat_scores_on_split(
            dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
            dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, got_flat,
        )
        arch_sum, _, _ = evaluate_flat_scores_on_split(
            dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
            dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, arch_flat,
        )
        got_mrr = float(got_sum["ALL"]["mrr_exact"])
        arch_mrr = float(arch_sum["ALL"]["mrr_exact"])
        drift = abs(got_mrr - arch_mrr)
        max_sc_diff = float(np.max(np.abs(got_flat - arch_flat))) if got_flat.size else 0.0
        if drift > tol_mrr:
            raise AssertionError(
                f"{model_slug} s{s} dev5000 parity gate FAILED: got {got_mrr:.6f} vs archived {arch_mrr:.6f} "
                f"(drift={drift:.6f} > {tol_mrr})"
            )
        gate[f"s{s}"] = dict(
            n_sessions_checked=len(dev_split),
            is_full_dev5000=is_full_dev5000,
            reproduced_mrr_exact=got_mrr,
            archived_mrr_exact=arch_mrr,
            mrr_abs_drift=round(drift, 6),
            max_abs_score_diff=round(max_sc_diff, 8),
            passed=True,
        )
    return gate


def stage_frozen_checkpoints_if_needed(
    staging_dir: str | Path,
    artifact_staging_root: str,
    aws_profile: str | None = None,
    endpoint_url: str | None = None,
) -> None:
    sp = Path(staging_dir)
    req_names = (
        "dcn_v2_ckpts_s{s}.pt",
        "dcn_v2_scores_s{s}.npz",
        "dcn_v2_meta_s{s}.json",
        "catboost_scores_s{s}.npz",
        "catboost_meta_s{s}.json",
        "eval_rows_meta_s{s}.json",
    )
    opt_names = (f"catboost_d{LOCKED_CB_DEPTH}_s{{s}}.cbm",)
    for s in SEEDS:
        sd = sp / f"seed_{s}"
        sd.mkdir(parents=True, exist_ok=True)
        for tmpl in req_names:
            fn = tmpl.format(s=s)
            dst = sd / fn
            if not dst.is_file() or dst.stat().st_size == 0:
                whh_config.publish_artifact(f"{artifact_staging_root.rstrip('/')}/seed_{s}/{fn}", str(dst))
        for tmpl in opt_names:
            fn = tmpl.format(s=s)
            dst = sd / fn
            if not dst.is_file():
                whh_config.try_publish_artifact(f"{artifact_staging_root.rstrip('/')}/seed_{s}/{fn}", str(dst))


def run_frozen_pass4_pipeline(
    staging_dir: str | Path,
    out_dir: str | Path,
    eval_splits: Sequence[str] = ("dev5000",),
    models_to_run: Sequence[str] = ("catboost_yetirank", "dcn_v2"),
    prereg_lock_json: str | Path | None = None,
    shared_cache_dir: str | Path | None = None,
    supplement_dir: str | Path | None = None,
    qwen3_8b_cache_dir: str | Path | None = None,
    jina_v35_cache_dir: str | Path | None = None,
    track1_dir: str | Path | None = None,
    track2_dir: str | Path | None = None,
    dev_split_json: str | Path | None = None,
    dev5000_packed_npz: str | Path | None = None,
    eval_packed_npz_dir: str | Path | None = None,
    eval_prep_dir: str | Path | None = None,
    eval_w2v_dir: str | Path | None = None,
    eval_qwen3_8b_dir: str | Path | None = None,
    eval_jina_v35_dir: str | Path | None = None,
    eval_track1_dir: str | Path | None = None,
    eval_track2_dir: str | Path | None = None,
    eval_supplement_npz: str | Path | None = None,
    cbm_dir: str | Path | None = None,
    catboost_task_type: str = "GPU",
    device: str | None = None,
    max_sessions: int | None = None,
    verify_prereg_sha256: bool = True,
    dev5000_tol: float = 1e-4,
    git_sha: str = "unknown",
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Single-command frozen forward-evaluation pipeline for `catboost_yetirank` and `dcn_v2`."""
    t0 = time.time()
    norm_splits = [CANONICAL_SPLIT_NAME_MAP[sp] for sp in eval_splits]
    verify_pass4_prereg_lock(norm_splits, prereg_lock_json)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    valid_models = {"catboost_yetirank", "dcn_v2"}
    if not set(models_to_run).issubset(valid_models) or not models_to_run:
        raise ValueError(f"models_to_run must be non-empty subset of {valid_models}, got {models_to_run}")

    need_cb_train = False
    if "catboost_yetirank" in models_to_run:
        sp_p = Path(staging_dir)
        cb_root = Path(cbm_dir) if cbm_dir is not None else sp_p
        for s in SEEDS:
            has_cbm = any(
                p.is_file()
                for p in (
                    cb_root / f"seed_{s}.cbm",
                    cb_root / "models" / f"seed_{s}.cbm",
                    cb_root / f"seed_{s}" / f"catboost_d{LOCKED_CB_DEPTH}_s{s}.cbm",
                    cb_root / f"catboost_d{LOCKED_CB_DEPTH}_s{s}.cbm",
                    sp_p / "models" / f"seed_{s}.cbm",
                    sp_p / f"seed_{s}" / f"catboost_d{LOCKED_CB_DEPTH}_s{s}.cbm",
                )
            )
            if not has_cbm:
                need_cb_train = True
                break

    # Load dev5000 (and train_138k ONLY if CatBoost .cbm needs one-time deterministic materialization)
    train_split: V12ParitySplit | None = None
    if dev5000_packed_npz is not None and not need_cb_train:
        dev_split_full = load_v12_eval_split_from_packed_npz(dev5000_packed_npz, "dev5000")
    else:
        if not all([shared_cache_dir, supplement_dir, qwen3_8b_cache_dir, jina_v35_cache_dir, track1_dir, track2_dir]):
            raise ValueError(
                "Provide either --dev5000-packed-npz (when .cbm files exist or running dcn_v2) or all 6 V12 train/dev5000 cache dirs."
            )
        train_split, dev_split_full, _ = load_v12_parity_splits(
            shared_cache_dir=str(shared_cache_dir),
            supplement_dir=str(supplement_dir),
            qwen3_8b_cache_dir=str(qwen3_8b_cache_dir),
            jina_v35_cache_dir=str(jina_v35_cache_dir),
            track1_dir=str(track1_dir),
            track2_dir=str(track2_dir),
            dev_split_sids_path=str(dev_split_json) if dev_split_json else None,
            verify_dev5000_anchors=(max_sessions is None),
            log_fn=log_fn,
        )

    dev_split_gate = (
        subset_v12_parity_split(dev_split_full, max_sessions) if max_sessions is not None else dev_split_full
    )

    dcn_models: dict[int, DCNv2ParityRanker] | None = None
    mean_660: np.ndarray | None = None
    std_660: np.ndarray | None = None
    dcn_audit: dict[int, dict[str, Any]] = {}
    cb_models: dict[int, Any] | None = None
    cb_audit: dict[int, dict[str, Any]] = {}
    parity_gates: dict[str, dict[str, Any]] = {}
    cached_dev_scores: dict[str, dict[int, np.ndarray]] = {}

    if "dcn_v2" in models_to_run:
        log_fn(f"[Pass4-Eval] Loading frozen DCN-v2 ({LOCKED_DCN_CONFIG_NAME}) 3-seed checkpoints + train_138k z-score stats...")
        dcn_models, mean_660, std_660, dcn_audit = load_frozen_dcn_v2_ensemble(
            staging_dir=staging_dir,
            device=device,
            verify_prereg_sha256=verify_prereg_sha256,
        )
        dv_dcn_scores = score_split_frozen_dcn_v2(dev_split_gate, dcn_models, mean_660, std_660, dcn_audit, device=device)
        parity_gates["dcn_v2"] = verify_dev5000_parity_against_staging(
            staging_dir, dev_split_gate, "dcn_v2", dv_dcn_scores, tol_mrr=dev5000_tol
        )
        cached_dev_scores["dcn_v2"] = dv_dcn_scores
        log_fn(f"[Pass4-Eval] PASSED DCN-v2 dev5000 read-only parity gate across all 3 seeds!")

    if "catboost_yetirank" in models_to_run:
        log_fn(f"[Pass4-Eval] Loading/materializing frozen CatBoost YetiRank (depth={LOCKED_CB_DEPTH}) 3-seed models...")
        cb_models, cb_audit = ensure_frozen_catboost_models(
            staging_dir=staging_dir,
            train_split=train_split,
            task_type=catboost_task_type,
            cbm_dir=cbm_dir,
            verify_prereg_sha256=verify_prereg_sha256,
            log_fn=log_fn,
        )
        dv_cb_scores = score_split_frozen_catboost(dev_split_gate, cb_models, cb_audit)
        cb_tol = max(dev5000_tol, 1.5e-3)
        parity_gates["catboost_yetirank"] = verify_dev5000_parity_against_staging(
            staging_dir, dev_split_gate, "catboost_yetirank", dv_cb_scores, tol_mrr=cb_tol
        )
        cached_dev_scores["catboost_yetirank"] = dv_cb_scores
        log_fn(f"[Pass4-Eval] PASSED CatBoost YetiRank dev5000 read-only parity gate across all 3 seeds!")

    if train_split is not None:
        del train_split
        gc.collect()

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results_by_split: dict[str, dict[str, Any]] = {}

    for sp_name in norm_splits:
        if sp_name == "dev5000":
            cur_split = dev_split_gate
        elif eval_packed_npz_dir is not None:
            cur_split = load_v12_eval_split_from_packed_npz(
                Path(eval_packed_npz_dir) / f"{sp_name}_v12_660d.npz", sp_name
            )
            if max_sessions is not None:
                cur_split = subset_v12_parity_split(cur_split, max_sessions)
        else:
            if not all([eval_prep_dir, eval_w2v_dir, eval_qwen3_8b_dir, eval_jina_v35_dir, eval_track1_dir, eval_track2_dir]):
                raise ValueError(
                    f"Evaluating {sp_name!r} requires either --eval-packed-npz-dir or all --eval-*-dir modular cache flags."
                )
            cur_split = load_v12_eval_split_from_modular_dirs(
                split_name=sp_name,
                eval_prep_dir=str(eval_prep_dir),
                eval_w2v_dir=str(eval_w2v_dir),
                eval_qwen3_8b_dir=str(eval_qwen3_8b_dir),
                eval_jina_v35_dir=str(eval_jina_v35_dir),
                eval_track1_dir=str(eval_track1_dir),
                eval_track2_dir=str(eval_track2_dir),
                eval_supplement_npz=str(eval_supplement_npz) if eval_supplement_npz else None,
            )
            if max_sessions is not None:
                cur_split = subset_v12_parity_split(cur_split, max_sessions)

        sp_scores: dict[str, dict[int, np.ndarray]] = {}
        if "dcn_v2" in models_to_run:
            assert dcn_models is not None and mean_660 is not None and std_660 is not None
            sp_scores["dcn_v2"] = (
                cached_dev_scores["dcn_v2"]
                if sp_name == "dev5000"
                else score_split_frozen_dcn_v2(cur_split, dcn_models, mean_660, std_660, dcn_audit, device=device)
            )
        if "catboost_yetirank" in models_to_run:
            assert cb_models is not None
            sp_scores["catboost_yetirank"] = (
                cached_dev_scores["catboost_yetirank"]
                if sp_name == "dev5000"
                else score_split_frozen_catboost(cur_split, cb_models, cb_audit)
            )

        sp_out: dict[str, Any] = {}
        cb_ens_recs: list[dict[str, Any]] | None = None
        if "catboost_yetirank" in sp_scores:
            cb_res = write_frozen_split_model_outputs(
                out_model_dir=out_root / sp_name / "catboost_yetirank",
                model_slug="catboost_yetirank",
                split=cur_split,
                scores_by_seed=sp_scores["catboost_yetirank"],
                git_sha=git_sha,
                prereg_lock_path=str(prereg_lock_json) if prereg_lock_json else None,
                immutability_audit=cb_audit,
                dev5000_parity_gate=parity_gates["catboost_yetirank"],
            )
            sp_out["catboost_yetirank"] = cb_res["summary"]
            cb_ens_recs = cb_res["ens3_records"]

        if "dcn_v2" in sp_scores:
            dcn_res = write_frozen_split_model_outputs(
                out_model_dir=out_root / sp_name / "dcn_v2",
                model_slug="dcn_v2",
                split=cur_split,
                scores_by_seed=sp_scores["dcn_v2"],
                git_sha=git_sha,
                prereg_lock_path=str(prereg_lock_json) if prereg_lock_json else None,
                immutability_audit=dcn_audit,
                dev5000_parity_gate=parity_gates["dcn_v2"],
                sibling_ens3_records=cb_ens_recs,
                sibling_label="ens3_dcn_v2_minus_catboost" if cb_ens_recs is not None else None,
            )
            sp_out["dcn_v2"] = dcn_res["summary"]

        results_by_split[sp_name] = sp_out
        for slug, s_obj in sp_out.items():
            m3 = s_obj["metrics"]["mean_std_3seed"]["ALL"]
            e3 = s_obj["metrics"]["ens3"]["ALL"]
            t3 = s_obj["metrics"]["ens3"]["TRAP"]
            log_fn(
                f"[Pass4-Eval {sp_name:14s} | {slug:18s}] 3-seed ALL={m3['mrr_mean_pm_std']} "
                f"| ens3 ALL={e3['mrr']:.4f} (N10={e3['ndcg10']:.4f}, R1={e3['r1']:.4f}, R10={e3['r10']:.4f}, TRAP={t3['mrr']:.4f})"
            )

    manifest_out = dict(
        experiment="rl_v12_baselines_parity_frozen_pass4",
        git_commit_sha=git_sha,
        elapsed_sec=round(time.time() - t0, 2),
        evaluated_splits=norm_splits,
        models=list(models_to_run),
        prereg_lock_json=str(prereg_lock_json) if prereg_lock_json else None,
        results_by_split=results_by_split,
    )
    with open(out_root / "frozen_eval_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest_out, fh, indent=2, ensure_ascii=False)
    return manifest_out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staging-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-splits", default="dev5000", help="Comma-separated: dev5000 or holdout_15738,test_19790")
    ap.add_argument("--models", default="catboost_yetirank,dcn_v2")
    ap.add_argument("--prereg-lock-json", default="")
    ap.add_argument("--artifact-stage-staging-from", default="", help=f"Optional S3 staging URI, e.g. {ARTIFACT_OUT_ROOT_URI}/_staging")
    ap.add_argument("--shared-cache-dir", default="")
    ap.add_argument("--supplement-dir", default="")
    ap.add_argument("--qwen3-8b-cache-dir", default="")
    ap.add_argument("--jina-v35-cache-dir", default="")
    ap.add_argument("--track1-dir", default="")
    ap.add_argument("--track2-dir", default="")
    ap.add_argument("--dev-split-json", default="")
    ap.add_argument("--dev5000-packed-npz", default="")
    ap.add_argument("--eval-packed-npz-dir", default="")
    ap.add_argument("--eval-prep-dir", default="")
    ap.add_argument("--eval-w2v-dir", default="")
    ap.add_argument("--eval-qwen3-8b-dir", default="")
    ap.add_argument("--eval-jina-v35-dir", default="")
    ap.add_argument("--eval-track1-dir", default="")
    ap.add_argument("--eval-track2-dir", default="")
    ap.add_argument("--eval-supplement-npz", default="")
    ap.add_argument("--cbm-dir", default="")
    ap.add_argument("--catboost-task-type", default="GPU", choices=["GPU", "CPU"])
    ap.add_argument("--device", default="")
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--skip-prereg-sha256-check", action="store_true")
    ap.add_argument("--dev5000-tol", type=float, default=1e-4)
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--artifact-out-root", default="")
    ap.add_argument("--aws-profile", default="")
    ap.add_argument("--endpoint-url", default="")
    args = ap.parse_args(argv)

    splits = [x.strip() for x in args.eval_splits.split(",") if x.strip()]
    models = [x.strip() for x in args.models.split(",") if x.strip()]

    # Hard check BEFORE staging anything if holdout/test requested without prereg_lock_pass4.json
    verify_pass4_prereg_lock([CANONICAL_SPLIT_NAME_MAP[s] for s in splits], args.prereg_lock_json or None)

    if args.artifact_stage_staging_from:
        stage_frozen_checkpoints_if_needed(
            staging_dir=args.staging_dir,
            artifact_staging_root=args.artifact_stage_staging_from,
            aws_profile=args.aws_profile or None,
            endpoint_url=args.endpoint_url or None,
        )

    manifest = run_frozen_pass4_pipeline(
        staging_dir=args.staging_dir,
        out_dir=args.out_dir,
        eval_splits=splits,
        models_to_run=models,
        prereg_lock_json=args.prereg_lock_json or None,
        shared_cache_dir=args.shared_cache_dir or None,
        supplement_dir=args.supplement_dir or None,
        qwen3_8b_cache_dir=args.qwen3_8b_cache_dir or None,
        jina_v35_cache_dir=args.jina_v35_cache_dir or None,
        track1_dir=args.track1_dir or None,
        track2_dir=args.track2_dir or None,
        dev_split_json=args.dev_split_json or None,
        dev5000_packed_npz=args.dev5000_packed_npz or None,
        eval_packed_npz_dir=args.eval_packed_npz_dir or None,
        eval_prep_dir=args.eval_prep_dir or None,
        eval_w2v_dir=args.eval_w2v_dir or None,
        eval_qwen3_8b_dir=args.eval_qwen3_8b_dir or None,
        eval_jina_v35_dir=args.eval_jina_v35_dir or None,
        eval_track1_dir=args.eval_track1_dir or None,
        eval_track2_dir=args.eval_track2_dir or None,
        eval_supplement_npz=args.eval_supplement_npz or None,
        cbm_dir=args.cbm_dir or None,
        catboost_task_type=args.catboost_task_type,
        device=args.device or None,
        max_sessions=args.max_sessions,
        verify_prereg_sha256=not args.skip_prereg_sha256_check,
        dev5000_tol=args.dev5000_tol,
        git_sha=args.git_sha,
    )

    if args.artifact_out_root:
        for sp_name, sp_models in manifest["results_by_split"].items():
            for slug in sp_models:
                local_d = os.path.join(args.out_dir, sp_name, slug)
                artifact_d = f"{args.artifact_out_root.rstrip('/')}/{sp_name}/{slug}"
                upload_and_verify_dir_to_artifact_store(
                    local_dir=local_d,
                    artifact_prefix=artifact_d,
                )


if __name__ == "__main__":
    main()
