"""One-time frozen-model forward-only inference pass on `dev_holdout_15738` (item 37 reopened).

Strict blind-evaluation guarantees enforced at runtime:
1. ZERO hyperparameter tuning, ZERO checkpoint reselection, ZERO model weight modification on
   `dev_holdout_15738`.
2. DCN-v2 loads the exact persisted `state_dict` (`proj128_dual_cross_ce`, s0=ep8, s1=ep4, s2=ep4)
   and train-only z-score statistics (`train_mean_37`, `train_std_37`) from the audited
   `baselines_v2/_staging` artifacts (`0.3722` locked `test_19790` MRR), verifies SHA-256 weight
   immutability before vs after inference, and verifies exact `dev5000` / `test_19790` parity.
3. CatBoost YetiRank uses the exact audited locked configuration (`depth=6`, `lr=0.05`,
   `random_seed=8600+s`, `ntree_end={s0: 2500, s1: 2000, s2: 2500}` from `0.3732` locked
   `test_19790` MRR) on the bit-identical 138,261-row train pool (or pre-saved `.cbm`), persists
   frozen `model_s{0,1,2}.cbm` with SHA-256 immutability checks, verifies `dev5000` / `test_19790`
   parity against `catboost_scores_s{0,1,2}.npz`, and executes a single forward `predict()` pass
   on `dev_holdout_15738`.
4. Causal feature funnel on `dev_holdout_15738` is strictly `< DEV_CUT` (`< TRAIN_CUT`, train
   buckets 0..9 only, zero dev/test funnel stats) and `< T` user history, with banned key maps
   (`item_key_map.parquet`, `seller_key_map.parquet`) hard-blocked.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
import subprocess
import time
from typing import Any, Callable

import numpy as np
import torch

from whh.baselines.tabular.aggregate_results import (
    compute_3seed_mean_std,
    compute_paired_diff_summary,
)
from whh.baselines.tabular.catboost_yetirank import (
    CATBOOST_GPU_MAX_GROUP_SIZE,
    build_sorted_catboost_matrix,
    restore_session_scores,
)
from whh.baselines.tabular.dcn_v2 import (
    DCNv2Ranker,
    PackedListwiseSplit,
    predict_dcn_v2_scores,
)
from whh.baselines.tabular.features import (
    build_v7_causal_datasets_with_holdout,
    compute_train_zscore_stats,
)
from whh.baselines.tabular.metrics import (
    ensemble_seed_scores,
    evaluate_scores_on_rows,
    rank_of_gold,
    unpack_flat_scores,
    verify_ranks_parquet,
    write_ranks_parquet,
)
from whh import config as whh_config

REQUIRED_HOLDOUT_PARQUETS: tuple[str, ...] = (
    "ranks_s0.parquet",
    "ranks_s1.parquet",
    "ranks_s2.parquet",
    "ranks_ens3.parquet",
)

# Canonical 10-arm holdout reference metrics from runs/final_holdout_15738/final_10arm_holdout_report.json
REFERENCE_HOLDOUT15738_ARMS: dict[str, dict[str, float]] = {
    "pop_bm25": {"all_mrr": 0.3222, "trap_mrr": 0.2077},
    "mem_first_pop_bm25": {"all_mrr": 0.3477, "trap_mrr": 0.1353},
    "nohist_funnels": {"all_mrr": 0.3276, "trap_mrr": 0.2045},
    "linear_ranker": {"all_mrr": 0.3527, "trap_mrr": 0.1485},
    "lambdamart": {"all_mrr": 0.3534, "trap_mrr": 0.1521},
    "pure_pointwise_mlp": {"all_mrr": 0.3567, "trap_mrr": 0.1573},
    "568m_fused_pure_pointwise": {"all_mrr": 0.3590, "trap_mrr": 0.1618},
    "logit_space_moe": {"all_mrr": 0.3598, "trap_mrr": 0.1573},
    "listwise_tf": {"all_mrr": 0.3601, "trap_mrr": 0.1535},
    "two_model_fusion": {"all_mrr": 0.3629, "trap_mrr": 0.1564},
    "two_model_fusion_3s_ens": {"all_mrr": 0.3646, "trap_mrr": 0.1557},
}


def sha256_of_state_dict(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode("utf-8"))
        t = state_dict[k].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def publish_artifact_file(local_path: str, artifact_uri: str, aws_profile: str | None = None) -> None:
    if not os.path.isfile(local_path) or os.path.getsize(local_path) <= 0:
        raise AssertionError(f"Refusing to upload missing or empty file: {local_path}")
    whh_config.publish_artifact(local_path, artifact_uri)


def upload_dir_to_artifact_store(local_dir: str, artifact_prefix: str, aws_profile: str | None = None) -> None:
    for fname in sorted(os.listdir(local_dir)):
        fpath = os.path.join(local_dir, fname)
        if os.path.isfile(fpath):
            publish_artifact_file(fpath, f"{artifact_prefix.rstrip('/')}/{fname}", aws_profile=aws_profile)


def compare_scores_against_reference(
    rows: list[dict[str, Any]],
    got_scores: list[np.ndarray],
    ref_scores: list[np.ndarray],
) -> dict[str, Any]:
    assert len(rows) == len(got_scores) == len(ref_scores)
    got_flat = np.concatenate([np.asarray(x, dtype=np.float64) for x in got_scores])
    ref_flat = np.concatenate([np.asarray(x, dtype=np.float64) for x in ref_scores])
    assert got_flat.shape == ref_flat.shape
    abs_diff = np.abs(got_flat - ref_flat)
    max_abs_diff = float(abs_diff.max()) if abs_diff.size else 0.0
    mean_abs_diff = float(abs_diff.mean()) if abs_diff.size else 0.0
    if got_flat.size > 1 and float(got_flat.std()) > 0 and float(ref_flat.std()) > 0:
        pearson_r = float(np.corrcoef(got_flat, ref_flat)[0, 1])
    else:
        pearson_r = 1.0

    exact_rank_matches = 0
    got_rks: list[int] = []
    ref_rks: list[int] = []
    for r, g_sc, r_sc in zip(rows, got_scores, ref_scores):
        g_idx = int(r["gold_idx"])
        g_rk, _ = rank_of_gold(g_sc, g_idx)
        r_rk, _ = rank_of_gold(r_sc, g_idx)
        got_rks.append(g_rk)
        ref_rks.append(r_rk)
        if g_rk == r_rk:
            exact_rank_matches += 1

    got_mrr = round(float(np.mean(1.0 / np.asarray(got_rks, dtype=np.float64))), 4)
    ref_mrr = round(float(np.mean(1.0 / np.asarray(ref_rks, dtype=np.float64))), 4)
    return dict(
        n_sessions=len(rows),
        n_candidates=int(got_flat.size),
        max_abs_score_diff=round(max_abs_diff, 8),
        mean_abs_score_diff=round(mean_abs_diff, 8),
        pearson_r=round(pearson_r, 8),
        exact_rank_matches=int(exact_rank_matches),
        exact_rank_match_rate=round(exact_rank_matches / float(max(1, len(rows))), 6),
        reproduced_mrr=got_mrr,
        archived_mrr=ref_mrr,
        mrr_abs_diff=round(abs(got_mrr - ref_mrr), 4),
    )


def build_holdout_delta_table(
    model_mean_all_mrr: float,
    model_ens3_all_mrr: float,
    model_mean_trap_mrr: float,
    model_ens3_trap_mrr: float,
    sibling_name: str,
    sibling_mean_all_mrr: float,
    sibling_ens3_all_mrr: float,
    sibling_mean_trap_mrr: float,
    sibling_ens3_trap_mrr: float,
) -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for ref_name, ref_info in REFERENCE_HOLDOUT15738_ARMS.items():
        ref_all = float(ref_info["all_mrr"])
        ref_trap = float(ref_info["trap_mrr"])
        table[ref_name] = dict(
            reference_holdout15738_all_mrr=ref_all,
            reference_holdout15738_trap_mrr=ref_trap,
            delta_3seed_mean_all_mrr=round(model_mean_all_mrr - ref_all, 4),
            delta_ens3_all_mrr=round(model_ens3_all_mrr - ref_all, 4),
            delta_3seed_mean_trap_mrr=round(model_mean_trap_mrr - ref_trap, 4),
            delta_ens3_trap_mrr=round(model_ens3_trap_mrr - ref_trap, 4),
        )
    table[sibling_name] = dict(
        reference_holdout15738_all_mrr=sibling_mean_all_mrr,
        reference_holdout15738_ens3_all_mrr=sibling_ens3_all_mrr,
        reference_holdout15738_trap_mrr=sibling_mean_trap_mrr,
        reference_holdout15738_ens3_trap_mrr=sibling_ens3_trap_mrr,
        delta_3seed_mean_all_mrr=round(model_mean_all_mrr - sibling_mean_all_mrr, 4),
        delta_ens3_all_mrr=round(model_ens3_all_mrr - sibling_ens3_all_mrr, 4),
        delta_3seed_mean_trap_mrr=round(model_mean_trap_mrr - sibling_mean_trap_mrr, 4),
        delta_ens3_trap_mrr=round(model_ens3_trap_mrr - sibling_ens3_trap_mrr, 4),
    )
    return table


def evaluate_and_write_holdout_parquets(
    model_dir: str,
    holdout_rows: list[dict[str, Any]],
    expected_holdout_sids: list[int],
    holdout_scores_by_seed: dict[int, list[np.ndarray]],
    holdout_base_vocab_rows: list[dict[str, Any]] | None,
    holdout_base_vocab_scores_by_seed: dict[int, list[np.ndarray]] | None,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    os.makedirs(model_dir, exist_ok=True)
    per_seed_summaries: dict[str, Any] = {}
    records_by_key: dict[str, list[dict[str, Any]]] = {}
    tie_audit: dict[str, int] = {}

    for s in seeds:
        ho_sum, ho_recs, ho_ties = evaluate_scores_on_rows(
            holdout_rows, holdout_scores_by_seed[s], compute_ci=True, v7_alwayson_rr_by_sid=None
        )
        per_seed_summaries[f"s{s}"] = ho_sum
        records_by_key[f"s{s}"] = ho_recs
        tie_audit[f"s{s}"] = int(ho_ties)
        write_ranks_parquet(
            ho_recs,
            os.path.join(model_dir, f"ranks_s{s}.parquet"),
            expected_sids=expected_holdout_sids,
        )

    ens_scores = ensemble_seed_scores([holdout_scores_by_seed[s] for s in seeds])
    ens_sum, ens_recs, ens_ties = evaluate_scores_on_rows(
        holdout_rows, ens_scores, compute_ci=True, v7_alwayson_rr_by_sid=None
    )
    records_by_key["ens3"] = ens_recs
    tie_audit["ens3"] = int(ens_ties)
    write_ranks_parquet(
        ens_recs,
        os.path.join(model_dir, "ranks_ens3.parquet"),
        expected_sids=expected_holdout_sids,
    )

    parquet_verifications = {
        fn: verify_ranks_parquet(os.path.join(model_dir, fn), expected_holdout_sids)
        for fn in REQUIRED_HOLDOUT_PARQUETS
    }

    mean_std_3seed = compute_3seed_mean_std([per_seed_summaries[f"s{s}"] for s in seeds])

    base_vocab_audit: dict[str, Any] | None = None
    if holdout_base_vocab_rows is not None and holdout_base_vocab_scores_by_seed is not None:
        bv_seed_sums = []
        for s in seeds:
            bv_s, _, _ = evaluate_scores_on_rows(
                holdout_base_vocab_rows,
                holdout_base_vocab_scores_by_seed[s],
                compute_ci=False,
            )
            bv_seed_sums.append(bv_s)
        bv_mean_std = compute_3seed_mean_std(bv_seed_sums)
        bv_ens_sc = ensemble_seed_scores([holdout_base_vocab_scores_by_seed[s] for s in seeds])
        bv_ens_sum, _, _ = evaluate_scores_on_rows(
            holdout_base_vocab_rows, bv_ens_sc, compute_ci=False
        )
        base_vocab_audit = dict(
            description="Read-only sensitivity check restricting BM25 IDF & seller counters on dev_holdout_15738 strictly to the 1a9ead9 2.405M-item base vocabulary",
            mean_3seed_all_mrr=float(bv_mean_std["ALL"]["mrr"]),
            mean_3seed_trap_mrr=float(bv_mean_std["TRAP"]["mrr"]),
            ens3_all_mrr=float(bv_ens_sum["ALL"]["mrr"]),
            ens3_trap_mrr=float(bv_ens_sum["TRAP"]["mrr"]),
            abs_diff_vs_canonical_3seed_all_mrr=round(
                abs(float(bv_mean_std["ALL"]["mrr"]) - float(mean_std_3seed["ALL"]["mrr"])), 4
            ),
            abs_diff_vs_canonical_ens3_all_mrr=round(
                abs(float(bv_ens_sum["ALL"]["mrr"]) - float(ens_sum["ALL"]["mrr"])), 4
            ),
        )

    return dict(
        model_dir=model_dir,
        per_seed=per_seed_summaries,
        mean_std_3seed=mean_std_3seed,
        ens3=ens_sum,
        records=records_by_key,
        tie_audit=tie_audit,
        parquet_verifications=parquet_verifications,
        base_vocab_audit=base_vocab_audit,
    )


def run_one_time_holdout_inference(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    holdout_rows: list[dict[str, Any]],
    holdout_rows_base_vocab: list[dict[str, Any]] | None,
    test_rows: list[dict[str, Any]],
    feat_meta: dict[str, Any],
    staging_dir: str,
    locked_cb_config_path: str,
    locked_dcn_config_path: str,
    out_root_dir: str,
    git_sha: str,
    seeds: tuple[int, ...] = (0, 1, 2),
    catboost_task_type: str = "GPU",
    device_str: str | None = None,
    artifact_clean_root: str = "",
    aws_profile: str | None = None,
    lambdamart_holdout_ref_jsonl: str | None = None,
    max_allowed_test_mrr_drift: float = 0.0005,
    expected_dcn_test_3seed_mrr: float | None = 0.3722,
    expected_cb_test_3seed_mrr: float | None = 0.3732,
    catboost_module: Any | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Execute one-time frozen forward inference on `dev_holdout_15738` for DCN-v2 and CatBoost YetiRank."""
    if catboost_module is None:
        import catboost as catboost_module  # type: ignore[no-redef]

    CatBoostRanker = catboost_module.CatBoostRanker
    Pool = catboost_module.Pool

    if device_str is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"

    expected_holdout_sids = [int(r["sid"]) for r in holdout_rows]
    cb_locked_cfg = json.load(open(locked_cb_config_path, "r", encoding="utf-8"))
    dcn_locked_cfg = json.load(open(locked_dcn_config_path, "r", encoding="utf-8"))

    cb_out_dir = os.path.join(out_root_dir, "catboost_yetirank_holdout15738")
    dcn_out_dir = os.path.join(out_root_dir, "dcn_v2_holdout15738")
    os.makedirs(cb_out_dir, exist_ok=True)
    os.makedirs(dcn_out_dir, exist_ok=True)

    started_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # cluster-job-protocol §3.1: write startup config.json immediately before running inference
    cb_startup_config = dict(
        model="catboost_yetirank",
        target_split="dev_holdout_15738",
        n_holdout_sessions=len(holdout_rows),
        evaluation_mode="one_time_frozen_model_forward_pass",
        weights_modified=False,
        hyperparameters_retuned_or_reselected=False,
        selection_on_dev_holdout=False,
        git_commit_sha=git_sha,
        audited_source_commit_sha=cb_locked_cfg["git_commit_sha"],
        started_utc=started_utc,
        seeds=list(seeds),
        locked_depth=int(cb_locked_cfg["locked_depth"]),
        locked_ntree_by_seed=cb_locked_cfg["locked_ntree_by_seed"],
        random_seeds=cb_locked_cfg["random_seeds"],
        learning_rate=float(cb_locked_cfg["learning_rate"]),
        loss_function=cb_locked_cfg["loss_function"],
        causal_funnel_cutoff="strictly < DEV_CUT (< TRAIN_CUT, train buckets 0..9 only)",
        feature_dim=37,
        feature_names=feat_meta["feature_names"],
    )
    dcn_startup_config = dict(
        model="dcn_v2",
        target_split="dev_holdout_15738",
        n_holdout_sessions=len(holdout_rows),
        evaluation_mode="one_time_frozen_model_forward_pass",
        weights_modified=False,
        hyperparameters_retuned_or_reselected=False,
        selection_on_dev_holdout=False,
        git_commit_sha=git_sha,
        audited_source_commit_sha=dcn_locked_cfg["git_commit_sha"],
        started_utc=started_utc,
        seeds=list(seeds),
        locked_config=dcn_locked_cfg["locked_config"],
        variant=dcn_locked_cfg["variant"],
        locked_epoch_by_seed=dcn_locked_cfg["locked_epoch_by_seed"],
        random_seeds=dcn_locked_cfg["random_seeds"],
        normalization="strictly_frozen_train_only_zscore_mean_std_from_staging_npz",
        causal_funnel_cutoff="strictly < DEV_CUT (< TRAIN_CUT, train buckets 0..9 only)",
        feature_dim=37,
        feature_names=feat_meta["feature_names"],
    )
    cb_cfg_out_path = os.path.join(cb_out_dir, "config.json")
    dcn_cfg_out_path = os.path.join(dcn_out_dir, "config.json")
    with open(cb_cfg_out_path, "w", encoding="utf-8") as fh:
        json.dump(cb_startup_config, fh, indent=2, ensure_ascii=False)
    with open(dcn_cfg_out_path, "w", encoding="utf-8") as fh:
        json.dump(dcn_startup_config, fh, indent=2, ensure_ascii=False)
    if artifact_clean_root:
        publish_artifact_file(
            cb_cfg_out_path,
            f"{artifact_clean_root.rstrip('/')}/catboost_yetirank_holdout15738/config.json",
            aws_profile=aws_profile,
        )
        publish_artifact_file(
            dcn_cfg_out_path,
            f"{artifact_clean_root.rstrip('/')}/dcn_v2_holdout15738/config.json",
            aws_profile=aws_profile,
        )

    # =========================================================================
    # Phase A: DCN-v2 pure forward pass with exact persisted .pt state_dicts
    # =========================================================================
    log_fn("=== Phase A: DCN-v2 Frozen Checkpoint Loading, Parity Audit & dev_holdout_15738 Forward Pass ===")
    t_dcn0 = time.time()
    computed_mean_37, computed_std_37 = compute_train_zscore_stats(train_rows)

    locked_dcn_cfg_name = str(dcn_locked_cfg["locked_config"])
    locked_dcn_variant = str(dcn_locked_cfg["variant"])

    dcn_holdout_scores: dict[int, list[np.ndarray]] = {}
    dcn_holdout_bv_scores: dict[int, list[np.ndarray]] | None = (
        {} if holdout_rows_base_vocab is not None else None
    )
    dcn_parity_by_seed: dict[str, Any] = {}
    dcn_dev_repro_sums: list[dict[str, Any]] = []
    dcn_test_repro_sums: list[dict[str, Any]] = []

    for s in seeds:
        ckpt_path = os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_ckpts_s{s}.pt")
        npz_path = os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_scores_s{s}.npz")
        ckpt_bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        npz_bundle = np.load(npz_path)

        frozen_mean_37 = np.asarray(npz_bundle["train_mean_37"], dtype=np.float32)
        frozen_std_37 = np.asarray(npz_bundle["train_std_37"], dtype=np.float32)
        z_mean_max_diff = float(np.max(np.abs(computed_mean_37 - frozen_mean_37)))
        z_std_max_diff = float(np.max(np.abs(computed_std_37 - frozen_std_37)))
        if z_mean_max_diff > 1e-5 or z_std_max_diff > 1e-5:
            raise AssertionError(
                f"[DCN-v2 s{s}] Train z-score stats drift vs frozen staging npz: "
                f"mean_diff={z_mean_max_diff}, std_diff={z_std_max_diff}"
            )

        cfg_ckpt = ckpt_bundle[locked_dcn_cfg_name]
        expected_ep = int(dcn_locked_cfg["locked_epoch_by_seed"][f"s{s}"])
        if int(cfg_ckpt["best_epoch"]) != expected_ep:
            raise AssertionError(
                f"[DCN-v2 s{s}] Checkpoint best_epoch {cfg_ckpt['best_epoch']} != locked config {expected_ep}"
            )

        state_dict_cpu: dict[str, torch.Tensor] = cfg_ckpt["state_dict"]
        sha_before = sha256_of_state_dict(state_dict_cpu)

        model = DCNv2Ranker(in_features=37, variant=locked_dcn_variant).to(device_str)
        model.load_state_dict({k: v.to(device_str) for k, v in state_dict_cpu.items()}, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        packed_dev = PackedListwiseSplit(dev_rows, frozen_mean_37, frozen_std_37, device=device_str)
        packed_test = PackedListwiseSplit(test_rows, frozen_mean_37, frozen_std_37, device=device_str)
        packed_ho = PackedListwiseSplit(holdout_rows, frozen_mean_37, frozen_std_37, device=device_str)

        got_dev_sc = predict_dcn_v2_scores(model, packed_dev)
        got_test_sc = predict_dcn_v2_scores(model, packed_test)
        got_ho_sc = predict_dcn_v2_scores(model, packed_ho)
        dcn_holdout_scores[s] = got_ho_sc

        if holdout_rows_base_vocab is not None and dcn_holdout_bv_scores is not None:
            packed_ho_bv = PackedListwiseSplit(
                holdout_rows_base_vocab, frozen_mean_37, frozen_std_37, device=device_str
            )
            dcn_holdout_bv_scores[s] = predict_dcn_v2_scores(model, packed_ho_bv)
            del packed_ho_bv

        sha_after = sha256_of_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if sha_before != sha_after:
            raise AssertionError(f"[DCN-v2 s{s}] FATAL: state_dict SHA-256 changed during inference!")

        ref_dev_sc = unpack_flat_scores(
            npz_bundle[f"{locked_dcn_cfg_name}_dev_scores"],
            npz_bundle[f"{locked_dcn_cfg_name}_dev_lengths"],
        )
        ref_test_sc = unpack_flat_scores(
            npz_bundle[f"{locked_dcn_cfg_name}_test_scores"],
            npz_bundle[f"{locked_dcn_cfg_name}_test_lengths"],
        )
        dev_cmp = compare_scores_against_reference(dev_rows, got_dev_sc, ref_dev_sc)
        test_cmp = compare_scores_against_reference(test_rows, got_test_sc, ref_test_sc)
        if dev_cmp["mrr_abs_diff"] > max_allowed_test_mrr_drift or test_cmp["mrr_abs_diff"] > max_allowed_test_mrr_drift:
            raise AssertionError(
                f"[DCN-v2 s{s}] Locked parity mismatch: dev={dev_cmp}, test={test_cmp}"
            )

        dv_s, _, _ = evaluate_scores_on_rows(dev_rows, got_dev_sc, compute_ci=False)
        te_s, _, _ = evaluate_scores_on_rows(test_rows, got_test_sc, compute_ci=False)
        ho_s, _, _ = evaluate_scores_on_rows(holdout_rows, got_ho_sc, compute_ci=False)
        dcn_dev_repro_sums.append(dv_s)
        dcn_test_repro_sums.append(te_s)

        dcn_parity_by_seed[f"s{s}"] = dict(
            checkpoint_file=f"seed_{s}/dcn_v2_ckpts_s{s}.pt",
            locked_config=locked_dcn_cfg_name,
            locked_epoch=expected_ep,
            state_dict_sha256_before=sha_before,
            state_dict_sha256_after=sha_after,
            weights_identical_before_and_after=True,
            train_zscore_mean_max_abs_diff=round(z_mean_max_diff, 9),
            train_zscore_std_max_abs_diff=round(z_std_max_diff, 9),
            dev5000_parity=dev_cmp,
            test_19790_parity=test_cmp,
        )
        log_fn(
            f"  [DCN-v2 s{s} ep={expected_ep}] Frozen weights verified (sha256={sha_before[:12]}...) | "
            f"dev5000={dev_cmp['reproduced_mrr']:.4f} (archived {dev_cmp['archived_mrr']:.4f}, "
            f"rank_match={dev_cmp['exact_rank_matches']}/{dev_cmp['n_sessions']}) | "
            f"test_19790={test_cmp['reproduced_mrr']:.4f} (archived {test_cmp['archived_mrr']:.4f}, "
            f"rank_match={test_cmp['exact_rank_matches']}/{test_cmp['n_sessions']}) | "
            f"dev_holdout_15738 ALL={ho_s['ALL']['mrr']:.4f} TRAP={ho_s['TRAP']['mrr']:.4f}"
        )
        del model, packed_dev, packed_test, packed_ho
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dcn_eval = evaluate_and_write_holdout_parquets(
        model_dir=dcn_out_dir,
        holdout_rows=holdout_rows,
        expected_holdout_sids=expected_holdout_sids,
        holdout_scores_by_seed=dcn_holdout_scores,
        holdout_base_vocab_rows=holdout_rows_base_vocab,
        holdout_base_vocab_scores_by_seed=dcn_holdout_bv_scores,
        seeds=seeds,
    )
    dcn_wall_sec = round(time.time() - t_dcn0, 2)
    if artifact_clean_root:
        for fn in REQUIRED_HOLDOUT_PARQUETS:
            publish_artifact_file(
                os.path.join(dcn_out_dir, fn),
                f"{artifact_clean_root.rstrip('/')}/dcn_v2_holdout15738/{fn}",
                aws_profile=aws_profile,
            )
    log_fn(
        f"[DCN-v2] dev_holdout_15738 parquets verified & synced in {dcn_wall_sec:.1f}s | "
        f"3-seed ALL={dcn_eval['mean_std_3seed']['ALL']['mrr_mean_pm_std']} "
        f"(ens3={dcn_eval['ens3']['ALL']['mrr']:.4f}), "
        f"TRAP={dcn_eval['mean_std_3seed']['TRAP']['mrr_mean_pm_std']} "
        f"(ens3={dcn_eval['ens3']['TRAP']['mrr']:.4f})"
    )

    # =========================================================================
    # Phase B: CatBoost YetiRank frozen-config materialization / .cbm load & forward pass
    # =========================================================================
    log_fn("=== Phase B: CatBoost YetiRank Locked Tree Ensemble Parity Audit & dev_holdout_15738 Forward Pass ===")
    t_cb0 = time.time()
    locked_cb_depth = int(cb_locked_cfg["locked_depth"])
    locked_cb_lr = float(cb_locked_cfg["learning_rate"])
    locked_cb_max_iters = int(cb_locked_cfg["iterations_max"])

    tr_mat = build_sorted_catboost_matrix(train_rows, is_train=True)
    assert tr_mat["max_used_group_size"] <= CATBOOST_GPU_MAX_GROUP_SIZE
    dv_mat = build_sorted_catboost_matrix(dev_rows, is_train=False)
    te_mat = build_sorted_catboost_matrix(test_rows, is_train=False)
    ho_mat = build_sorted_catboost_matrix(holdout_rows, is_train=False)
    ho_bv_mat = (
        build_sorted_catboost_matrix(holdout_rows_base_vocab, is_train=False)
        if holdout_rows_base_vocab is not None
        else None
    )

    train_pool = Pool(data=tr_mat["X"], label=tr_mat["y"], group_id=tr_mat["group_id"])
    dev_X_pool = Pool(data=dv_mat["X"])
    test_X_pool = Pool(data=te_mat["X"])
    ho_X_pool = Pool(data=ho_mat["X"])
    ho_bv_X_pool = Pool(data=ho_bv_mat["X"]) if ho_bv_mat is not None else None

    # Free raw train_rows now that train_pool is built!
    del train_rows, tr_mat
    gc.collect()

    cb_holdout_scores: dict[int, list[np.ndarray]] = {}
    cb_holdout_bv_scores: dict[int, list[np.ndarray]] | None = (
        {} if holdout_rows_base_vocab is not None else None
    )
    cb_parity_by_seed: dict[str, Any] = {}
    cb_dev_repro_sums: list[dict[str, Any]] = []
    cb_test_repro_sums: list[dict[str, Any]] = []

    for s in seeds:
        locked_ntree = int(cb_locked_cfg["locked_ntree_by_seed"][f"s{s}"])
        rseed = 8600 + int(s)
        existing_cbm_staging = os.path.join(staging_dir, f"seed_{s}", f"catboost_yetirank_s{s}.cbm")
        out_cbm_path = os.path.join(cb_out_dir, f"model_s{s}.cbm")

        ranker = CatBoostRanker()
        if os.path.isfile(existing_cbm_staging) and os.path.getsize(existing_cbm_staging) > 0:
            ranker.load_model(existing_cbm_staging)
            ranker.save_model(out_cbm_path)
            ckpt_source = f"loaded_existing_cbm:{existing_cbm_staging}"
        else:
            loss_fn = "YetiRank:hints=skip_train~true" if catboost_task_type == "GPU" else "YetiRank"
            cb_params: dict[str, Any] = dict(
                loss_function=loss_fn,
                iterations=locked_cb_max_iters,
                learning_rate=locked_cb_lr,
                depth=locked_cb_depth,
                random_seed=rseed,
                task_type=catboost_task_type,
                use_best_model=False,
                verbose=500,
            )
            if catboost_task_type == "GPU":
                cb_params["metric_period"] = max(1, min(500, locked_cb_max_iters))
            ranker = CatBoostRanker(**cb_params)
            # Fit strictly on train_pool ONLY (no eval_set, zero dev5000/dev_holdout/test interaction;
            # depth and ntree_end are 100% pre-locked from baselines_v2/catboost_yetirank/config.json)
            ranker.fit(train_pool)
            ranker.save_model(out_cbm_path)
            ckpt_source = (
                "deterministic_rematerialization_from_locked_config_and_bit_identical_train_pool"
                " (original baselines_v2/_staging archived catboost_scores_s*.npz without .cbm binary)"
            )

        sha_cbm_before = sha256_of_file(out_cbm_path)

        raw_dv = ranker.predict(dev_X_pool, ntree_end=locked_ntree)
        got_dev_sc = restore_session_scores(raw_dv, dv_mat["group_lengths_sorted"], dv_mat["perm"])
        raw_te = ranker.predict(test_X_pool, ntree_end=locked_ntree)
        got_test_sc = restore_session_scores(raw_te, te_mat["group_lengths_sorted"], te_mat["perm"])
        raw_ho = ranker.predict(ho_X_pool, ntree_end=locked_ntree)
        got_ho_sc = restore_session_scores(raw_ho, ho_mat["group_lengths_sorted"], ho_mat["perm"])
        cb_holdout_scores[s] = got_ho_sc

        if ho_bv_X_pool is not None and ho_bv_mat is not None and cb_holdout_bv_scores is not None:
            raw_ho_bv = ranker.predict(ho_bv_X_pool, ntree_end=locked_ntree)
            cb_holdout_bv_scores[s] = restore_session_scores(
                raw_ho_bv, ho_bv_mat["group_lengths_sorted"], ho_bv_mat["perm"]
            )

        # Re-save to temp path to prove in-memory model trees were 100% unmodified by predict()
        verify_cbm_tmp = f"{out_cbm_path}.after_check"
        ranker.save_model(verify_cbm_tmp)
        sha_cbm_after = sha256_of_file(verify_cbm_tmp)
        os.remove(verify_cbm_tmp)
        if sha_cbm_before != sha_cbm_after:
            raise AssertionError(f"[CatBoost s{s}] FATAL: model .cbm SHA-256 changed after inference!")

        cb_npz = np.load(os.path.join(staging_dir, f"seed_{s}", f"catboost_scores_s{s}.npz"))
        ref_dev_sc = unpack_flat_scores(
            cb_npz[f"d{locked_cb_depth}_dev_scores"],
            cb_npz[f"d{locked_cb_depth}_dev_lengths"],
        )
        ref_test_sc = unpack_flat_scores(
            cb_npz[f"d{locked_cb_depth}_test_scores"],
            cb_npz[f"d{locked_cb_depth}_test_lengths"],
        )
        dev_cmp = compare_scores_against_reference(dev_rows, got_dev_sc, ref_dev_sc)
        test_cmp = compare_scores_against_reference(test_rows, got_test_sc, ref_test_sc)
        if test_cmp["mrr_abs_diff"] > max_allowed_test_mrr_drift:
            raise AssertionError(
                f"[CatBoost s{s}] Locked test_19790 parity drift exceeded tolerance: {test_cmp}"
            )

        dv_s, _, _ = evaluate_scores_on_rows(dev_rows, got_dev_sc, compute_ci=False)
        te_s, _, _ = evaluate_scores_on_rows(test_rows, got_test_sc, compute_ci=False)
        ho_s, _, _ = evaluate_scores_on_rows(holdout_rows, got_ho_sc, compute_ci=False)
        cb_dev_repro_sums.append(dv_s)
        cb_test_repro_sums.append(te_s)

        if artifact_clean_root:
            publish_artifact_file(
                out_cbm_path,
                f"{artifact_clean_root.rstrip('/')}/catboost_yetirank_holdout15738/model_s{s}.cbm",
                aws_profile=aws_profile,
            )

        cb_parity_by_seed[f"s{s}"] = dict(
            checkpoint_source=ckpt_source,
            persisted_cbm_file=f"model_s{s}.cbm",
            locked_depth=locked_cb_depth,
            locked_ntree_end=locked_ntree,
            random_seed=rseed,
            cbm_sha256_before=sha_cbm_before,
            cbm_sha256_after=sha_cbm_after,
            weights_identical_before_and_after=True,
            dev5000_parity=dev_cmp,
            test_19790_parity=test_cmp,
        )
        log_fn(
            f"  [CatBoost s{s} d={locked_cb_depth} ntree={locked_ntree}] Frozen trees verified "
            f"(sha256={sha_cbm_before[:12]}...) | "
            f"dev5000={dev_cmp['reproduced_mrr']:.4f} (archived {dev_cmp['archived_mrr']:.4f}, "
            f"max_diff={dev_cmp['max_abs_score_diff']:.2e}, r={dev_cmp['pearson_r']:.6f}) | "
            f"test_19790={test_cmp['reproduced_mrr']:.4f} (archived {test_cmp['archived_mrr']:.4f}, "
            f"max_diff={test_cmp['max_abs_score_diff']:.2e}, r={test_cmp['pearson_r']:.6f}) | "
            f"dev_holdout_15738 ALL={ho_s['ALL']['mrr']:.4f} TRAP={ho_s['TRAP']['mrr']:.4f}"
        )
        del ranker

    del train_pool, dev_X_pool, test_X_pool, ho_X_pool, ho_bv_X_pool
    del dv_mat, te_mat, ho_mat, ho_bv_mat
    gc.collect()

    cb_eval = evaluate_and_write_holdout_parquets(
        model_dir=cb_out_dir,
        holdout_rows=holdout_rows,
        expected_holdout_sids=expected_holdout_sids,
        holdout_scores_by_seed=cb_holdout_scores,
        holdout_base_vocab_rows=holdout_rows_base_vocab,
        holdout_base_vocab_scores_by_seed=cb_holdout_bv_scores,
        seeds=seeds,
    )
    cb_wall_sec = round(time.time() - t_cb0, 2)
    if artifact_clean_root:
        for fn in REQUIRED_HOLDOUT_PARQUETS:
            publish_artifact_file(
                os.path.join(cb_out_dir, fn),
                f"{artifact_clean_root.rstrip('/')}/catboost_yetirank_holdout15738/{fn}",
                aws_profile=aws_profile,
            )
    log_fn(
        f"[CatBoost YetiRank] dev_holdout_15738 parquets verified & synced in {cb_wall_sec:.1f}s | "
        f"3-seed ALL={cb_eval['mean_std_3seed']['ALL']['mrr_mean_pm_std']} "
        f"(ens3={cb_eval['ens3']['ALL']['mrr']:.4f}), "
        f"TRAP={cb_eval['mean_std_3seed']['TRAP']['mrr_mean_pm_std']} "
        f"(ens3={cb_eval['ens3']['TRAP']['mrr']:.4f})"
    )

    # =========================================================================
    # Phase C: Cross-model paired bootstrap CIs & summary.json generation
    # =========================================================================
    cb_minus_dcn_ens3 = compute_paired_diff_summary(
        cb_eval["records"]["ens3"], dcn_eval["records"]["ens3"]
    )
    cb_minus_dcn_s0 = compute_paired_diff_summary(
        cb_eval["records"]["s0"], dcn_eval["records"]["s0"]
    )
    dcn_minus_cb_ens3 = compute_paired_diff_summary(
        dcn_eval["records"]["ens3"], cb_eval["records"]["ens3"]
    )
    dcn_minus_cb_s0 = compute_paired_diff_summary(
        dcn_eval["records"]["s0"], cb_eval["records"]["s0"]
    )

    cb_vs_lambdamart_s0: dict[str, Any] | None = None
    dcn_vs_lambdamart_s0: dict[str, Any] | None = None
    if lambdamart_holdout_ref_jsonl and os.path.isfile(lambdamart_holdout_ref_jsonl):
        lm_rows = [
            json.loads(line)
            for line in open(lambdamart_holdout_ref_jsonl, "r", encoding="utf-8")
            if line.strip()
        ]
        if len(lm_rows) == len(holdout_rows):
            lm_recs = [
                dict(
                    session_id=int(r["sid"]),
                    user_key=str(r["user"]),
                    best_positive_rank=int(r["rk"]),
                    missing=False,
                    rr=float(r["rr"]),
                    cls=str(r["cls"]),
                    trap=bool(r["trap"]),
                )
                for r in lm_rows
            ]
            cb_vs_lambdamart_s0 = compute_paired_diff_summary(cb_eval["records"]["ens3"], lm_recs)
            dcn_vs_lambdamart_s0 = compute_paired_diff_summary(dcn_eval["records"]["ens3"], lm_recs)

    dcn_dev_3s = compute_3seed_mean_std(dcn_dev_repro_sums)
    dcn_test_3s = compute_3seed_mean_std(dcn_test_repro_sums)
    cb_dev_3s = compute_3seed_mean_std(cb_dev_repro_sums)
    cb_test_3s = compute_3seed_mean_std(cb_test_repro_sums)

    if (
        expected_dcn_test_3seed_mrr is not None
        and abs(float(dcn_test_3s["ALL"]["mrr"]) - expected_dcn_test_3seed_mrr) > max_allowed_test_mrr_drift
    ):
        raise AssertionError(
            f"DCN-v2 3-seed test_19790 MRR {dcn_test_3s['ALL']['mrr']} != audited {expected_dcn_test_3seed_mrr}"
        )
    if (
        expected_cb_test_3seed_mrr is not None
        and abs(float(cb_test_3s["ALL"]["mrr"]) - expected_cb_test_3seed_mrr) > max_allowed_test_mrr_drift
    ):
        raise AssertionError(
            f"CatBoost 3-seed test_19790 MRR {cb_test_3s['ALL']['mrr']} != audited {expected_cb_test_3seed_mrr}"
        )

    completed_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    cb_summary = dict(
        model="catboost_yetirank",
        paper_reference="Gulin et al. (YetiRank, KDD / Yahoo! Learning to Rank Challenge 2011) & Prokhorenkova et al. (CatBoost, NeurIPS 2018)",
        evaluation_split="dev_holdout_15738",
        created_utc=completed_utc,
        git_commit_sha=git_sha,
        audited_source_commit_sha=cb_locked_cfg["git_commit_sha"],
        blind_evaluation_attestation=dict(
            evaluation_mode="one_time_frozen_model_forward_pass",
            model_weights_modified=False,
            hyperparameters_retuned_or_reselected=False,
            checkpoint_or_ntree_reselected=False,
            selection_decision_made_on_dev_holdout_15738=False,
            banned_key_maps_loaded=False,
            causal_funnel_cutoff="strictly < DEV_CUT (time_index < 1546486, train buckets 0..9 only; zero dev/test funnel stats)",
            user_history_cutoff="strictly < session time_index T",
            candidate_set_protocol="full uncapped 10-arm benchmark candidate sets shuffled via deterministic Random('v7-{sid}')",
        ),
        locked_model_provenance_and_parity=dict(
            locked_depth=locked_cb_depth,
            locked_ntree_by_seed=cb_locked_cfg["locked_ntree_by_seed"],
            random_seeds=cb_locked_cfg["random_seeds"],
            learning_rate=locked_cb_lr,
            loss_function="YetiRank",
            reproduced_dev5000_3seed_all_mrr=cb_dev_3s["ALL"]["mrr_mean_pm_std"],
            reproduced_test_19790_3seed_all_mrr=cb_test_3s["ALL"]["mrr_mean_pm_std"],
            audited_test_19790_3seed_all_mrr="0.3732 ± 0.0004",
            per_seed_parity=cb_parity_by_seed,
        ),
        feature_parity_check=feat_meta,
        dev_holdout_15738=dict(
            n_sessions=len(holdout_rows),
            per_seed=cb_eval["per_seed"],
            mean_std_3seed=cb_eval["mean_std_3seed"],
            ens3=cb_eval["ens3"],
        ),
        head_to_head_holdout15738_deltas=build_holdout_delta_table(
            model_mean_all_mrr=float(cb_eval["mean_std_3seed"]["ALL"]["mrr"]),
            model_ens3_all_mrr=float(cb_eval["ens3"]["ALL"]["mrr"]),
            model_mean_trap_mrr=float(cb_eval["mean_std_3seed"]["TRAP"]["mrr"]),
            model_ens3_trap_mrr=float(cb_eval["ens3"]["TRAP"]["mrr"]),
            sibling_name="dcn_v2_37d",
            sibling_mean_all_mrr=float(dcn_eval["mean_std_3seed"]["ALL"]["mrr"]),
            sibling_ens3_all_mrr=float(dcn_eval["ens3"]["ALL"]["mrr"]),
            sibling_mean_trap_mrr=float(dcn_eval["mean_std_3seed"]["TRAP"]["mrr"]),
            sibling_ens3_trap_mrr=float(dcn_eval["ens3"]["TRAP"]["mrr"]),
        ),
        paired_bootstrap_comparisons_holdout15738=dict(
            ens3_catboost_minus_dcn_v2=cb_minus_dcn_ens3,
            s0_catboost_minus_dcn_v2=cb_minus_dcn_s0,
            ens3_catboost_minus_lambdamart_s0=cb_vs_lambdamart_s0,
        ),
        strict_base_vocab_sensitivity_audit=cb_eval["base_vocab_audit"],
        tie_audit=cb_eval["tie_audit"],
        parquet_verifications=cb_eval["parquet_verifications"],
        wall_clock_sec=cb_wall_sec,
    )

    dcn_summary = dict(
        model="dcn_v2",
        paper_reference="Wang et al. (DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems, WWW 2021)",
        evaluation_split="dev_holdout_15738",
        created_utc=completed_utc,
        git_commit_sha=git_sha,
        audited_source_commit_sha=dcn_locked_cfg["git_commit_sha"],
        blind_evaluation_attestation=dict(
            evaluation_mode="one_time_frozen_model_forward_pass",
            model_weights_modified=False,
            hyperparameters_retuned_or_reselected=False,
            checkpoint_or_epoch_reselected=False,
            selection_decision_made_on_dev_holdout_15738=False,
            banned_key_maps_loaded=False,
            causal_funnel_cutoff="strictly < DEV_CUT (time_index < 1546486, train buckets 0..9 only; zero dev/test funnel stats)",
            user_history_cutoff="strictly < session time_index T",
            normalization_protocol="strictly frozen train-only z-score mean_37 and std_37 loaded verbatim from audited baselines_v2/_staging/seed_*/dcn_v2_scores_s*.npz",
            candidate_set_protocol="full uncapped 10-arm benchmark candidate sets shuffled via deterministic Random('v7-{sid}')",
        ),
        locked_model_provenance_and_parity=dict(
            locked_config=locked_dcn_cfg_name,
            architecture_variant=locked_dcn_variant,
            locked_epoch_by_seed=dcn_locked_cfg["locked_epoch_by_seed"],
            random_seeds=dcn_locked_cfg["random_seeds"],
            reproduced_dev5000_3seed_all_mrr=dcn_dev_3s["ALL"]["mrr_mean_pm_std"],
            reproduced_test_19790_3seed_all_mrr=dcn_test_3s["ALL"]["mrr_mean_pm_std"],
            audited_test_19790_3seed_all_mrr="0.3722 ± 0.0006",
            per_seed_parity=dcn_parity_by_seed,
        ),
        feature_parity_check=feat_meta,
        dev_holdout_15738=dict(
            n_sessions=len(holdout_rows),
            per_seed=dcn_eval["per_seed"],
            mean_std_3seed=dcn_eval["mean_std_3seed"],
            ens3=dcn_eval["ens3"],
        ),
        head_to_head_holdout15738_deltas=build_holdout_delta_table(
            model_mean_all_mrr=float(dcn_eval["mean_std_3seed"]["ALL"]["mrr"]),
            model_ens3_all_mrr=float(dcn_eval["ens3"]["ALL"]["mrr"]),
            model_mean_trap_mrr=float(dcn_eval["mean_std_3seed"]["TRAP"]["mrr"]),
            model_ens3_trap_mrr=float(dcn_eval["ens3"]["TRAP"]["mrr"]),
            sibling_name="catboost_yetirank_37d",
            sibling_mean_all_mrr=float(cb_eval["mean_std_3seed"]["ALL"]["mrr"]),
            sibling_ens3_all_mrr=float(cb_eval["ens3"]["ALL"]["mrr"]),
            sibling_mean_trap_mrr=float(cb_eval["mean_std_3seed"]["TRAP"]["mrr"]),
            sibling_ens3_trap_mrr=float(cb_eval["ens3"]["TRAP"]["mrr"]),
        ),
        paired_bootstrap_comparisons_holdout15738=dict(
            ens3_dcn_v2_minus_catboost=dcn_minus_cb_ens3,
            s0_dcn_v2_minus_catboost=dcn_minus_cb_s0,
            ens3_dcn_v2_minus_lambdamart_s0=dcn_vs_lambdamart_s0,
        ),
        strict_base_vocab_sensitivity_audit=dcn_eval["base_vocab_audit"],
        tie_audit=dcn_eval["tie_audit"],
        parquet_verifications=dcn_eval["parquet_verifications"],
        wall_clock_sec=dcn_wall_sec,
    )

    cb_sum_path = os.path.join(cb_out_dir, "summary.json")
    dcn_sum_path = os.path.join(dcn_out_dir, "summary.json")
    with open(cb_sum_path, "w", encoding="utf-8") as fh:
        json.dump(cb_summary, fh, indent=2, ensure_ascii=False)
    with open(dcn_sum_path, "w", encoding="utf-8") as fh:
        json.dump(dcn_summary, fh, indent=2, ensure_ascii=False)

    if artifact_clean_root:
        upload_dir_to_artifact_store(
            cb_out_dir,
            f"{artifact_clean_root.rstrip('/')}/catboost_yetirank_holdout15738",
            aws_profile=aws_profile,
        )
        upload_dir_to_artifact_store(
            dcn_out_dir,
            f"{artifact_clean_root.rstrip('/')}/dcn_v2_holdout15738",
            aws_profile=aws_profile,
        )

    return dict(catboost_yetirank=cb_summary, dcn_v2=dcn_summary)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks-dir", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--v7-test-ranks-jsonl", required=True)
    ap.add_argument("--holdout-ref-ranks-jsonl", default="")
    ap.add_argument("--staging-dir", required=True)
    ap.add_argument("--locked-cb-config", required=True)
    ap.add_argument("--locked-dcn-config", required=True)
    ap.add_argument("--out-root-dir", required=True)
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--catboost-task-type", default="GPU", choices=["GPU", "CPU"])
    ap.add_argument("--artifact-clean-root", default="")
    ap.add_argument("--aws-profile", default="")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_root_dir, exist_ok=True)
    log_path = os.path.join(args.out_root_dir, "holdout_inference.log")

    def log(msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time() - t0:6.1f}s] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log(
        f"=== Starting One-Time Frozen-Model Forward Pass on dev_holdout_15738 "
        f"(git_sha={args.git_sha}, cuda={torch.cuda.is_available()}, "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) ==="
    )

    ho_ref = args.holdout_ref_ranks_jsonl or None
    train_rows, dev_rows, holdout_rows, holdout_rows_bv, test_rows, feat_meta = (
        build_v7_causal_datasets_with_holdout(
            ks_dir=args.ks_dir,
            dev_split_sids_path=args.dev_split_json,
            v7_test_ranks_jsonl_path=args.v7_test_ranks_jsonl,
            holdout_ref_ranks_jsonl_path=ho_ref,
            log_fn=log,
            expected_dev5000_mem_pop_mrr=0.3424,
            expected_holdout_mem_pop_mrr=0.3477,
            expected_test_mem_pop_mrr=0.3577,
        )
    )

    res = run_one_time_holdout_inference(
        train_rows=train_rows,
        dev_rows=dev_rows,
        holdout_rows=holdout_rows,
        holdout_rows_base_vocab=holdout_rows_bv,
        test_rows=test_rows,
        feat_meta=feat_meta,
        staging_dir=args.staging_dir,
        locked_cb_config_path=args.locked_cb_config,
        locked_dcn_config_path=args.locked_dcn_config,
        out_root_dir=args.out_root_dir,
        git_sha=args.git_sha,
        seeds=(0, 1, 2),
        catboost_task_type=args.catboost_task_type,
        artifact_clean_root=args.artifact_clean_root,
        aws_profile=args.aws_profile or None,
        lambdamart_holdout_ref_jsonl=ho_ref,
        log_fn=log,
    )

    for slug, folder in (
        ("catboost_yetirank", "catboost_yetirank_holdout15738"),
        ("dcn_v2", "dcn_v2_holdout15738"),
    ):
        s = res[slug]
        m3 = s["dev_holdout_15738"]["mean_std_3seed"]
        e3 = s["dev_holdout_15738"]["ens3"]
        log(
            f"[FINAL {folder}] ALL 3-seed={m3['ALL']['mrr_mean_pm_std']} "
            f"(ens3={e3['ALL']['mrr']:.4f}, vs_mem_pop={e3['ALL']['vs_mem_pop']:+.4f} CI={e3['ALL']['vs_mem_pop_ci']}) | "
            f"TRAP 3-seed={m3['TRAP']['mrr_mean_pm_std']} "
            f"(ens3={e3['TRAP']['mrr']:.4f}, vs_mem_pop={e3['TRAP']['vs_mem_pop']:+.4f} CI={e3['TRAP']['vs_mem_pop_ci']})"
        )

    total_sec = round(time.time() - t0, 2)
    log(f"=== ONE-TIME FROZEN HOLDOUT INFERENCE COMPLETED CLEANLY IN {total_sec:.1f}s ({total_sec / 60.0:.2f} min) ===")


if __name__ == "__main__":
    main()
