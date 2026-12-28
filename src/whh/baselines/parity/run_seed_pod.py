"""Single-seed GPU runner for V12 Feature-Parity Baselines (`bl-v12p-s0`, `bl-v12p-s1`, `bl-v12p-s2`).

1. Loads & verifies row-for-row alignment of the exact 660d V12 feature matrix from precomputed S3 caches
   (strictly `train_138k` + locked `dev5000` ONLY; ZERO `dev_holdout_15738`, `test_19790`, or `product_key`).
2. Runs CatBoost YetiRank (`depth in {6, 8}`, `iterations=3000`, `lr=0.05`, GPU) and evaluates checkpoints on `dev5000`.
3. Computes strictly `train_138k`-only float64 two-pass z-score stats, standardizes in-place, moves to GPU VRAM,
   frees CPU train matrix, and trains canonical DCN-v2 configurations (`raw660_crossv2_parallel`,
   `raw660_crossmix_parallel`, `proj192_dual_cross`) for 18 epochs on `train_138k`, selecting strictly on `dev5000`.
4. Uploads verified per-seed staging artifacts to S3 immediately upon completion.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import subprocess
import time
from typing import Any

import numpy as np
import torch

from whh.baselines.parity.catboost_yetirank import train_and_eval_catboost_v12_parity
from whh.baselines.parity.dcn_v2 import (
    PackedCSRListwiseSplit,
    train_and_select_dcn_v2_parity,
)
from whh.baselines.parity.feature_matrix import (
    compute_train_zscore_stats_matrix,
    load_v12_parity_splits,
    standardize_matrix_inplace,
)
from whh.baselines.parity.metrics_eval import cgroup_mem_gb
from whh import config as whh_config


def publish_artifact(local_path: str, artifact_uri: str) -> None:
    whh_config.publish_artifact(local_path, artifact_uri)


def export_dev5000_eval_meta(dev_split: Any) -> dict[str, Any]:
    return dict(
        session_ids=dev_split.session_ids.tolist(),
        user_keys=list(dev_split.user_keys),
        cls_list=list(dev_split.cls_list),
        trap=dev_split.trap.tolist(),
        gold_idx=dev_split.gold_idx.tolist(),
        mp_rk=dev_split.mp_rk.tolist(),
        pb_rk=dev_split.pb_rk.tolist(),
        cand_indptr=dev_split.cand_indptr.tolist(),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True, choices=[0, 1, 2])
    ap.add_argument("--shared-cache-dir", required=True)
    ap.add_argument("--supplement-dir", required=True)
    ap.add_argument("--qwen3-8b-cache-dir", required=True)
    ap.add_argument("--jina-v35-cache-dir", required=True)
    ap.add_argument("--track1-dir", required=True)
    ap.add_argument("--track2-dir", required=True)
    ap.add_argument("--dev-split-json", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-staging-prefix", default="")
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--catboost-iterations", type=int, default=3000)
    ap.add_argument("--catboost-depths", default="6,8")
    ap.add_argument("--catboost-task-type", default="GPU", choices=["GPU", "CPU"])
    ap.add_argument("--dcn-epochs", type=int, default=18)
    ap.add_argument("--dcn-batch-size", type=int, default=128)
    ap.add_argument("--dcn-max-steps-per-epoch", type=int, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    seed = int(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    log_file = os.path.join(args.out_dir, f"live_s{seed}.log")

    def push_if_remote(local_path: str, remote_name: str) -> None:
        if args.artifact_staging_prefix:
            uri = f"{args.artifact_staging_prefix.rstrip('/')}/{remote_name}"
            publish_artifact(local_path, uri)

    def log(msg: str, push_log: bool = False) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time() - t0:6.1f}s | s{seed} | mem={cgroup_mem_gb()}GiB] {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push_log and args.artifact_staging_prefix:
            try:
                push_if_remote(log_file, f"live_s{seed}.log")
            except Exception as exc:
                print(f"[WARN] log push failed: {exc}", flush=True)

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    log(
        f"=== Starting V12 Feature-Parity Baselines Pod s{seed} "
        f"(git_sha={args.git_sha}, cuda={torch.cuda.is_available()}, device={dev_name}) ===",
        push_log=True,
    )

    # 1. Load & verify exact 660d V12 feature matrix from precomputed caches
    t_feat = time.time()
    train_split, dev_split, feat_audit = load_v12_parity_splits(
        shared_cache_dir=args.shared_cache_dir,
        supplement_dir=args.supplement_dir,
        qwen3_8b_cache_dir=args.qwen3_8b_cache_dir,
        jina_v35_cache_dir=args.jina_v35_cache_dir,
        track1_dir=args.track1_dir,
        track2_dir=args.track2_dir,
        dev_split_sids_path=args.dev_split_json or None,
        verify_dev5000_anchors=True,
        require_strict_w2v=True,
        log_fn=lambda m: log(m, push_log=False),
    )
    feat_wall_sec = round(time.time() - t_feat, 2)

    eval_meta_path = os.path.join(args.out_dir, f"eval_rows_meta_s{seed}.json")
    with open(eval_meta_path, "w", encoding="utf-8") as fh:
        json.dump(
            dict(
                seed=seed,
                git_sha=args.git_sha,
                feature_load_wall_sec=feat_wall_sec,
                feature_audit={k: v for k, v in feat_audit.items() if k != "feature_names"},
                feature_names=feat_audit["feature_names"],
                dev5000_eval_meta=export_dev5000_eval_meta(dev_split),
            ),
            fh,
        )
    push_if_remote(eval_meta_path, f"eval_rows_meta_s{seed}.json")
    log(f"Verified 660d V12 feature matrix & uploaded eval_rows_meta_s{seed}.json", push_log=True)

    # 2. Phase 1: CatBoost YetiRank (on raw float32 660d V12 features)
    depths_tuple = tuple(int(x.strip()) for x in args.catboost_depths.split(",") if x.strip())
    cb_ckpts = tuple(
        sorted(
            {min(args.catboost_iterations, c) for c in (500, 1000, 1500, 2000, 2500, 3000) if c <= args.catboost_iterations}
            | {args.catboost_iterations}
        )
    )
    log(f"=== Phase 1/2: Training CatBoost YetiRank (depths={depths_tuple}, iters={args.catboost_iterations}) ===", push_log=True)
    t_cb = time.time()
    cb_out = train_and_eval_catboost_v12_parity(
        train_split=train_split,
        dev_split=dev_split,
        seed=seed,
        depths=depths_tuple,
        iterations=args.catboost_iterations,
        eval_checkpoints=cb_ckpts,
        learning_rate=0.05,
        task_type=args.catboost_task_type,
        save_model_dir=args.out_dir,
        log_fn=lambda m: log(m, push_log=False),
    )
    cb_wall_sec = round(time.time() - t_cb, 2)

    cb_npz_dict: dict[str, np.ndarray] = {}
    cb_json_by_depth: dict[str, Any] = {}
    for depth_int, d_res in cb_out["by_depth"].items():
        cb_npz_dict[f"d{depth_int}_dev_flat_scores"] = np.asarray(d_res["dev_flat_scores"], dtype=np.float32)
        cb_json_by_depth[str(depth_int)] = {
            k: v for k, v in d_res.items() if k != "dev_flat_scores"
        }
        cbm_p = d_res.get("saved_cbm_path")
        if cbm_p and os.path.exists(cbm_p):
            push_if_remote(cbm_p, os.path.basename(cbm_p))

    cb_scores_path = os.path.join(args.out_dir, f"catboost_scores_s{seed}.npz")
    np.savez_compressed(cb_scores_path, **cb_npz_dict)
    cb_meta_path = os.path.join(args.out_dir, f"catboost_meta_s{seed}.json")
    with open(cb_meta_path, "w", encoding="utf-8") as fh:
        json.dump(
            dict(
                seed=seed,
                random_seed_used=cb_out["random_seed_used"],
                catboost_total_wall_sec=cb_wall_sec,
                group_size_audit=cb_out["group_size_audit"],
                by_depth=cb_json_by_depth,
            ),
            fh,
            indent=2,
        )
    push_if_remote(cb_scores_path, f"catboost_scores_s{seed}.npz")
    push_if_remote(cb_meta_path, f"catboost_meta_s{seed}.json")
    log(
        f"CatBoost YetiRank finished & uploaded in {cb_wall_sec:.1f}s | "
        + ", ".join(
            f"d={d}: best_ntree={r['best_ntree_on_dev5000']} dev5000_ALL={r['best_dev5000_mrr']:.4f} ({r['best_dev5000_mrr_exact']:.6f})"
            for d, r in cb_json_by_depth.items()
        ),
        push_log=True,
    )
    del cb_out, cb_npz_dict
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Phase 2: Train-only z-score standardization & DCN-v2 on GPU
    log("=== Phase 2/2: Fitting train-only z-score stats & packing 660d tensors to GPU for DCN-v2 ===", push_log=True)
    t_dcn = time.time()
    mean_660, std_660 = compute_train_zscore_stats_matrix(train_split.X)
    standardize_matrix_inplace(train_split.X, mean_660, std_660)
    standardize_matrix_inplace(dev_split.X, mean_660, std_660)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    packed_train = PackedCSRListwiseSplit(
        x_std_np=train_split.X,
        cand_bp_np=train_split.cand_bp,
        cand_indptr_np=train_split.cand_indptr,
        gold_idx_np=train_split.gold_idx,
        device=device_str,
    )
    packed_dev = PackedCSRListwiseSplit(
        x_std_np=dev_split.X,
        cand_bp_np=dev_split.cand_bp,
        cand_indptr_np=dev_split.cand_indptr,
        gold_idx_np=dev_split.gold_idx,
        device=device_str,
    )
    # Free 11 GiB CPU X_train once packed onto GPU VRAM!
    if device_str == "cuda":
        train_split.X = np.empty((0, 0), dtype=np.float32)
        dev_split.X = np.empty((0, 0), dtype=np.float32)
        gc.collect()
    log(f"Packed 660d tensors onto {device_str} & released CPU buffers", push_log=False)

    dcn_configs = [
        ("raw660_crossv2_parallel_ce", "raw660_crossv2_parallel", 0.0),
        ("raw660_crossmix_parallel_ce", "raw660_crossmix_parallel", 0.0),
        ("proj192_dual_cross_ce", "proj192_dual_cross", 0.0),
    ]
    dcn_npz_dict: dict[str, np.ndarray] = {
        "train_mean_660": mean_660,
        "train_std_660": std_660,
    }
    dcn_json_by_cfg: dict[str, Any] = {}
    dcn_ckpts: dict[str, Any] = {}

    for cfg_name, arch_variant, hn_w in dcn_configs:
        log(f"Training DCN-v2 config={cfg_name} (variant={arch_variant})...", push_log=False)
        res = train_and_select_dcn_v2_parity(
            packed_train=packed_train,
            packed_dev=packed_dev,
            dev_split=dev_split,
            seed=seed,
            variant=arch_variant,
            epochs=args.dcn_epochs,
            batch_size=args.dcn_batch_size,
            lr=1e-3,
            weight_decay=1e-2,
            hn_weight=hn_w,
            l2_delta_weight=1e-4,
            max_steps_per_epoch=args.dcn_max_steps_per_epoch,
            log_fn=lambda m: log(m, push_log=False),
        )
        dcn_npz_dict[f"{cfg_name}_dev_flat_scores"] = np.asarray(res["dev_flat_scores"], dtype=np.float32)
        dcn_ckpts[cfg_name] = dict(
            best_epoch=res["best_epoch"],
            best_dev5000_mrr=res["best_dev5000_mrr"],
            best_dev5000_mrr_exact=res["best_dev5000_mrr_exact"],
            state_dict=res["best_state"],
        )
        dcn_json_by_cfg[cfg_name] = dict(
            config_name=cfg_name,
            variant=arch_variant,
            hn_weight=hn_w,
            epochs_trained=args.dcn_epochs,
            batch_size=args.dcn_batch_size,
            lr=1e-3,
            weight_decay=1e-2,
            random_seed_used=res["random_seed_used"],
            n_params=res["n_params"],
            best_epoch_on_dev5000=res["best_epoch"],
            best_dev5000_mrr=res["best_dev5000_mrr"],
            best_dev5000_mrr_exact=res["best_dev5000_mrr_exact"],
            best_dev5000_summary=res["best_dev5000_summary"],
            best_dev5000_tie_audit=res["best_dev5000_tie_audit"],
            epoch_history=res["epoch_history"],
            train_wall_sec=res["train_wall_sec"],
        )
        del res
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dcn_wall_sec = round(time.time() - t_dcn, 2)
    dcn_scores_path = os.path.join(args.out_dir, f"dcn_v2_scores_s{seed}.npz")
    np.savez_compressed(dcn_scores_path, **dcn_npz_dict)
    dcn_ckpt_path = os.path.join(args.out_dir, f"dcn_v2_ckpts_s{seed}.pt")
    torch.save(dcn_ckpts, dcn_ckpt_path)
    dcn_meta_path = os.path.join(args.out_dir, f"dcn_v2_meta_s{seed}.json")
    with open(dcn_meta_path, "w", encoding="utf-8") as fh:
        json.dump(
            dict(
                seed=seed,
                dcn_v2_total_wall_sec=dcn_wall_sec,
                zscore_normalization="strictly_train_138k_only_float64_two_pass",
                by_config=dcn_json_by_cfg,
            ),
            fh,
            indent=2,
        )
    push_if_remote(dcn_scores_path, f"dcn_v2_scores_s{seed}.npz")
    push_if_remote(dcn_ckpt_path, f"dcn_v2_ckpts_s{seed}.pt")
    push_if_remote(dcn_meta_path, f"dcn_v2_meta_s{seed}.json")
    log(
        f"DCN-v2 finished & uploaded in {dcn_wall_sec:.1f}s | "
        + ", ".join(
            f"{k}: best_ep={r['best_epoch_on_dev5000']} dev5000_ALL={r['best_dev5000_mrr']:.4f} ({r['best_dev5000_mrr_exact']:.6f})"
            for k, r in dcn_json_by_cfg.items()
        ),
        push_log=True,
    )

    total_wall_sec = round(time.time() - t0, 2)
    done_path = os.path.join(args.out_dir, f"seed_done_s{seed}.json")
    with open(done_path, "w", encoding="utf-8") as fh:
        json.dump(
            dict(
                seed=seed,
                status="COMPLETED",
                git_sha=args.git_sha,
                feature_load_wall_sec=feat_wall_sec,
                catboost_wall_sec=cb_wall_sec,
                dcn_v2_wall_sec=dcn_wall_sec,
                total_wall_sec=total_wall_sec,
                dev_holdout_15738_touched=False,
                test_19790_touched=False,
                product_key_used=False,
            ),
            fh,
            indent=2,
        )
    push_if_remote(done_path, f"seed_done_s{seed}.json")
    log(
        f"=== ALL TASKS FOR SEED s{seed} SUCCEEDED IN {total_wall_sec:.1f}s ({total_wall_sec / 60.0:.2f} min) ===",
        push_log=True,
    )


if __name__ == "__main__":
    main()
