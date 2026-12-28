"""Single-seed GPU runner executed inside each L40S pod (bl-tab-s0, bl-tab-s1, bl-tab-s2).

Builds the exact 37-dimensional causal feature matrices ONCE in memory, runs:
1) CatBoost YetiRank (GPU, 2,500 iterations, lr=0.05, depth in {6, 8}, dev5000 checkpoint grid)
2) DCN-v2 (Wang et al., WWW 2021; train-only z-score standardized 37-dim inputs; raw-37d parallel
   CrossNetV2 vs projected-128d + raw-37d CrossNetMix + DeepMLP [256,256,128]; 18 epochs AdamW + cosine LR,
   best epoch selected strictly on dev5000 ALL MRR)
and pushes per-model outputs immediately to S3 staging upon completion.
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

from whh.baselines.tabular.catboost_yetirank import train_and_eval_catboost_yetirank_grid
from whh.baselines.tabular.dcn_v2 import (
    PackedListwiseSplit,
    predict_dcn_v2_scores,
    train_and_select_dcn_v2,
)
from whh.baselines.tabular.features import (
    build_v7_causal_datasets,
    compute_train_zscore_stats,
)
from whh.baselines.tabular.metrics import pack_flat_scores
from whh import config as whh_config


def publish_artifact(local_path: str, artifact_uri: str) -> None:
    whh_config.publish_artifact(local_path, artifact_uri)


def export_eval_rows_meta(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(
            sid=int(r["sid"]),
            user=str(r["user"]),
            cls=str(r["cls"]),
            trap=bool(r["trap"]),
            gold_idx=int(r["gold_idx"]),
            n_cands=int(r["x37"].shape[0]),
            rk_mp_full=int(r["rk_mp_full"]),
            rk_pb_full=int(r["rk_pb_full"]),
        )
        for r in rows
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=[0, 1, 2])
    ap.add_argument("--ks-dir", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--v7-test-ranks-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-staging-prefix", default="")
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--catboost-iterations", type=int, default=2500)
    ap.add_argument("--catboost-task-type", default="GPU", choices=["GPU", "CPU"])
    ap.add_argument("--dcn-epochs", type=int, default=18)
    ap.add_argument("--dcn-batch-size", type=int, default=128)
    args = ap.parse_args()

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
        line = f"[{ts} | +{time.time() - t0:6.1f}s | s{seed}] {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push_log and args.artifact_staging_prefix:
            try:
                push_if_remote(log_file, f"live_s{seed}.log")
            except Exception as exc:
                print(f"[WARN] log push failed: {exc}", flush=True)

    log(
        f"=== Starting Tabular-v2 Seed Pod s{seed} (git_sha={args.git_sha}, "
        f"cuda={torch.cuda.is_available()}, device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) ===",
        push_log=True,
    )

    # 1. Build exact 37-dim causal datasets ONCE & verify mem_pop parity + zero dev_holdout touch
    cache_pkl = "/tmp/v7_37d_cache.pkl"
    t_feat = time.time()
    if os.path.exists(cache_pkl) and os.path.getsize(cache_pkl) > 0:
        import pickle

        log(f"Loading pre-built verified 37-dim feature cache from {cache_pkl}...", push_log=True)
        with open(cache_pkl, "rb") as cfh:
            train_rows, dev_rows, test_rows, feat_meta = pickle.load(cfh)
        feat_wall_sec = round(time.time() - t_feat, 2)
        log(f"Loaded verified 37-dim feature cache in {feat_wall_sec:.1f}s", push_log=True)
    else:
        import pickle

        train_rows, dev_rows, test_rows, feat_meta = build_v7_causal_datasets(
            ks_dir=args.ks_dir,
            dev_split_sids_path=args.dev_split_json,
            v7_test_ranks_jsonl_path=args.v7_test_ranks_jsonl,
            log_fn=lambda m: log(m, push_log=False),
            expected_dev5000_mem_pop_mrr=0.3424,
            expected_test_mem_pop_mrr=0.3577,
        )
        feat_wall_sec = round(time.time() - t_feat, 2)
        try:
            tmp_cache = f"{cache_pkl}.tmp"
            with open(tmp_cache, "wb") as cfh:
                pickle.dump((train_rows, dev_rows, test_rows, feat_meta), cfh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_cache, cache_pkl)
        except Exception as exc:
            log(f"[WARN] Could not persist local feature cache: {exc}", push_log=False)
        log(f"Feature build & parity verification finished in {feat_wall_sec:.1f}s", push_log=True)

    eval_meta_path = os.path.join(args.out_dir, f"eval_rows_meta_s{seed}.json")
    with open(eval_meta_path, "w", encoding="utf-8") as fh:
        json.dump(
            dict(
                seed=seed,
                git_sha=args.git_sha,
                feature_build_wall_sec=feat_wall_sec,
                feature_meta=feat_meta,
                dev5000_rows=export_eval_rows_meta(dev_rows),
                test_19790_rows=export_eval_rows_meta(test_rows),
            ),
            fh,
        )
    push_if_remote(eval_meta_path, f"eval_rows_meta_s{seed}.json")

    # 2. CatBoost YetiRank (depths 6 and 8, checkpoints {500, 1000, 1500, 2000, 2500} on dev5000)
    log("=== Phase 1/2: Training CatBoost YetiRank (depths 6 & 8) ===", push_log=True)
    t_cb = time.time()
    cb_ckpts = tuple(
        sorted({min(args.catboost_iterations, c) for c in (500, 1000, 1500, 2000, 2500) if c <= args.catboost_iterations} | {args.catboost_iterations})
    )
    cb_out = train_and_eval_catboost_yetirank_grid(
        train_rows=train_rows,
        dev_rows=dev_rows,
        test_rows=test_rows,
        seed=seed,
        depths=(6, 8),
        iterations=args.catboost_iterations,
        eval_checkpoints=cb_ckpts,
        learning_rate=0.05,
        task_type=args.catboost_task_type,
        log_fn=lambda m: log(m, push_log=False),
    )
    cb_wall_sec = round(time.time() - t_cb, 2)

    cb_npz_dict: dict[str, np.ndarray] = {}
    cb_json_by_depth: dict[str, Any] = {}
    for depth_int, d_res in cb_out["by_depth"].items():
        dv_flat, dv_lens = pack_flat_scores(d_res["dev_scores"])
        te_flat, te_lens = pack_flat_scores(d_res["test_scores"])
        cb_npz_dict[f"d{depth_int}_dev_scores"] = dv_flat
        cb_npz_dict[f"d{depth_int}_dev_lengths"] = dv_lens
        cb_npz_dict[f"d{depth_int}_test_scores"] = te_flat
        cb_npz_dict[f"d{depth_int}_test_lengths"] = te_lens
        cb_json_by_depth[str(depth_int)] = {
            k: v for k, v in d_res.items() if k not in ("dev_scores", "test_scores")
        }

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
            f"d={d}: best_ntree={r['best_ntree_on_dev5000']} dev5000_ALL={r['best_dev5000_mrr']:.4f}"
            for d, r in cb_json_by_depth.items()
        ),
        push_log=True,
    )
    del cb_out, cb_npz_dict
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Train-only z-score standardization & DCN-v2 training on GPU
    log("=== Phase 2/2: Computing train-only z-score stats & training DCN-v2 variants ===", push_log=True)
    t_dcn = time.time()
    mean_37, std_37 = compute_train_zscore_stats(train_rows)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    packed_train = PackedListwiseSplit(train_rows, mean_37, std_37, device=device_str)
    packed_dev = PackedListwiseSplit(dev_rows, mean_37, std_37, device=device_str)
    packed_test = PackedListwiseSplit(test_rows, mean_37, std_37, device=device_str)

    # Free Python train_rows dicts now that tensors are packed contiguously
    del train_rows
    gc.collect()

    dcn_configs = [
        ("raw37_parallel_ce", "raw37_parallel", 0.0),
        ("proj128_dual_cross_ce", "proj128_dual_cross", 0.0),
        ("proj128_dual_cross_ce_hn", "proj128_dual_cross", 0.25),
    ]
    dcn_npz_dict: dict[str, np.ndarray] = {
        "train_mean_37": mean_37,
        "train_std_37": std_37,
    }
    dcn_json_by_cfg: dict[str, Any] = {}
    dcn_ckpts: dict[str, Any] = {}

    for cfg_name, arch_variant, hn_w in dcn_configs:
        log(f"Training DCN-v2 config={cfg_name} (variant={arch_variant}, hn_weight={hn_w})...", push_log=False)
        res = train_and_select_dcn_v2(
            packed_train=packed_train,
            packed_dev=packed_dev,
            dev_rows=dev_rows,
            seed=seed,
            variant=arch_variant,
            epochs=args.dcn_epochs,
            batch_size=args.dcn_batch_size,
            lr=1e-3,
            weight_decay=1e-2,
            hn_weight=hn_w,
            l2_delta_weight=1e-4,
            log_fn=lambda m: log(m, push_log=False),
        )
        # Predict test_19790 ONLY at the dev5000-locked best_epoch checkpoint
        test_scores = predict_dcn_v2_scores(res["model"], packed_test)
        dv_flat, dv_lens = pack_flat_scores(res["dev_scores"])
        te_flat, te_lens = pack_flat_scores(test_scores)
        dcn_npz_dict[f"{cfg_name}_dev_scores"] = dv_flat
        dcn_npz_dict[f"{cfg_name}_dev_lengths"] = dv_lens
        dcn_npz_dict[f"{cfg_name}_test_scores"] = te_flat
        dcn_npz_dict[f"{cfg_name}_test_lengths"] = te_lens
        dcn_ckpts[cfg_name] = dict(
            best_epoch=res["best_epoch"],
            best_dev5000_mrr=res["best_dev5000_mrr"],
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
            best_dev5000_summary=res["best_dev5000_summary"],
            epoch_history=res["epoch_history"],
            train_wall_sec=res["train_wall_sec"],
        )
        del res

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
                zscore_normalization="train_only_float64_two_pass",
                train_mean_37=[round(float(x), 6) for x in mean_37],
                train_std_37=[round(float(x), 6) for x in std_37],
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
            f"{k}: best_ep={r['best_epoch_on_dev5000']} dev5000_ALL={r['best_dev5000_mrr']:.4f}"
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
                feature_build_wall_sec=feat_wall_sec,
                catboost_wall_sec=cb_wall_sec,
                dcn_v2_wall_sec=dcn_wall_sec,
                total_wall_sec=total_wall_sec,
                dev_holdout_touched=False,
            ),
            fh,
            indent=2,
        )
    push_if_remote(done_path, f"seed_done_s{seed}.json")
    log(f"=== ALL TASKS FOR SEED s{seed} SUCCEEDED IN {total_wall_sec:.1f}s ({total_wall_sec / 60.0:.2f} min) ===", push_log=True)


if __name__ == "__main__":
    main()
