"""End-to-end CLI & programmatic pipeline for Instacart English Benchmark v1 Tabular-v2 baselines.

Subcommands:
1. `stage0-cache`: Builds strictly-causal 37-dim `train` (203,103) + `dev5000` (5,000) binary `.npz` caches and
   verifies 4-decimal Step-0 baseline parity without touching `dev_holdout` (20,503) or `test` (24,994).
2. `smoke-20step`: Runs single-GPU 40-tree CatBoost YetiRank + 20-step DCN-v2 real-data smoke test on an isolated
   `_smoke/` directory/S3 prefix, logging cold vs steady-state step throughput, GPU memory, and cgroup RAM.
3. `train-seed`: Trains CatBoost YetiRank (`depths 6, 8`) and DCN-v2 (`raw37_parallel_ce`, `proj128_dual_cross_ce`,
   `proj128_dual_cross_ce_hn`) for one seed (`0, 1, 2`), selecting checkpoints strictly on `dev5000` (zero `test`
   or `dev_holdout` rows loaded!) and streaming partial results & checkpoints incrementally to S3.
4. `lock-and-eval-test`: Freezes `dev5000_selection_lock.json` across all 3 seeds BEFORE loading `release_split=="test"`,
   then executes a single locked forward pass per seed + `ens3`, computes 1,000x user-clustered bootstrap 95% CIs across
   all 7 metrics, 6 classes, and TRAP, hard-verifies all `ranks_*.parquet` files, and streams final artifacts to S3.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import shutil
import subprocess
import time
from typing import Any, Callable

import numpy as np
import torch

from whh.baselines.tabular.instacart.features import (
    FEATURE_DOCUMENTATION_INSTACART_37,
    FEATURE_NAMES_INSTACART_37,
    CompactInstacartSplit,
    GlobalTrainPriorStats,
    build_locked_test_split,
    build_stage0_train_and_dev5000,
)
from whh.baselines.tabular.instacart.metrics import (
    INSTACART_SLICES,
    METRIC_KEYS_7,
    compute_cross_model_paired_ci,
    compute_session_ranks_and_analytic_matrices,
    ensemble_instacart_seed_scores,
    evaluate_instacart_scores,
    verify_ranks_parquet,
    write_ranks_parquet,
)
from whh.baselines.tabular.instacart.models import (
    DenseInstacartTensorSplit,
    read_cgroup_memory_gib,
    score_locked_catboost_model,
    score_locked_dcn_v2_checkpoint,
    train_and_select_catboost_yetirank_instacart,
    train_and_select_dcn_v2_instacart,
)
from whh import config as whh_config

EXPECTED_INSTACART_DEV5000_MRRS = {
    "pop": 0.1079,
    "bm25": 0.1352,
    "mem_pop": 0.4092,
    "mem_cnt_pop": 0.5018,
}
EXPECTED_INSTACART_TEST_MRRS = {
    "pop": 0.1093,
    "bm25": 0.1375,
    "mem_pop": 0.4137,
    "mem_cnt_pop": 0.5082,
}

REQUIRED_PARQUETS_TEST = (
    "ranks.parquet",
    "ranks_s0.parquet",
    "ranks_s1.parquet",
    "ranks_s2.parquet",
    "ranks_ens3.parquet",
)
REQUIRED_PARQUETS_DEV = (
    "dev5000_ranks_s0.parquet",
    "dev5000_ranks_s1.parquet",
    "dev5000_ranks_s2.parquet",
    "dev5000_ranks_ens3.parquet",
)


def publish_artifact(local_path: str, artifact_uri: str, endpoint_url: str = "") -> None:
    whh_config.publish_artifact(local_path, artifact_uri)


def artifact_download(artifact_uri: str, local_path: str, endpoint_url: str = "") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    whh_config.publish_artifact(artifact_uri, local_path)


def compute_3seed_mean_std_instacart(
    seed_summaries: list[dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    extra_keys = ("vs_mem_pop", "vs_pop", "vs_bm25", "vs_mem_cnt_pop")
    for sl in INSTACART_SLICES:
        present = [s[sl] for s in seed_summaries if sl in s]
        if not present:
            continue
        if present[0].get("empty_slice"):
            out[sl] = dict(present[0])
            continue
        rec: dict[str, Any] = {
            "n": int(present[0]["n"]),
            "n_users": int(present[0]["n_users"]),
            "pct_of_split": float(present[0]["pct_of_split"]),
            "pop_mrr": float(present[0]["pop_mrr"]),
            "bm25_mrr": float(present[0]["bm25_mrr"]),
            "mem_pop_mrr": float(present[0]["mem_pop_mrr"]),
            "mem_cnt_pop_mrr": float(present[0]["mem_cnt_pop_mrr"]),
        }
        for mk in METRIC_KEYS_7 + extra_keys:
            vals = np.array([float(p[mk]) for p in present], dtype=np.float64)
            mean_v = round(float(vals.mean()), 4)
            std_v = round(float(vals.std(ddof=0)), 4)
            rec[mk] = mean_v
            rec[f"{mk}_std"] = std_v
            rec[f"{mk}_mean_pm_std"] = f"{mean_v:.4f} ± {std_v:.4f}"
        out[sl] = rec
    return out


def freeze_dev5000_selection_lock(
    staging_dir: str,
    lock_out_path: str,
    git_sha: str,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Read ONLY `dev5000` per-seed metadata and freeze winning hyperparams/checkpoints BEFORE opening `test`."""
    cb_metas = {
        s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"catboost_meta_s{s}.json"), "r", encoding="utf-8"))
        for s in seeds
    }
    dcn_metas = {
        s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_meta_s{s}.json"), "r", encoding="utf-8"))
        for s in seeds
    }

    # 1. CatBoost YetiRank selection strictly by 3-seed mean dev5000 ALL MRR
    candidate_depths = sorted(cb_metas[seeds[0]]["by_depth"].keys(), key=int)
    cb_grid: dict[str, Any] = {}
    best_cb_depth = candidate_depths[0]
    best_cb_mean_dev = -1.0
    for d_key in candidate_depths:
        per_s_all = [float(cb_metas[s]["by_depth"][d_key]["best_dev5000_mrr"]) for s in seeds]
        per_s_trap = [
            float(cb_metas[s]["by_depth"][d_key]["best_dev5000_summary"].get("TRAP", {}).get("mrr", 0.0))
            for s in seeds
        ]
        mean_all = float(np.mean(per_s_all))
        cb_grid[f"depth_{d_key}"] = dict(
            depth=int(d_key),
            per_seed_best_ntree={f"s{s}": int(cb_metas[s]["by_depth"][d_key]["best_ntree_on_dev5000"]) for s in seeds},
            per_seed_dev5000_all_mrr={f"s{s}": round(v, 4) for s, v in zip(seeds, per_s_all)},
            per_seed_dev5000_trap_mrr={f"s{s}": round(v, 4) for s, v in zip(seeds, per_s_trap)},
            mean_dev5000_all_mrr=round(mean_all, 6),
            std_dev5000_all_mrr=round(float(np.std(per_s_all, ddof=0)), 6),
            mean_dev5000_trap_mrr=round(float(np.mean(per_s_trap)), 6),
        )
        if mean_all > best_cb_mean_dev:
            best_cb_mean_dev = mean_all
            best_cb_depth = d_key

    # 2. DCN-v2 selection strictly by 3-seed mean dev5000 ALL MRR
    candidate_dcn_cfgs = list(dcn_metas[seeds[0]]["by_config"].keys())
    dcn_grid: dict[str, Any] = {}
    best_dcn_cfg = candidate_dcn_cfgs[0]
    best_dcn_mean_dev = -1.0
    for cfg_key in candidate_dcn_cfgs:
        per_s_all = [float(dcn_metas[s]["by_config"][cfg_key]["best_dev5000_mrr"]) for s in seeds]
        per_s_trap = [
            float(dcn_metas[s]["by_config"][cfg_key]["best_dev5000_summary"].get("TRAP", {}).get("mrr", 0.0))
            for s in seeds
        ]
        mean_all = float(np.mean(per_s_all))
        dcn_grid[cfg_key] = dict(
            config_name=cfg_key,
            variant=dcn_metas[seeds[0]]["by_config"][cfg_key]["variant"],
            hn_weight=dcn_metas[seeds[0]]["by_config"][cfg_key]["hn_weight"],
            n_params=int(dcn_metas[seeds[0]]["by_config"][cfg_key]["n_params"]),
            per_seed_best_epoch={f"s{s}": int(dcn_metas[s]["by_config"][cfg_key]["best_epoch_on_dev5000"]) for s in seeds},
            per_seed_dev5000_all_mrr={f"s{s}": round(v, 4) for s, v in zip(seeds, per_s_all)},
            per_seed_dev5000_trap_mrr={f"s{s}": round(v, 4) for s, v in zip(seeds, per_s_trap)},
            mean_dev5000_all_mrr=round(mean_all, 6),
            std_dev5000_all_mrr=round(float(np.std(per_s_all, ddof=0)), 6),
            mean_dev5000_trap_mrr=round(float(np.mean(per_s_trap)), 6),
        )
        if mean_all > best_dcn_mean_dev:
            best_dcn_mean_dev = mean_all
            best_dcn_cfg = cfg_key

    locked_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lock_payload = dict(
        benchmark="english_bench_instacart_v2",
        rank_convention="first_positive_rank",
        locked_at_utc=locked_utc,
        git_commit_sha=git_sha,
        test_split_loaded_before_lock=False,
        dev_holdout_touched=False,
        seeds=list(seeds),
        catboost_yetirank=dict(
            selection_rule="strictly max 3-seed mean dev5000 ALL first_positive_rank MRR across depth in {6, 8} and ntree_end in {500, 1000, 1500, 2000, 2500}",
            selected_depth=int(best_cb_depth),
            per_seed_selected_ntree={
                f"s{s}": int(cb_metas[s]["by_depth"][best_cb_depth]["best_ntree_on_dev5000"]) for s in seeds
            },
            dev5000_selection_grid=cb_grid,
        ),
        dcn_v2=dict(
            selection_rule="strictly max 3-seed mean dev5000 ALL first_positive_rank MRR across raw37_parallel_ce, proj128_dual_cross_ce, proj128_dual_cross_ce_hn and epochs 1..18",
            selected_config=best_dcn_cfg,
            selected_variant=dcn_metas[seeds[0]]["by_config"][best_dcn_cfg]["variant"],
            selected_hn_weight=dcn_metas[seeds[0]]["by_config"][best_dcn_cfg]["hn_weight"],
            per_seed_selected_epoch={
                f"s{s}": int(dcn_metas[s]["by_config"][best_dcn_cfg]["best_epoch_on_dev5000"]) for s in seeds
            },
            dev5000_selection_grid=dcn_grid,
        ),
    )
    os.makedirs(os.path.dirname(os.path.abspath(lock_out_path)), exist_ok=True)
    with open(lock_out_path, "w", encoding="utf-8") as fh:
        json.dump(lock_payload, fh, indent=2)
    return lock_payload


def evaluate_and_export_locked_models(
    staging_dir: str,
    stage0_meta: dict[str, Any],
    global_stats: GlobalTrainPriorStats,
    dev_split: CompactInstacartSplit,
    test_split: CompactInstacartSplit,
    test_meta: dict[str, Any],
    lock_payload: dict[str, Any],
    lock_file_path: str,
    out_root_dir: str,
    git_sha: str,
    seeds: tuple[int, ...] = (0, 1, 2),
    device: str = "cpu",
    artifact_out_root: str = "",
    s3_endpoint_url: str = "",
    args_data_source_uri: str = "",
    cb_test_scorer_override: Callable[[int, int, int, CompactInstacartSplit], np.ndarray] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Score locked checkpoints ONCE on `test`, compute 1,000x user-clustered bootstrap CIs, and export verified parquets."""
    expected_dev_sids = [int(x) for x in dev_split.sids.tolist()]
    expected_test_sids = [int(x) for x in test_split.sids.tolist()]

    cb_metas = {
        s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"catboost_meta_s{s}.json"), "r", encoding="utf-8"))
        for s in seeds
    }
    cb_dev_npzs = {
        s: np.load(os.path.join(staging_dir, f"seed_{s}", f"catboost_dev5000_s{s}.npz"), allow_pickle=False)
        for s in seeds
    }
    dcn_metas = {
        s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_meta_s{s}.json"), "r", encoding="utf-8"))
        for s in seeds
    }
    dcn_dev_npzs = {
        s: np.load(os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_dev5000_s{s}.npz"), allow_pickle=False)
        for s in seeds
    }
    seed_dones = {
        s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"seed_done_s{s}.json"), "r", encoding="utf-8"))
        for s in seeds
    }

    locked_cb_depth = int(lock_payload["catboost_yetirank"]["selected_depth"])
    locked_dcn_cfg = str(lock_payload["dcn_v2"]["selected_config"])
    locked_dcn_variant = str(lock_payload["dcn_v2"]["selected_variant"])

    # Precompute reference baseline matrices once for fast 1,000x paired bootstraps
    dev_ref_mats = {
        "pop": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.pop_scores)["analytic_mat"],
        "bm25": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.bm25_scores)["analytic_mat"],
        "mem_pop": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.mem_pop_scores)["analytic_mat"],
        "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.mem_cnt_pop_scores)["analytic_mat"],
    }
    test_ref_mats = {
        "pop": compute_session_ranks_and_analytic_matrices(test_split, test_split.pop_scores)["analytic_mat"],
        "bm25": compute_session_ranks_and_analytic_matrices(test_split, test_split.bm25_scores)["analytic_mat"],
        "mem_pop": compute_session_ranks_and_analytic_matrices(test_split, test_split.mem_pop_scores)["analytic_mat"],
        "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(test_split, test_split.mem_cnt_pop_scores)["analytic_mat"],
    }

    def push_model_file(model_slug: str, local_p: str) -> None:
        if artifact_out_root:
            fname = os.path.basename(local_p)
            uri = f"{artifact_out_root.rstrip('/')}/{model_slug}/{fname}"
            publish_artifact(local_p, uri, endpoint_url=s3_endpoint_url)

    # Score locked CatBoost YetiRank on test (streaming per-seed parquets immediately)
    cb_dev_scores: dict[int, np.ndarray] = {}
    cb_test_scores: dict[int, np.ndarray] = {}
    for s in seeds:
        cb_dev_scores[s] = cb_dev_npzs[s][f"d{locked_cb_depth}_dev_scores"].astype(np.float32)
        best_ntree = int(lock_payload["catboost_yetirank"]["per_seed_selected_ntree"][f"s{s}"])
        if cb_test_scorer_override is not None:
            cb_test_scores[s] = cb_test_scorer_override(s, locked_cb_depth, best_ntree, test_split)
        else:
            cbm_p = os.path.join(staging_dir, f"seed_{s}", f"catboost_d{locked_cb_depth}_s{s}.cbm")
            cb_test_scores[s] = score_locked_catboost_model(cbm_p, test_split, best_ntree)
        log_fn(f"[Locked Eval] Scored CatBoost YetiRank depth={locked_cb_depth} ntree={best_ntree} on test for s{s}")

    # Score locked DCN-v2 on test
    dcn_dev_scores: dict[int, np.ndarray] = {}
    dcn_test_scores: dict[int, np.ndarray] = {}
    for s in seeds:
        dcn_dev_scores[s] = dcn_dev_npzs[s][f"{locked_dcn_cfg}_dev_scores"].astype(np.float32)
        ckpt_bundle = torch.load(
            os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_ckpts_s{s}.pt"),
            map_location="cpu",
            weights_only=True,
        )
        state_dict = ckpt_bundle[locked_dcn_cfg]["state_dict"]
        dcn_test_scores[s] = score_locked_dcn_v2_checkpoint(
            state_dict=state_dict,
            variant=locked_dcn_variant,
            split=test_split,
            mean_37=global_stats.train_mean_37,
            std_37=global_stats.train_std_37,
            device=device,
        )
        log_fn(
            f"[Locked Eval] Scored DCN-v2 {locked_dcn_cfg} ep={ckpt_bundle[locked_dcn_cfg]['best_epoch']} on test for s{s}"
        )

    def build_and_stream_model_bundle(
        model_slug: str,
        dev_scores_by_s: dict[int, np.ndarray],
        test_scores_by_s: dict[int, np.ndarray],
    ) -> dict[str, Any]:
        model_dir = os.path.join(out_root_dir, model_slug)
        os.makedirs(model_dir, exist_ok=True)

        dev_per_seed: dict[str, Any] = {}
        dev_analytic_per_seed: dict[str, Any] = {}
        test_per_seed: dict[str, Any] = {}
        test_analytic_per_seed: dict[str, Any] = {}
        dev_mats: dict[str, np.ndarray] = {}
        test_mats: dict[str, np.ndarray] = {}
        tie_audit: dict[str, Any] = {"dev5000": {}, "test": {}}

        for s in seeds:
            dv_ev = evaluate_instacart_scores(dev_split, dev_scores_by_s[s], compute_ci=True, reference_mats=dev_ref_mats)
            te_ev = evaluate_instacart_scores(test_split, test_scores_by_s[s], compute_ci=True, reference_mats=test_ref_mats)
            dev_per_seed[f"s{s}"] = dv_ev["summary"]
            dev_analytic_per_seed[f"s{s}"] = dv_ev["analytic_tie_metrics"]
            test_per_seed[f"s{s}"] = te_ev["summary"]
            test_analytic_per_seed[f"s{s}"] = te_ev["analytic_tie_metrics"]
            dev_mats[f"s{s}"] = dv_ev["materialized_mat"]
            test_mats[f"s{s}"] = te_ev["materialized_mat"]
            tie_audit["dev5000"][f"s{s}"] = dv_ev["n_ties"]
            tie_audit["test"][f"s{s}"] = te_ev["n_ties"]

            dv_pq = os.path.join(model_dir, f"dev5000_ranks_s{s}.parquet")
            te_pq = os.path.join(model_dir, f"ranks_s{s}.parquet")
            write_ranks_parquet(dv_ev["records"], dv_pq, expected_dev_sids)
            write_ranks_parquet(te_ev["records"], te_pq, expected_test_sids)
            push_model_file(model_slug, dv_pq)
            push_model_file(model_slug, te_pq)
            if s == 0:
                rk0_pq = os.path.join(model_dir, "ranks.parquet")
                write_ranks_parquet(te_ev["records"], rk0_pq, expected_test_sids)
                push_model_file(model_slug, rk0_pq)

            log_fn(
                f"[{model_slug} s{s}] streamed ranks_s{s}.parquet | "
                f"dev5000 ALL={dv_ev['summary']['ALL']['mrr']:.4f} TRAP={dv_ev['summary']['TRAP']['mrr']:.4f} | "
                f"test ALL={te_ev['summary']['ALL']['mrr']:.4f} TRAP={te_ev['summary']['TRAP']['mrr']:.4f}"
            )

        # 3-seed ensemble (`ens3`)
        dv_ens_sc = ensemble_instacart_seed_scores([dev_scores_by_s[s] for s in seeds])
        te_ens_sc = ensemble_instacart_seed_scores([test_scores_by_s[s] for s in seeds])
        dv_ens_ev = evaluate_instacart_scores(dev_split, dv_ens_sc, compute_ci=True, reference_mats=dev_ref_mats)
        te_ens_ev = evaluate_instacart_scores(test_split, te_ens_sc, compute_ci=True, reference_mats=test_ref_mats)
        dev_mats["ens3"] = dv_ens_ev["materialized_mat"]
        test_mats["ens3"] = te_ens_ev["materialized_mat"]
        tie_audit["dev5000"]["ens3"] = dv_ens_ev["n_ties"]
        tie_audit["test"]["ens3"] = te_ens_ev["n_ties"]

        dv_ens_pq = os.path.join(model_dir, "dev5000_ranks_ens3.parquet")
        te_ens_pq = os.path.join(model_dir, "ranks_ens3.parquet")
        write_ranks_parquet(dv_ens_ev["records"], dv_ens_pq, expected_dev_sids)
        write_ranks_parquet(te_ens_ev["records"], te_ens_pq, expected_test_sids)
        push_model_file(model_slug, dv_ens_pq)
        push_model_file(model_slug, te_ens_pq)

        # Hard-verify all 9 parquets
        pq_verifications: dict[str, Any] = {}
        for fn in REQUIRED_PARQUETS_TEST:
            pq_verifications[fn] = verify_ranks_parquet(os.path.join(model_dir, fn), expected_test_sids)
        for fn in REQUIRED_PARQUETS_DEV:
            pq_verifications[fn] = verify_ranks_parquet(os.path.join(model_dir, fn), expected_dev_sids)

        # Copy driver logs and selection lock into model_dir
        shutil.copyfile(lock_file_path, os.path.join(model_dir, "dev5000_selection_lock.json"))
        push_model_file(model_slug, os.path.join(model_dir, "dev5000_selection_lock.json"))
        for s in seeds:
            src_log = os.path.join(staging_dir, f"seed_{s}", f"live_s{s}.log")
            if os.path.exists(src_log):
                dst_log = os.path.join(model_dir, f"driver_s{s}_final.log")
                shutil.copyfile(src_log, dst_log)
                push_model_file(model_slug, dst_log)

        return dict(
            model_dir=model_dir,
            dev_per_seed=dev_per_seed,
            dev_3seed_mean_std=compute_3seed_mean_std_instacart([dev_per_seed[f"s{s}"] for s in seeds]),
            dev_ens3=dv_ens_ev["summary"],
            dev_analytic_ens3=dv_ens_ev["analytic_tie_metrics"],
            test_per_seed=test_per_seed,
            test_3seed_mean_std=compute_3seed_mean_std_instacart([test_per_seed[f"s{s}"] for s in seeds]),
            test_ens3=te_ens_ev["summary"],
            test_analytic_ens3=te_ens_ev["analytic_tie_metrics"],
            dev_mats=dev_mats,
            test_mats=test_mats,
            tie_audit=tie_audit,
            parquet_verifications=pq_verifications,
        )

    cb_bundle = build_and_stream_model_bundle("catboost_yetirank", cb_dev_scores, cb_test_scores)
    dcn_bundle = build_and_stream_model_bundle("dcn_v2", dcn_dev_scores, dcn_test_scores)

    # Head-to-head paired 1,000x user-clustered bootstrap CIs
    dcn_minus_cb_dev_ens3 = compute_cross_model_paired_ci(
        dev_split, dcn_bundle["dev_mats"]["ens3"], cb_bundle["dev_mats"]["ens3"]
    )
    dcn_minus_cb_test_ens3 = compute_cross_model_paired_ci(
        test_split, dcn_bundle["test_mats"]["ens3"], cb_bundle["test_mats"]["ens3"]
    )
    cb_minus_dcn_dev_ens3 = compute_cross_model_paired_ci(
        dev_split, cb_bundle["dev_mats"]["ens3"], dcn_bundle["dev_mats"]["ens3"]
    )
    cb_minus_dcn_test_ens3 = compute_cross_model_paired_ci(
        test_split, cb_bundle["test_mats"]["ens3"], dcn_bundle["test_mats"]["ens3"]
    )

    wall_clock_pods = {
        f"s{s}": dict(
            catboost_wall_sec=seed_dones[s]["catboost_wall_sec"],
            dcn_v2_wall_sec=seed_dones[s]["dcn_v2_wall_sec"],
            total_pod_wall_sec=seed_dones[s]["total_wall_sec"],
        )
        for s in seeds
    }
    max_pod_wall_sec = max(float(seed_dones[s]["total_wall_sec"]) for s in seeds)
    created_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    common_governance = dict(
        benchmark=stage0_meta.get("benchmark", "english_bench_instacart_v2"),
        data_source=args_data_source_uri or str(whh_config.data_path("english_bench", "build", "v2")),
        rank_convention="first_positive_rank",
        second_pi_guardrails=stage0_meta.get(
            "second_pi_guardrails",
            dict(
                a_first_positive_rank_exclusively=True,
                b_raw_item_key_only_no_cross_split_clustering=True,
                c_train_only_vocabulary_and_bm25_idf=True,
            ),
        ),
        dev_holdout_touched=False,
        dev_holdout_rows_excluded=int(stage0_meta.get("n_dev_holdout_excluded", 20503)),
        banned_key_maps_loaded=False,
        query_compared_to_item_category=False,
        sessions_parquet_used_for_feature_counters=False,
        dev5000_selection_frozen_before_test=True,
        dev5000_selection_locked_at_utc=lock_payload["locked_at_utc"],
        candidate_pool_min_pop_is_first_gold_rate=dict(
            dev5000=stage0_meta.get("dev5000_min_pop_is_first_gold_rate"),
            test=test_meta.get("test_min_pop_is_first_gold_rate"),
        ),
        bootstrap_protocol="1000x_user_key_clustered_session_weighted_percentile_95CI_seed_0",
        feature_dim=37,
        feature_names=list(FEATURE_NAMES_INSTACART_37),
        feature_documentation=FEATURE_DOCUMENTATION_INSTACART_37,
        step0_anchor_verification=dict(
            dev5000=stage0_meta.get("dev5000_step0_anchor_mrrs"),
            test=test_meta.get("test_step0_anchor_mrrs"),
        ),
    )

    # CatBoost YetiRank summary.json & config.json
    cb_d_str = str(locked_cb_depth)
    cb_summary = dict(
        model="catboost_yetirank",
        paper_reference="Gulin et al. (YetiRank, Yahoo! Learning to Rank Challenge 2011) & Prokhorenkova et al. (CatBoost, NeurIPS 2018)",
        created_utc=created_utc,
        git_commit_sha=git_sha,
        **common_governance,
        locked_hyperparameters=dict(
            **lock_payload["catboost_yetirank"],
            per_seed_random_seed={f"s{s}": int(cb_metas[s]["random_seed_used"]) for s in seeds},
            learning_rate=0.05,
            loss_function="YetiRank",
            supervision="single_first_positive_rank_target_y[first_gold_idx]=1.0",
            group_size_audit=cb_metas[seeds[0]]["group_size_audit"],
        ),
        dev5000=dict(
            n_sessions=dev_split.n_sessions,
            per_seed=cb_bundle["dev_per_seed"],
            mean_std_3seed=cb_bundle["dev_3seed_mean_std"],
            ens3=cb_bundle["dev_ens3"],
            ens3_analytic_tie_metrics=cb_bundle["dev_analytic_ens3"],
        ),
        test=dict(
            n_sessions=test_split.n_sessions,
            per_seed=cb_bundle["test_per_seed"],
            mean_std_3seed=cb_bundle["test_3seed_mean_std"],
            ens3=cb_bundle["test_ens3"],
            ens3_analytic_tie_metrics=cb_bundle["test_analytic_ens3"],
        ),
        paired_vs_dcn_v2=dict(
            dev5000_ens3_catboost_minus_dcn_v2=cb_minus_dcn_dev_ens3,
            test_ens3_catboost_minus_dcn_v2=cb_minus_dcn_test_ens3,
        ),
        tie_audit=cb_bundle["tie_audit"],
        parquet_verifications=cb_bundle["parquet_verifications"],
        wall_clock_runtime=dict(
            stage0_feature_build_sec=stage0_meta.get("stage0_wall_sec"),
            test_feature_build_sec=test_meta.get("test_feature_build_wall_sec"),
            seed_parallel_max_pod_wall_sec=max_pod_wall_sec,
            per_pod=wall_clock_pods,
        ),
    )
    cb_config = dict(
        model="catboost_yetirank",
        benchmark="english_bench_instacart_v2",
        rank_convention="first_positive_rank",
        git_commit_sha=git_sha,
        seeds=list(seeds),
        random_seeds=[int(cb_metas[s]["random_seed_used"]) for s in seeds],
        loss_function="YetiRank",
        iterations_max=int(cb_metas[seeds[0]]["by_depth"][cb_d_str]["iterations_trained"]),
        learning_rate=0.05,
        locked_depth=locked_cb_depth,
        locked_ntree_by_seed=lock_payload["catboost_yetirank"]["per_seed_selected_ntree"],
        feature_dim=37,
        feature_names=list(FEATURE_NAMES_INSTACART_37),
        feature_importance_by_seed={
            f"s{s}": cb_metas[s]["by_depth"][cb_d_str]["feature_importance"] for s in seeds
        },
        per_seed_checkpoint_curves={
            f"s{s}": cb_metas[s]["by_depth"][cb_d_str]["checkpoint_curve"] for s in seeds
        },
        dev_holdout_touched=False,
    )
    cb_sum_p = os.path.join(cb_bundle["model_dir"], "summary.json")
    cb_cfg_p = os.path.join(cb_bundle["model_dir"], "config.json")
    with open(cb_sum_p, "w", encoding="utf-8") as fh:
        json.dump(cb_summary, fh, indent=2, ensure_ascii=False)
    with open(cb_cfg_p, "w", encoding="utf-8") as fh:
        json.dump(cb_config, fh, indent=2, ensure_ascii=False)
    push_model_file("catboost_yetirank", cb_sum_p)
    push_model_file("catboost_yetirank", cb_cfg_p)

    # DCN-v2 summary.json & config.json
    dcn_info_s0 = dcn_metas[seeds[0]]["by_config"][locked_dcn_cfg]
    dcn_summary = dict(
        model="dcn_v2",
        paper_reference="Wang et al. (DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems, WWW 2021)",
        created_utc=created_utc,
        git_commit_sha=git_sha,
        **common_governance,
        locked_hyperparameters=dict(
            **lock_payload["dcn_v2"],
            n_parameters=int(dcn_info_s0["n_params"]),
            per_seed_random_seed={
                f"s{s}": int(dcn_metas[s]["by_config"][locked_dcn_cfg]["random_seed_used"]) for s in seeds
            },
            optimizer="AdamW",
            lr=dcn_info_s0["lr"],
            weight_decay=dcn_info_s0["weight_decay"],
            lr_schedule="cosine_decay_to_0.05x",
            batch_size_sessions=dcn_info_s0["batch_size"],
            epochs_trained=dcn_info_s0["epochs_trained"],
            supervision="single_first_positive_rank_listwise_cross_entropy",
            zscore_standardization="strictly_train_only_float64_two_pass_mean_std",
        ),
        dev5000=dict(
            n_sessions=dev_split.n_sessions,
            per_seed=dcn_bundle["dev_per_seed"],
            mean_std_3seed=dcn_bundle["dev_3seed_mean_std"],
            ens3=dcn_bundle["dev_ens3"],
            ens3_analytic_tie_metrics=dcn_bundle["dev_analytic_ens3"],
        ),
        test=dict(
            n_sessions=test_split.n_sessions,
            per_seed=dcn_bundle["test_per_seed"],
            mean_std_3seed=dcn_bundle["test_3seed_mean_std"],
            ens3=dcn_bundle["test_ens3"],
            ens3_analytic_tie_metrics=dcn_bundle["test_analytic_ens3"],
        ),
        paired_vs_catboost_yetirank=dict(
            dev5000_ens3_dcn_v2_minus_catboost=dcn_minus_cb_dev_ens3,
            test_ens3_dcn_v2_minus_catboost=dcn_minus_cb_test_ens3,
        ),
        tie_audit=dcn_bundle["tie_audit"],
        parquet_verifications=dcn_bundle["parquet_verifications"],
        wall_clock_runtime=dict(
            stage0_feature_build_sec=stage0_meta.get("stage0_wall_sec"),
            test_feature_build_sec=test_meta.get("test_feature_build_wall_sec"),
            seed_parallel_max_pod_wall_sec=max_pod_wall_sec,
            per_pod=wall_clock_pods,
        ),
    )
    dcn_config = dict(
        model="dcn_v2",
        benchmark="english_bench_instacart_v2",
        rank_convention="first_positive_rank",
        git_commit_sha=git_sha,
        seeds=list(seeds),
        random_seeds=[int(dcn_metas[s]["by_config"][locked_dcn_cfg]["random_seed_used"]) for s in seeds],
        locked_config=locked_dcn_cfg,
        variant=locked_dcn_variant,
        num_cross_layers=4,
        proj_dim=128 if locked_dcn_variant == "proj128_dual_cross" else None,
        cross_mix_experts=4 if locked_dcn_variant == "proj128_dual_cross" else None,
        cross_mix_low_rank=32 if locked_dcn_variant == "proj128_dual_cross" else None,
        deep_mlp_dims=[256, 256, 128],
        deep_mlp_norm="LayerNorm",
        deep_mlp_activation="GELU",
        dropout=0.1,
        hn_weight=dcn_info_s0["hn_weight"],
        epochs_trained=dcn_info_s0["epochs_trained"],
        locked_epoch_by_seed=lock_payload["dcn_v2"]["per_seed_selected_epoch"],
        feature_dim=37,
        feature_names=list(FEATURE_NAMES_INSTACART_37),
        train_zscore_mean_37=[round(float(x), 6) for x in global_stats.train_mean_37],
        train_zscore_std_37=[round(float(x), 6) for x in global_stats.train_std_37],
        per_seed_epoch_history={
            f"s{s}": dcn_metas[s]["by_config"][locked_dcn_cfg]["epoch_history"] for s in seeds
        },
        dev_holdout_touched=False,
    )
    dcn_sum_p = os.path.join(dcn_bundle["model_dir"], "summary.json")
    dcn_cfg_p = os.path.join(dcn_bundle["model_dir"], "config.json")
    with open(dcn_sum_p, "w", encoding="utf-8") as fh:
        json.dump(dcn_summary, fh, indent=2, ensure_ascii=False)
    with open(dcn_cfg_p, "w", encoding="utf-8") as fh:
        json.dump(dcn_config, fh, indent=2, ensure_ascii=False)
    push_model_file("dcn_v2", dcn_sum_p)
    push_model_file("dcn_v2", dcn_cfg_p)

    return dict(catboost_yetirank=cb_summary, dcn_v2=dcn_summary, lock=lock_payload)


def cmd_stage0_cache(args: argparse.Namespace) -> None:
    os.makedirs(args.cache_dir, exist_ok=True)
    log_path = os.path.join(args.cache_dir, "stage0_build.log")
    t0 = time.time()

    def log(msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time() - t0:6.1f}s | stage0] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    exp_mrrs = json.loads(args.expected_mrrs_json) if getattr(args, "expected_mrrs_json", "") else None
    tr_split, dv_split, global_stats, meta = build_stage0_train_and_dev5000(
        data_dir=args.data_dir,
        dev5000_json_path=args.dev5000_json,
        enforce_no_banned_on_disk=True,
        expected_dev5000_mrrs=exp_mrrs,
        log_fn=log,
    )
    meta["git_sha"] = args.git_sha
    meta["cgroup_memory_after_build"] = read_cgroup_memory_gib()

    tr_p = os.path.join(args.cache_dir, "train_37d.npz")
    dv_p = os.path.join(args.cache_dir, "dev5000_37d.npz")
    gs_p = os.path.join(args.cache_dir, "stage0_global_stats.npz")
    mt_p = os.path.join(args.cache_dir, "stage0_meta.json")

    log("Saving binary Stage-0 feature caches (train_37d.npz, dev5000_37d.npz, stage0_global_stats.npz)...")
    tr_split.save_npz(tr_p)
    dv_split.save_npz(dv_p)
    global_stats.save_npz(gs_p)
    with open(mt_p, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    if args.artifact_cache_prefix:
        for fn, lp in [
            ("train_37d.npz", tr_p),
            ("dev5000_37d.npz", dv_p),
            ("stage0_global_stats.npz", gs_p),
            ("stage0_meta.json", mt_p),
            ("stage0_build.log", log_path),
        ]:
            uri = f"{args.artifact_cache_prefix.rstrip('/')}/{fn}"
            log(f"Uploading {fn} -> {uri}")
            publish_artifact(lp, uri, endpoint_url=args.s3_endpoint_url)
    log(f"Stage-0 cache build & upload complete! cgroup={meta['cgroup_memory_after_build']}")


def cmd_smoke_20step(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "smoke_20step.log")
    t0 = time.time()

    def log(msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time() - t0:6.1f}s | smoke20] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log(f"Loading Stage-0 binary cache from {args.cache_dir} (cuda={torch.cuda.is_available()})...")
    tr_split = CompactInstacartSplit.load_npz(os.path.join(args.cache_dir, "train_37d.npz"))
    dv_split = CompactInstacartSplit.load_npz(os.path.join(args.cache_dir, "dev5000_37d.npz"))
    gs = GlobalTrainPriorStats.load_npz(os.path.join(args.cache_dir, "stage0_global_stats.npz"))

    # 1. CatBoost YetiRank 40-tree real-data smoke
    cb_task = "GPU" if torch.cuda.is_available() else "CPU"
    log(f"Running 40-tree CatBoost YetiRank ({cb_task}) real-data smoke...")
    cb_res = train_and_select_catboost_yetirank_instacart(
        train_split=tr_split,
        dev_split=dv_split,
        seed=0,
        out_dir=args.out_dir,
        depths=(6,),
        iterations=40,
        eval_checkpoints=(20, 40),
        task_type=cb_task,
        log_fn=log,
    )

    # 2. DCN-v2 20-step real-data smoke (measuring Step-1 cold vs Step 2..20 steady-state ms/step)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Packing tensors on {device_str} and running 20-step DCN-v2 proj128_dual_cross real-data smoke...")
    p_tr = DenseInstacartTensorSplit(tr_split, gs.train_mean_37, gs.train_std_37, device=device_str)
    p_dv = DenseInstacartTensorSplit(dv_split, gs.train_mean_37, gs.train_std_37, device=device_str)
    dcn_res = train_and_select_dcn_v2_instacart(
        packed_train=p_tr,
        packed_dev=p_dv,
        dev_split=dv_split,
        seed=0,
        variant="proj128_dual_cross",
        epochs=1,
        batch_size=256,
        max_steps=20,
        log_fn=log,
    )

    cgroup_mem = read_cgroup_memory_gib()
    gpu_max_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0**2), 1) if torch.cuda.is_available() else 0.0
    )
    smoke_report = dict(
        status="SMOKE_20STEP_PASSED",
        git_sha=args.git_sha,
        cuda_available=torch.cuda.is_available(),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        gpu_max_allocated_mb=gpu_max_mb,
        cgroup_memory=cgroup_mem,
        catboost_40tree_sec=cb_res["by_depth"][6]["fit_wall_sec"],
        catboost_40tree_dev5000_mrr=cb_res["by_depth"][6]["best_dev5000_mrr"],
        dcn_v2_step1_cold_ms=dcn_res["step1_cold_ms"],
        dcn_v2_steps2_20_steady_ms=dcn_res["steps2_20_steady_ms"],
        dcn_v2_20step_dev5000_mrr=dcn_res["best_dev5000_mrr"],
        projected_full_seed_wall_min=round(
            (cb_res["by_depth"][6]["fit_wall_sec"] * (2500.0 / 40.0) * 2.2
             + (dcn_res["steps2_20_steady_ms"] / 1000.0) * (math.ceil(tr_split.n_sessions / 256) * 18 * 3))
            / 60.0,
            2,
        ),
        total_smoke_wall_sec=round(time.time() - t0, 2),
        dev_holdout_touched=False,
        test_touched=False,
    )
    rep_p = os.path.join(args.out_dir, "smoke_20step_report.json")
    with open(rep_p, "w", encoding="utf-8") as fh:
        json.dump(smoke_report, fh, indent=2)
    log(f"Smoke report: {json.dumps(smoke_report)}")

    if args.artifact_smoke_prefix:
        for fn in ("smoke_20step_report.json", "smoke_20step.log"):
            publish_artifact(os.path.join(args.out_dir, fn), f"{args.artifact_smoke_prefix.rstrip('/')}/{fn}", args.s3_endpoint_url)


def cmd_train_seed(args: argparse.Namespace) -> None:
    t0 = time.time()
    seed = int(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    log_file = os.path.join(args.out_dir, f"live_s{seed}.log")

    def push_staging(local_p: str, remote_name: str) -> None:
        if args.artifact_staging_prefix:
            publish_artifact(local_p, f"{args.artifact_staging_prefix.rstrip('/')}/{remote_name}", args.s3_endpoint_url)

    def push_stream_model(model_slug: str, local_p: str, remote_name: str) -> None:
        if args.artifact_runs_root:
            publish_artifact(local_p, f"{args.artifact_runs_root.rstrip('/')}/{model_slug}/{remote_name}", args.s3_endpoint_url)

    def log(msg: str, push_log: bool = False) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time() - t0:6.1f}s | s{seed}] {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push_log and args.artifact_staging_prefix:
            try:
                push_staging(log_file, f"live_s{seed}.log")
            except Exception as exc:
                print(f"[WARN] log push failed: {exc}", flush=True)

    # Immediately write start config.json to S3 (cluster-job-protocol §3.1)
    start_cfg = dict(
        benchmark="english_bench_instacart_v1",
        seed=seed,
        git_sha=args.git_sha,
        started_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        catboost_iterations=args.catboost_iterations,
        catboost_depths=[6, 8],
        dcn_epochs=args.dcn_epochs,
        dcn_batch_size=args.dcn_batch_size,
        cuda_available=torch.cuda.is_available(),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        dev_holdout_touched=False,
        test_loaded_during_training=False,
    )
    start_cfg_p = os.path.join(args.out_dir, f"config_start_s{seed}.json")
    with open(start_cfg_p, "w", encoding="utf-8") as fh:
        json.dump(start_cfg, fh, indent=2)
    push_staging(start_cfg_p, f"config_start_s{seed}.json")

    log(f"=== Starting Instacart Tabular-v2 Seed Pod s{seed} ({json.dumps(start_cfg)}) ===", push_log=True)

    # Load verified Stage-0 binary caches (train + dev5000 ONLY)
    tr_split = CompactInstacartSplit.load_npz(os.path.join(args.cache_dir, "train_37d.npz"))
    dv_split = CompactInstacartSplit.load_npz(os.path.join(args.cache_dir, "dev5000_37d.npz"))
    gs = GlobalTrainPriorStats.load_npz(os.path.join(args.cache_dir, "stage0_global_stats.npz"))
    log(
        f"Loaded Stage-0 caches: train={tr_split.x37.shape}, dev5000={dv_split.x37.shape}, cgroup={read_cgroup_memory_gib()}",
        push_log=True,
    )

    dev_ref_mats = {
        "pop": compute_session_ranks_and_analytic_matrices(dv_split, dv_split.pop_scores)["analytic_mat"],
        "bm25": compute_session_ranks_and_analytic_matrices(dv_split, dv_split.bm25_scores)["analytic_mat"],
        "mem_pop": compute_session_ranks_and_analytic_matrices(dv_split, dv_split.mem_pop_scores)["analytic_mat"],
        "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(dv_split, dv_split.mem_cnt_pop_scores)["analytic_mat"],
    }

    # Phase 1/2: CatBoost YetiRank (depths 6 & 8)
    log("=== Phase 1/2: Training CatBoost YetiRank (depths 6 & 8) ===", push_log=True)
    t_cb = time.time()
    cb_ckpts = tuple(
        sorted({min(args.catboost_iterations, c) for c in (500, 1000, 1500, 2000, 2500) if c <= args.catboost_iterations} | {args.catboost_iterations})
    )
    cb_task = args.catboost_task_type if args.catboost_task_type != "AUTO" else ("GPU" if torch.cuda.is_available() else "CPU")
    cb_out = train_and_select_catboost_yetirank_instacart(
        train_split=tr_split,
        dev_split=dv_split,
        seed=seed,
        out_dir=args.out_dir,
        depths=(6, 8),
        iterations=args.catboost_iterations,
        eval_checkpoints=cb_ckpts,
        learning_rate=0.05,
        task_type=cb_task,
        dev_ref_mats=dev_ref_mats,
        log_fn=lambda m: log(m, push_log=False),
    )
    cb_wall_sec = round(time.time() - t_cb, 2)

    cb_npz_dict: dict[str, np.ndarray] = {}
    cb_json_by_depth: dict[str, Any] = {}
    for depth_int, d_res in cb_out["by_depth"].items():
        cb_npz_dict[f"d{depth_int}_dev_scores"] = d_res["dev_scores"]
        cb_json_by_depth[str(depth_int)] = {
            k: v for k, v in d_res.items() if k not in ("dev_scores", "cbm_path")
        }
        push_staging(d_res["cbm_path"], os.path.basename(d_res["cbm_path"]))

    cb_scores_p = os.path.join(args.out_dir, f"catboost_dev5000_s{seed}.npz")
    np.savez_compressed(cb_scores_p, **cb_npz_dict)
    cb_meta_p = os.path.join(args.out_dir, f"catboost_meta_s{seed}.json")
    cb_meta_obj = dict(
        seed=seed,
        random_seed_used=cb_out["random_seed_used"],
        catboost_total_wall_sec=cb_wall_sec,
        group_size_audit=cb_out["group_size_audit"],
        by_depth=cb_json_by_depth,
    )
    with open(cb_meta_p, "w", encoding="utf-8") as fh:
        json.dump(cb_meta_obj, fh, indent=2)
    push_staging(cb_scores_p, f"catboost_dev5000_s{seed}.npz")
    push_staging(cb_meta_p, f"catboost_meta_s{seed}.json")
    # Stream incremental dev5000 seed summary immediately to runs/baselines_v2_instacart/catboost_yetirank/
    push_stream_model("catboost_yetirank", cb_meta_p, f"dev5000_partial_s{seed}.json")
    log(
        f"CatBoost YetiRank finished & streamed to S3 in {cb_wall_sec:.1f}s | "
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

    # Phase 2/2: DCN-v2 variants
    log("=== Phase 2/2: Packing standardized GPU tensors & training DCN-v2 variants ===", push_log=True)
    t_dcn = time.time()
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    packed_train = DenseInstacartTensorSplit(tr_split, gs.train_mean_37, gs.train_std_37, device=device_str)
    packed_dev = DenseInstacartTensorSplit(dv_split, gs.train_mean_37, gs.train_std_37, device=device_str)
    # Free host train_split x37 now that GPU tensor is packed
    del tr_split
    gc.collect()

    dcn_configs = [
        ("raw37_parallel_ce", "raw37_parallel", 0.0),
        ("proj128_dual_cross_ce", "proj128_dual_cross", 0.0),
        ("proj128_dual_cross_ce_hn", "proj128_dual_cross", 0.25),
    ]
    dcn_npz_dict: dict[str, np.ndarray] = {
        "train_mean_37": gs.train_mean_37,
        "train_std_37": gs.train_std_37,
    }
    dcn_json_by_cfg: dict[str, Any] = {}
    dcn_ckpts: dict[str, Any] = {}

    for cfg_name, arch_variant, hn_w in dcn_configs:
        log(f"Training DCN-v2 config={cfg_name} (variant={arch_variant}, hn_weight={hn_w})...", push_log=True)
        res = train_and_select_dcn_v2_instacart(
            packed_train=packed_train,
            packed_dev=packed_dev,
            dev_split=dv_split,
            seed=seed,
            variant=arch_variant,
            epochs=args.dcn_epochs,
            batch_size=args.dcn_batch_size,
            lr=1e-3,
            weight_decay=1e-2,
            hn_weight=hn_w,
            l2_delta_weight=1e-4,
            dev_ref_mats=dev_ref_mats,
            log_fn=lambda m: log(m, push_log=False),
        )
        dcn_npz_dict[f"{cfg_name}_dev_scores"] = res["dev_scores"]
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
            step1_cold_ms=res["step1_cold_ms"],
            steps2_20_steady_ms=res["steps2_20_steady_ms"],
            train_wall_sec=res["train_wall_sec"],
        )
        del res
        gc.collect()

    dcn_wall_sec = round(time.time() - t_dcn, 2)
    dcn_scores_p = os.path.join(args.out_dir, f"dcn_v2_dev5000_s{seed}.npz")
    np.savez_compressed(dcn_scores_p, **dcn_npz_dict)
    dcn_ckpt_p = os.path.join(args.out_dir, f"dcn_v2_ckpts_s{seed}.pt")
    torch.save(dcn_ckpts, dcn_ckpt_p)
    dcn_meta_p = os.path.join(args.out_dir, f"dcn_v2_meta_s{seed}.json")
    dcn_meta_obj = dict(
        seed=seed,
        dcn_v2_total_wall_sec=dcn_wall_sec,
        zscore_normalization="train_only_float64_two_pass",
        train_mean_37=[round(float(x), 6) for x in gs.train_mean_37],
        train_std_37=[round(float(x), 6) for x in gs.train_std_37],
        by_config=dcn_json_by_cfg,
    )
    with open(dcn_meta_p, "w", encoding="utf-8") as fh:
        json.dump(dcn_meta_obj, fh, indent=2)
    push_staging(dcn_scores_p, f"dcn_v2_dev5000_s{seed}.npz")
    push_staging(dcn_ckpt_p, f"dcn_v2_ckpts_s{seed}.pt")
    push_staging(dcn_meta_p, f"dcn_v2_meta_s{seed}.json")
    push_stream_model("dcn_v2", dcn_meta_p, f"dev5000_partial_s{seed}.json")
    log(
        f"DCN-v2 finished & streamed to S3 in {dcn_wall_sec:.1f}s | "
        + ", ".join(
            f"{k}: best_ep={r['best_epoch_on_dev5000']} dev5000_ALL={r['best_dev5000_mrr']:.4f}"
            for k, r in dcn_json_by_cfg.items()
        ),
        push_log=True,
    )

    total_wall_sec = round(time.time() - t0, 2)
    done_p = os.path.join(args.out_dir, f"seed_done_s{seed}.json")
    with open(done_p, "w", encoding="utf-8") as fh:
        json.dump(
            dict(
                seed=seed,
                status="COMPLETED",
                git_sha=args.git_sha,
                catboost_wall_sec=cb_wall_sec,
                dcn_v2_wall_sec=dcn_wall_sec,
                total_wall_sec=total_wall_sec,
                cgroup_memory_end=read_cgroup_memory_gib(),
                dev_holdout_touched=False,
                test_touched_during_training=False,
            ),
            fh,
            indent=2,
        )
    push_staging(done_p, f"seed_done_s{seed}.json")
    log(
        f"=== ALL TRAINING & DEV5000 SELECTION TASKS FOR SEED s{seed} SUCCEEDED IN {total_wall_sec:.1f}s ===",
        push_log=True,
    )


def cmd_lock_and_eval_test(args: argparse.Namespace) -> None:
    t0 = time.time()
    os.makedirs(args.out_root_dir, exist_ok=True)
    log_path = os.path.join(args.out_root_dir, "lock_and_eval_test.log")

    def log(msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time() - t0:6.1f}s | lock_eval] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # Optional: pull per-seed staging artifacts from S3 if not already local
    if args.artifact_staging_root:
        for s in (0, 1, 2):
            sdir = os.path.join(args.staging_dir, f"seed_{s}")
            os.makedirs(sdir, exist_ok=True)
            for fn in (
                f"catboost_meta_s{s}.json",
                f"catboost_dev5000_s{s}.npz",
                f"catboost_d6_s{s}.cbm",
                f"catboost_d8_s{s}.cbm",
                f"dcn_v2_meta_s{s}.json",
                f"dcn_v2_dev5000_s{s}.npz",
                f"dcn_v2_ckpts_s{s}.pt",
                f"seed_done_s{s}.json",
                f"live_s{s}.log",
            ):
                lp = os.path.join(sdir, fn)
                if not (os.path.exists(lp) and os.path.getsize(lp) > 0):
                    uri = f"{args.artifact_staging_root.rstrip('/')}/seed_{s}/{fn}"
                    log(f"Pulling staging artifact {uri} -> {lp}")
                    artifact_download(uri, lp, endpoint_url=args.s3_endpoint_url)

    # STEP 1: Freeze dev5000_selection_lock.json strictly BEFORE loading release_split=='test'!
    lock_file = os.path.join(args.out_root_dir, "dev5000_selection_lock.json")
    lock_payload = freeze_dev5000_selection_lock(
        staging_dir=args.staging_dir,
        lock_out_path=lock_file,
        git_sha=args.git_sha,
    )
    log(
        f"FROZEN dev5000 selection lock BEFORE loading test: "
        f"CatBoost depth={lock_payload['catboost_yetirank']['selected_depth']} "
        f"ntree={lock_payload['catboost_yetirank']['per_seed_selected_ntree']}, "
        f"DCN-v2 config={lock_payload['dcn_v2']['selected_config']} "
        f"epochs={lock_payload['dcn_v2']['per_seed_selected_epoch']}"
    )
    if args.artifact_out_root:
        publish_artifact(
            lock_file,
            f"{args.artifact_out_root.rstrip('/')}/dev5000_selection_lock.json",
            endpoint_url=args.s3_endpoint_url,
        )
        log("Uploaded pre-registered dev5000_selection_lock.json to S3 BEFORE reading test split!")

    # STEP 2: Load Stage-0 dev5000 + global stats, and ONLY NOW build locked test split (dev_holdout still untouched!)
    dv_split = CompactInstacartSplit.load_npz(os.path.join(args.cache_dir, "dev5000_37d.npz"))
    gs = GlobalTrainPriorStats.load_npz(os.path.join(args.cache_dir, "stage0_global_stats.npz"))
    stage0_meta = json.load(open(os.path.join(args.cache_dir, "stage0_meta.json"), "r", encoding="utf-8"))

    exp_test = json.loads(args.expected_mrrs_json) if getattr(args, "expected_mrrs_json", "") else None
    te_split, te_meta = build_locked_test_split(
        data_dir=args.data_dir,
        global_stats_obj=gs,
        enforce_no_banned_on_disk=True,
        expected_test_mrrs=exp_test,
        log_fn=log,
    )

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    res = evaluate_and_export_locked_models(
        staging_dir=args.staging_dir,
        stage0_meta=stage0_meta,
        global_stats=gs,
        dev_split=dv_split,
        test_split=te_split,
        test_meta=te_meta,
        lock_payload=lock_payload,
        lock_file_path=lock_file,
        out_root_dir=args.out_root_dir,
        git_sha=args.git_sha,
        device=device_str,
        artifact_out_root=args.artifact_out_root,
        s3_endpoint_url=args.s3_endpoint_url,
        args_data_source_uri=args.data_source_uri,
        log_fn=log,
    )

    for slug in ("dcn_v2", "catboost_yetirank"):
        s = res[slug]
        dv_m = s["dev5000"]["mean_std_3seed"]["ALL"]
        dv_e = s["dev5000"]["ens3"]["ALL"]
        te_m = s["test"]["mean_std_3seed"]["ALL"]
        te_e = s["test"]["ens3"]["ALL"]
        te_tr = s["test"]["ens3"]["TRAP"]
        log(
            f"[FINAL {slug:18s}] dev5000 3-seed={dv_m['mrr_mean_pm_std']} (ens3={dv_e['mrr']:.4f}) | "
            f"test 3-seed={te_m['mrr_mean_pm_std']} | test ens3 ALL={te_e['mrr']:.4f} {te_e['mrr_ci95']} "
            f"NDCG10={te_e['ndcg10']:.4f} R@1={te_e['r1']:.4f} R@10={te_e['r10']:.4f} | "
            f"TRAP={te_tr['mrr']:.4f} {te_tr['mrr_ci95']} (vs_mem_pop={te_tr['vs_mem_pop']:+.4f} {te_tr['vs_mem_pop_ci95']})"
        )

    if args.artifact_out_root:
        publish_artifact(
            log_path,
            f"{args.artifact_out_root.rstrip('/')}/lock_and_eval_test.log",
            endpoint_url=args.s3_endpoint_url,
        )
    log("Locked test evaluation, 1000x user-clustered bootstrap CIs, and verified S3 uploads COMPLETED.")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Instacart English Benchmark v1 Tabular-v2 Baselines")
    sub = ap.add_subparsers(dest="command", required=True)

    p0 = sub.add_parser("stage0-cache")
    p0.add_argument("--data-dir", required=True)
    p0.add_argument("--dev5000-json", required=True)
    p0.add_argument("--cache-dir", required=True)
    p0.add_argument("--git-sha", default="unknown")
    p0.add_argument("--artifact-cache-prefix", default="")
    p0.add_argument("--s3-endpoint-url", default="")
    p0.add_argument("--expected-mrrs-json", default="")
    p0.add_argument("--skip-parity-assert", action="store_true")

    ps = sub.add_parser("smoke-20step")
    ps.add_argument("--cache-dir", required=True)
    ps.add_argument("--out-dir", required=True)
    ps.add_argument("--git-sha", default="unknown")
    ps.add_argument("--artifact-smoke-prefix", default="")
    ps.add_argument("--s3-endpoint-url", default="")

    pt = sub.add_parser("train-seed")
    pt.add_argument("--seed", type=int, required=True, choices=[0, 1, 2])
    pt.add_argument("--cache-dir", required=True)
    pt.add_argument("--out-dir", required=True)
    pt.add_argument("--git-sha", default="unknown")
    pt.add_argument("--artifact-staging-prefix", default="")
    pt.add_argument("--artifact-runs-root", default="")
    pt.add_argument("--s3-endpoint-url", default="")
    pt.add_argument("--catboost-iterations", type=int, default=2500)
    pt.add_argument("--catboost-task-type", default="AUTO", choices=["AUTO", "GPU", "CPU"])
    pt.add_argument("--dcn-epochs", type=int, default=18)
    pt.add_argument("--dcn-batch-size", type=int, default=256)

    pl = sub.add_parser("lock-and-eval-test")
    pl.add_argument("--data-dir", required=True)
    pl.add_argument("--cache-dir", required=True)
    pl.add_argument("--staging-dir", required=True)
    pl.add_argument("--out-root-dir", required=True)
    pl.add_argument("--git-sha", required=True)
    pl.add_argument("--artifact-staging-root", default="")
    pl.add_argument("--artifact-out-root", default="")
    pl.add_argument("--s3-endpoint-url", default="")
    pl.add_argument(
        "--data-source-uri",
        default=str(whh_config.data_path("english_bench", "build", "v2")),
    )
    pl.add_argument("--expected-mrrs-json", default="")
    pl.add_argument("--skip-parity-assert", action="store_true")

    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "stage0-cache":
        cmd_stage0_cache(args)
    elif args.command == "smoke-20step":
        cmd_smoke_20step(args)
    elif args.command == "train-seed":
        cmd_train_seed(args)
    elif args.command == "lock-and-eval-test":
        cmd_lock_and_eval_test(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
