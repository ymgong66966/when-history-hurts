"""3-Seed Aggregator & Hard Verifier for V12 Feature-Parity Baselines (`catboost_yetirank`, `dcn_v2`) on `dev5000`.

STRICT DEV5000-ONLY PROTOCOL:
- Zero touch of `dev_holdout_15738` or `test_19790`.
- Selects CatBoost depth and DCN-v2 configuration strictly by 3-seed mean `dev5000` ALL MRR.
- Writes and schema-verifies `ranks_s0.parquet`, `ranks_s1.parquet`, `ranks_s2.parquet`, `ranks_ens3.parquet`
  (plus `dev5000_ranks_*.parquet` aliases, `dev5000_scores_*.npy`, `summary.json`, `config.json`, and
  `driver_s0..s2_final.log`) for both `catboost_yetirank` and `dcn_v2`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
from typing import Any

import numpy as np

from whh.baselines.parity.metrics_eval import (
    compute_3seed_mean_std_summary,
    compute_paired_diff_summary,
    ensemble_flat_seed_scores,
    evaluate_flat_scores_on_split,
    verify_ranks_parquet,
    write_ranks_parquet,
)
from whh import config as whh_config

REFERENCE_DEV5000_ANCHORS: dict[str, dict[str, Any]] = {
    "mem_pop": {"all_mrr": 0.3424, "trap_mrr": 0.1367},
    "pop_bm25": {"all_mrr": 0.3197},
    "dcn_v2_37d": {"all_mrr": 0.3543, "ens3_all_mrr": 0.3536},
    "catboost_yetirank_37d": {"all_mrr": 0.3564, "ens3_all_mrr": 0.3566},
    "moe_e1_noid_jina_qwen3_8b": {"all_mrr": 0.3713},
    "moe_click_pretrain_multitask": {"all_mrr": 0.3753},
    "v12_track1_abc_s0": {"all_mrr": 0.3794, "trap_mrr": 0.1890},
    "v12_click_bypass_s0": {"all_mrr": 0.3820},
}

REQUIRED_PARQUETS_DEV5000: tuple[str, ...] = (
    "ranks_s0.parquet",
    "ranks_s1.parquet",
    "ranks_s2.parquet",
    "ranks_ens3.parquet",
    "dev5000_ranks_s0.parquet",
    "dev5000_ranks_s1.parquet",
    "dev5000_ranks_s2.parquet",
    "dev5000_ranks_ens3.parquet",
)


def build_reference_delta_table(
    mean_3seed_all_mrr: float,
    ens3_all_mrr: float,
    sibling_name: str,
    sibling_mean_all_mrr: float,
    sibling_ens3_all_mrr: float,
) -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for ref_name, info in REFERENCE_DEV5000_ANCHORS.items():
        ref_mrr = float(info["all_mrr"])
        rec: dict[str, Any] = dict(
            reference_dev5000_all_mrr=ref_mrr,
            delta_3seed_mean_vs_ref=round(mean_3seed_all_mrr - ref_mrr, 4),
            delta_ens3_vs_ref=round(ens3_all_mrr - ref_mrr, 4),
        )
        if "ens3_all_mrr" in info:
            rec["reference_dev5000_ens3_all_mrr"] = float(info["ens3_all_mrr"])
            rec["delta_ens3_vs_ref_ens3"] = round(ens3_all_mrr - float(info["ens3_all_mrr"]), 4)
        table[ref_name] = rec
    table[sibling_name] = dict(
        reference_dev5000_all_mrr=sibling_mean_all_mrr,
        reference_dev5000_ens3_all_mrr=sibling_ens3_all_mrr,
        delta_3seed_mean_vs_ref=round(mean_3seed_all_mrr - sibling_mean_all_mrr, 4),
        delta_ens3_vs_ref=round(ens3_all_mrr - sibling_ens3_all_mrr, 4),
    )
    return table


def aggregate_v12_parity_results(
    staging_dir: str,
    out_root_dir: str,
    git_sha: str,
    dev_split_json_path: str | None = None,
    ref_score_files: dict[str, str] | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    eval_meta_s0 = json.load(
        open(os.path.join(staging_dir, f"seed_{seeds[0]}", f"eval_rows_meta_s{seeds[0]}.json"), "r", encoding="utf-8")
    )
    dm = eval_meta_s0["dev5000_eval_meta"]
    session_ids = np.asarray(dm["session_ids"], dtype=np.int64)
    expected_dev5000_sids = session_ids.tolist()
    user_keys = [str(x) for x in dm["user_keys"]]
    cls_list = [str(x) for x in dm["cls_list"]]
    trap = np.asarray(dm["trap"], dtype=np.bool_)
    gold_idx = np.asarray(dm["gold_idx"], dtype=np.int32)
    mp_rk = np.asarray(dm["mp_rk"], dtype=np.int32)
    pb_rk = np.asarray(dm["pb_rk"], dtype=np.int32)
    cand_indptr = np.asarray(dm["cand_indptr"], dtype=np.int64)

    if dev_split_json_path and os.path.exists(dev_split_json_path):
        ds = json.load(open(dev_split_json_path, "r", encoding="utf-8"))
        locked_dv = [int(x) for x in ds["dev5000"]]
        holdout_set = {int(x) for x in ds["dev_holdout"]}
        if expected_dev5000_sids != locked_dv:
            raise AssertionError("dev5000 session_ids mismatch vs locked dev_split_sids.json!")
        if not set(expected_dev5000_sids).isdisjoint(holdout_set):
            raise AssertionError("dev_holdout leakage detected in dev5000 session_ids!")

    for s in seeds[1:]:
        em = json.load(
            open(os.path.join(staging_dir, f"seed_{s}", f"eval_rows_meta_s{s}.json"), "r", encoding="utf-8")
        )
        if em["dev5000_eval_meta"]["session_ids"] != expected_dev5000_sids:
            raise AssertionError(f"Seed s{s} dev5000 session_ids mismatch vs s{seeds[0]}!")
        if em["dev5000_eval_meta"]["cand_indptr"] != dm["cand_indptr"]:
            raise AssertionError(f"Seed s{s} dev5000 cand_indptr mismatch vs s{seeds[0]}!")

    cb_metas = {
        s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"catboost_meta_s{s}.json"), "r", encoding="utf-8"))
        for s in seeds
    }
    cb_npzs = {
        s: np.load(os.path.join(staging_dir, f"seed_{s}", f"catboost_scores_s{s}.npz"))
        for s in seeds
    }
    dcn_metas = {
        s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_meta_s{s}.json"), "r", encoding="utf-8"))
        for s in seeds
    }
    dcn_npzs = {
        s: np.load(os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_scores_s{s}.npz"))
        for s in seeds
    }
    seed_dones = {
        s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"seed_done_s{s}.json"), "r", encoding="utf-8"))
        for s in seeds
    }

    # 1. Select CatBoost YetiRank depth by 3-seed mean dev5000 ALL MRR (exact)
    candidate_depths = sorted(cb_metas[seeds[0]]["by_depth"].keys(), key=int)
    cb_selection_table: dict[str, Any] = {}
    best_cb_depth = candidate_depths[0]
    best_cb_mean_dev = -1.0
    for d_key in candidate_depths:
        per_s_ex = [float(cb_metas[s]["by_depth"][d_key]["best_dev5000_mrr_exact"]) for s in seeds]
        mean_dev = float(np.mean(per_s_ex))
        cb_selection_table[f"depth_{d_key}"] = dict(
            depth=int(d_key),
            per_seed_best_ntree={f"s{s}": int(cb_metas[s]["by_depth"][d_key]["best_ntree_on_dev5000"]) for s in seeds},
            per_seed_dev5000_all_mrr={f"s{s}": round(v, 4) for s, v in zip(seeds, per_s_ex)},
            per_seed_dev5000_all_mrr_exact={f"s{s}": round(v, 6) for s, v in zip(seeds, per_s_ex)},
            mean_dev5000_all_mrr_exact=round(mean_dev, 6),
            std_dev5000_all_mrr_exact=round(float(np.std(per_s_ex, ddof=0)), 6),
        )
        if mean_dev > best_cb_mean_dev:
            best_cb_mean_dev = mean_dev
            best_cb_depth = d_key

    # 2. Select DCN-v2 configuration by 3-seed mean dev5000 ALL MRR (exact)
    candidate_dcn_cfgs = list(dcn_metas[seeds[0]]["by_config"].keys())
    dcn_selection_table: dict[str, Any] = {}
    best_dcn_cfg = candidate_dcn_cfgs[0]
    best_dcn_mean_dev = -1.0
    for cfg_key in candidate_dcn_cfgs:
        per_s_ex = [float(dcn_metas[s]["by_config"][cfg_key]["best_dev5000_mrr_exact"]) for s in seeds]
        mean_dev = float(np.mean(per_s_ex))
        dcn_selection_table[cfg_key] = dict(
            config_name=cfg_key,
            variant=dcn_metas[seeds[0]]["by_config"][cfg_key]["variant"],
            hn_weight=dcn_metas[seeds[0]]["by_config"][cfg_key]["hn_weight"],
            n_params=int(dcn_metas[seeds[0]]["by_config"][cfg_key]["n_params"]),
            per_seed_best_epoch={f"s{s}": int(dcn_metas[s]["by_config"][cfg_key]["best_epoch_on_dev5000"]) for s in seeds},
            per_seed_dev5000_all_mrr={f"s{s}": round(v, 4) for s, v in zip(seeds, per_s_ex)},
            per_seed_dev5000_all_mrr_exact={f"s{s}": round(v, 6) for s, v in zip(seeds, per_s_ex)},
            mean_dev5000_all_mrr_exact=round(mean_dev, 6),
            std_dev5000_all_mrr_exact=round(float(np.std(per_s_ex, ddof=0)), 6),
        )
        if mean_dev > best_dcn_mean_dev:
            best_dcn_mean_dev = mean_dev
            best_dcn_cfg = cfg_key

    # Optional reference flat score files for paired user-clustered bootstrap CIs
    ref_records_map: dict[str, list[dict[str, Any]]] = {}
    if ref_score_files:
        for ref_label, ref_path in ref_score_files.items():
            if ref_path and os.path.exists(ref_path):
                ref_flat = np.load(ref_path).astype(np.float32)
                if ref_flat.shape == (int(cand_indptr[-1]),):
                    _, r_recs, _ = evaluate_flat_scores_on_split(
                        session_ids=session_ids,
                        user_keys=user_keys,
                        cls_list=cls_list,
                        trap=trap,
                        cand_indptr=cand_indptr,
                        gold_idx=gold_idx,
                        mp_rk=mp_rk,
                        pb_rk=pb_rk,
                        flat_scores=ref_flat,
                        compute_ci=False,
                    )
                    ref_records_map[ref_label] = r_recs

    def evaluate_and_write_model(
        model_slug: str,
        flat_scores_by_seed: dict[int, np.ndarray],
    ) -> dict[str, Any]:
        model_dir = os.path.join(out_root_dir, model_slug)
        os.makedirs(model_dir, exist_ok=True)

        dev_summaries: dict[str, Any] = {}
        dev_records_by_key: dict[str, list[dict[str, Any]]] = {}
        tie_audit: dict[str, Any] = {}

        for s in seeds:
            flat_sc = np.asarray(flat_scores_by_seed[s], dtype=np.float32)
            dv_sum, dv_recs, dv_ties = evaluate_flat_scores_on_split(
                session_ids=session_ids,
                user_keys=user_keys,
                cls_list=cls_list,
                trap=trap,
                cand_indptr=cand_indptr,
                gold_idx=gold_idx,
                mp_rk=mp_rk,
                pb_rk=pb_rk,
                flat_scores=flat_sc,
                compute_ci=True,
            )
            dev_summaries[f"s{s}"] = dv_sum
            dev_records_by_key[f"s{s}"] = dv_recs
            tie_audit[f"s{s}"] = dv_ties

            write_ranks_parquet(dv_recs, os.path.join(model_dir, f"ranks_s{s}.parquet"), expected_dev5000_sids)
            write_ranks_parquet(dv_recs, os.path.join(model_dir, f"dev5000_ranks_s{s}.parquet"), expected_dev5000_sids)
            np.save(os.path.join(model_dir, f"dev5000_scores_s{s}.npy"), flat_sc)

        ens_flat = ensemble_flat_seed_scores([flat_scores_by_seed[s] for s in seeds], cand_indptr)
        ens_sum, ens_recs, ens_ties = evaluate_flat_scores_on_split(
            session_ids=session_ids,
            user_keys=user_keys,
            cls_list=cls_list,
            trap=trap,
            cand_indptr=cand_indptr,
            gold_idx=gold_idx,
            mp_rk=mp_rk,
            pb_rk=pb_rk,
            flat_scores=ens_flat,
            compute_ci=True,
        )
        dev_records_by_key["ens3"] = ens_recs
        tie_audit["ens3"] = ens_ties

        write_ranks_parquet(ens_recs, os.path.join(model_dir, "ranks_ens3.parquet"), expected_dev5000_sids)
        write_ranks_parquet(ens_recs, os.path.join(model_dir, "dev5000_ranks_ens3.parquet"), expected_dev5000_sids)
        np.save(os.path.join(model_dir, "dev5000_scores_ens3.npy"), ens_flat)

        parquet_verifications = {}
        for fn in REQUIRED_PARQUETS_DEV5000:
            parquet_verifications[fn] = verify_ranks_parquet(os.path.join(model_dir, fn), expected_dev5000_sids)

        for s in seeds:
            src_log = os.path.join(staging_dir, f"seed_{s}", f"live_s{s}.log")
            dst_log = os.path.join(model_dir, f"driver_s{s}_final.log")
            if os.path.exists(src_log):
                shutil.copyfile(src_log, dst_log)

        paired_vs_refs = {
            ref_lbl: compute_paired_diff_summary(ens_recs, r_recs)
            for ref_lbl, r_recs in ref_records_map.items()
        }

        return dict(
            model_dir=model_dir,
            dev_per_seed=dev_summaries,
            dev_3seed_mean_std=compute_3seed_mean_std_summary([dev_summaries[f"s{s}"] for s in seeds]),
            dev_ens3=ens_sum,
            dev_records=dev_records_by_key,
            tie_audit=tie_audit,
            parquet_verifications=parquet_verifications,
            paired_vs_refs=paired_vs_refs,
        )

    cb_flat_by_seed = {s: cb_npzs[s][f"d{best_cb_depth}_dev_flat_scores"] for s in seeds}
    dcn_flat_by_seed = {s: dcn_npzs[s][f"{best_dcn_cfg}_dev_flat_scores"] for s in seeds}

    cb_agg = evaluate_and_write_model("catboost_yetirank", cb_flat_by_seed)
    dcn_agg = evaluate_and_write_model("dcn_v2", dcn_flat_by_seed)

    cb_minus_dcn_ens3 = compute_paired_diff_summary(cb_agg["dev_records"]["ens3"], dcn_agg["dev_records"]["ens3"])
    dcn_minus_cb_ens3 = compute_paired_diff_summary(dcn_agg["dev_records"]["ens3"], cb_agg["dev_records"]["ens3"])

    wall_clock_pods = {
        f"s{s}": dict(
            feature_load_wall_sec=seed_dones[s]["feature_load_wall_sec"],
            catboost_wall_sec=seed_dones[s]["catboost_wall_sec"],
            dcn_v2_wall_sec=seed_dones[s]["dcn_v2_wall_sec"],
            total_pod_wall_sec=seed_dones[s]["total_wall_sec"],
        )
        for s in seeds
    }
    max_pod_wall_sec = max(seed_dones[s]["total_wall_sec"] for s in seeds)
    created_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Mean CatBoost block feature importance across 3 seeds
    cb_block_imp_mean: dict[str, float] = {}
    sample_blk_imp = cb_metas[seeds[0]]["by_depth"][best_cb_depth].get("block_importance_pct", {})
    for b_name in sample_blk_imp:
        vals = [
            float(cb_metas[s]["by_depth"][best_cb_depth].get("block_importance_pct", {}).get(b_name, 0.0))
            for s in seeds
        ]
        cb_block_imp_mean[b_name] = round(float(np.mean(vals)), 3)

    cb_summary = dict(
        model="catboost_yetirank",
        experiment="rl_v12_baselines_parity",
        paper_reference="Gulin et al. (YetiRank, KDD / Yahoo! Learning to Rank Challenge 2011) & Prokhorenkova et al. (CatBoost, NeurIPS 2018)",
        created_utc=created_utc,
        git_commit_sha=git_sha,
        eval_split="STRICTLY locked dev5000 ONLY (train_138k -> dev5000)",
        dev_holdout_15738_touched=False,
        test_19790_touched=False,
        product_key_used=False,
        banned_key_maps_loaded=False,
        ranking_convention="first_positive_rank (single canonical gold_idx)",
        feature_parity_audit=eval_meta_s0["feature_audit"],
        locked_hyperparameters=dict(
            selection_rule="strictly max 3-seed mean dev5000 ALL MRR across depth in {6, 8} and ntree_end checkpoints; dev5000-only protocol",
            selected_depth=int(best_cb_depth),
            per_seed_selected_ntree={
                f"s{s}": int(cb_metas[s]["by_depth"][best_cb_depth]["best_ntree_on_dev5000"]) for s in seeds
            },
            per_seed_random_seed={f"s{s}": int(cb_metas[s]["random_seed_used"]) for s in seeds},
            learning_rate=0.05,
            loss_function="YetiRank",
            dev5000_selection_grid=cb_selection_table,
            group_size_audit=cb_metas[seeds[0]]["group_size_audit"],
        ),
        feature_block_importance_pct_3seed_mean=cb_block_imp_mean,
        dev5000=dict(
            n_sessions=int(len(expected_dev5000_sids)),
            per_seed=cb_agg["dev_per_seed"],
            mean_std_3seed=cb_agg["dev_3seed_mean_std"],
            ens3=cb_agg["dev_ens3"],
        ),
        head_to_head_dev5000_deltas=build_reference_delta_table(
            mean_3seed_all_mrr=float(cb_agg["dev_3seed_mean_std"]["ALL"]["mrr"]),
            ens3_all_mrr=float(cb_agg["dev_ens3"]["ALL"]["mrr"]),
            sibling_name="dcn_v2_v12_660d",
            sibling_mean_all_mrr=float(dcn_agg["dev_3seed_mean_std"]["ALL"]["mrr"]),
            sibling_ens3_all_mrr=float(dcn_agg["dev_ens3"]["ALL"]["mrr"]),
        ),
        paired_1000x_user_bootstrap=dict(
            ens3_catboost_minus_dcn_v2=cb_minus_dcn_ens3,
            **cb_agg["paired_vs_refs"],
        ),
        tie_audit=cb_agg["tie_audit"],
        parquet_verifications=cb_agg["parquet_verifications"],
        wall_clock_runtime=dict(
            seed_parallel_max_pod_wall_sec=max_pod_wall_sec,
            per_pod=wall_clock_pods,
        ),
    )
    cb_config = dict(
        model="catboost_yetirank",
        experiment="rl_v12_baselines_parity",
        git_commit_sha=git_sha,
        seeds=list(seeds),
        random_seeds=[int(cb_metas[s]["random_seed_used"]) for s in seeds],
        loss_function="YetiRank",
        learning_rate=0.05,
        candidate_depths=[int(d) for d in candidate_depths],
        locked_depth=int(best_cb_depth),
        locked_ntree_by_seed={
            f"s{s}": int(cb_metas[s]["by_depth"][best_cb_depth]["best_ntree_on_dev5000"]) for s in seeds
        },
        feature_dim=eval_meta_s0["feature_audit"]["feature_dim"],
        feature_blocks=eval_meta_s0["feature_audit"]["feature_blocks"],
        block_importance_pct_by_seed={
            f"s{s}": cb_metas[s]["by_depth"][best_cb_depth].get("block_importance_pct", {}) for s in seeds
        },
        per_seed_checkpoint_curves={
            f"s{s}": cb_metas[s]["by_depth"][best_cb_depth]["checkpoint_curve"] for s in seeds
        },
        dev_holdout_15738_touched=False,
        test_19790_touched=False,
        product_key_used=False,
    )
    with open(os.path.join(cb_agg["model_dir"], "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(cb_summary, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(cb_agg["model_dir"], "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cb_config, fh, indent=2, ensure_ascii=False)

    locked_dcn_s0 = dcn_metas[seeds[0]]["by_config"][best_dcn_cfg]
    dcn_summary = dict(
        model="dcn_v2",
        experiment="rl_v12_baselines_parity",
        paper_reference="Wang et al. (DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems, WWW 2021)",
        created_utc=created_utc,
        git_commit_sha=git_sha,
        eval_split="STRICTLY locked dev5000 ONLY (train_138k -> dev5000)",
        dev_holdout_15738_touched=False,
        test_19790_touched=False,
        product_key_used=False,
        banned_key_maps_loaded=False,
        ranking_convention="first_positive_rank (single canonical gold_idx)",
        feature_parity_audit=eval_meta_s0["feature_audit"],
        locked_hyperparameters=dict(
            selection_rule="strictly max 3-seed mean dev5000 ALL MRR across canonical DCN-v2 660d variants and epochs; dev5000-only protocol",
            selected_config=best_dcn_cfg,
            selected_architecture_variant=locked_dcn_s0["variant"],
            selected_hn_weight=locked_dcn_s0["hn_weight"],
            n_parameters=int(locked_dcn_s0["n_params"]),
            per_seed_selected_epoch={
                f"s{s}": int(dcn_metas[s]["by_config"][best_dcn_cfg]["best_epoch_on_dev5000"]) for s in seeds
            },
            per_seed_random_seed={
                f"s{s}": int(dcn_metas[s]["by_config"][best_dcn_cfg]["random_seed_used"]) for s in seeds
            },
            optimizer="AdamW",
            lr=locked_dcn_s0["lr"],
            weight_decay=locked_dcn_s0["weight_decay"],
            lr_schedule="cosine_decay_to_0.05x",
            batch_size_sessions=locked_dcn_s0["batch_size"],
            epochs_trained=locked_dcn_s0["epochs_trained"],
            zscore_standardization="strictly_train_138k_only_float64_two_pass",
            dev5000_selection_grid=dcn_selection_table,
        ),
        dev5000=dict(
            n_sessions=int(len(expected_dev5000_sids)),
            per_seed=dcn_agg["dev_per_seed"],
            mean_std_3seed=dcn_agg["dev_3seed_mean_std"],
            ens3=dcn_agg["dev_ens3"],
        ),
        head_to_head_dev5000_deltas=build_reference_delta_table(
            mean_3seed_all_mrr=float(dcn_agg["dev_3seed_mean_std"]["ALL"]["mrr"]),
            ens3_all_mrr=float(dcn_agg["dev_ens3"]["ALL"]["mrr"]),
            sibling_name="catboost_yetirank_v12_660d",
            sibling_mean_all_mrr=float(cb_agg["dev_3seed_mean_std"]["ALL"]["mrr"]),
            sibling_ens3_all_mrr=float(cb_agg["dev_ens3"]["ALL"]["mrr"]),
        ),
        paired_1000x_user_bootstrap=dict(
            ens3_dcn_v2_minus_catboost=dcn_minus_cb_ens3,
            **dcn_agg["paired_vs_refs"],
        ),
        tie_audit=dcn_agg["tie_audit"],
        parquet_verifications=dcn_agg["parquet_verifications"],
        wall_clock_runtime=dict(
            seed_parallel_max_pod_wall_sec=max_pod_wall_sec,
            per_pod=wall_clock_pods,
        ),
    )
    dcn_config = dict(
        model="dcn_v2",
        experiment="rl_v12_baselines_parity",
        git_commit_sha=git_sha,
        seeds=list(seeds),
        random_seeds=[int(dcn_metas[s]["by_config"][best_dcn_cfg]["random_seed_used"]) for s in seeds],
        locked_config=best_dcn_cfg,
        variant=locked_dcn_s0["variant"],
        num_cross_layers=4,
        deep_mlp_dims=[384, 256, 128],
        deep_mlp_norm="LayerNorm",
        deep_mlp_activation="GELU",
        dropout=0.15,
        supervision_loss="Listwise Cross-Entropy",
        epochs_trained=locked_dcn_s0["epochs_trained"],
        locked_epoch_by_seed={
            f"s{s}": int(dcn_metas[s]["by_config"][best_dcn_cfg]["best_epoch_on_dev5000"]) for s in seeds
        },
        feature_dim=eval_meta_s0["feature_audit"]["feature_dim"],
        feature_blocks=eval_meta_s0["feature_audit"]["feature_blocks"],
        per_seed_epoch_history={
            f"s{s}": dcn_metas[s]["by_config"][best_dcn_cfg]["epoch_history"] for s in seeds
        },
        dev_holdout_15738_touched=False,
        test_19790_touched=False,
        product_key_used=False,
    )
    with open(os.path.join(dcn_agg["model_dir"], "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(dcn_summary, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(dcn_agg["model_dir"], "config.json"), "w", encoding="utf-8") as fh:
        json.dump(dcn_config, fh, indent=2, ensure_ascii=False)

    return dict(catboost_yetirank=cb_summary, dcn_v2=dcn_summary)


def upload_and_verify_dir_to_artifact_store(
    local_dir: str,
    artifact_prefix: str,
) -> dict[str, int]:
    """Publishes every file in ``local_dir`` and re-reads each one to verify the byte count."""
    uploaded: dict[str, int] = {}
    prefix = str(artifact_prefix).rstrip("/")

    for fname in sorted(os.listdir(local_dir)):
        fpath = os.path.join(local_dir, fname)
        if not os.path.isfile(fpath):
            continue
        local_sz = os.path.getsize(fpath)
        if local_sz <= 0:
            raise AssertionError(f"Refusing to publish empty file: {fpath}")

        dst = f"{prefix}/{fname}"
        whh_config.publish_artifact(fpath, dst, check=True)
        remote_sz = int(whh_config.head_artifact(dst)["size_bytes"])
        if remote_sz != local_sz or remote_sz <= 0:
            raise AssertionError(
                f"Artifact size verification failed for {fname}: published={remote_sz} vs local={local_sz}"
            )
        uploaded[fname] = remote_sz
    return uploaded


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staging-dir", required=True)
    ap.add_argument("--out-root-dir", required=True)
    ap.add_argument("--git-sha", required=True)
    ap.add_argument("--dev-split-json", default="")
    ap.add_argument("--ref-03713-lp", default="")
    ap.add_argument("--ref-03753-lp", default="")
    ap.add_argument("--ref-03794-lp", default="")
    ap.add_argument("--artifact-out-root", default="")
    ap.add_argument("--aws-profile", default="")
    ap.add_argument("--endpoint-url", default="")
    args = ap.parse_args(argv)

    refs: dict[str, str] = {}
    if args.ref_03713_lp:
        refs["vs_moe_03713_anchor"] = args.ref_03713_lp
    if args.ref_03753_lp:
        refs["vs_moe_03753_multitask"] = args.ref_03753_lp
    if args.ref_03794_lp:
        refs["vs_v12_abc_03794_s0"] = args.ref_03794_lp

    res = aggregate_v12_parity_results(
        staging_dir=args.staging_dir,
        out_root_dir=args.out_root_dir,
        git_sha=args.git_sha,
        dev_split_json_path=args.dev_split_json or None,
        ref_score_files=refs or None,
    )

    for slug in ("catboost_yetirank", "dcn_v2"):
        s = res[slug]
        dv_m = s["dev5000"]["mean_std_3seed"]["ALL"]
        dv_e = s["dev5000"]["ens3"]["ALL"]
        tr_m = s["dev5000"]["mean_std_3seed"]["TRAP"]
        tr_e = s["dev5000"]["ens3"]["TRAP"]
        print(
            f"[{slug:18s}] dev5000 3-seed ALL={dv_m['mrr_mean_pm_std']} (ens3={dv_e['mrr']:.4f}, "
            f"NDCG@10={dv_e['ndcg10']:.4f}, R@1={dv_e['r1']:.4f}, R@10={dv_e['r10']:.4f}) | "
            f"TRAP 3-seed={tr_m['mrr_mean_pm_std']} (ens3={tr_e['mrr']:.4f}) | "
            f"vs_mem_pop={dv_e['vs_mem_pop']:+.4f} CI={dv_e['vs_mem_pop_ci']}",
            flush=True,
        )

    if args.artifact_out_root:
        for slug in ("catboost_yetirank", "dcn_v2"):
            local_d = os.path.join(args.out_root_dir, slug)
            artifact_d = f"{args.artifact_out_root.rstrip('/')}/{slug}"
            print(f"Publishing & verifying {slug} -> {artifact_d}/ ...", flush=True)
            up = upload_and_verify_dir_to_artifact_store(
                local_dir=local_d,
                artifact_prefix=artifact_d,
            )
            print(f"  Verified {len(up)} non-empty artifacts for {slug}", flush=True)


if __name__ == "__main__":
    main()
