"""3-Seed Aggregator & Hard Verifier for DCN-v2 and CatBoost YetiRank.

Locks hyperparameters strictly by 3-seed mean `dev5000` ALL MRR (zero test peeking),
computes per-seed (`s0, s1, s2`), `3-seed mean ± std`, and `ens3` metrics + 1000-rep
user-clustered paired bootstrap 95% CIs across ALL, TRAP, and all 6 classes on BOTH
`dev5000` (5,000 rows) and `test_19790` (19,790 rows), writes & verifies all 9 required
parquet files + `summary.json` + `config.json` + `driver_s0..s2_final.log` for each model,
and uploads to S3 if `--artifact-out-root` is provided.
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

from whh.baselines.tabular.metrics import (
    CANONICAL_SLICES,
    ensemble_seed_scores,
    evaluate_scores_on_rows,
    unpack_flat_scores,
    user_clustered_bootstrap_ci,
    verify_ranks_parquet,
    write_ranks_parquet,
)
from whh import config as whh_config

METRIC_KEYS: tuple[str, ...] = ("mrr", "ndcg5", "ndcg10", "r1", "r3", "r5", "r10", "vs_mem_pop")

# Verified 3-seed mean dev5000 baselines from v8_ablations_dev5000 & v8_attribution_dev5000
REFERENCE_DEV5000_BASELINES: dict[str, dict[str, Any]] = {
    "mem_pop": {"all_mrr": 0.3424, "trap_mrr": 0.1367, "seeds": [0.3424]},
    "pointwise_gbdt_37d": {"all_mrr": 0.3453, "trap_mrr": 0.1540, "seeds": [0.3448, 0.3463, 0.3449]},
    "linear_ranker_37d": {"all_mrr": 0.3475, "trap_mrr": 0.1482, "seeds": [0.3477, 0.3466, 0.3481]},
    "pure_pointwise_mlp_32d": {"all_mrr": 0.3513, "trap_mrr": 0.1540, "seeds": [0.3513, 0.3510, 0.3515]},
    "list_stats_mlp_37d": {"all_mrr": 0.3521, "trap_mrr": 0.1542, "seeds": [0.3524, 0.3506, 0.3534]},
    "lambdamart_37d": {"all_mrr": 0.3522, "trap_mrr": 0.1542, "seeds": [0.3506, 0.3499, 0.3560]},
    "listwise_tf_37d": {"all_mrr": 0.3522, "trap_mrr": 0.1563, "seeds": [0.3536, 0.3505, 0.3524]},
    "logit_space_moe_37d": {"all_mrr": 0.3539, "trap_mrr": 0.1558, "seeds": [0.3550, 0.3550, 0.3517]},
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


def compute_3seed_mean_std(seed_summaries: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sl in CANONICAL_SLICES:
        present = [s[sl] for s in seed_summaries if sl in s]
        if not present:
            continue
        rec: dict[str, Any] = {
            "n": int(present[0]["n"]),
            "mem_pop_mrr": float(present[0]["mem_pop_mrr"]),
        }
        if "v7_alwayson_mrr" in present[0]:
            rec["v7_alwayson_mrr"] = float(present[0]["v7_alwayson_mrr"])
        for mk in METRIC_KEYS:
            vals = np.array([float(p[mk]) for p in present], dtype=np.float64)
            mean_v = round(float(vals.mean()), 4)
            std_v = round(float(vals.std(ddof=0)), 4)
            rec[mk] = mean_v
            rec[f"{mk}_std"] = std_v
            rec[f"{mk}_mean_pm_std"] = f"{mean_v:.4f} ± {std_v:.4f}"
        out[sl] = rec
    return out


def compute_paired_diff_summary(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    assert len(records_a) == len(records_b)
    slice_preds: list[tuple[str, Any]] = [
        ("ALL", lambda p: True),
        ("TRAP", lambda p: bool(p["trap"])),
        ("new_category", lambda p: p["cls"] == "new_category"),
        ("new_in_bought_category", lambda p: p["cls"] == "new_in_bought_category"),
        ("new_in_clicked_category", lambda p: p["cls"] == "new_in_clicked_category"),
        ("no_history", lambda p: p["cls"] == "no_history"),
        ("reclick", lambda p: p["cls"] == "reclick"),
        ("repurchase", lambda p: p["cls"] == "repurchase"),
    ]
    out: dict[str, dict[str, Any]] = {}
    for sn, pred in slice_preds:
        pairs = [
            (str(pa["user_key"]), float(pa["rr"]) - float(pb["rr"]))
            for pa, pb in zip(records_a, records_b)
            if pred(pa)
        ]
        if not pairs:
            continue
        out[sn] = dict(
            n=len(pairs),
            diff_mrr=round(float(np.mean([v for _, v in pairs])), 4),
            ci_95=user_clustered_bootstrap_ci(pairs),
        )
    return out


def build_dev5000_delta_table(
    model_mean_all_mrr: float,
    model_ens3_all_mrr: float,
    sibling_name: str,
    sibling_mean_all_mrr: float,
    sibling_ens3_all_mrr: float,
) -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for ref_name, ref_info in REFERENCE_DEV5000_BASELINES.items():
        ref_mrr = float(ref_info["all_mrr"])
        table[ref_name] = dict(
            reference_dev5000_all_mrr=ref_mrr,
            delta_3seed_mean_vs_ref=round(model_mean_all_mrr - ref_mrr, 4),
            delta_ens3_vs_ref=round(model_ens3_all_mrr - ref_mrr, 4),
        )
    table[sibling_name] = dict(
        reference_dev5000_all_mrr=sibling_mean_all_mrr,
        reference_dev5000_ens3_all_mrr=sibling_ens3_all_mrr,
        delta_3seed_mean_vs_ref=round(model_mean_all_mrr - sibling_mean_all_mrr, 4),
        delta_ens3_vs_ref=round(model_ens3_all_mrr - sibling_ens3_all_mrr, 4),
    )
    return table


def aggregate_all(
    staging_dir: str,
    dev_split_json_path: str,
    v7_alwayson_test_ranks_path: str,
    out_root_dir: str,
    git_sha: str,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    with open(dev_split_json_path, "r", encoding="utf-8") as fh:
        dev_split = json.load(fh)
    expected_dev5000_sids = [int(x) for x in dev_split["dev5000"]]
    dev_holdout_set = {int(x) for x in dev_split["dev_holdout"]}

    with open(v7_alwayson_test_ranks_path, "r", encoding="utf-8") as fh:
        v7_test_ref = [json.loads(line) for line in fh if line.strip()]
    expected_test_sids = [int(r["sid"]) for r in v7_test_ref]
    v7_alwayson_rr_by_sid = {int(r["sid"]): float(r["rr"]) for r in v7_test_ref}
    assert len(expected_dev5000_sids) == 5000
    assert len(expected_test_sids) == 19790

    # Verify eval_rows_meta consistency across all seeds
    eval_meta_s0 = json.load(open(os.path.join(staging_dir, f"seed_{seeds[0]}", f"eval_rows_meta_s{seeds[0]}.json")))
    dev_rows = eval_meta_s0["dev5000_rows"]
    test_rows = eval_meta_s0["test_19790_rows"]
    assert [int(r["sid"]) for r in dev_rows] == expected_dev5000_sids
    assert [int(r["sid"]) for r in test_rows] == expected_test_sids
    assert set(expected_dev5000_sids).isdisjoint(dev_holdout_set)
    assert set(expected_test_sids).isdisjoint(dev_holdout_set)

    for s in seeds[1:]:
        em = json.load(open(os.path.join(staging_dir, f"seed_{s}", f"eval_rows_meta_s{s}.json")))
        assert [int(r["sid"]) for r in em["dev5000_rows"]] == expected_dev5000_sids
        assert [int(r["sid"]) for r in em["test_19790_rows"]] == expected_test_sids

    # Load per-seed metadata & score archives
    cb_metas = {s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"catboost_meta_s{s}.json"))) for s in seeds}
    cb_npzs = {s: np.load(os.path.join(staging_dir, f"seed_{s}", f"catboost_scores_s{s}.npz")) for s in seeds}
    dcn_metas = {s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_meta_s{s}.json"))) for s in seeds}
    dcn_npzs = {s: np.load(os.path.join(staging_dir, f"seed_{s}", f"dcn_v2_scores_s{s}.npz")) for s in seeds}
    seed_dones = {s: json.load(open(os.path.join(staging_dir, f"seed_{s}", f"seed_done_s{s}.json"))) for s in seeds}

    # 1. Lock CatBoost YetiRank depth strictly by 3-seed mean dev5000 ALL MRR (ZERO test peeking!)
    candidate_depths = sorted(cb_metas[seeds[0]]["by_depth"].keys(), key=int)
    cb_selection_table: dict[str, Any] = {}
    best_cb_depth = candidate_depths[0]
    best_cb_mean_dev = -1.0
    for d_key in candidate_depths:
        per_s_dev = [float(cb_metas[s]["by_depth"][d_key]["best_dev5000_mrr"]) for s in seeds]
        mean_dev = float(np.mean(per_s_dev))
        cb_selection_table[f"depth_{d_key}"] = dict(
            depth=int(d_key),
            per_seed_best_ntree={f"s{s}": int(cb_metas[s]["by_depth"][d_key]["best_ntree_on_dev5000"]) for s in seeds},
            per_seed_dev5000_all_mrr={f"s{s}": round(v, 4) for s, v in zip(seeds, per_s_dev)},
            mean_dev5000_all_mrr=round(mean_dev, 6),
            std_dev5000_all_mrr=round(float(np.std(per_s_dev, ddof=0)), 6),
        )
        if mean_dev > best_cb_mean_dev:
            best_cb_mean_dev = mean_dev
            best_cb_depth = d_key

    # 2. Lock DCN-v2 configuration strictly by 3-seed mean dev5000 ALL MRR (ZERO test peeking!)
    candidate_dcn_cfgs = list(dcn_metas[seeds[0]]["by_config"].keys())
    dcn_selection_table: dict[str, Any] = {}
    best_dcn_cfg = candidate_dcn_cfgs[0]
    best_dcn_mean_dev = -1.0
    for cfg_key in candidate_dcn_cfgs:
        per_s_dev = [float(dcn_metas[s]["by_config"][cfg_key]["best_dev5000_mrr"]) for s in seeds]
        mean_dev = float(np.mean(per_s_dev))
        dcn_selection_table[cfg_key] = dict(
            config_name=cfg_key,
            variant=dcn_metas[seeds[0]]["by_config"][cfg_key]["variant"],
            hn_weight=dcn_metas[seeds[0]]["by_config"][cfg_key]["hn_weight"],
            n_params=int(dcn_metas[seeds[0]]["by_config"][cfg_key]["n_params"]),
            per_seed_best_epoch={f"s{s}": int(dcn_metas[s]["by_config"][cfg_key]["best_epoch_on_dev5000"]) for s in seeds},
            per_seed_dev5000_all_mrr={f"s{s}": round(v, 4) for s, v in zip(seeds, per_s_dev)},
            mean_dev5000_all_mrr=round(mean_dev, 6),
            std_dev5000_all_mrr=round(float(np.std(per_s_dev, ddof=0)), 6),
        )
        if mean_dev > best_dcn_mean_dev:
            best_dcn_mean_dev = mean_dev
            best_dcn_cfg = cfg_key

    def evaluate_locked_model(
        model_slug: str,
        dev_scores_by_seed: dict[int, list[np.ndarray]],
        test_scores_by_seed: dict[int, list[np.ndarray]],
    ) -> dict[str, Any]:
        model_dir = os.path.join(out_root_dir, model_slug)
        os.makedirs(model_dir, exist_ok=True)

        dev_summaries: dict[str, Any] = {}
        test_summaries: dict[str, Any] = {}
        dev_records_by_key: dict[str, list[dict[str, Any]]] = {}
        test_records_by_key: dict[str, list[dict[str, Any]]] = {}
        tie_audit: dict[str, Any] = {"dev5000": {}, "test_19790": {}}

        for s in seeds:
            dv_sum, dv_recs, dv_ties = evaluate_scores_on_rows(
                dev_rows, dev_scores_by_seed[s], compute_ci=True, v7_alwayson_rr_by_sid=None
            )
            te_sum, te_recs, te_ties = evaluate_scores_on_rows(
                test_rows, test_scores_by_seed[s], compute_ci=True, v7_alwayson_rr_by_sid=v7_alwayson_rr_by_sid
            )
            dev_summaries[f"s{s}"] = dv_sum
            test_summaries[f"s{s}"] = te_sum
            dev_records_by_key[f"s{s}"] = dv_recs
            test_records_by_key[f"s{s}"] = te_recs
            tie_audit["dev5000"][f"s{s}"] = dv_ties
            tie_audit["test_19790"][f"s{s}"] = te_ties

            write_ranks_parquet(dv_recs, os.path.join(model_dir, f"dev5000_ranks_s{s}.parquet"), expected_dev5000_sids)
            write_ranks_parquet(te_recs, os.path.join(model_dir, f"ranks_s{s}.parquet"), expected_test_sids)
            if s == 0:
                write_ranks_parquet(te_recs, os.path.join(model_dir, "ranks.parquet"), expected_test_sids)

        # 3-seed ensemble (`ens3`)
        dv_ens_scores = ensemble_seed_scores([dev_scores_by_seed[s] for s in seeds])
        te_ens_scores = ensemble_seed_scores([test_scores_by_seed[s] for s in seeds])
        dv_ens_sum, dv_ens_recs, dv_ens_ties = evaluate_scores_on_rows(
            dev_rows, dv_ens_scores, compute_ci=True, v7_alwayson_rr_by_sid=None
        )
        te_ens_sum, te_ens_recs, te_ens_ties = evaluate_scores_on_rows(
            test_rows, te_ens_scores, compute_ci=True, v7_alwayson_rr_by_sid=v7_alwayson_rr_by_sid
        )
        dev_records_by_key["ens3"] = dv_ens_recs
        test_records_by_key["ens3"] = te_ens_recs
        tie_audit["dev5000"]["ens3"] = dv_ens_ties
        tie_audit["test_19790"]["ens3"] = te_ens_ties

        write_ranks_parquet(dv_ens_recs, os.path.join(model_dir, "dev5000_ranks_ens3.parquet"), expected_dev5000_sids)
        write_ranks_parquet(te_ens_recs, os.path.join(model_dir, "ranks_ens3.parquet"), expected_test_sids)

        # Hard-verify all 9 parquets!
        parquet_verifications = {}
        for fn in REQUIRED_PARQUETS_TEST:
            parquet_verifications[fn] = verify_ranks_parquet(os.path.join(model_dir, fn), expected_test_sids)
        for fn in REQUIRED_PARQUETS_DEV:
            parquet_verifications[fn] = verify_ranks_parquet(os.path.join(model_dir, fn), expected_dev5000_sids)

        # Copy driver_s0..s2_final.log into model_dir
        for s in seeds:
            src_log = os.path.join(staging_dir, f"seed_{s}", f"live_s{s}.log")
            dst_log = os.path.join(model_dir, f"driver_s{s}_final.log")
            if os.path.exists(src_log):
                shutil.copyfile(src_log, dst_log)

        return dict(
            model_dir=model_dir,
            dev_per_seed=dev_summaries,
            dev_3seed_mean_std=compute_3seed_mean_std([dev_summaries[f"s{s}"] for s in seeds]),
            dev_ens3=dv_ens_sum,
            test_per_seed=test_summaries,
            test_3seed_mean_std=compute_3seed_mean_std([test_summaries[f"s{s}"] for s in seeds]),
            test_ens3=te_ens_sum,
            dev_records=dev_records_by_key,
            test_records=test_records_by_key,
            tie_audit=tie_audit,
            parquet_verifications=parquet_verifications,
        )

    # Unpack locked CatBoost YetiRank scores
    cb_dev_scores = {
        s: unpack_flat_scores(
            cb_npzs[s][f"d{best_cb_depth}_dev_scores"],
            cb_npzs[s][f"d{best_cb_depth}_dev_lengths"],
        )
        for s in seeds
    }
    cb_test_scores = {
        s: unpack_flat_scores(
            cb_npzs[s][f"d{best_cb_depth}_test_scores"],
            cb_npzs[s][f"d{best_cb_depth}_test_lengths"],
        )
        for s in seeds
    }

    # Unpack locked DCN-v2 scores
    dcn_dev_scores = {
        s: unpack_flat_scores(
            dcn_npzs[s][f"{best_dcn_cfg}_dev_scores"],
            dcn_npzs[s][f"{best_dcn_cfg}_dev_lengths"],
        )
        for s in seeds
    }
    dcn_test_scores = {
        s: unpack_flat_scores(
            dcn_npzs[s][f"{best_dcn_cfg}_test_scores"],
            dcn_npzs[s][f"{best_dcn_cfg}_test_lengths"],
        )
        for s in seeds
    }

    cb_agg = evaluate_locked_model("catboost_yetirank", cb_dev_scores, cb_test_scores)
    dcn_agg = evaluate_locked_model("dcn_v2", dcn_dev_scores, dcn_test_scores)

    # Cross-model paired bootstrap CIs (DCN-v2 vs CatBoost YetiRank)
    dcn_minus_cb_dev_ens3 = compute_paired_diff_summary(
        dcn_agg["dev_records"]["ens3"], cb_agg["dev_records"]["ens3"]
    )
    dcn_minus_cb_test_ens3 = compute_paired_diff_summary(
        dcn_agg["test_records"]["ens3"], cb_agg["test_records"]["ens3"]
    )
    dcn_minus_cb_test_s0 = compute_paired_diff_summary(
        dcn_agg["test_records"]["s0"], cb_agg["test_records"]["s0"]
    )
    cb_minus_dcn_dev_ens3 = compute_paired_diff_summary(
        cb_agg["dev_records"]["ens3"], dcn_agg["dev_records"]["ens3"]
    )
    cb_minus_dcn_test_ens3 = compute_paired_diff_summary(
        cb_agg["test_records"]["ens3"], dcn_agg["test_records"]["ens3"]
    )

    wall_clock_pods = {
        f"s{s}": dict(
            feature_build_wall_sec=seed_dones[s]["feature_build_wall_sec"],
            catboost_wall_sec=seed_dones[s]["catboost_wall_sec"],
            dcn_v2_wall_sec=seed_dones[s]["dcn_v2_wall_sec"],
            total_pod_wall_sec=seed_dones[s]["total_wall_sec"],
        )
        for s in seeds
    }
    max_pod_wall_sec = max(seed_dones[s]["total_wall_sec"] for s in seeds)

    created_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Write summary.json and config.json for CatBoost YetiRank
    cb_summary = dict(
        model="catboost_yetirank",
        paper_reference="Gulin et al. (YetiRank, KDD / Yahoo! Learning to Rank Challenge 2011) & Prokhorenkova et al. (CatBoost, NeurIPS 2018)",
        created_utc=created_utc,
        git_commit_sha=git_sha,
        dev_holdout_touched=False,
        banned_key_maps_loaded=False,
        feature_parity_check=eval_meta_s0["feature_meta"],
        locked_hyperparameters=dict(
            selection_rule="strictly max 3-seed mean dev5000 ALL MRR across depth in {6, 8} and ntree_end in {500, 1000, 1500, 2000, 2500}; zero test peeking",
            selected_depth=int(best_cb_depth),
            per_seed_selected_ntree={
                f"s{s}": int(cb_metas[s]["by_depth"][best_cb_depth]["best_ntree_on_dev5000"]) for s in seeds
            },
            per_seed_random_seed={f"s{s}": int(cb_metas[s]["random_seed_used"]) for s in seeds},
            learning_rate=0.05,
            loss_function="YetiRank",
            eval_metric="NDCG:top=10",
            dev5000_selection_grid=cb_selection_table,
            group_size_audit=cb_metas[seeds[0]]["group_size_audit"],
        ),
        dev5000=dict(
            n_sessions=5000,
            per_seed=cb_agg["dev_per_seed"],
            mean_std_3seed=cb_agg["dev_3seed_mean_std"],
            ens3=cb_agg["dev_ens3"],
        ),
        test_19790=dict(
            n_sessions=19790,
            per_seed=cb_agg["test_per_seed"],
            mean_std_3seed=cb_agg["test_3seed_mean_std"],
            ens3=cb_agg["test_ens3"],
        ),
        head_to_head_dev5000_deltas=build_dev5000_delta_table(
            model_mean_all_mrr=float(cb_agg["dev_3seed_mean_std"]["ALL"]["mrr"]),
            model_ens3_all_mrr=float(cb_agg["dev_ens3"]["ALL"]["mrr"]),
            sibling_name="dcn_v2_37d",
            sibling_mean_all_mrr=float(dcn_agg["dev_3seed_mean_std"]["ALL"]["mrr"]),
            sibling_ens3_all_mrr=float(dcn_agg["dev_ens3"]["ALL"]["mrr"]),
        ),
        paired_vs_dcn_v2=dict(
            dev5000_ens3_catboost_minus_dcn_v2=cb_minus_dcn_dev_ens3,
            test_19790_ens3_catboost_minus_dcn_v2=cb_minus_dcn_test_ens3,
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
        git_commit_sha=git_sha,
        seeds=list(seeds),
        random_seeds=[int(cb_metas[s]["random_seed_used"]) for s in seeds],
        loss_function="YetiRank",
        eval_metric="NDCG:top=10",
        iterations_max=2500,
        learning_rate=0.05,
        candidate_depths=[int(d) for d in candidate_depths],
        locked_depth=int(best_cb_depth),
        locked_ntree_by_seed={
            f"s{s}": int(cb_metas[s]["by_depth"][best_cb_depth]["best_ntree_on_dev5000"]) for s in seeds
        },
        feature_dim=37,
        feature_names=eval_meta_s0["feature_meta"]["feature_names"],
        feature_importance_by_seed={
            f"s{s}": cb_metas[s]["by_depth"][best_cb_depth]["feature_importance"] for s in seeds
        },
        per_seed_checkpoint_curves={
            f"s{s}": cb_metas[s]["by_depth"][best_cb_depth]["checkpoint_curve"] for s in seeds
        },
        dev_holdout_touched=False,
    )
    with open(os.path.join(cb_agg["model_dir"], "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(cb_summary, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(cb_agg["model_dir"], "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cb_config, fh, indent=2, ensure_ascii=False)

    # Write summary.json and config.json for DCN-v2
    locked_dcn_info_s0 = dcn_metas[seeds[0]]["by_config"][best_dcn_cfg]
    dcn_summary = dict(
        model="dcn_v2",
        paper_reference="Wang et al. (DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems, WWW 2021)",
        created_utc=created_utc,
        git_commit_sha=git_sha,
        dev_holdout_touched=False,
        banned_key_maps_loaded=False,
        feature_parity_check=eval_meta_s0["feature_meta"],
        locked_hyperparameters=dict(
            selection_rule="strictly max 3-seed mean dev5000 ALL MRR across raw-37d vs projected-128d dual-cross DCN-v2 variants and epochs 1..18; zero test peeking",
            selected_config=best_dcn_cfg,
            selected_architecture_variant=locked_dcn_info_s0["variant"],
            selected_hn_weight=locked_dcn_info_s0["hn_weight"],
            n_parameters=int(locked_dcn_info_s0["n_params"]),
            per_seed_selected_epoch={
                f"s{s}": int(dcn_metas[s]["by_config"][best_dcn_cfg]["best_epoch_on_dev5000"]) for s in seeds
            },
            per_seed_random_seed={
                f"s{s}": int(dcn_metas[s]["by_config"][best_dcn_cfg]["random_seed_used"]) for s in seeds
            },
            optimizer="AdamW",
            lr=locked_dcn_info_s0["lr"],
            weight_decay=locked_dcn_info_s0["weight_decay"],
            lr_schedule="cosine_decay_to_0.05x",
            batch_size_sessions=locked_dcn_info_s0["batch_size"],
            epochs_trained=locked_dcn_info_s0["epochs_trained"],
            zscore_standardization="strictly_train_only_mean_std",
            dev5000_selection_grid=dcn_selection_table,
        ),
        dev5000=dict(
            n_sessions=5000,
            per_seed=dcn_agg["dev_per_seed"],
            mean_std_3seed=dcn_agg["dev_3seed_mean_std"],
            ens3=dcn_agg["dev_ens3"],
        ),
        test_19790=dict(
            n_sessions=19790,
            per_seed=dcn_agg["test_per_seed"],
            mean_std_3seed=dcn_agg["test_3seed_mean_std"],
            ens3=dcn_agg["test_ens3"],
        ),
        head_to_head_dev5000_deltas=build_dev5000_delta_table(
            model_mean_all_mrr=float(dcn_agg["dev_3seed_mean_std"]["ALL"]["mrr"]),
            model_ens3_all_mrr=float(dcn_agg["dev_ens3"]["ALL"]["mrr"]),
            sibling_name="catboost_yetirank_37d",
            sibling_mean_all_mrr=float(cb_agg["dev_3seed_mean_std"]["ALL"]["mrr"]),
            sibling_ens3_all_mrr=float(cb_agg["dev_ens3"]["ALL"]["mrr"]),
        ),
        paired_vs_catboost_yetirank=dict(
            dev5000_ens3_dcn_v2_minus_catboost=dcn_minus_cb_dev_ens3,
            test_19790_ens3_dcn_v2_minus_catboost=dcn_minus_cb_test_ens3,
            test_19790_s0_dcn_v2_minus_catboost=dcn_minus_cb_test_s0,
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
        git_commit_sha=git_sha,
        seeds=list(seeds),
        random_seeds=[int(dcn_metas[s]["by_config"][best_dcn_cfg]["random_seed_used"]) for s in seeds],
        locked_config=best_dcn_cfg,
        variant=locked_dcn_info_s0["variant"],
        num_cross_layers=4,
        proj_dim=128 if locked_dcn_info_s0["variant"] == "proj128_dual_cross" else None,
        cross_mix_experts=4 if locked_dcn_info_s0["variant"] == "proj128_dual_cross" else None,
        cross_mix_low_rank=32 if locked_dcn_info_s0["variant"] == "proj128_dual_cross" else None,
        deep_mlp_dims=[256, 256, 128],
        deep_mlp_norm="LayerNorm",
        deep_mlp_activation="GELU",
        dropout=0.1,
        supervision_loss="Listwise Cross-Entropy" + (" + 0.25*Top3HardNegMargin" if locked_dcn_info_s0["hn_weight"] > 0 else ""),
        hn_weight=locked_dcn_info_s0["hn_weight"],
        epochs_trained=locked_dcn_info_s0["epochs_trained"],
        locked_epoch_by_seed={
            f"s{s}": int(dcn_metas[s]["by_config"][best_dcn_cfg]["best_epoch_on_dev5000"]) for s in seeds
        },
        feature_dim=37,
        feature_names=eval_meta_s0["feature_meta"]["feature_names"],
        train_zscore_mean_37=dcn_metas[seeds[0]]["train_mean_37"],
        train_zscore_std_37=dcn_metas[seeds[0]]["train_std_37"],
        per_seed_epoch_history={
            f"s{s}": dcn_metas[s]["by_config"][best_dcn_cfg]["epoch_history"] for s in seeds
        },
        dev_holdout_touched=False,
    )
    with open(os.path.join(dcn_agg["model_dir"], "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(dcn_summary, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(dcn_agg["model_dir"], "config.json"), "w", encoding="utf-8") as fh:
        json.dump(dcn_config, fh, indent=2, ensure_ascii=False)

    return dict(catboost_yetirank=cb_summary, dcn_v2=dcn_summary)


def upload_verified_dir_to_artifact_store(local_dir: str, artifact_prefix: str, aws_profile: str | None) -> None:
    for fname in sorted(os.listdir(local_dir)):
        fpath = os.path.join(local_dir, fname)
        if not os.path.isfile(fpath):
            continue
        if os.path.getsize(fpath) <= 0:
            raise AssertionError(f"Refusing to upload empty file: {fpath}")
        whh_config.publish_artifact(fpath, f"{artifact_prefix.rstrip('/')}/{fname}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--v7-test-ranks-jsonl", required=True)
    ap.add_argument("--out-root-dir", required=True)
    ap.add_argument("--git-sha", required=True)
    ap.add_argument("--artifact-out-root", default="")
    ap.add_argument("--aws-profile", default="")
    args = ap.parse_args()

    res = aggregate_all(
        staging_dir=args.staging_dir,
        dev_split_json_path=args.dev_split_json,
        v7_alwayson_test_ranks_path=args.v7_test_ranks_jsonl,
        out_root_dir=args.out_root_dir,
        git_sha=args.git_sha,
    )

    for slug in ("dcn_v2", "catboost_yetirank"):
        s = res[slug]
        dv_m = s["dev5000"]["mean_std_3seed"]["ALL"]
        dv_e = s["dev5000"]["ens3"]["ALL"]
        te_m = s["test_19790"]["mean_std_3seed"]["ALL"]
        te_e = s["test_19790"]["ens3"]["ALL"]
        print(
            f"[{slug:18s}] dev5000 3-seed={dv_m['mrr_mean_pm_std']} (ens3={dv_e['mrr']:.4f}, TRAP={s['dev5000']['mean_std_3seed']['TRAP']['mrr_mean_pm_std']}) | "
            f"test_19790 3-seed={te_m['mrr_mean_pm_std']} (ens3={te_e['mrr']:.4f}, vs_mp={te_e['vs_mem_pop']:+.4f} CI={te_e['vs_mem_pop_ci']}, "
            f"vs_v7_alwayson={te_e['vs_v7_alwayson']:+.4f} CI={te_e['vs_v7_alwayson_ci']})",
            flush=True,
        )

    if args.artifact_out_root:
        prof = args.aws_profile or None
        for slug in ("dcn_v2", "catboost_yetirank"):
            local_d = os.path.join(args.out_root_dir, slug)
            s3_d = f"{args.artifact_out_root.rstrip('/')}/{slug}"
            print(f"Uploading verified {slug} artifacts -> {s3_d}/ ...", flush=True)
            upload_verified_dir_to_artifact_store(local_d, s3_d, prof)
        print("All S3 uploads complete.", flush=True)


if __name__ == "__main__":
    main()
