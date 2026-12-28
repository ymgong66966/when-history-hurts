"""Master 3-seed aggregator (`ens3_prob` & `ens3_logit`) & strict 5-fold `user_key` OOF Grand Fusion CLI."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .aggregate_3seed import aggregate_3seed_arm_dir
from .data_cache import CleanCSRSplit, load_clean_shared_cache
from .fusion_oof import FusionModelInput, run_5fold_user_oof_fusion
from .metrics import build_records_from_flat_scores, first_positive_rank_from_scores, summarize_dev5000_records
from whh import config as whh_config

ALL_10_MOE_GROUPS: tuple[str, ...] = (
    "arm_d1_noid_qwen3_4b",
    "arm_d1_noid_qwen3_8b",
    "arm_e1_noid_qwen3_4b",
    "arm_e1_noid_qwen3_8b",
    "arm_e1_noid_proj_qwen3_4b",
    "arm_e1_noid_proj_qwen3_8b",
    "arm_e1_noid_jina_e5_small",
    "arm_e1_noid_jina_qwen3_4b",
    "arm_e1_noid_jina_qwen3_8b",
    "arm_e12c_noid_jina_qwen3_8b",
)


def _prob_ens_from_logp_files(paths: list[Path], cand_indptr: np.ndarray) -> np.ndarray:
    probs = [np.exp(np.load(p).astype(np.float64)) for p in paths]
    ens_p = sum(probs) / float(len(probs))
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        ens_p[cs:ce] /= max(float(ens_p[cs:ce].sum()), 1e-12)
    return np.log(np.maximum(ens_p, 1e-300)).astype(np.float64)


def _load_catboost_dev5000(
    cb_summary_json: Path,
    cb_npzs: list[Path],
    cb_ranks_parquet: Path,
    dev_split: CleanCSRSplit,
) -> FusionModelInput:
    summary = json.loads(cb_summary_json.read_text(encoding="utf-8"))
    depth = int(summary["locked_hyperparameters"]["selected_depth"])
    c_tot, n_sess = int(dev_split.cand_indptr[-1]), len(dev_split)
    z_acc = np.zeros(c_tot, dtype=np.float64)
    for npz_p in cb_npzs:
        with np.load(npz_p) as z:
            sc = z[f"d{depth}_dev_scores"].astype(np.float64)
            lens = z[f"d{depth}_dev_lengths"].astype(np.int64)
            assert int(lens.sum()) == c_tot and len(lens) == n_sess
            for i in range(n_sess):
                cs, ce = int(dev_split.cand_indptr[i]), int(dev_split.cand_indptr[i + 1])
                seg = sc[cs:ce]
                sd = float(seg.std())
                z_acc[cs:ce] += (seg - float(seg.mean())) / (sd + 1e-6) if sd > 1e-12 else (seg - float(seg.mean()))
    ens_scores = z_acc / float(len(cb_npzs))
    if cb_ranks_parquet.exists():
        ref_tbl = pq.read_table(cb_ranks_parquet)
        assert ref_tbl["session_id"].to_pylist() == dev_split.session_ids.tolist()
        got_rks = [
            first_positive_rank_from_scores(
                ens_scores[int(dev_split.cand_indptr[i]) : int(dev_split.cand_indptr[i + 1])],
                int(dev_split.gold_idx[i]),
                tie_break_position=True,
            )
            for i in range(n_sess)
        ]
        ref_mrr = round(float(np.mean(1.0 / np.asarray(ref_tbl["best_positive_rank"].to_pylist(), dtype=np.float64))), 4)
        got_mrr = round(float(np.mean(1.0 / np.asarray(got_rks, dtype=np.float64))), 4)
        assert abs(ref_mrr - got_mrr) <= 1e-4, f"CatBoost parity drift: {ref_mrr} vs {got_mrr}"
    return FusionModelInput(name="path3_catboost_yetirank_ens3", flat_scores=ens_scores, is_log_prob=False)


def run_master_aggregation_and_grand_fusion(
    cache_dir: str | Path,
    moe_runs_dir: str | Path,
    upstream_dir: str | Path,
    out_dir: str | Path,
    artifact_exp_root: str | None = None,
) -> dict[str, Any]:
    _, dv_sp, _, _, _ = load_clean_shared_cache(cache_dir, use_id=False, use_w2v=False, dense_mode="none")
    mp_root, up_root, op = Path(moe_runs_dir), Path(upstream_dir), Path(out_dir)
    op.mkdir(parents=True, exist_ok=True)

    ladder_table: dict[str, Any] = {}
    ens3_prob_inputs: dict[str, FusionModelInput] = {}

    for grp in ALL_10_MOE_GROUPS:
        gdir = mp_root / grp
        if not all((gdir / f"seed_{s}" / "dev5000_metrics.json").exists() for s in (0, 1, 2)):
            continue
        sm = aggregate_3seed_arm_dir(gdir, dv_sp)
        ladder_table[grp] = {
            "per_seed_all_mrr": sm["per_seed_all_mrr"],
            "per_seed_all_mrr_exact": sm["per_seed_all_mrr_exact"],
            "mean_3seed_all_mrr": sm["mean_std_3seed"]["ALL"]["mrr_mean"],
            "std_3seed_all_mrr": sm["mean_std_3seed"]["ALL"]["mrr_sample_std"],
            "mean_3seed_trap_mrr": sm["mean_std_3seed"]["TRAP"]["mrr_mean"],
            "mean_3seed_new_cat_mrr": sm["mean_std_3seed"]["new_category"]["mrr_mean"],
            "ens3_prob_all_mrr": sm["ens3_prob_slices"]["ALL"]["mrr"],
            "ens3_prob_all_mrr_exact": sm["ens3_prob_slices"]["ALL"]["mrr_exact"],
            "ens3_prob_all_ci95": sm["ens3_prob_slices"]["ALL"]["mrr_ci"],
            "ens3_prob_trap_mrr": sm["ens3_prob_slices"]["TRAP"]["mrr"],
            "ens3_prob_new_cat_mrr": sm["ens3_prob_slices"]["new_category"]["mrr"],
            "ens3_prob_ndcg10": sm["ens3_prob_slices"]["ALL"]["ndcg10"],
            "ens3_prob_r1": sm["ens3_prob_slices"]["ALL"]["r1"],
            "ens3_logit_all_mrr": sm["ens3_logit_slices"]["ALL"]["mrr"],
        }
        ens3_prob_inputs[grp] = FusionModelInput(
            name=f"{grp}_ens3",
            flat_scores=np.load(gdir / "dev5000_log_probs_ens3_prob.npy"),
            is_log_prob=True,
        )
        if artifact_exp_root:
            base = f"{artifact_exp_root.rstrip('/')}/moe_runs/{grp}"
            for fn in (
                "summary_3seed.json",
                "dev5000_log_probs_ens3_prob.npy",
                "dev5000_log_probs_ens3_logit.npy",
                "dev5000_gate_probs_ens3.npy",
                "dev5000_ranks_ens3.parquet",
            ):
                whh_config.publish_artifact(str(gdir / fn), f"{base}/{fn}", check=True)

    # Equal-weight zero-hyperparameter probability mixture of top Zero-ID Qwen3+Jina arms (ZERO OOF fitting needed!)
    zero_param_bundles: dict[str, Any] = {}
    for b_name, b_grps in (
        ("noid_e1_jina_q4b_plus_q8b_ens6", ("arm_e1_noid_jina_qwen3_4b", "arm_e1_noid_jina_qwen3_8b")),
        (
            "noid_all_qwen3_plus_jina_ens15",
            (
                "arm_e1_noid_jina_qwen3_4b",
                "arm_e1_noid_jina_qwen3_8b",
                "arm_e12c_noid_jina_qwen3_8b",
                "arm_d1_noid_qwen3_8b",
                "arm_e1_noid_proj_qwen3_8b",
            ),
        ),
    ):
        if all(g in ens3_prob_inputs for g in b_grps):
            seed_files = [mp_root / g / f"seed_{s}" / "dev5000_log_probs.npy" for g in b_grps for s in (0, 1, 2)]
            lp_mix = _prob_ens_from_logp_files(seed_files, dv_sp.cand_indptr)
            recs = build_records_from_flat_scores(
                session_ids=dv_sp.session_ids, user_keys=dv_sp.user_keys, cls_list=dv_sp.cls_list,
                trap=dv_sp.trap, cand_indptr=dv_sp.cand_indptr, gold_idx=dv_sp.gold_idx,
                mp_rk=dv_sp.mp_rk, pb_rk=dv_sp.pb_rk, flat_scores=lp_mix, verify_log_prob_sum=True,
            )
            sl = summarize_dev5000_records(recs, compute_ci=True, verify_anchors=True)
            zero_param_bundles[b_name] = {
                "all_mrr": sl["ALL"]["mrr"],
                "all_mrr_exact": sl["ALL"]["mrr_exact"],
                "all_ci95": sl["ALL"]["mrr_ci"],
                "trap_mrr": sl["TRAP"]["mrr"],
                "new_cat_mrr": sl["new_category"]["mrr"],
                "ndcg10": sl["ALL"]["ndcg10"],
                "r1": sl["ALL"]["r1"],
            }
            ens3_prob_inputs[b_name] = FusionModelInput(name=b_name, flat_scores=lp_mix, is_log_prob=True)

    extra: dict[str, FusionModelInput] = {}
    for arm_nm in ("arm_d1_clean", "arm_e1_persona_gate", "arm_e3_lf_spu", "arm_e123_cal", "arm_e123_e5proj"):
        fp = up_root / f"{arm_nm}_ens3_prob.npy"
        if fp.exists():
            extra[f"{arm_nm}_ens3"] = FusionModelInput(name=f"{arm_nm}_ens3", flat_scores=np.load(fp), is_log_prob=True)
    for r_tag in ("s1_full", "s1_notxt"):
        r_files = [up_root / f"{r_tag}_s{s}_dev5000_log_probs.npy" for s in (0, 1, 2)]
        if all(p.exists() for p in r_files):
            extra[f"scale568m_{r_tag}_ens3"] = FusionModelInput(
                name=f"scale568m_{r_tag}_ens3",
                flat_scores=_prob_ens_from_logp_files(r_files, dv_sp.cand_indptr),
                is_log_prob=True,
            )
    if (up_root / "jina_ft_s0_log_probs.npy").exists():
        extra["jina_v35_residual_ft_s0"] = FusionModelInput(
            name="jina_v35_residual_ft_s0", flat_scores=np.load(up_root / "jina_ft_s0_log_probs.npy"), is_log_prob=True
        )
    cb_npzs = [up_root / f"catboost_scores_s{s}.npz" for s in (0, 1, 2)]
    if (up_root / "cb_summary.json").exists() and all(p.exists() for p in cb_npzs):
        extra["path3_catboost_yetirank_ens3"] = _load_catboost_dev5000(
            up_root / "cb_summary.json", cb_npzs, up_root / "cb_ranks_ens3.parquet", dv_sp
        )

    tiers: dict[str, list[FusionModelInput]] = {}
    pure_list = [
        ens3_prob_inputs[k]
        for k in (
            "arm_e1_noid_jina_qwen3_4b",
            "arm_e1_noid_jina_qwen3_8b",
            "arm_e12c_noid_jina_qwen3_8b",
            "arm_d1_noid_qwen3_8b",
            "arm_e1_noid_proj_qwen3_8b",
            "arm_e1_noid_qwen3_8b",
            "arm_e1_noid_qwen3_4b",
        )
        if k in ens3_prob_inputs
    ]
    if len(pure_list) >= 2:
        tiers["tier1_pure_noid_qwen3_jina"] = pure_list

    clean_moe_list = list(pure_list[:5]) + [
        extra[k] for k in ("arm_e3_lf_spu_ens3", "arm_e123_e5proj_ens3", "arm_d1_clean_ens3") if k in extra
    ]
    if len(clean_moe_list) > len(pure_list[:5]):
        tiers["tier2_all_clean_moe_qwen3_jina_plus_spu_id"] = clean_moe_list

    neural_orth = list(clean_moe_list) + [
        extra[k] for k in ("scale568m_s1_full_ens3", "scale568m_s1_notxt_ens3", "jina_v35_residual_ft_s0") if k in extra
    ]
    if len(neural_orth) > len(clean_moe_list):
        tiers["tier3_all_neural_qwen3_jina_spu_scale568m"] = neural_orth

    if "path3_catboost_yetirank_ens3" in extra:
        tiers["tier4_grand_all_families_orthogonal_oof"] = [*neural_orth, extra["path3_catboost_yetirank_ens3"]]
        if (
            "noid_all_qwen3_plus_jina_ens15" in ens3_prob_inputs
            and "arm_e123_e5proj_ens3" in extra
            and "scale568m_s1_full_ens3" in extra
        ):
            tiers["tier5_compact_4way_ens15_id_568m_cb"] = [
                ens3_prob_inputs["noid_all_qwen3_plus_jina_ens15"],
                extra["arm_e123_e5proj_ens3"],
                extra["scale568m_s1_full_ens3"],
                extra["path3_catboost_yetirank_ens3"],
            ]
        if (
            "arm_e1_noid_jina_qwen3_4b" in ens3_prob_inputs
            and "arm_e1_noid_jina_qwen3_8b" in ens3_prob_inputs
            and "scale568m_s1_full_ens3" in extra
        ):
            tiers["tier5b_compact_4way_q4b_q8b_568m_cb"] = [
                ens3_prob_inputs["arm_e1_noid_jina_qwen3_4b"],
                ens3_prob_inputs["arm_e1_noid_jina_qwen3_8b"],
                extra["scale568m_s1_full_ens3"],
                extra["path3_catboost_yetirank_ens3"],
            ]

    fusion_results: dict[str, Any] = {}
    for t_name, m_list in tiers.items():
        res = run_5fold_user_oof_fusion(m_list, dv_sp, out_dir=op / t_name)
        bm = res["best_oof_method"]
        bsl = res["oof_methods"][bm]
        fusion_results[t_name] = {
            "models": res["models"],
            "best_single_model": res["best_single_model"],
            "best_single_all_mrr": res["best_single_all_mrr"],
            "best_oof_method": bm,
            "best_oof_all_mrr": res["best_oof_all_mrr"],
            "best_oof_all_mrr_exact": res["best_oof_all_mrr_exact"],
            "best_oof_all_ci95": bsl["ALL"]["mrr_ci"],
            "best_oof_trap_mrr": bsl["TRAP"]["mrr"],
            "best_oof_new_cat_mrr": bsl["new_category"]["mrr"],
            "best_oof_ndcg10": bsl["ALL"]["ndcg10"],
            "best_oof_r1": bsl["ALL"]["r1"],
            "delta_vs_best_single": res["delta_vs_best_single"]["ALL"],
        }

    master = {
        "hard_locks": {
            "eval_split": "STRICTLY locked dev5000 ONLY (5,000 sessions; TEST & dev_holdout_15738 UNTOUCHED)",
            "product_key_used": False,
            "strict_train_cut_w2v": True,
            "oof_cv": "Strict 5-fold user_key-clustered OOF CV (float64 + tie_break_position=True)",
        },
        "moe_3seed_ladder": ladder_table,
        "zero_hyperparam_noid_ensembles": zero_param_bundles,
        "oof_fusions": fusion_results,
    }
    (op / "grand_ladder_master_summary.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if artifact_exp_root:
        whh_config.sync_artifact_dir(str(op) + "/", f"{artifact_exp_root.rstrip('/')}/grand_fusion_5fold/", check=True)
    return master


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--moe-runs-dir", required=True)
    ap.add_argument("--upstream-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-exp-root", default=None)
    args = ap.parse_args(argv)
    res = run_master_aggregation_and_grand_fusion(
        args.cache_dir, args.moe_runs_dir, args.upstream_dir, args.out_dir, args.artifact_exp_root
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
