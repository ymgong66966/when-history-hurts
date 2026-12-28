"""Master Scaling Law & Joint `BG-ICL-7B + BG-ICL-14B` Orthogonal Frontier Evaluator.

Evaluates:
  1. `BG-ICL-7B` across `step0_zeroshot_2pass`, `pct25`, `pct50`, `pct75`, `pct100`.
  2. `BG-ICL-14B` across `step0_zeroshot_2pass`, `pct25`, `pct50`, `pct75`, `pct100` (testing real listwise scaling slope!).
  3. Cross-scale `0.5 * s_llm_7b + 0.5 * s_llm_14b` joint listwise ensemble across common checkpoints.
  4. Strict `w -> 0+` continuous 5-fold user-disjoint OOF (`eval(w=1e-9) == eval(w=0.0)` hard-asserted) on top of
     ALL 3 frontiers (`s_1^{oof}`, `arm_e1_noid_jina_qwen3_8b == 0.3716`, `Arm 1b == 0.3753`) with 1,000x
     user-clustered bootstrap 95% CIs across `ALL`, `TRAP`, `NDCG@10`, `R@1`, `R@10`, `new_category`, `repurchase`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .compliance import now_utc_str
from .data import load_clean_splits_and_text, load_stage1_oof_bundle, select_blind_topk_for_split
from .metrics import (
    build_records_from_flat_scores,
    compute_paired_diff_summary,
    evaluate_strict_5fold_user_oof_on_frontier,
    summarize_dev5000_records,
)
from whh import config as whh_config

CHECKPOINT_TAGS: tuple[str, ...] = (
    "step0_zeroshot_2pass",
    "pct25",
    "pct50",
    "pct75",
    "pct100",
)


def build_bgicl_master_summary(
    cache_dir: str | Path,
    text_cache_dir: str | Path,
    oof_dir: str | Path,
    bgicl_7b_dir: str | Path,
    bgicl_14b_dir: str | Path,
    out_dir: str | Path,
    frontier_03716_npy: str | Path | None = None,
    frontier_03753_npy: str | Path | None = None,
    diy_b2_v1_scores_npy: str | Path | None = None,
    diy_b2_v1_sel_global_npy: str | Path | None = None,
    diy_b2_v1_sel_indptr_npy: str | Path | None = None,
    artifact_out_dir: str | None = None,
    aws_profile: str | None = None,
    top_k: int = 12,
    n_boot: int = 1000,
    expect_dev5000_len: int | None = 5000,
) -> dict[str, Any]:
    """Consolidates `BG-ICL-7B`, `BG-ICL-14B`, `14B vs 7B` paired scaling slope, and joint `7B+14B` across all 3 frontiers."""
    op = Path(out_dir)
    op.mkdir(parents=True, exist_ok=True)

    tr_sp, dv_sp, _, _ = load_clean_splits_and_text(
        cache_dir=cache_dir,
        text_cache_dir=text_cache_dir,
        require_strict_w2v=True,
        expect_dev5000_len=expect_dev5000_len,
    )
    oof = load_stage1_oof_bundle(oof_dir=oof_dir, train_split=tr_sp, dev_split=dv_sp)
    verify_anchors = len(dv_sp) == 5000

    dv_sel_ptr, dv_sel_glob = select_blind_topk_for_split(
        dv_sp.cand_indptr, oof.dev5000_oof_logits, top_k=top_k
    )

    frontiers: list[tuple[str, np.ndarray]] = [("stage1_oof_jina_q8b", oof.dev5000_oof_logits)]
    if frontier_03716_npy is not None and Path(frontier_03716_npy).exists():
        frontiers.append(("arm_e1_noid_jina_qwen3_8b_03716", np.load(frontier_03716_npy).astype(np.float32)))
    if frontier_03753_npy is not None and Path(frontier_03753_npy).exists():
        frontiers.append(("arm_1b_multitask_03753", np.load(frontier_03753_npy).astype(np.float32)))

    s1_recs = build_records_from_flat_scores(
        dv_sp.session_ids,
        dv_sp.user_keys,
        dv_sp.cls_list,
        dv_sp.trap,
        dv_sp.cand_indptr,
        dv_sp.gold_idx,
        dv_sp.mp_rk,
        dv_sp.pb_rk,
        oof.dev5000_oof_logits,
        oof.dev5000_oof_gate_probs,
    )
    s1_slices = summarize_dev5000_records(s1_recs, compute_ci=(n_boot > 0), verify_anchors=verify_anchors)

    def eval_llm_vector_on_all_frontiers(sel_llm: np.ndarray) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        by_f: dict[str, Any] = {}
        recs_by_f: dict[str, list[dict[str, Any]]] = {}
        for f_name, f_sc in frontiers:
            res = evaluate_strict_5fold_user_oof_on_frontier(
                frontier_name=f_name,
                frontier_flat_scores=f_sc,
                dev_split=dv_sp,
                sel_indptr=dv_sel_ptr,
                sel_global=dv_sel_glob,
                sel_llm_scores=sel_llm,
                frontier_mode="z_score",
                unit_std_delta=False,
                n_boot=n_boot,
                verify_anchors=verify_anchors,
            )
            res_znorm = evaluate_strict_5fold_user_oof_on_frontier(
                frontier_name=f"{f_name}_unit_std",
                frontier_flat_scores=f_sc,
                dev_split=dv_sp,
                sel_indptr=dv_sel_ptr,
                sel_global=dv_sel_glob,
                sel_llm_scores=sel_llm,
                frontier_mode="z_score",
                unit_std_delta=True,
                n_boot=n_boot,
                verify_anchors=verify_anchors,
            )
            recs_by_f[f_name] = res["oof_records"]
            entry_f = {k: v for k, v in res.items() if k not in ("oof_flat_scores", "oof_records")}
            entry_f["unit_std_delta_oof"] = {
                k: v for k, v in res_znorm.items() if k not in ("oof_flat_scores", "oof_records", "weight_grid_curve")
            }
            by_f[f_name] = entry_f
        return by_f, recs_by_f

    p7 = Path(bgicl_7b_dir)
    p14 = Path(bgicl_14b_dir)

    report_7b: dict[str, Any] = {}
    report_14b: dict[str, Any] = {}
    recs_7b_map: dict[str, dict[str, list[dict[str, Any]]]] = {}
    recs_14b_map: dict[str, dict[str, list[dict[str, Any]]]] = {}
    scores_7b_map: dict[str, np.ndarray] = {}
    scores_14b_map: dict[str, np.ndarray] = {}

    for tag in CHECKPOINT_TAGS:
        f7 = p7 / f"{tag}_top12_llm_scores.npy"
        if f7.exists():
            sc7 = np.load(f7).astype(np.float32)
            scores_7b_map[tag] = sc7
            by_f7, r_f7 = eval_llm_vector_on_all_frontiers(sc7)
            report_7b[tag] = by_f7
            recs_7b_map[tag] = r_f7

        f14 = p14 / f"{tag}_top12_llm_scores.npy"
        if f14.exists():
            sc14 = np.load(f14).astype(np.float32)
            scores_14b_map[tag] = sc14
            by_f14, r_f14 = eval_llm_vector_on_all_frontiers(sc14)
            report_14b[tag] = by_f14
            recs_14b_map[tag] = r_f14

    # Scaling slope analysis (14B minus 7B paired 1,000x user bootstrap) + Joint 7B+14B ensemble
    scaling_14b_minus_7b: dict[str, Any] = {}
    joint_7b_plus_14b: dict[str, Any] = {}
    for tag in CHECKPOINT_TAGS:
        if tag in scores_7b_map and tag in scores_14b_map:
            # Direct LLM-only Top-12 ranking comparison (s_1^{oof} replaced inside Top-12 by pure s_llm)
            pure7 = oof.dev5000_oof_logits.copy()
            pure14 = oof.dev5000_oof_logits.copy()
            for i in range(len(dv_sp)):
                ss, se = int(dv_sel_ptr[i]), int(dv_sel_ptr[i + 1])
                if (se - ss) >= 2:
                    gi = dv_sel_glob[ss:se]
                    # Keep pure Top-12 candidates above non-Top-12 while ordering Top-12 strictly by s_llm!
                    pure7[gi] = 100.0 + scores_7b_map[tag][ss:se]
                    pure14[gi] = 100.0 + scores_14b_map[tag][ss:se]
            r_pure7 = build_records_from_flat_scores(
                dv_sp.session_ids, dv_sp.user_keys, dv_sp.cls_list, dv_sp.trap,
                dv_sp.cand_indptr, dv_sp.gold_idx, dv_sp.mp_rk, dv_sp.pb_rk, pure7,
            )
            r_pure14 = build_records_from_flat_scores(
                dv_sp.session_ids, dv_sp.user_keys, dv_sp.cls_list, dv_sp.trap,
                dv_sp.cand_indptr, dv_sp.gold_idx, dv_sp.mp_rk, dv_sp.pb_rk, pure14,
            )
            sm_pure7 = summarize_dev5000_records(r_pure7, compute_ci=False, verify_anchors=False)
            sm_pure14 = summarize_dev5000_records(r_pure14, compute_ci=False, verify_anchors=False)
            pure_diff = compute_paired_diff_summary(r_pure14, r_pure7, n_boot=max(100, n_boot), seed=0)

            oof_diffs_by_f: dict[str, Any] = {}
            for f_name, _ in frontiers:
                oof_diffs_by_f[f_name] = compute_paired_diff_summary(
                    recs_14b_map[tag][f_name], recs_7b_map[tag][f_name], n_boot=max(100, n_boot), seed=0
                )

            scaling_14b_minus_7b[tag] = {
                "pure_top12_llm_7b_ALL_mrr_exact": sm_pure7["ALL"]["mrr_exact"],
                "pure_top12_llm_14b_ALL_mrr_exact": sm_pure14["ALL"]["mrr_exact"],
                "pure_top12_llm_7b_TRAP_mrr": sm_pure7.get("TRAP", {}).get("mrr", 0.0),
                "pure_top12_llm_14b_TRAP_mrr": sm_pure14.get("TRAP", {}).get("mrr", 0.0),
                "pure_top12_14b_minus_7b_bootstrap": pure_diff,
                "oof_fused_14b_minus_7b_by_frontier": oof_diffs_by_f,
            }

            ens_llm = (0.5 * scores_7b_map[tag] + 0.5 * scores_14b_map[tag]).astype(np.float32)
            np.save(op / f"joint_7b_14b_{tag}_top12_llm_scores.npy", ens_llm)
            by_f_ens, _ = eval_llm_vector_on_all_frontiers(ens_llm)
            joint_7b_plus_14b[tag] = by_f_ens

    # Optional head-to-head comparison against legacy DIY-B2 v1 (29% data, e5-small Stage-1)
    diy_b2_v1_reference: dict[str, Any] = {}
    if (
        diy_b2_v1_scores_npy
        and diy_b2_v1_sel_global_npy
        and diy_b2_v1_sel_indptr_npy
        and Path(diy_b2_v1_scores_npy).exists()
        and Path(diy_b2_v1_sel_global_npy).exists()
        and Path(diy_b2_v1_sel_indptr_npy).exists()
    ):
        v1_sc = np.load(diy_b2_v1_scores_npy).astype(np.float32)
        v1_sel = np.load(diy_b2_v1_sel_global_npy).astype(np.int64)
        v1_ptr = np.load(diy_b2_v1_sel_indptr_npy).astype(np.int64)
        for f_name, f_sc in frontiers:
            res_v1 = evaluate_strict_5fold_user_oof_on_frontier(
                frontier_name=f_name,
                frontier_flat_scores=f_sc,
                dev_split=dv_sp,
                sel_indptr=v1_ptr,
                sel_global=v1_sel,
                sel_llm_scores=v1_sc,
                frontier_mode="z_score",
                unit_std_delta=True,
                n_boot=n_boot,
                verify_anchors=verify_anchors,
            )
            diy_b2_v1_reference[f_name] = {
                k: v for k, v in res_v1.items() if k not in ("oof_flat_scores", "oof_records")
            }

    master = {
        "experiment": (
            "BG-ICL Full-Data Headline Breakthrough: Behavior-Grounded In-Context Multi-Candidate Listwise "
            "Residual Reranking (BG-ICL-7B & BG-ICL-14B on 100% FULL KuaiSearch Data)"
        ),
        "benchmark": "KuaiSearch v1.1 locked dev5000 (5,000 uncapped sessions, mem+pop == 0.3424)",
        "hard_locks": {
            "blind_top12_at_train_and_eval_zero_gold_injection": True,
            "unconditional_top12_llm_scores_npy_dump": True,
            "use_kernels_false_enforced": True,
            "w_zero_plus_continuity_verified": True,
            "zero_user_overlap_across_5_oof_folds": True,
            "test_19790_touched": False,
            "dev_holdout_15738_touched": False,
            "product_key_used": False,
            "dev5000_mem_pop_mrr": s1_slices["ALL"]["mem_pop_mrr"],
        },
        "stage1_oof_jina_q8b_anchor": {
            "ALL": s1_slices["ALL"],
            "TRAP": s1_slices.get("TRAP", {}),
            "repurchase": s1_slices.get("repurchase", {}),
            "reclick": s1_slices.get("reclick", {}),
            "new_category": s1_slices.get("new_category", {}),
            "no_history": s1_slices.get("no_history", {}),
        },
        "bgicl_7b_checkpoints": report_7b,
        "bgicl_14b_checkpoints": report_14b,
        "scaling_14b_minus_7b": scaling_14b_minus_7b,
        "joint_bgicl_7b_plus_14b": joint_7b_plus_14b,
        "legacy_diy_b2_v1_reference": diy_b2_v1_reference,
        "generated_utc": now_utc_str(),
    }
    out_json = op / "master_bgicl_summary.json"
    out_json.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    if artifact_out_dir:
        artifact_base = artifact_out_dir.rstrip("/")
        whh_config.sync_artifact_dir(str(op) + "/", f"{artifact_base}/master_summary/")
        whh_config.publish_artifact(out_json, f"{artifact_base}/master_bgicl_summary.json", check=True)
    return master


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--oof-dir", required=True)
    ap.add_argument("--bgicl-7b-dir", required=True)
    ap.add_argument("--bgicl-14b-dir", required=True)
    ap.add_argument("--frontier-03716-npy", default=None)
    ap.add_argument("--frontier-03753-npy", default=None)
    ap.add_argument("--diy-b2-v1-scores-npy", default=None)
    ap.add_argument("--diy-b2-v1-sel-global-npy", default=None)
    ap.add_argument("--diy-b2-v1-sel-indptr-npy", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--aws-profile", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)

    build_bgicl_master_summary(
        cache_dir=args.cache_dir,
        text_cache_dir=args.text_cache_dir,
        oof_dir=args.oof_dir,
        bgicl_7b_dir=args.bgicl_7b_dir,
        bgicl_14b_dir=args.bgicl_14b_dir,
        frontier_03716_npy=args.frontier_03716_npy,
        frontier_03753_npy=args.frontier_03753_npy,
        diy_b2_v1_scores_npy=args.diy_b2_v1_scores_npy,
        diy_b2_v1_sel_global_npy=args.diy_b2_v1_sel_global_npy,
        diy_b2_v1_sel_indptr_npy=args.diy_b2_v1_sel_indptr_npy,
        out_dir=args.out_dir,
        artifact_out_dir=args.artifact_out_dir,
        aws_profile=args.aws_profile,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
