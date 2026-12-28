"""Stage-2 Master V13 3-Seed Aggregator, Paired Bootstrap vs V12 Champions, & 1-DOF `unit_std` DIY-B2 5-Fold User-OOF."""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    CLOSED_V13_ARMS,
    ARTIFACT_ROOT_URI,
    ARTIFACT_STEP1_CACHE_URI,
    ARTIFACT_V12_CHAMP_URI,
    ARTIFACT_V13_URI,
    publish_artifact,
    verify_artifact_nonempty,
)
from .data import CleanCSRSplit, load_clean_shared_cache
from .metrics import (
    aggregate_3seed_summaries,
    build_records_from_flat_scores,
    compute_paired_diff_summary,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)
from .oof_math import (
    UNIT_STD_1DOF_GRID,
    build_sparse_topk_zero_mean_delta,
    compute_3seed_mean_paired_bootstrap,
    logit_mean_per_session,
    logsumexp_per_session,
    run_1dof_unit_std_5fold_user_oof,
    summarize_3seed_stability,
)
from whh import config as whh_config

DIY_B2_S3_SPECS: dict[str, str] = {
    "scores": f"{ARTIFACT_ROOT_URI}/runs/rl_diy_ab/diy_b/b2_qwen7b_first_listwise/ckpt_ex_29952_dev5000_top12_llm.npy",
    "sel_global": f"{ARTIFACT_ROOT_URI}/runs/rl_diy_ab/diy_b_v2/sm-b2-unbiased/dev5000_top12_sel_global.npy",
    "sel_indptr": f"{ARTIFACT_ROOT_URI}/runs/rl_diy_ab/diy_b_v2/sm-b2-unbiased/dev5000_top12_sel_indptr.npy",
}


def _build_mem_pop_records(dev_split: CleanCSRSplit) -> list[dict[str, Any]]:
    return [
        {
            "session_id": int(dev_split.session_ids[i]), "user_key": str(dev_split.user_keys[i]),
            "cls": str(dev_split.cls_list[i]), "trap": bool(dev_split.trap[i]),
            "rk": int(dev_split.mp_rk[i]), "rr": 1.0 / float(dev_split.mp_rk[i]),
            "mp_rk": int(dev_split.mp_rk[i]), "mp_rr": 1.0 / float(dev_split.mp_rk[i]),
            "pb_rk": int(dev_split.pb_rk[i]), "pb_rr": 1.0 / float(dev_split.pb_rk[i]),
        }
        for i in range(len(dev_split))
    ]


def build_v13_master_summary(
    cache_dir: str | Path,
    runs_dir: str | Path,
    v12_abc_dir: str | Path,
    v12_e12c_dir: str | Path,
    out_dir: str | Path,
    diy_b2_triple: tuple[str | Path, str | Path, str | Path] | None = None,
    stage0_manifest_path: str | Path | None = None,
    stage0_micro20_path: str | Path | None = None,
    artifact_push_dir: str | None = None,
    aws_profile: str | None = None,
    verify_anchors: bool = True,
) -> dict[str, Any]:
    """Computes full 4-arm 3-seed metrics, 1000x Bootstrap CIs vs V12 champions, & 1-DOF `unit_std` DIY-B2 5-fold user-OOF."""
    _, dev_split, _, _, manifest = load_clean_shared_cache(
        cache_dir=cache_dir, dense_tier="e5_small", use_e1=False, use_jina=False, use_w2v=False,
        require_strict_w2v=False, expect_dev5000_len=(5000 if verify_anchors else None),
    )
    hl = manifest.get("hard_locks", {})
    if verify_anchors:
        assert len(dev_split) == 5000 and hl.get("test_19790_touched") is False and hl.get("dev_holdout_15738_touched") is False

    rp, out_p = Path(runs_dir), Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    mp_recs = _build_mem_pop_records(dev_split)

    p_v12_abc = Path(v12_abc_dir) / "dev5000_log_probs_ens3_prob.npy"
    p_v12_e12c = Path(v12_e12c_dir) / "dev5000_log_probs_ens3_prob.npy"
    recs_v12_abc = (
        build_records_from_flat_scores(
            dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
            dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, np.load(p_v12_abc),
        )
        if p_v12_abc.exists() else None
    )
    recs_v12_e12c = (
        build_records_from_flat_scores(
            dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
            dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, np.load(p_v12_e12c),
        )
        if p_v12_e12c.exists() else None
    )

    groups_3seed: dict[str, Any] = {}
    ens3_prob_lps: dict[str, np.ndarray] = {}
    ens3_prob_recs: dict[str, list[dict[str, Any]]] = {}

    for grp in CLOSED_V13_ARMS:
        gdir = rp / grp
        if not gdir.is_dir() or not all((gdir / f"seed_{s}" / "dev5000_metrics.json").exists() for s in (0, 1, 2)):
            continue
        sms = [json.loads((gdir / f"seed_{s}" / "dev5000_metrics.json").read_text(encoding="utf-8"))["slices"] for s in (0, 1, 2)]
        lps = [np.load(gdir / f"seed_{s}" / "dev5000_log_probs.npy") for s in (0, 1, 2)]
        mean_std = aggregate_3seed_summaries(sms)
        stability = summarize_3seed_stability(gdir)
        ens_prob_lp = logsumexp_per_session(lps, dev_split.cand_indptr)
        ens_logit_lp = logit_mean_per_session(lps, dev_split.cand_indptr)

        np.save(gdir / "dev5000_log_probs.npy", ens_prob_lp)
        np.save(gdir / "dev5000_log_probs_ens3_prob.npy", ens_prob_lp)
        np.save(gdir / "dev5000_log_probs_ens3_logit.npy", ens_logit_lp)

        prob_recs = build_records_from_flat_scores(
            dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
            dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, ens_prob_lp, verify_log_prob_sum=True,
        )
        logit_recs = build_records_from_flat_scores(
            dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
            dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, ens_logit_lp, verify_log_prob_sum=True,
        )
        write_dev5000_ranks_parquet(prob_recs, str(gdir / "dev5000_ranks_ens3.parquet"), expected_sids=dev_split.session_ids.tolist())
        write_dev5000_ranks_parquet(prob_recs, str(gdir / "dev5000_ranks.parquet"), expected_sids=dev_split.session_ids.tolist())

        prob_sm = summarize_dev5000_records(prob_recs, compute_ci=True, verify_anchors=verify_anchors)
        logit_sm = summarize_dev5000_records(logit_recs, compute_ci=True, verify_anchors=verify_anchors)

        grp_payload: dict[str, Any] = {
            "arm": grp,
            "mean_std_3seed": mean_std,
            "stability_ep5_vs_best": stability,
            "ens3_prob_slices": prob_sm,
            "ens3_logit_slices": logit_sm,
            "ens3_vs_mem_pop_03424_1000x_boot": compute_paired_diff_summary(prob_recs, mp_recs, n_boot=1000, seed=0),
        }
        if recs_v12_abc is not None:
            grp_payload["ens3_vs_v12_arm1b_abc_03820_1000x_boot"] = compute_paired_diff_summary(prob_recs, recs_v12_abc, n_boot=1000, seed=0)
        if recs_v12_e12c is not None:
            grp_payload["ens3_vs_v12_e12c_arm1b_abce_1000x_boot"] = compute_paired_diff_summary(prob_recs, recs_v12_e12c, n_boot=1000, seed=0)
        if all((Path(v12_abc_dir) / f"seed_{s}" / "dev5000_log_probs.npy").exists() for s in (0, 1, 2)):
            grp_payload["mean3seed_vs_v12_arm1b_abc_03814_1000x_boot"] = compute_3seed_mean_paired_bootstrap(gdir, v12_abc_dir, dev_split)
        if all((Path(v12_e12c_dir) / f"seed_{s}" / "dev5000_log_probs.npy").exists() for s in (0, 1, 2)):
            grp_payload["mean3seed_vs_v12_e12c_arm1b_abce_03774_1000x_boot"] = compute_3seed_mean_paired_bootstrap(gdir, v12_e12c_dir, dev_split)

        (gdir / "summary_3seed.json").write_text(json.dumps(grp_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        groups_3seed[grp] = grp_payload
        ens3_prob_lps[grp] = ens_prob_lp
        ens3_prob_recs[grp] = prob_recs

        if artifact_push_dir:
            s3_g = f"{artifact_push_dir.rstrip('/')}/runs/{grp}"
            for fn in ("summary_3seed.json", "dev5000_log_probs.npy", "dev5000_log_probs_ens3_prob.npy", "dev5000_log_probs_ens3_logit.npy", "dev5000_ranks.parquet", "dev5000_ranks_ens3.parquet"):
                publish_artifact(gdir / fn, f"{s3_g}/{fn}", check=True, profile=aws_profile)

    deconfounded_pairs: dict[str, Any] = {}
    for tag, arm_a, arm_b in (
        ("a_plus_full_vs_sem_neg_a1", "v13_all_a_plus", "v13_sem_neg"),
        ("a_plus_full_vs_clickbait_a2", "v13_all_a_plus", "v13_clickbait"),
        ("e12c_a_plus_vs_all_a_plus", "v13_e12c_a_plus", "v13_all_a_plus"),
    ):
        if arm_a in groups_3seed and arm_b in groups_3seed:
            deconfounded_pairs[tag] = {
                "arm_a": arm_a, "arm_b": arm_b,
                "mean3seed_1000x_user_bootstrap": compute_3seed_mean_paired_bootstrap(rp / arm_a, rp / arm_b, dev_split),
                "ens3_prob_1000x_user_bootstrap": compute_paired_diff_summary(ens3_prob_recs[arm_a], ens3_prob_recs[arm_b], n_boot=1000, seed=0),
            }

    oof_1dof_unit_std: dict[str, Any] = {}
    best_oof_scores: np.ndarray | None = None
    best_oof_records: list[dict[str, Any]] | None = None
    best_oof_mrr_exact = -1.0
    best_oof_key = None

    if ens3_prob_lps and diy_b2_triple is not None and all(Path(p).exists() for p in diy_b2_triple):
        b2_delta = build_sparse_topk_zero_mean_delta(
            np.load(diy_b2_triple[0]), np.load(diy_b2_triple[1]), np.load(diy_b2_triple[2]), dev_split.cand_indptr
        )
        for grp in CLOSED_V13_ARMS:
            if grp not in ens3_prob_lps:
                continue
            cfg_key = f"{grp}_plus_diy_b2_1dof_unit_std"
            res = run_1dof_unit_std_5fold_user_oof(
                anchor_name=grp, anchor_scores=ens3_prob_lps[grp], sparse_name="diy_b2_top12_sparse",
                sparse_delta=b2_delta, dev_split=dev_split, grid=UNIT_STD_1DOF_GRID, verify_anchors=verify_anchors,
            )
            entry = {k: v for k, v in res.items() if k not in ("oof_flat_scores", "oof_records")}
            if recs_v12_abc is not None:
                entry["paired_vs_v12_arm1b_abc_03820_1000x_boot"] = compute_paired_diff_summary(res["oof_records"], recs_v12_abc, n_boot=1000, seed=0)
            oof_1dof_unit_std[cfg_key] = entry
            if float(res["oof_all_mrr_exact"]) > best_oof_mrr_exact:
                best_oof_mrr_exact = float(res["oof_all_mrr_exact"])
                best_oof_scores = res["oof_flat_scores"]
                best_oof_records = res["oof_records"]
                best_oof_key = cfg_key

    best_single_grp = (
        max(ens3_prob_lps.keys(), key=lambda g: groups_3seed[g]["ens3_prob_slices"]["ALL"]["mrr_exact"])
        if ens3_prob_lps else None
    )
    if best_single_grp is not None:
        np.save(out_p / "dev5000_log_probs.npy", ens3_prob_lps[best_single_grp])
        write_dev5000_ranks_parquet(ens3_prob_recs[best_single_grp], str(out_p / "dev5000_ranks.parquet"), expected_sids=dev_split.session_ids.tolist())
    if best_oof_scores is not None and best_oof_records is not None:
        np.save(out_p / "oof_best_dev5000_scores.npy", best_oof_scores.astype(np.float32))
        write_dev5000_ranks_parquet(best_oof_records, str(out_p / "oof_best_dev5000_ranks.parquet"), expected_sids=dev_split.session_ids.tolist())

    best_trap_grp = (
        max(groups_3seed.keys(), key=lambda g: groups_3seed[g]["ens3_prob_slices"].get("TRAP", {}).get("mrr_exact", -1.0))
        if groups_3seed else None
    )
    master = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hard_locks": {
            "eval_split": "STRICTLY locked dev5000 ONLY (n=5,000; mem+pop=0.3424, pop+bm25=0.3197; dev_holdout_15738 & test_19790 UNTOUCHED)",
            "train_cut": 1546477, "product_key_used": False, "banned_key_maps_touched": False,
            "closed_4arm_3seed_one_round_seal": True, "wave2_wave3_opened": False,
        },
        "stage0_aplus_manifest": json.loads(Path(stage0_manifest_path).read_text(encoding="utf-8")) if (stage0_manifest_path and Path(stage0_manifest_path).exists()) else None,
        "stage0_micro20_benchmark": json.loads(Path(stage0_micro20_path).read_text(encoding="utf-8")) if (stage0_micro20_path and Path(stage0_micro20_path).exists()) else None,
        "best_3seed_all_arm": best_single_grp,
        "best_3seed_trap_arm": best_trap_grp,
        "best_1dof_unit_std_oof_key": best_oof_key,
        "groups_3seed": groups_3seed,
        "deconfounded_1000x_paired_bootstrap": deconfounded_pairs,
        "oof_1dof_unit_std_5fold_user_disjoint": oof_1dof_unit_std,
    }
    master_path = out_p / "v13_neg_sem_master_summary.json"
    master_path.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    if artifact_push_dir:
        s3_b = artifact_push_dir.rstrip("/")
        for fn in ("v13_neg_sem_master_summary.json", "dev5000_log_probs.npy", "dev5000_ranks.parquet", "oof_best_dev5000_scores.npy", "oof_best_dev5000_ranks.parquet"):
            if (out_p / fn).exists():
                publish_artifact(out_p / fn, f"{s3_b}/{fn}", check=True, profile=aws_profile)
                verify_artifact_nonempty(f"{s3_b}/{fn}", profile=aws_profile)
    return master


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--aws-profile", default="aad-mlops-prod")
    ap.add_argument("--pull-artifacts", dest="pull_artifact", action="store_true")
    ap.add_argument("--push-artifacts", dest="push_artifact", action="store_true")
    args = ap.parse_args(argv)

    wp = Path(args.work_dir)
    prof = args.aws_profile or None
    cache_d, runs_d, anc_d, out_d = wp / "cache", wp / "runs", wp / "anchors", wp / "out"
    for d in (cache_d, runs_d, anc_d, out_d):
        d.mkdir(parents=True, exist_ok=True)

    if args.pull_artifact:
        for fn in ("cache_manifest.json", "splits_core.pkl"):
            if not (cache_d / fn).exists():
                publish_artifact(f"{ARTIFACT_STEP1_CACHE_URI}/{fn}", cache_d / fn, check=True, profile=prof)
        # HARD RULE: ALWAYS pass --exclude "*.pt" when pulling S3 artifacts locally!
        whh_config.sync_artifact_dir(f"{ARTIFACT_V13_URI}/runs/", f"{runs_d}/", excludes=("*.pt",))
        whh_config.try_publish_artifact(f"{ARTIFACT_V13_URI}/shared_aplus_cache/aplus_manifest.json", str(wp / "aplus_manifest.json"))
        whh_config.try_publish_artifact(f"{ARTIFACT_V13_URI}/stage0_prep/stage0_micro20.json", str(wp / "stage0_micro20.json"))
        for nm, uri in (("v12_arm1b_abc", f"{ARTIFACT_V12_CHAMP_URI}/runs/v12_arm1b_abc/"), ("v12_e12c_arm1b_abce", f"{ARTIFACT_V12_CHAMP_URI}/runs/v12_e12c_arm1b_abce/")):
            (anc_d / nm).mkdir(parents=True, exist_ok=True)
            whh_config.sync_artifact_dir(uri, f"{anc_d / nm}/", excludes=("*.pt",))
        for k, s3_u in DIY_B2_S3_SPECS.items():
            dst = anc_d / f"diy_b2_{k}.npy"
            if not dst.exists():
                publish_artifact(s3_u, dst, check=False, profile=prof)

    b2_paths = tuple(anc_d / f"diy_b2_{k}.npy" for k in ("scores", "sel_global", "sel_indptr"))
    b2_triple = b2_paths if all(p.exists() for p in b2_paths) else None  # type: ignore[assignment]
    master = build_v13_master_summary(
        cache_dir=cache_d, runs_dir=runs_d, v12_abc_dir=anc_d / "v12_arm1b_abc", v12_e12c_dir=anc_d / "v12_e12c_arm1b_abce",
        out_dir=out_d, diy_b2_triple=b2_triple, stage0_manifest_path=wp / "aplus_manifest.json",
        stage0_micro20_path=wp / "stage0_micro20.json", artifact_push_dir=(ARTIFACT_V13_URI if args.push_artifact else None), aws_profile=prof,
    )
    print(json.dumps({
        "best_3seed_all_arm": master["best_3seed_all_arm"],
        "best_3seed_trap_arm": master["best_3seed_trap_arm"],
        "best_1dof_unit_std_oof_key": master["best_1dof_unit_std_oof_key"],
    }, indent=2))


if __name__ == "__main__":
    main()
