"""Root aggregator building `summary_all_arms.json` with 1000x user_key bootstrap CIs & TRAP dose-response."""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from . import ARM_NAMES
from .data import JDSplitArrays
from .dose_response import (
    compute_trap_dose_response,
    load_test_pack_and_counts,
    save_test_eval_meta_npz,
)
from .metrics import (
    compute_first_positive_ranks,
    compute_multi_metrics,
    ensemble_flat_scores,
    paired_bootstrap_mrr_diffs,
)

CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def _read_parquet_rr(parquet_path: str | Path, expected_sids: np.ndarray) -> np.ndarray:
    t = pq.read_table(str(parquet_path))
    if not np.array_equal(t.column("session_id").to_numpy(), expected_sids.astype(np.int64)):
        raise AssertionError(f"SID mismatch in {parquet_path}")
    return t.column("rr").to_numpy().astype(np.float64)


def _load_external_baseline_rrs(
    te: JDSplitArrays,
    baseline_dir: Path | None,
    score_npz_pattern: str | None = None,
    score_key: str | None = None,
) -> dict[str, np.ndarray] | None:
    if baseline_dir is None or not baseline_dir.exists():
        return None
    ens_pq = baseline_dir / "ranks_ens3.parquet"
    if not ens_pq.exists():
        return None
    out: dict[str, np.ndarray] = {"rr_ens3": _read_parquet_rr(ens_pq, te.sids)}
    seed_rrs = [
        _read_parquet_rr(baseline_dir / f"ranks_s{s}.parquet", te.sids)
        for s in range(3)
        if (baseline_dir / f"ranks_s{s}.parquet").exists()
    ]
    if len(seed_rrs) == 3:
        out["rr_mean3"] = np.mean(np.stack(seed_rrs, axis=0), axis=0)

    if score_npz_pattern and score_key:
        sc_seeds: list[np.ndarray] = []
        pur_rr_seeds: list[np.ndarray] = []
        for s in range(3):
            p = Path(score_npz_pattern.format(seed=s))
            if p.exists():
                with np.load(str(p), allow_pickle=False) as arc:
                    key_use = score_key if score_key in arc else next(
                        (k for k in arc.keys() if "test" in k and "score" in k), ""
                    )
                    if key_use:
                        sc = np.asarray(arc[key_use], dtype=np.float32)
                        sc_seeds.append(sc)
                        _, rk_p, _ = compute_first_positive_ranks(sc, te.labels, te.offsets, te.lengths)
                        pur_rr_seeds.append(np.where(te.has_purch, 1.0 / np.maximum(rk_p, 1).astype(np.float64), 0.0))
        if len(sc_seeds) == 3:
            ens_sc = ensemble_flat_scores(sc_seeds, te.offsets, te.lengths)
            _, rk_p_ens, _ = compute_first_positive_ranks(ens_sc, te.labels, te.offsets, te.lengths)
            out["rr_pur_ens3"] = np.where(te.has_purch, 1.0 / np.maximum(rk_p_ens, 1).astype(np.float64), 0.0)
            out["rr_pur_mean3"] = np.mean(np.stack(pur_rr_seeds, axis=0), axis=0)
    return out


def build_summary_all_arms(
    arms_root_dir: str | Path,
    out_json_path: str | Path,
    npz_path: str | Path | None = None,
    test_meta_npz: str | Path | None = None,
    dcn_dir: str | Path | None = None,
    catboost_dir: str | Path | None = None,
    dcn_score_pattern: str | None = None,
    catboost_score_pattern: str | None = None,
    v6_multimetric_json: str | Path | None = None,
    B: int = 1000,
    git_commit: str = "unknown",
) -> dict[str, Any]:
    root = Path(arms_root_dir)
    te, n_old, n_new = load_test_pack_and_counts(npz_path, test_meta_npz)

    arm_summaries: dict[str, Any] = {}
    rr_mean3: dict[str, np.ndarray] = {}
    rr_ens3: dict[str, np.ndarray] = {}
    rr_pur_mean3: dict[str, np.ndarray] = {}
    rr_pur_ens3: dict[str, np.ndarray] = {}

    for arm in ARM_NAMES:
        adir = root / arm
        arm_summaries[arm] = json.loads((adir / "summary.json").read_text(encoding="utf-8"))
        with np.load(str(adir / "scores_3seed.npz"), allow_pickle=False) as sc_arc:
            rks_seeds = [np.asarray(sc_arc[f"test_rks_all_s{s}"], dtype=np.int32) for s in range(3)]
            pur_seeds = [np.asarray(sc_arc[f"test_rks_pur_s{s}"], dtype=np.int32) for s in range(3)]
            rks_ens = np.asarray(sc_arc["test_rks_all_ens3"], dtype=np.int32)
            pur_ens = np.asarray(sc_arc["test_rks_pur_ens3"], dtype=np.int32)

        rr_mean3[arm] = np.mean(np.stack([1.0 / r.astype(np.float64) for r in rks_seeds], axis=0), axis=0)
        rr_ens3[arm] = 1.0 / rks_ens.astype(np.float64)
        rr_pur_mean3[arm] = np.mean(
            np.stack([np.where(te.has_purch, 1.0 / np.maximum(p, 1).astype(np.float64), 0.0) for p in pur_seeds], axis=0),
            axis=0,
        )
        rr_pur_ens3[arm] = np.where(te.has_purch, 1.0 / np.maximum(pur_ens, 1).astype(np.float64), 0.0)

    mp_rr = 1.0 / te.rk_mp.astype(np.float64)
    pop_rr = 1.0 / te.rk_pop.astype(np.float64)
    mp_pur_rr = np.where(te.has_purch, 1.0 / np.maximum(te.rk_mp_pur, 1).astype(np.float64), 0.0)
    pop_pur_rr = np.where(te.has_purch, 1.0 / np.maximum(te.rk_pop_pur, 1).astype(np.float64), 0.0)

    dcn_ext = _load_external_baseline_rrs(
        te, Path(dcn_dir) if dcn_dir else None, dcn_score_pattern, "raw39_parallel_ce_test_scores"
    )
    cb_ext = _load_external_baseline_rrs(
        te, Path(catboost_dir) if catboost_dir else None, catboost_score_pattern, "d8_test_scores"
    )

    paired_3seed_mean: dict[str, Any] = {}
    paired_ens3: dict[str, Any] = {}
    for arm in ARM_NAMES:
        paired_3seed_mean[f"{arm} - mem24_pop"] = paired_bootstrap_mrr_diffs(
            te, rr_mean3[arm], mp_rr, rr_pur_mean3[arm], mp_pur_rr, B=B
        )
        paired_ens3[f"{arm} - mem24_pop"] = paired_bootstrap_mrr_diffs(
            te, rr_ens3[arm], mp_rr, rr_pur_ens3[arm], mp_pur_rr, B=B
        )
        paired_3seed_mean[f"{arm} - pop"] = paired_bootstrap_mrr_diffs(
            te, rr_mean3[arm], pop_rr, rr_pur_mean3[arm], pop_pur_rr, B=B
        )
        paired_ens3[f"{arm} - pop"] = paired_bootstrap_mrr_diffs(
            te, rr_ens3[arm], pop_rr, rr_pur_ens3[arm], pop_pur_rr, B=B
        )

    for a, b in (
        ("single_list", "no_hist"),
        ("separate_simplex_moe", "no_hist"),
        ("logit_space_moe", "no_hist"),
        ("single_list", "separate_simplex_moe"),
        ("logit_space_moe", "separate_simplex_moe"),
        ("logit_space_moe", "single_list"),
    ):
        paired_3seed_mean[f"{a} - {b}"] = paired_bootstrap_mrr_diffs(
            te, rr_mean3[a], rr_mean3[b], rr_pur_mean3[a], rr_pur_mean3[b], B=B
        )
        paired_ens3[f"{a} - {b}"] = paired_bootstrap_mrr_diffs(
            te, rr_ens3[a], rr_ens3[b], rr_pur_ens3[a], rr_pur_ens3[b], B=B
        )

    for ext_name, ext_d in (("dcn_v2", dcn_ext), ("catboost_yetirank", cb_ext)):
        if ext_d is None:
            continue
        for arm in ARM_NAMES:
            paired_ens3[f"{arm} - {ext_name}"] = paired_bootstrap_mrr_diffs(
                te, rr_ens3[arm], ext_d["rr_ens3"],
                rr_pur_ens3[arm] if "rr_pur_ens3" in ext_d else None, ext_d.get("rr_pur_ens3"), B=B,
            )
            if "rr_mean3" in ext_d:
                paired_3seed_mean[f"{arm} - {ext_name}"] = paired_bootstrap_mrr_diffs(
                    te, rr_mean3[arm], ext_d["rr_mean3"],
                    rr_pur_mean3[arm] if "rr_pur_mean3" in ext_d else None, ext_d.get("rr_pur_mean3"), B=B,
                )

    dose_response = {
        mode_k: {
            "single_list_minus_separate_simplex_moe": compute_trap_dose_response(
                te, n_old, n_new, r_map["single_list"], r_map["separate_simplex_moe"], B=B
            ),
            "logit_space_moe_minus_separate_simplex_moe": compute_trap_dose_response(
                te, n_old, n_new, r_map["logit_space_moe"], r_map["separate_simplex_moe"], B=B
            ),
            "logit_space_moe_minus_single_list": compute_trap_dose_response(
                te, n_old, n_new, r_map["logit_space_moe"], r_map["single_list"], B=B
            ),
        }
        for mode_k, r_map in (("3seed_mean", rr_mean3), ("ens3", rr_ens3))
    }

    anchors: dict[str, Any] = {
        "pop": {
            "ALL": compute_multi_metrics(te.rk_pop),
            "TRAP": compute_multi_metrics(te.rk_pop[te.trap]),
            "PURCH": compute_multi_metrics(te.rk_pop_pur[te.has_purch]),
        },
        "mem24_pop": {
            "ALL": compute_multi_metrics(te.rk_mp),
            "TRAP": compute_multi_metrics(te.rk_mp[te.trap]),
            "PURCH": compute_multi_metrics(te.rk_mp_pur[te.has_purch]),
        },
    }
    if v6_multimetric_json and Path(v6_multimetric_json).exists():
        anchors["v6_jdsearch_exact_mem24_reference"] = json.loads(
            Path(v6_multimetric_json).read_text(encoding="utf-8")
        )

    payload = {
        "experiment": "jdsearch_39d_moe_symmetric_4arm",
        "dataset": "JDsearch_v1_exact_mem24",
        "protocol": "80/10/10 unseen user_hash_split (train=137,360 / dev=17,335 / test=17,033), exact_mem24 (>=86400s), strictly train-only OOU/LOUO 39d causal features",
        "rank_ruler": "first_positive_rank (100% parity with runs/v6_jdsearch_exact_mem24)",
        "selection_discipline": "strictly dev (17,335) best ALL MRR checkpoint selection -> single locked test (17,033) forward evaluation",
        "bootstrap_protocol": f"{B}x user_key-clustered paired bootstrap 95% CI (seed=0)",
        "git_commit": git_commit,
        "created_cst": datetime.datetime.now(CST_TZ).strftime("%Y-%m-%d %H:%M:%S CST"),
        "anchors": anchors,
        "arms": {
            arm: {
                "wall_sec": arm_summaries[arm]["wall_sec"],
                "selected_epochs": {
                    s: arm_summaries[arm]["seed_training_metadata"][s]["selected_epoch"] for s in ("s0", "s1", "s2")
                },
                "dev_17335": {
                    "mean_3seed": arm_summaries[arm]["dev_17335"]["mean_3seed"],
                    "std_3seed": arm_summaries[arm]["dev_17335"]["std_3seed"],
                    "ens3": arm_summaries[arm]["dev_17335"]["ens3"],
                },
                "test_17033": arm_summaries[arm]["test_17033"],
            }
            for arm in ARM_NAMES
        },
        "paired_bootstrap_95ci": {"3seed_mean": paired_3seed_mean, "ens3": paired_ens3},
        "trap_log_new_over_old_dose_response": dose_response,
    }
    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[summarize_all] Wrote {out_p} ({out_p.stat().st_size} bytes)", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save-test-meta-only", action="store_true")
    ap.add_argument("--npz", default=None)
    ap.add_argument("--test-meta-npz", default=None)
    ap.add_argument("--arms-root-dir", default="/tmp/jd39_arms")
    ap.add_argument("--out-json", default="/tmp/jd39_arms/summary_all_arms.json")
    ap.add_argument("--dcn-dir", default=None)
    ap.add_argument("--catboost-dir", default=None)
    ap.add_argument("--dcn-score-pattern", default=None)
    ap.add_argument("--catboost-score-pattern", default=None)
    ap.add_argument("--v6-multimetric-json", default=None)
    ap.add_argument("--bootstrap-reps", type=int, default=1000)
    ap.add_argument("--git-commit", default="unknown")
    args = ap.parse_args()

    if args.save_test_meta_only:
        if not args.npz or not args.test_meta_npz:
            raise ValueError("--save-test-meta-only requires --npz and --test-meta-npz")
        save_test_eval_meta_npz(args.npz, args.test_meta_npz)
        return

    build_summary_all_arms(
        arms_root_dir=args.arms_root_dir,
        out_json_path=args.out_json,
        npz_path=args.npz,
        test_meta_npz=args.test_meta_npz,
        dcn_dir=args.dcn_dir,
        catboost_dir=args.catboost_dir,
        dcn_score_pattern=args.dcn_score_pattern,
        catboost_score_pattern=args.catboost_score_pattern,
        v6_multimetric_json=args.v6_multimetric_json,
        B=args.bootstrap_reps,
        git_commit=args.git_commit,
    )


if __name__ == "__main__":
    main()
