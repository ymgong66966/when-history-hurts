"""3-seed probability-mixture (`ens3_prob`, canonical parity with `moe_w2v_id_e5`) & logit aggregator."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .data_cache import CleanCSRSplit
from .metrics import (
    aggregate_3seed_summaries,
    build_records_from_flat_scores,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)


def aggregate_3seed_arm_dir(
    arm_dir: str | Path,
    dev_split: CleanCSRSplit,
    verify_anchors: bool = True,
) -> dict[str, Any]:
    """Aggregates `seed_{0,1,2}` outputs into `summary_3seed.json` + `ens3_prob` & `ens3_logit` arrays."""
    ap_dir = Path(arm_dir)
    seed_metrics, lps, probs, gps = [], [], [], []
    for s in (0, 1, 2):
        sd = ap_dir / f"seed_{s}"
        m = json.loads((sd / "dev5000_metrics.json").read_text(encoding="utf-8"))
        seed_metrics.append(m["slices"])
        lp = np.load(sd / "dev5000_log_probs.npy").astype(np.float64)
        lps.append(lp)
        probs.append(np.exp(lp))
        gps.append(np.load(sd / "dev5000_gate_probs.npy").astype(np.float64))

    # 1) Canonical probability-mixture ensemble (`ens3_prob`, exact parity with moe_w2v_id_e5 0.3682)
    ens_prob_raw = np.mean(np.stack(probs, axis=0), axis=0)
    for i in range(len(dev_split)):
        cs, ce = int(dev_split.cand_indptr[i]), int(dev_split.cand_indptr[i + 1])
        ps = float(ens_prob_raw[cs:ce].sum())
        if abs(ps - 1.0) > 1e-3:
            raise AssertionError(f"3-seed prob sum drift at row {i}: {ps}")
        ens_prob_raw[cs:ce] /= ps
    ens_lp_prob = np.log(np.maximum(ens_prob_raw, 1e-300)).astype(np.float32)

    # 2) Log-prob geometric-mean ensemble (`ens3_logit`)
    ens_logit_raw = np.mean(np.stack(lps, axis=0), axis=0)
    ens_lp_logit = np.empty_like(ens_logit_raw, dtype=np.float32)
    for i in range(len(dev_split)):
        cs, ce = int(dev_split.cand_indptr[i]), int(dev_split.cand_indptr[i + 1])
        seg = ens_logit_raw[cs:ce]
        mx = float(seg.max())
        ens_lp_logit[cs:ce] = (seg - (mx + math.log(float(np.exp(seg - mx).sum())))).astype(np.float32)

    ens_gp = np.mean(np.stack(gps, axis=0), axis=0).astype(np.float32)

    prob_records = build_records_from_flat_scores(
        session_ids=dev_split.session_ids, user_keys=dev_split.user_keys, cls_list=dev_split.cls_list,
        trap=dev_split.trap, cand_indptr=dev_split.cand_indptr, gold_idx=dev_split.gold_idx,
        mp_rk=dev_split.mp_rk, pb_rk=dev_split.pb_rk, flat_scores=ens_lp_prob,
        gate_probs=ens_gp, verify_log_prob_sum=True,
    )
    logit_records = build_records_from_flat_scores(
        session_ids=dev_split.session_ids, user_keys=dev_split.user_keys, cls_list=dev_split.cls_list,
        trap=dev_split.trap, cand_indptr=dev_split.cand_indptr, gold_idx=dev_split.gold_idx,
        mp_rk=dev_split.mp_rk, pb_rk=dev_split.pb_rk, flat_scores=ens_lp_logit,
        gate_probs=ens_gp, verify_log_prob_sum=True,
    )
    ens_prob_summary = summarize_dev5000_records(prob_records, compute_ci=True, verify_anchors=verify_anchors)
    ens_logit_summary = summarize_dev5000_records(logit_records, compute_ci=True, verify_anchors=verify_anchors)

    np.save(ap_dir / "dev5000_log_probs_ens3_prob.npy", ens_lp_prob)
    np.save(ap_dir / "dev5000_log_probs_ens3_logit.npy", ens_lp_logit)
    np.save(ap_dir / "dev5000_gate_probs_ens3.npy", ens_gp)
    write_dev5000_ranks_parquet(
        prob_records, str(ap_dir / "dev5000_ranks_ens3.parquet"), expected_sids=dev_split.session_ids.tolist()
    )
    summary_3s = {
        "mean_std_3seed": aggregate_3seed_summaries(seed_metrics),
        "ens3_prob_slices": ens_prob_summary,
        "ens3_logit_slices": ens_logit_summary,
        "per_seed_all_mrr": [float(sm["ALL"]["mrr"]) for sm in seed_metrics],
        "per_seed_all_mrr_exact": [float(sm["ALL"]["mrr_exact"]) for sm in seed_metrics],
    }
    (ap_dir / "summary_3seed.json").write_text(json.dumps(summary_3s, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary_3s
