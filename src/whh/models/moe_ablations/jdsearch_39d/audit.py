"""Step 1 zero-leakage & 100% row-by-row parity audit for JDsearch 39-dim exact_mem24 cache."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from .audit_raw import audit_raw_tar_cold_items_and_mem24
from .data import (
    FEATURE_NAMES_39,
    HIST_COL_INDICES,
    NON_HIST_COL_INDICES,
    JDSplitArrays,
    apply_no_hist_mask_np,
    compute_session_old_new_counts,
    load_jd39_npz,
)
from .metrics import compute_multi_metrics
from .models import JD39ListwiseModel, JD39ModelConfig


def _user_hash_split(user_key: str) -> str:
    digest = hashlib.sha256(user_key.encode("utf-8")).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    if frac < 0.8:
        return "train"
    if frac < 0.9:
        return "dev"
    return "test"


def _col_stats(x: np.ndarray) -> list[dict[str, Any]]:
    stats: list[dict[str, Any]] = []
    for j, name in enumerate(FEATURE_NAMES_39):
        col = x[:, j]
        stats.append(
            {
                "index": j,
                "name": name,
                "is_history_feature": j in HIST_COL_INDICES,
                "mean": round(float(col.mean(dtype=np.float64)), 6),
                "std": round(float(col.std(dtype=np.float64)), 6),
                "min": round(float(col.min()), 6),
                "max": round(float(col.max()), 6),
                "nonzero_rate": round(float(np.mean(col != 0.0)), 6),
            }
        )
    return stats


def _verify_no_hist_mask_and_model_invariance(dev_pack: JDSplitArrays) -> dict[str, Any]:
    sample_x = dev_pack.X[:4096].copy()
    masked_x = apply_no_hist_mask_np(sample_x)
    hist_max_abs = float(np.max(np.abs(masked_x[:, list(HIST_COL_INDICES)])))
    if hist_max_abs != 0.0:
        raise AssertionError(f"no_hist mask failed to zero history features: max_abs={hist_max_abs}")
    non_hist_diff = float(
        np.max(np.abs(masked_x[:, list(NON_HIST_COL_INDICES)] - sample_x[:, list(NON_HIST_COL_INDICES)]))
    )
    if non_hist_diff != 0.0:
        raise AssertionError(f"no_hist mask altered non-history features: diff={non_hist_diff}")

    nh_idx = np.flatnonzero(dev_pack.cls == "no_history")
    nh_zero_cols = [c for c in HIST_COL_INDICES if c != 5]
    for i in nh_idx[:100]:
        o, l = int(dev_pack.offsets[i]), int(dev_pack.lengths[i])
        seg = dev_pack.X[o : o + l]
        if float(np.max(np.abs(seg[:, nh_zero_cols]))) != 0.0:
            raise AssertionError(f"no_history session sid={int(dev_pack.sids[i])} has non-zero history features")
        if not np.allclose(seg[:, 5], 1.0, atol=1e-6):
            raise AssertionError(f"no_history session sid={int(dev_pack.sids[i])} log_age_gap != 1.0")

    torch.manual_seed(42)
    model = JD39ListwiseModel(JD39ModelConfig(arm="no_hist")).eval()
    bsz, max_m = 8, 32
    valid = torch.ones((bsz, max_m), dtype=torch.bool)
    valid[:, 24:] = False
    x_norm_a = torch.randn((bsz, max_m, 39), dtype=torch.float32)
    x_raw_a = torch.randn((bsz, max_m, 39), dtype=torch.float32)
    bp = x_raw_a[:, :, 36].clone()

    x_norm_b = x_norm_a.clone()
    x_raw_b = x_raw_a.clone()
    for c in HIST_COL_INDICES:
        x_norm_b[:, :, c] = torch.randn((bsz, max_m)) * 50.0 + 17.0
        x_raw_b[:, :, c] = torch.randn((bsz, max_m)) * 50.0 - 9.0

    with torch.no_grad():
        out_a = model({"cand_valid": valid, "cand_x_norm": x_norm_a, "cand_x_raw": x_raw_a, "cand_bp": bp})
        out_b = model({"cand_valid": valid, "cand_x_norm": x_norm_b, "cand_x_raw": x_raw_b, "cand_bp": bp})
    logit_diff = float((out_a["finite_log_probs"] - out_b["finite_log_probs"]).abs().max().item())
    if logit_diff != 0.0:
        raise AssertionError(f"no_hist model leaked history columns! max_abs_diff={logit_diff}")

    return {
        "passed": True,
        "masked_history_col_count": len(HIST_COL_INDICES),
        "retained_non_history_col_count": len(NON_HIST_COL_INDICES),
        "masked_history_max_abs": hist_max_abs,
        "model_corrupted_history_max_logit_diff": logit_diff,
        "checked_no_history_sessions": int(min(100, nh_idx.size)),
    }


def run_full_audit(
    npz_path: str | Path,
    meta_json_path: str | Path,
    v6_multimetric_json_path: str | Path,
    v6_test_ranks_jsonl_path: str | Path,
    classes_parquet_path: str | Path,
    raw_tar_path: str | Path,
    out_report_path: str | Path,
) -> dict[str, Any]:
    t0 = time.time()
    meta = json.loads(Path(meta_json_path).read_text(encoding="utf-8"))
    if meta["feature_dim"] != 39 or tuple(meta["feature_names"]) != FEATURE_NAMES_39:
        raise AssertionError("39-dim feature_names mismatch vs jd_tabular_v2_features_v1.npz.meta.json")

    packs = load_jd39_npz(npz_path, splits=("train", "dev", "test"))
    tr, dv, te = packs["train"], packs["dev"], packs["test"]
    if (tr.n_sessions, dv.n_sessions, te.n_sessions) != (137360, 17335, 17033):
        raise AssertionError(f"Split counts {(tr.n_sessions, dv.n_sessions, te.n_sessions)} != (137360, 17335, 17033)")

    for sp, pk in packs.items():
        if not (np.all(np.isfinite(pk.X)) and np.all(np.isfinite(pk.base_prior)) and np.all(np.isfinite(pk.labels))):
            raise AssertionError(f"[{sp}] Non-finite values found in X/base_prior/labels")
        is_old_012 = (pk.X[:, 0] > 0.5) | (pk.X[:, 1] > 0.5) | (pk.X[:, 2] > 0.5)
        if not (np.array_equal(is_old_012, pk.X[:, 3] > 0.0) and np.array_equal(is_old_012, pk.X[:, 4] > 0.0)):
            raise AssertionError(f"[{sp}] Inconsistent exact_mem24 indicators across cols 0..4")
        n_old, _ = compute_session_old_new_counts(pk)
        sess_flag = np.array([bool(pk.X[int(o), 25] > 0.5) for o in pk.offsets], dtype=bool)
        if not np.array_equal(n_old > 0, sess_flag):
            raise AssertionError(f"[{sp}] session_has_hist_cand (col 25) mismatch vs any(is_old)")

    u_tr, u_dv, u_te = set(tr.users.tolist()), set(dv.users.tolist()), set(te.users.tolist())
    if len(u_tr) != 137360 or len(u_dv) != 17335 or len(u_te) != 17033:
        raise AssertionError("Duplicate user_key within split")
    if (u_tr & u_dv) or (u_tr & u_te) or (u_dv & u_te):
        raise AssertionError("CRITICAL LEAK: Overlapping user_key across train/dev/test!")
    for sp, pk in packs.items():
        for u in pk.users:
            if _user_hash_split(str(u)) != sp:
                raise AssertionError(f"user_hash_split mismatch for {u} in {sp}")

    cls_tbl = pq.read_table(str(classes_parquet_path))
    cls_by_sid = {
        int(s): (str(u), str(tc), bool(tp), bool(hp), int(nc), str(sp))
        for s, u, tc, tp, hp, nc, sp in zip(
            cls_tbl.column("session_id").to_pylist(),
            cls_tbl.column("user_key").to_pylist(),
            cls_tbl.column("target_class").to_pylist(),
            cls_tbl.column("trap").to_pylist(),
            cls_tbl.column("has_purchase_candidate").to_pylist(),
            cls_tbl.column("n_candidates").to_pylist(),
            cls_tbl.column("user_hash_split").to_pylist(),
        )
    }
    for sp, pk in packs.items():
        for i, sid in enumerate(pk.sids):
            u, tc, tp, hp, nc, sp_ref = cls_by_sid[int(sid)]
            if (
                u != str(pk.users[i])
                or tc != str(pk.cls[i])
                or tp != bool(pk.trap[i])
                or hp != bool(pk.has_purch[i])
                or nc != int(pk.lengths[i])
                or sp_ref != sp
            ):
                raise AssertionError(f"[{sp}] classes.parquet mismatch at sid={int(sid)}")

    v6_mm = json.loads(Path(v6_multimetric_json_path).read_text(encoding="utf-8"))
    v6_rows = [
        json.loads(line)
        for line in Path(v6_test_ranks_jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(v6_rows) != 17033:
        raise AssertionError(f"v6 test_ranks.jsonl len {len(v6_rows)} != 17033")
    for i, r in enumerate(v6_rows):
        if int(r["sid"]) != int(te.sids[i]) or str(r["user"]) != str(te.users[i]):
            raise AssertionError(f"Row {i} sid/user mismatch vs v6_jdsearch_exact_mem24")
        if bool(r["trap"]) != bool(te.trap[i]) or (r["pur_rr"] is not None) != bool(te.has_purch[i]):
            raise AssertionError(f"Row {i} trap/PURCH mismatch vs v6_jdsearch_exact_mem24")
        if int(round(1.0 / float(r["mp_rr"]))) != int(te.rk_mp[i]) or int(round(1.0 / float(r["p_rr"]))) != int(te.rk_pop[i]):
            raise AssertionError(f"Row {i} anchor first_positive_rank mismatch vs v6")
        if r["pur_rr"] is not None:
            if int(round(1.0 / float(r["pur_mp_rr"]))) != int(te.rk_mp_pur[i]) or int(round(1.0 / float(r["pur_p_rr"]))) != int(te.rk_pop_pur[i]):
                raise AssertionError(f"Row {i} PURCH anchor rank mismatch vs v6")

    pop_metrics = {
        "ALL": compute_multi_metrics(te.rk_pop),
        "TRAP": compute_multi_metrics(te.rk_pop[te.trap]),
        "PURCH": compute_multi_metrics(te.rk_pop_pur[te.has_purch]),
    }
    mp_metrics = {
        "ALL": compute_multi_metrics(te.rk_mp),
        "TRAP": compute_multi_metrics(te.rk_mp[te.trap]),
        "PURCH": compute_multi_metrics(te.rk_mp_pur[te.has_purch]),
    }
    if pop_metrics != v6_mm["pop"] or mp_metrics != v6_mm["mem24_pop"]:
        raise AssertionError(f"Anchor multi-metric mismatch vs v6: pop={pop_metrics}, mp={mp_metrics}")
    dev_pop_mrr = round(float(np.mean(1.0 / dv.rk_pop.astype(np.float64))), 4)
    dev_mp_mrr = round(float(np.mean(1.0 / dv.rk_mp.astype(np.float64))), 4)
    if (dev_pop_mrr, dev_mp_mrr) != (0.3394, 0.3564):
        raise AssertionError(f"Dev anchor MRR {(dev_pop_mrr, dev_mp_mrr)} != (0.3394, 0.3564)")

    no_hist_audit = _verify_no_hist_mask_and_model_invariance(dv)
    raw_leak_audit = audit_raw_tar_cold_items_and_mem24(raw_tar_path, packs)
    te_n_old, te_n_new = compute_session_old_new_counts(te)
    mixed_trap_n = int(np.sum(te.trap & (te_n_old >= 1) & (te_n_new >= 1)))

    report = {
        "status": "PASSED_ALL_ZERO_LEAKAGE_AND_ROW_PARITY_GATES",
        "dataset": "JDsearch_v1_exact_mem24",
        "rank_ruler": "first_positive_rank (exact runs/v6_jdsearch_exact_mem24 parity)",
        "elapsed_sec": round(time.time() - t0, 2),
        "splits": {
            "train": {"n_sessions": tr.n_sessions, "total_candidates": tr.total_candidates, "n_users": len(u_tr)},
            "dev": {"n_sessions": dv.n_sessions, "total_candidates": dv.total_candidates, "n_users": len(u_dv)},
            "test": {"n_sessions": te.n_sessions, "total_candidates": te.total_candidates, "n_users": len(u_te)},
            "train_dev_user_overlap": len(u_tr & u_dv),
            "train_test_user_overlap": len(u_tr & u_te),
            "dev_test_user_overlap": len(u_dv & u_te),
        },
        "v6_row_by_row_alignment": {
            "test_rows_checked": 17033,
            "sid_exact_matches": 17033,
            "user_key_exact_matches": 17033,
            "n_candidates_exact_matches": 17033,
            "official_classes_parquet_7class_exact_matches": 17033,
            "trap_exact_matches": 17033,
            "n_test_trap": int(te.trap.sum()),
            "n_test_mixed_trap": mixed_trap_n,
            "purch_mask_exact_matches": 17033,
            "n_test_purch": int(te.has_purch.sum()),
            "pop_rank_exact_matches": 17033,
            "mem24_pop_rank_exact_matches": 17033,
            "dev_pop_mrr": dev_pop_mrr,
            "dev_mem24_pop_mrr": dev_mp_mrr,
            "test_pop_multimetrics": pop_metrics,
            "test_mem24_pop_multimetrics": mp_metrics,
        },
        "raw_ground_truth_cold_item_and_mem24_audit": raw_leak_audit,
        "no_hist_mask_audit": no_hist_audit,
        "feature_distributions": {
            "train": _col_stats(tr.X),
            "dev": _col_stats(dv.X),
            "test": _col_stats(te.X),
        },
    }
    out_p = Path(out_report_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[audit] ALL GATES PASSED in {report['elapsed_sec']}s -> {out_p}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--v6-multimetric-json", required=True)
    ap.add_argument("--v6-test-ranks-jsonl", required=True)
    ap.add_argument("--classes-parquet", required=True)
    ap.add_argument("--raw-tar", required=True)
    ap.add_argument("--out-report", required=True)
    args = ap.parse_args()
    run_full_audit(
        npz_path=args.npz,
        meta_json_path=args.meta_json,
        v6_multimetric_json_path=args.v6_multimetric_json,
        v6_test_ranks_jsonl_path=args.v6_test_ranks_jsonl,
        classes_parquet_path=args.classes_parquet,
        raw_tar_path=args.raw_tar,
        out_report_path=args.out_report,
    )


if __name__ == "__main__":
    main()
