"""Instacart English Benchmark v2 leak-free `first_positive_rank` evaluator.

Benchmark integrity guardrails:
  - Uses `first_positive_rank_of_gold(sc, int(m["first_gold_idx"]))` EXCLUSIVELY for all
    `dev5000` checkpoint selections, all `dev5000`/`test` multi-metric evaluations, and all
    exported `ranks*.parquet` files — NEVER `best_positive_rank`.
  - Exact 7-column `INSTACART_RANKS_ARROW_SCHEMA` (`session_id`, `user_key`,
    `first_positive_rank`, `missing`, `rr`, `cls`, `trap`) using the `first_positive_rank`
    column name exclusively (`best_positive_rank` column strictly absent).
  - Vectorized 1,000x `user_key`-clustered percentile 95% bootstrap CIs (`seed = 0`)
    on every metric (`mrr`, `ndcg5`, `ndcg10`, `r1`, `r3`, `r5`, `r10`) and paired baseline
    difference (`vs_mem_pop`, `vs_pop`, `vs_bm25`, all evaluated under `first_positive_rank`).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .evaluate import (
    METRIC_KEYS,
    compute_multi_metrics,
    first_positive_rank_of_gold,
    znorm_session_logits,
)

INSTACART_RANKS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("session_id", pa.int64()),
        pa.field("user_key", pa.string()),
        pa.field("first_positive_rank", pa.int64()),
        pa.field("missing", pa.bool_()),
        pa.field("rr", pa.float64()),
        pa.field("cls", pa.string()),
        pa.field("trap", pa.bool_()),
    ]
)


def write_and_verify_instacart_ranks_parquet(
    table: pa.Table,
    path: str | Path,
    expected_rows: int,
    expected_sids: Sequence[int] | None = None,
) -> Path:
    """Writes `table` to `path` and verifies `INSTACART_RANKS_ARROW_SCHEMA` (`first_positive_rank`
    column exclusively; `best_positive_rank` strictly absent), row count, and exact `session_id` order.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")

    read_back = pq.read_table(out_path)
    if "best_positive_rank" in read_back.column_names:
        raise AssertionError(f"Banned column 'best_positive_rank' present in {out_path}")
    if read_back.schema != INSTACART_RANKS_ARROW_SCHEMA:
        raise AssertionError(
            f"Schema mismatch in {out_path}: got {read_back.schema}, expected {INSTACART_RANKS_ARROW_SCHEMA}"
        )
    if read_back.num_rows != expected_rows:
        raise AssertionError(f"Row count mismatch in {out_path}: got {read_back.num_rows}, expected {expected_rows}")
    miss_arr = read_back["missing"].to_numpy(zero_copy_only=False)
    if bool(np.any(miss_arr)):
        raise AssertionError(f"Found missing=True rows in {out_path}")
    rk_arr = read_back["first_positive_rank"].to_numpy(zero_copy_only=False)
    if bool(np.any(rk_arr < 1)):
        raise AssertionError(f"Invalid first_positive_rank < 1 in {out_path}")
    rr_arr = read_back["rr"].to_numpy(zero_copy_only=False)
    if not np.allclose(rr_arr, 1.0 / rk_arr.astype(np.float64), atol=1e-12):
        raise AssertionError(f"rr != 1.0 / first_positive_rank in {out_path}")
    if expected_sids is not None:
        sids_arr = read_back["session_id"].to_numpy(zero_copy_only=False)
        exp_arr = np.asarray(expected_sids, dtype=np.int64)
        if not np.array_equal(sids_arr, exp_arr):
            raise AssertionError(f"session_id order mismatch in {out_path}")
    return out_path

SIX_CLASSES_ORDERED = (
    "repurchase",
    "reclick",
    "new_in_bought_category",
    "new_in_clicked_category",
    "new_category",
    "no_history",
)
INSTACART_SLICES = ("ALL", "TRAP", "non_trap_explore") + SIX_CLASSES_ORDERED


def ensemble_instacart_logits(seed_logits_list: Sequence[Sequence[np.ndarray]]) -> list[np.ndarray]:
    """Averages within-session z-normalized candidate logits across seeds and applies
    outer z-normalization to restore unit variance (`experiment-loop` Section 6.3).
    """
    n_seeds = len(seed_logits_list)
    if n_seeds == 0:
        raise ValueError("seed_logits_list must be non-empty")
    n_sess = len(seed_logits_list[0])
    out: list[np.ndarray] = []
    for i in range(n_sess):
        acc = znorm_session_logits(seed_logits_list[0][i])
        for s in range(1, n_seeds):
            acc = acc + znorm_session_logits(seed_logits_list[s][i])
        mean_z = acc / float(n_seeds)
        out.append(znorm_session_logits(mean_z).astype(np.float32))
    return out


def cluster_bootstrap_matrix_ci(
    user_keys: Sequence[str],
    mat: np.ndarray,
    B: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Vectorized 1,000x `user_key`-clustered session-weighted 95% bootstrap CI (`seed=0`)."""
    n_rows, n_cols = mat.shape
    if n_rows == 0:
        z = np.zeros(n_cols, dtype=np.float64)
        return z, z, z, 0
    u_to_i: dict[str, int] = {}
    u_idx = np.empty(n_rows, dtype=np.int64)
    for r_i, u in enumerate(user_keys):
        idx = u_to_i.get(u)
        if idx is None:
            idx = len(u_to_i)
            u_to_i[u] = idx
        u_idx[r_i] = idx
    n_u = len(u_to_i)
    u_cnt = np.bincount(u_idx, minlength=n_u).astype(np.float64)
    u_sum = np.zeros((n_u, n_cols), dtype=np.float64)
    np.add.at(u_sum, u_idx, mat)

    point = mat.mean(axis=0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_u, size=(B, n_u))
    samp_cnt = u_cnt[draws].sum(axis=1, keepdims=True)
    samp_sum = u_sum[draws].sum(axis=1)
    boot_means = samp_sum / np.maximum(samp_cnt, 1.0)
    lo, hi = np.percentile(boot_means, [2.5, 97.5], axis=0)
    return point, lo, hi, n_u


def _cluster_bootstrap_ols_slope_ci(
    user_keys: Sequence[str],
    x: np.ndarray,
    y: np.ndarray,
    B: int = 1000,
    seed: int = 0,
) -> dict:
    """1,000x `user_key`-clustered bootstrap 95% CI for OLS slope of `y ~ 1 + x`."""
    n = int(x.shape[0])
    if n < 3 or float(np.std(x)) < 1e-9:
        return {"n": n, "slope": 0.0, "slope_ci": [0.0, 0.0], "intercept": 0.0, "x_mean": float(x.mean()) if n else 0.0}

    xm = float(x.mean())
    ym = float(y.mean())
    vx = float(np.sum((x - xm) ** 2))
    slope_pt = float(np.sum((x - xm) * (y - ym)) / max(vx, 1e-12))
    inter_pt = ym - slope_pt * xm

    suff = np.column_stack([np.ones(n), x, y, x * x, x * y]).astype(np.float64)
    u_to_i: dict[str, int] = {}
    u_idx = np.empty(n, dtype=np.int64)
    for r_i, u in enumerate(user_keys):
        idx = u_to_i.get(u)
        if idx is None:
            idx = len(u_to_i)
            u_to_i[u] = idx
        u_idx[r_i] = idx
    n_u = len(u_to_i)
    u_suff = np.zeros((n_u, 5), dtype=np.float64)
    np.add.at(u_suff, u_idx, suff)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_u, size=(B, n_u))
    agg = u_suff[draws].sum(axis=1)
    cnt = np.maximum(agg[:, 0], 1.0)
    sx, sy, sxx, sxy = agg[:, 1], agg[:, 2], agg[:, 3], agg[:, 4]
    num = sxy - (sx * sy) / cnt
    den = sxx - (sx * sx) / cnt
    slopes = np.where(den > 1e-12, num / np.maximum(den, 1e-12), slope_pt)
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return {
        "n": n,
        "n_users": n_u,
        "x_mean": round(xm, 4),
        "x_std": round(float(np.std(x)), 4),
        "slope": round(slope_pt, 4),
        "slope_ci": [round(float(lo), 4), round(float(hi), 4)],
        "intercept": round(inter_pt, 4),
    }


def _summarize_records_slice(records: Sequence[dict], compute_ci: bool = True, B: int = 1000) -> dict:
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "n_users": 0,
            "note": "0 sessions in Instacart purchase-only benchmark (>=3 prior orders/user)",
        }

    rks = np.array([int(r["rk"]) for r in records], dtype=np.float64)
    users = [str(r["user"]) for r in records]
    rr = 1.0 / rks
    ndcg5 = np.where(rks <= 5, 1.0 / np.log2(rks + 1.0), 0.0)
    ndcg10 = np.where(rks <= 10, 1.0 / np.log2(rks + 1.0), 0.0)
    r1 = (rks <= 1).astype(np.float64)
    r3 = (rks <= 3).astype(np.float64)
    r5 = (rks <= 5).astype(np.float64)
    r10 = (rks <= 10).astype(np.float64)

    mcp_rr = np.array([float(r.get("mcp_rr", r["mp_rr"])) for r in records], dtype=np.float64)
    mp_rr = np.array([float(r["mp_rr"]) for r in records], dtype=np.float64)
    pop_rr = np.array([float(r["pop_rr"]) for r in records], dtype=np.float64)
    bm25_rr = np.array([float(r["bm25_rr"]) for r in records], dtype=np.float64)

    mat = np.column_stack(
        [
            rr,
            ndcg5,
            ndcg10,
            r1,
            r3,
            r5,
            r10,
            rr - mcp_rr,
            rr - mp_rr,
            rr - pop_rr,
            rr - bm25_rr,
        ]
    )

    out: dict = {
        "n": n,
        "n_users": len(set(users)),
        **compute_multi_metrics(rks),
        "mem_cnt_pop_mrr": round(float(mcp_rr.mean()), 4),
        "mem_pop_mrr": round(float(mp_rr.mean()), 4),
        "pop_mrr": round(float(pop_rr.mean()), 4),
        "bm25_mrr": round(float(bm25_rr.mean()), 4),
        "vs_mem_cnt_pop": round(float((rr - mcp_rr).mean()), 4),
        "vs_mem_pop": round(float((rr - mp_rr).mean()), 4),
        "vs_pop": round(float((rr - pop_rr).mean()), 4),
        "vs_bm25": round(float((rr - bm25_rr).mean()), 4),
    }

    if compute_ci:
        _, lo, hi, n_u = cluster_bootstrap_matrix_ci(users, mat, B=B, seed=0)
        out["n_users"] = n_u
        for idx_k, mk in enumerate(METRIC_KEYS):
            out[f"{mk}_ci"] = [round(float(lo[idx_k]), 4), round(float(hi[idx_k]), 4)]
        out["vs_mem_cnt_pop_ci"] = [round(float(lo[7]), 4), round(float(hi[7]), 4)]
        out["vs_mem_pop_ci"] = [round(float(lo[8]), 4), round(float(hi[8]), 4)]
        out["vs_pop_ci"] = [round(float(lo[9]), 4), round(float(hi[9]), 4)]
        out["vs_bm25_ci"] = [round(float(lo[10]), 4), round(float(hi[10]), 4)]
    return out


def evaluate_instacart_logits(
    logits_list: Sequence[np.ndarray],
    meta_rows: Sequence[dict],
    compute_ci: bool = True,
    B: int = 1000,
) -> tuple[dict[str, dict], pa.Table, dict, dict[str, int]]:
    """Evaluates per-session candidate scores strictly via `first_positive_rank`."""
    if len(logits_list) != len(meta_rows):
        raise AssertionError(f"logits_list len {len(logits_list)} != meta_rows len {len(meta_rows)}")

    per: list[dict] = []
    sids_col: list[int] = []
    users_col: list[str] = []
    rk_col: list[int] = []
    miss_col: list[bool] = []
    rr_col: list[float] = []
    cls_col: list[str] = []
    trap_col: list[bool] = []
    n_ties = 0

    for sc, m in zip(logits_list, meta_rows):
        sid = int(m["sid"])
        fpr, had_tie = first_positive_rank_of_gold(sc, int(m["first_gold_idx"]))
        if had_tie:
            n_ties += 1
        rr = 1.0 / float(fpr)
        n_old = int(m.get("n_old", 0))
        n_cand = int(m.get("n_cand", len(sc)))
        log_no = math.log(max(1, n_cand - n_old) / float(n_old)) if n_old > 0 else None

        rec = {
            "sid": sid,
            "user": str(m["user_key"]),
            "cls": str(m["cls"]),
            "trap": bool(m["trap"]),
            "rk": fpr,
            "rr": rr,
            "mcp_rr": float(m.get("mcp_rr", m.get("mp_rr", 0.0))),
            "mp_rr": float(m.get("mp_rr", 0.0)),
            "pop_rr": float(m.get("pop_rr", 0.0)),
            "bm25_rr": float(m.get("bm25_rr", 0.0)),
            "n_old": n_old,
            "n_cand": n_cand,
            "log_new_over_old": log_no,
            "first_pos_in_aisle_top25": bool(m.get("first_pos_in_aisle_top25", True)),
        }
        per.append(rec)

        sids_col.append(sid)
        users_col.append(rec["user"])
        rk_col.append(fpr)
        miss_col.append(False)
        rr_col.append(rr)
        cls_col.append(rec["cls"])
        trap_col.append(rec["trap"])

    ranks_table = pa.Table.from_arrays(
        [
            pa.array(sids_col, type=pa.int64()),
            pa.array(users_col, type=pa.string()),
            pa.array(rk_col, type=pa.int64()),
            pa.array(miss_col, type=pa.bool_()),
            pa.array(rr_col, type=pa.float64()),
            pa.array(cls_col, type=pa.string()),
            pa.array(trap_col, type=pa.bool_()),
        ],
        schema=INSTACART_RANKS_ARROW_SCHEMA,
    )

    slice_buckets: dict[str, list[dict]] = {
        "ALL": per,
        "TRAP": [p for p in per if p["trap"]],
        "non_trap_explore": [p for p in per if (p["cls"] not in ("repurchase", "reclick")) and (not p["trap"])],
    }
    for c in SIX_CLASSES_ORDERED:
        slice_buckets[c] = [p for p in per if p["cls"] == c]

    slices_summary: dict[str, dict] = {}
    for sn in INSTACART_SLICES:
        slices_summary[sn] = _summarize_records_slice(slice_buckets[sn], compute_ci=compute_ci, B=B)

    trap_probe: dict = {}
    if compute_ci:
        trap_recs = slice_buckets["TRAP"]
        strata_n_old = {
            "n_old_eq_1": [p for p in trap_recs if p["n_old"] == 1],
            "n_old_2_to_3": [p for p in trap_recs if 2 <= p["n_old"] <= 3],
            "n_old_ge_4": [p for p in trap_recs if p["n_old"] >= 4],
        }
        trap_by_n_old: dict[str, dict] = {}
        for s_key, s_recs in strata_n_old.items():
            s_sum = _summarize_records_slice(s_recs, compute_ci=True, B=B)
            if s_recs:
                s_sum["mean_n_old"] = round(float(np.mean([p["n_old"] for p in s_recs])), 4)
                s_sum["mean_log_new_over_old"] = round(
                    float(np.mean([p["log_new_over_old"] for p in s_recs if p["log_new_over_old"] is not None])), 4
                )
            trap_by_n_old[s_key] = s_sum

        valid_trap = [p for p in trap_recs if p["log_new_over_old"] is not None]
        if valid_trap:
            t_users = [p["user"] for p in valid_trap]
            x_lno = np.array([float(p["log_new_over_old"]) for p in valid_trap], dtype=np.float64)
            y_rr = np.array([float(p["rr"]) for p in valid_trap], dtype=np.float64)
            y_dpop = np.array([float(p["rr"] - p["pop_rr"]) for p in valid_trap], dtype=np.float64)
            dose_resp = {
                "sim_rr_vs_log_new_over_old": _cluster_bootstrap_ols_slope_ci(t_users, x_lno, y_rr, B=B, seed=0),
                "sim_minus_pop_rr_vs_log_new_over_old": _cluster_bootstrap_ols_slope_ci(
                    t_users, x_lno, y_dpop, B=B, seed=0
                ),
            }
        else:
            dose_resp = {}

        pool_probe = {
            "ALL_first_pos_in_aisle_top25_zero_replacement": _summarize_records_slice(
                [p for p in per if p["first_pos_in_aisle_top25"]], compute_ci=True, B=B
            ),
            "ALL_first_pos_outside_aisle_top25": _summarize_records_slice(
                [p for p in per if not p["first_pos_in_aisle_top25"]], compute_ci=True, B=B
            ),
            "TRAP_first_pos_in_aisle_top25_zero_replacement": _summarize_records_slice(
                [p for p in trap_recs if p["first_pos_in_aisle_top25"]], compute_ci=True, B=B
            ),
            "TRAP_first_pos_outside_aisle_top25": _summarize_records_slice(
                [p for p in trap_recs if not p["first_pos_in_aisle_top25"]], compute_ci=True, B=B
            ),
        }

        def _displacement(recs: Sequence[dict], ref_key: str) -> dict:
            if not recs:
                return {"n": 0}
            sim_top1 = np.array([p["rk"] == 1 for p in recs], dtype=bool)
            ref_top1 = np.array([p[ref_key] >= 0.9999 for p in recs], dtype=bool)
            sim_top5 = np.array([p["rk"] <= 5 for p in recs], dtype=bool)
            ref_top5 = np.array([p[ref_key] >= (1.0 / 5.0 - 1e-9) for p in recs], dtype=bool)
            return {
                "n": len(recs),
                "top1_promoted": int(np.sum(sim_top1 & (~ref_top1))),
                "top1_displaced": int(np.sum((~sim_top1) & ref_top1)),
                "top1_net": int(np.sum(sim_top1) - np.sum(ref_top1)),
                "top5_promoted": int(np.sum(sim_top5 & (~ref_top5))),
                "top5_displaced": int(np.sum((~sim_top5) & ref_top5)),
                "top5_net": int(np.sum(sim_top5) - np.sum(ref_top5)),
            }

        trap_probe = {
            "definition": (
                "first_positive_rank exclusively; TRAP = bool(M_u) and (|P_s & M_u| == 0) and (|C_s & M_u| > 0); "
                "bootstrap = 1000x user_key-clustered 95% CI (seed=0)"
            ),
            "overview": {
                "ALL": slices_summary["ALL"],
                "TRAP": slices_summary["TRAP"],
                "non_trap_explore": slices_summary["non_trap_explore"],
                "repurchase": slices_summary["repurchase"],
            },
            "trap_by_cardinality_n_old": trap_by_n_old,
            "trap_dose_response_log_new_over_old": dose_resp,
            "candidate_pool_top25_tail_replacement_probe": pool_probe,
            "displacement_audit": {
                "ALL_vs_mem_cnt_pop": _displacement(per, "mcp_rr"),
                "ALL_vs_mem_pop": _displacement(per, "mp_rr"),
                "ALL_vs_pop": _displacement(per, "pop_rr"),
                "TRAP_vs_mem_cnt_pop": _displacement(trap_recs, "mcp_rr"),
                "TRAP_vs_mem_pop": _displacement(trap_recs, "mp_rr"),
                "TRAP_vs_pop": _displacement(trap_recs, "pop_rr"),
            },
        }

    tie_audit = {"n_sessions_with_gold_ties": int(n_ties)}
    return slices_summary, ranks_table, trap_probe, tie_audit


def summarize_instacart_3seed_mean_std(seed_summaries: Sequence[dict[str, dict]]) -> dict[str, dict]:
    """Computes `mean` and `std` across seeds (`s0, s1, s2`) for every slice and metric."""
    if not seed_summaries:
        return {}
    out: dict[str, dict] = {}
    keys_to_agg = list(METRIC_KEYS) + ["vs_mem_cnt_pop", "vs_mem_pop", "vs_pop", "vs_bm25"]
    for sn in INSTACART_SLICES:
        present = [s[sn] for s in seed_summaries if sn in s and s[sn].get("n", 0) > 0]
        if not present:
            out[sn] = {"n": 0, "n_seeds": len(seed_summaries)}
            continue
        row: dict = {
            "n": present[0]["n"],
            "n_users": present[0].get("n_users", 0),
            "n_seeds": len(present),
            "mem_cnt_pop_mrr": present[0].get("mem_cnt_pop_mrr", 0.0),
            "mem_pop_mrr": present[0].get("mem_pop_mrr", 0.0),
            "pop_mrr": present[0].get("pop_mrr", 0.0),
            "bm25_mrr": present[0].get("bm25_mrr", 0.0),
        }
        for k in keys_to_agg:
            if all(k in p for p in present):
                vals = np.array([float(p[k]) for p in present], dtype=np.float64)
                row[f"{k}_mean"] = round(float(vals.mean()), 4)
                row[f"{k}_std"] = round(float(vals.std(ddof=0)), 4)
        out[sn] = row
    return out
