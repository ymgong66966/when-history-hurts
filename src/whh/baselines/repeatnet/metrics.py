"""Evaluation metrics, user-clustered bootstrap CIs, and Parquet rank export for RepeatNet.

Exclusively uses canonical `first_positive_rank` (matching `v7_alwayson` / `DCN-v2` / `CatBoost`),
never multi-purchase `best_positive_rank`.
"""
from __future__ import annotations

import collections
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TARGET_CLASSES = (
    "new_category",
    "new_in_bought_category",
    "new_in_clicked_category",
    "no_history",
    "reclick",
    "repurchase",
)

ALL_SLICES = ("ALL", "TRAP") + TARGET_CLASSES

RANKS_ARROW_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("first_positive_rank", pa.int64()),
        ("best_positive_rank", pa.int64()),
        ("missing", pa.bool_()),
        ("rr", pa.float64()),
        ("cls", pa.string()),
        ("trap", pa.bool_()),
        ("p_repeat_gate", pa.float32()),
    ]
)


def first_positive_rank_from_scores(
    scores: np.ndarray,
    first_pos_idx: int,
) -> tuple[int, bool]:
    """Computes canonical 1-indexed `first_positive_rank` matching v7_alwayson / DCN-v2 / CatBoost.

    Candidates are pre-shuffled deterministically per session via `random.Random(f"v7-{sid}")`.
    When all candidate scores are distinct, this equals `1 + sum(sc > sc[first_pos_idx])`.
    Exact float ties are broken uniformly without optimistic rank-1 bias by counting
    `sc == sc[first_pos_idx]` at indices `< first_pos_idx` (identical to `tabular_v2.metrics.rank_of_gold`).
    """
    sc = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite candidate scores passed to first_positive_rank_from_scores")
    idx = int(first_pos_idx)
    if idx < 0 or idx >= sc.shape[0]:
        raise IndexError(f"first_pos_idx={idx} out of bounds for candidate len={sc.shape[0]}")
    g_sc = float(sc[idx])
    strictly_greater = int(np.sum(sc > g_sc))
    ties_other = int(np.sum(sc == g_sc)) - 1
    had_tie = ties_other > 0
    if had_tie:
        ties_before = int(np.sum(sc[:idx] == g_sc))
        return 1 + strictly_greater + ties_before, True
    return 1 + strictly_greater, False


def compute_multi_metrics(ranks: list[int] | np.ndarray) -> dict[str, float]:
    """Computes MRR, NDCG@5/10, and R@1/3/5/10 matching run_v7_rich.py."""
    r = np.asarray(ranks, dtype=np.float64)
    if r.size == 0:
        return {k: 0.0 for k in ("mrr", "ndcg5", "ndcg10", "r1", "r3", "r5", "r10")}
    return {
        "mrr": round(float(np.mean(1.0 / r)), 4),
        "ndcg5": round(float(np.mean(np.where(r <= 5, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "ndcg10": round(float(np.mean(np.where(r <= 10, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "r1": round(float(np.mean(r <= 1)), 4),
        "r3": round(float(np.mean(r <= 3)), 4),
        "r5": round(float(np.mean(r <= 5)), 4),
        "r10": round(float(np.mean(r <= 10)), 4),
    }


def user_clustered_bootstrap_ci(
    user_diff_pairs: list[tuple[str, float]],
    n_boot: int = 1000,
    seed: int = 0,
) -> list[float]:
    """1,000x user_key-clustered paired bootstrap 95% CI matching run_v7_rich.py `boot()`."""
    if not user_diff_pairs:
        return [0.0, 0.0]
    by_user: dict[str, list[float]] = collections.defaultdict(list)
    for u, diff in user_diff_pairs:
        by_user[u].append(float(diff))
    users = list(by_user.keys())
    sums = np.array([np.sum(by_user[u]) for u in users], dtype=np.float64)
    counts = np.array([len(by_user[u]) for u in users], dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_u = len(users)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize_eval_records(
    records: list[dict[str, Any]],
    compute_ci: bool = True,
    has_v7_ref: bool = False,
) -> dict[str, dict[str, Any]]:
    """Aggregates per-session `first_positive_rank` records across ALL, TRAP, and all 6 target classes."""
    slices: dict[str, list[dict[str, Any]]] = {
        "ALL": records,
        "TRAP": [r for r in records if r["trap"]],
    }
    for cls_name in TARGET_CLASSES:
        slices[cls_name] = [r for r in records if r["cls"] == cls_name]

    out: dict[str, dict[str, Any]] = {}
    for slice_name, rows in slices.items():
        if not rows:
            continue
        rks = np.array([int(r["first_positive_rank"]) for r in rows], dtype=np.int64)
        rrs = 1.0 / rks.astype(np.float64)
        mp_rrs = np.array([float(r["mp_rr"]) for r in rows], dtype=np.float64)
        gates = np.array([float(r["p_repeat_gate"]) for r in rows], dtype=np.float64)
        has_rep = np.array([bool(r.get("has_repeat_cand", False)) for r in rows], dtype=bool)

        d: dict[str, Any] = {
            "n": len(rows),
            **compute_multi_metrics(rks),
            "mrr_exact": round(float(np.mean(rrs)), 6),
            "mem_pop_mrr": round(float(np.mean(mp_rrs)), 4),
        }
        d["vs_mem_pop"] = round(float(np.mean(rrs - mp_rrs)), 4)
        if compute_ci:
            d["vs_mem_pop_ci"] = user_clustered_bootstrap_ci(
                [(r["user_key"], float(rr - mp_rr)) for r, rr, mp_rr in zip(rows, rrs, mp_rrs)]
            )

        if has_v7_ref:
            v7_rrs = np.array([float(r["v7_rr"]) for r in rows], dtype=np.float64)
            d["v7_alwayson_mrr"] = round(float(np.mean(v7_rrs)), 4)
            d["vs_v7_alwayson"] = round(float(np.mean(rrs - v7_rrs)), 4)
            if compute_ci:
                d["vs_v7_alwayson_ci"] = user_clustered_bootstrap_ci(
                    [(r["user_key"], float(rr - v7_rr)) for r, rr, v7_rr in zip(rows, rrs, v7_rrs)]
                )

        d["mean_p_repeat_gate"] = round(float(np.mean(gates)), 4)
        d["frac_has_repeat_cand"] = round(float(np.mean(has_rep)), 4)
        d["mean_p_repeat_gate_when_active"] = (
            round(float(np.mean(gates[has_rep])), 4) if np.any(has_rep) else 0.0
        )
        out[slice_name] = d
    return out


def aggregate_3seed_mean_std(seed_summaries: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Computes 3-seed mean +/- std across s0, s1, s2 for every slice and metric."""
    metric_keys = (
        "mrr",
        "ndcg5",
        "ndcg10",
        "r1",
        "r3",
        "r5",
        "r10",
        "vs_mem_pop",
        "vs_v7_alwayson",
        "mean_p_repeat_gate",
        "mean_p_repeat_gate_when_active",
    )
    out: dict[str, dict[str, Any]] = {}
    all_slice_names = [s for s in ALL_SLICES if all(s in sm for sm in seed_summaries)]
    for sname in all_slice_names:
        row_out: dict[str, Any] = {"n": seed_summaries[0][sname]["n"]}
        if "mem_pop_mrr" in seed_summaries[0][sname]:
            row_out["mem_pop_mrr"] = seed_summaries[0][sname]["mem_pop_mrr"]
        if "v7_alwayson_mrr" in seed_summaries[0][sname]:
            row_out["v7_alwayson_mrr"] = seed_summaries[0][sname]["v7_alwayson_mrr"]
        for mk in metric_keys:
            if all(mk in sm[sname] for sm in seed_summaries):
                vals = np.array([float(sm[sname][mk]) for sm in seed_summaries], dtype=np.float64)
                row_out[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
                row_out[f"{mk}_std"] = round(float(np.std(vals, ddof=0)), 4)
        out[sname] = row_out
    return out


def build_ranks_arrow_table(records: list[dict[str, Any]]) -> pa.Table:
    """Builds strictly schema-validated PyArrow Table for `ranks*.parquet` export.

    Both `first_positive_rank` and `best_positive_rank` (retained solely for DCN-v2/CatBoost
    7-column reader compatibility) store the exact same `first_positive_rank` integer array.
    """
    fpr_arr = pa.array([int(r["first_positive_rank"]) for r in records], type=pa.int64())
    arrays = [
        pa.array([int(r["session_id"]) for r in records], type=pa.int64()),
        pa.array([str(r["user_key"]) for r in records], type=pa.string()),
        fpr_arr,
        fpr_arr,
        pa.array([bool(r.get("missing", False)) for r in records], type=pa.bool_()),
        pa.array([float(r["rr"]) for r in records], type=pa.float64()),
        pa.array([str(r["cls"]) for r in records], type=pa.string()),
        pa.array([bool(r["trap"]) for r in records], type=pa.bool_()),
        pa.array([np.float32(r["p_repeat_gate"]) for r in records], type=pa.float32()),
    ]
    table = pa.Table.from_arrays(arrays, schema=RANKS_ARROW_SCHEMA)
    if any(table["missing"].to_pylist()):
        raise AssertionError("ranks table contains missing=True rows; expected all False")
    rks = table["first_positive_rank"].to_numpy(zero_copy_only=False)
    bpr_alias = table["best_positive_rank"].to_numpy(zero_copy_only=False)
    if not np.array_equal(rks, bpr_alias):
        raise AssertionError("best_positive_rank alias column must equal first_positive_rank")
    if np.any(rks < 1):
        raise AssertionError("ranks table contains first_positive_rank < 1")
    rrs = table["rr"].to_numpy(zero_copy_only=False)
    if not np.allclose(rrs, 1.0 / rks.astype(np.float64), atol=1e-12):
        raise AssertionError("rr != 1.0 / first_positive_rank in ranks table")
    return table


def write_ranks_parquet(records: list[dict[str, Any]], path: str, expected_sids: list[int] | None = None) -> pa.Table:
    """Writes `ranks*.parquet` with hard row-count, sid-alignment, and schema verification."""
    table = build_ranks_arrow_table(records)
    if expected_sids is not None:
        actual_sids = table["session_id"].to_pylist()
        if actual_sids != expected_sids:
            raise AssertionError(
                f"Session ID ordering mismatch when writing {path}: "
                f"len_actual={len(actual_sids)} vs len_expected={len(expected_sids)}"
            )
    pq.write_table(table, path, compression="zstd")
    return table
