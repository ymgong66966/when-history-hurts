"""Unified KuaiSearch v1.1 purchase-reranking evaluator and Parquet rank exporter.

Aligned 100% with `v7_alwayson`, `DCN-v2`, and `CatBoost` (`baselines/tabular_v2/metrics.py`):
  - Full uncapped candidate pool (zero 64-candidate truncation)
  - Strict `first_positive_rank` metric definition (`first_gold_idx` from `first_by[part][sid]`,
    with position-tie-broken `first_positive_rank_of_gold` over `Random(f"v7-{sid}")`-shuffled
    candidates — ZERO `min_{g in pos_set} rank(g)` multi-purchase optimism anywhere)
  - Exact 7-column `RANKS_ARROW_SCHEMA` (`session_id`, `user_key`, `best_positive_rank`,
    `missing`, `rr`, `cls`, `trap`) matching `DCN-v2` / `CatBoost` schema & column names
  - Exact `MRR`, `NDCG@5`, `NDCG@10`, `R@1`, `R@3`, `R@5`, `R@10` formulas
  - 1000-rep user-clustered paired bootstrap 95% CIs (`np.random.default_rng(0)`)
  - Exact 8 slices: `ALL`, `TRAP`, and all 6 `target_class_item` classes
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ALL_CLASSES = (
    "new_category",
    "new_in_bought_category",
    "new_in_clicked_category",
    "no_history",
    "reclick",
    "repurchase",
)
ALL_SLICES = ("ALL", "TRAP") + ALL_CLASSES
METRIC_KEYS = ("mrr", "ndcg5", "ndcg10", "r1", "r3", "r5", "r10")

# Exact 7-column Parquet schema matching DCN-v2 & CatBoost (`baselines/tabular_v2/metrics.py`),
# storing `first_positive_rank` (`first_gold_idx`) in column `best_positive_rank`.
RANKS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("session_id", pa.int64()),
        pa.field("user_key", pa.string()),
        pa.field("best_positive_rank", pa.int64()),
        pa.field("missing", pa.bool_()),
        pa.field("rr", pa.float64()),
        pa.field("cls", pa.string()),
        pa.field("trap", pa.bool_()),
    ]
)


def compute_multi_metrics(rks: Sequence[int] | np.ndarray) -> dict[str, float]:
    """Exact multi-metric calculator matching `run_v7_rich.py` and `tabular_v2/metrics.py`."""
    r = np.asarray(rks, dtype=np.float64)
    return dict(
        mrr=round(float(np.mean(1.0 / r)), 4),
        ndcg5=round(float(np.mean(np.where(r <= 5, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        ndcg10=round(float(np.mean(np.where(r <= 10, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        r1=round(float(np.mean(r <= 1)), 4),
        r3=round(float(np.mean(r <= 3)), 4),
        r5=round(float(np.mean(r <= 5)), 4),
        r10=round(float(np.mean(r <= 10)), 4),
    )


def paired_user_bootstrap_ci(pairs: Sequence[tuple[str, float]], B: int = 1000) -> list[float]:
    """1000-rep user-clustered paired bootstrap 95% CI matching `run_v7_rich.py`."""
    if not pairs:
        return [0.0, 0.0]
    by: dict[str, list[float]] = collections.defaultdict(list)
    for u, x in pairs:
        by[u].append(float(x))
    us = list(by)
    rng = np.random.default_rng(0)
    m = np.array([np.sum(by[u]) for u in us], dtype=np.float64)
    w = np.array([len(by[u]) for u in us], dtype=np.float64)
    bs = [
        float(m[ix].sum() / w[ix].sum())
        for ix in (rng.integers(0, len(us), len(us)) for _ in range(B))
    ]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def first_positive_rank_of_gold(
    scores: np.ndarray,
    first_gold_idx: int,
) -> tuple[int, bool]:
    """Computes 1-indexed `first_positive_rank` of `first_gold_idx` matching `DCN-v2` / `CatBoost` `rank_of_gold`.

    Since candidates are deterministically shuffled via `Random(f'v7-{sid}')`, any exact float
    ties are broken without optimistic rank-1 bias via `1 + sum(sc > g_sc) + sum(sc[:g_idx] == g_sc)`.
    When candidate scores are distinct, this equals `1 + sum(sc > sc[first_gold_idx])` (`v7_alwayson`).
    """
    sc = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(sc)):
        sc = np.where(np.isfinite(sc), sc, -1e30)
    g_idx = int(first_gold_idx)
    g_sc = float(sc[g_idx])
    strictly_greater = int(np.sum(sc > g_sc))
    ties_other = int(np.sum(sc == g_sc)) - 1
    had_tie = ties_other > 0
    if had_tie:
        ties_before = int(np.sum(sc[:g_idx] == g_sc))
        return 1 + strictly_greater + ties_before, True
    return 1 + strictly_greater, False


def znorm_session_logits(sc: np.ndarray) -> np.ndarray:
    arr = np.asarray(sc, dtype=np.float64)
    std = float(arr.std())
    if std < 1e-8:
        return arr - float(arr.mean())
    return (arr - float(arr.mean())) / (std + 1e-6)


def ensemble_session_logits(seed_logits_list: Sequence[Sequence[np.ndarray]]) -> list[np.ndarray]:
    """Averages within-session z-normalized candidate logits across seeds."""
    n_seeds = len(seed_logits_list)
    if n_seeds == 0:
        raise ValueError("seed_logits_list must be non-empty")
    n_sess = len(seed_logits_list[0])
    out: list[np.ndarray] = []
    for i in range(n_sess):
        acc = znorm_session_logits(seed_logits_list[0][i])
        for s in range(1, n_seeds):
            acc = acc + znorm_session_logits(seed_logits_list[s][i])
        out.append((acc / float(n_seeds)).astype(np.float32))
    return out


def evaluate_session_logits(
    logits_list: Sequence[np.ndarray],
    meta_rows: Sequence[dict],
    compute_ci: bool = True,
    include_v7_ref: bool = False,
) -> tuple[dict[str, dict], pa.Table, list[dict], dict[str, int]]:
    """Evaluates per-session candidate score arrays strictly via `first_positive_rank`.

    Each entry in `meta_rows` must provide:
      `sid`: int, `user_key`: str, `cls`: str, `trap`: bool,
      `first_gold_idx`: int, `mp_rr`: float, and (if `include_v7_ref`) `v7_alwayson_rr`: float.
    """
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
        rec = {
            "sid": sid,
            "user": str(m["user_key"]),
            "cls": str(m["cls"]),
            "trap": bool(m["trap"]),
            "rk": fpr,
            "rr": rr,
            "mp_rr": float(m["mp_rr"]),
        }
        if include_v7_ref and "v7_alwayson_rr" in m and m["v7_alwayson_rr"] is not None:
            rec["v7_rr"] = float(m["v7_alwayson_rr"])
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
        schema=RANKS_ARROW_SCHEMA,
    )

    slices: dict[str, list[dict]] = {
        "ALL": per,
        "TRAP": [p for p in per if p["trap"]],
    }
    for c in ALL_CLASSES:
        slices[c] = [p for p in per if p["cls"] == c]

    summary_out: dict[str, dict] = {}
    for sn in ALL_SLICES:
        ps = slices.get(sn, [])
        if not ps:
            continue
        d: dict = {"n": len(ps), **compute_multi_metrics([p["rk"] for p in ps])}
        d["mem_pop_mrr"] = round(float(np.mean([p["mp_rr"] for p in ps])), 4)
        d["vs_mem_pop"] = round(float(np.mean([p["rr"] - p["mp_rr"] for p in ps])), 4)
        if compute_ci:
            d["vs_mem_pop_ci"] = paired_user_bootstrap_ci([(p["user"], p["rr"] - p["mp_rr"]) for p in ps])
        if include_v7_ref and all("v7_rr" in p for p in ps):
            d["v7_alwayson_mrr"] = round(float(np.mean([p["v7_rr"] for p in ps])), 4)
            d["vs_v7_alwayson"] = round(float(np.mean([p["rr"] - p["v7_rr"] for p in ps])), 4)
            if compute_ci:
                d["vs_v7_alwayson_ci"] = paired_user_bootstrap_ci([(p["user"], p["rr"] - p["v7_rr"]) for p in ps])
        summary_out[sn] = d

    tie_diag = {"n_sessions_with_gold_ties": int(n_ties)}
    return summary_out, ranks_table, per, tie_diag


def summarize_3seed_mean_std(seed_summaries: Sequence[dict[str, dict]]) -> dict[str, dict]:
    """Computes `mean` and `std` across seeds (`s0, s1, s2`) for every slice and metric."""
    if not seed_summaries:
        return {}
    out: dict[str, dict] = {}
    keys_to_agg = list(METRIC_KEYS) + ["vs_mem_pop", "vs_v7_alwayson"]
    for sn in ALL_SLICES:
        present = [s[sn] for s in seed_summaries if sn in s]
        if not present:
            continue
        row: dict = {"n": present[0]["n"], "n_seeds": len(present)}
        if "mem_pop_mrr" in present[0]:
            row["mem_pop_mrr"] = present[0]["mem_pop_mrr"]
        if "v7_alwayson_mrr" in present[0]:
            row["v7_alwayson_mrr"] = present[0]["v7_alwayson_mrr"]
        for k in keys_to_agg:
            if all(k in p for p in present):
                vals = np.array([float(p[k]) for p in present], dtype=np.float64)
                row[f"{k}_mean"] = round(float(vals.mean()), 4)
                row[f"{k}_std"] = round(float(vals.std(ddof=0)), 4)
        out[sn] = row
    return out


def write_and_verify_ranks_parquet(
    table: pa.Table,
    path: str | Path,
    expected_rows: int,
    expected_sids: Sequence[int] | None = None,
) -> Path:
    """Writes `table` to `path` and immediately verifies schema, row count,
    `missing == False` on all rows, valid positive ranks, and exact `sid` order.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")

    read_back = pq.read_table(out_path)
    if read_back.schema != RANKS_ARROW_SCHEMA:
        raise AssertionError(f"Schema mismatch in {out_path}: got {read_back.schema}, expected {RANKS_ARROW_SCHEMA}")
    if read_back.num_rows != expected_rows:
        raise AssertionError(f"Row count mismatch in {out_path}: got {read_back.num_rows}, expected {expected_rows}")
    miss_arr = read_back["missing"].to_numpy(zero_copy_only=False)
    if bool(np.any(miss_arr)):
        raise AssertionError(f"Found missing=True rows in {out_path}")
    rk_arr = read_back["best_positive_rank"].to_numpy(zero_copy_only=False)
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
