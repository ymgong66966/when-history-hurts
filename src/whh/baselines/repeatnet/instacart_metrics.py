"""Exact-expectation multi-metric evaluator, 1000x user-clustered bootstrap CIs,
and Parquet rank exporter for RepeatNet on the Instacart English Benchmark v1.

Aligned 100% with `english_bench/eval_baselines_v1.py` and `baselines/repeatnet/metrics.py`:
  - Exact analytic expectation over uniform permutations of tied score blocks (`TOL = 1e-9`)
    across all 7 metrics: `MRR`, `NDCG@5`, `NDCG@10`, `R@1`, `R@3`, `R@5`, `R@10`
    (plus `ndcg_at_10_multipos` and `set_recall_at_10`).
  - Deterministic session-keyed SHA-256 tie-breaking (`SEED = 20261221`) for materialized
    `best_positive_rank`, `ranked_candidate_keys`, and `ranked_candidate_scores`.
  - Vectorized 1,000x `user_key`-clustered bootstrap 95% percentile CIs (`seed = 0`)
    for both single-arm point metrics and paired differences (`vs_mem_pop`, `vs_pop`, `vs_bm25`).
  - Complete 6-class (`repurchase`, `reclick`, `new_in_bought_category`,
    `new_in_clicked_category`, `new_category`, `no_history`) + `TRAP` + `non_trap_explore`
    + `ALL` decomposition.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

INSTACART_SEED = 20261222
BOOTSTRAP_SEED = 0
N_BOOTSTRAP = 1000
TIE_TOL = 1e-9

SIX_CLASSES: tuple[str, ...] = (
    "repurchase",
    "reclick",
    "new_in_bought_category",
    "new_in_clicked_category",
    "new_category",
    "no_history",
)

SLICE_ORDER: tuple[str, ...] = ("ALL", "TRAP", "non_trap_explore") + SIX_CLASSES

# Canonical short metric keys matching baselines_v2 summary.json + long aliases matching english_bench
METRIC_SHORT_KEYS: tuple[str, ...] = ("mrr", "ndcg5", "ndcg10", "r1", "r3", "r5", "r10")
METRIC_LONG_ALIASES: dict[str, str] = {
    "mrr": "mrr",
    "ndcg5": "ndcg_at_5",
    "ndcg10": "ndcg_at_10",
    "r1": "r_at_1",
    "r3": "r_at_3",
    "r5": "r_at_5",
    "r10": "r_at_10",
}

# Superset schema compatible with BOTH baselines/repeatnet/metrics.py AND english_bench/eval_baselines_v1.py
INSTACART_RANKS_ARROW_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("part", pa.string()),
        ("release_split", pa.string()),
        ("time_index", pa.int64()),
        ("in_memory", pa.bool_()),
        ("cls", pa.string()),
        ("trap", pa.bool_()),
        ("n_candidates", pa.int32()),
        ("first_positive_rank", pa.int64()),
        ("best_positive_rank", pa.int64()),
        ("gold_rank_jitter", pa.int32()),
        ("gold_rank", pa.float64()),
        ("gold_rank_lo", pa.int32()),
        ("gold_rank_hi", pa.int32()),
        ("missing", pa.bool_()),
        ("rr", pa.float64()),
        ("ndcg_at_5", pa.float64()),
        ("ndcg_at_10", pa.float64()),
        ("ndcg_at_10_multipos", pa.float64()),
        ("hits_at_1", pa.float64()),
        ("hits_at_3", pa.float64()),
        ("hits_at_5", pa.float64()),
        ("hits_at_10", pa.float64()),
        ("set_recall_at_10", pa.float64()),
        ("p_repeat_gate", pa.float32()),
        ("ranked_candidate_keys", pa.list_(pa.int64())),
        ("ranked_candidate_scores", pa.list_(pa.float64())),
    ]
)


def score_blocks(
    items: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    tol: float = TIE_TOL,
) -> list[tuple[int, int, float, list[int]]]:
    """Groups candidates in descending score order into tied blocks within `tol`."""
    n = len(scores)
    order = sorted(range(n), key=lambda i: -float(scores[i]))
    blocks: list[tuple[int, int, float, list[int]]] = []
    i = 0
    while i < n:
        j = i
        anc = float(scores[order[i]])
        while j + 1 < n and abs(float(scores[order[j + 1]]) - anc) <= tol:
            j += 1
        blocks.append((i + 1, j + 1, anc, [int(items[idx]) for idx in order[i : j + 1]]))
        i = j + 1
    return blocks


def eval_and_materialize_instacart_session(
    session_id: int,
    cands: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    pos_set: set[int],
    materialize: bool = True,
    seed: int = INSTACART_SEED,
    tol: float = TIE_TOL,
) -> dict[str, Any]:
    """Exact-expectation tie-aware multi-metric evaluation for a single session using
    `first_positive_rank` EXCLUSIVELY (`|pos_set| == 1`).

    Hard-bans multi-positive `best_positive_rank` (`|pos_set| > 1`).
    """
    if len(pos_set) != 1:
        raise AssertionError(
            f"Session {session_id}: best_positive_rank over multiple positives (|pos_set|={len(pos_set)}) "
            "is strictly banned; evaluation/selection/export must pass single {first_pos}!"
        )
    blocks = score_blocks(cands, scores, tol=tol)
    first_pos_block: tuple[int, int, int] | None = None
    exp_dcg10_multi = 0.0
    exp_hits10_count_multi = 0.0

    for lo, hi, _, bitems in blocks:
        c_b = sum(1 for it in bitems if it in pos_set)
        if c_b == 0:
            continue
        if first_pos_block is None:
            first_pos_block = (lo, hi, c_b)
        m_b = hi - lo + 1
        if lo <= 10:
            disc = sum(1.0 / math.log2(r + 1.0) for r in range(lo, min(10, hi) + 1))
            exp_dcg10_multi += (c_b / float(m_b)) * disc
            cov10 = min(10, hi) - lo + 1
            exp_hits10_count_multi += c_b * (cov10 / float(m_b))

    if first_pos_block is None:
        raise AssertionError(f"Positive item missing from candidates in session {session_id}")

    lo, hi, c = first_pos_block
    m = hi - lo + 1
    p = c / float(m)
    mrr = 0.0
    ndcg5 = 0.0
    ndcg10 = 0.0
    r1 = 0.0
    r3 = 0.0
    r5 = 0.0
    r10 = 0.0

    for j in range(m - c + 1):
        r = lo + j
        mrr += p / float(r)
        if r <= 1:
            r1 += p
        if r <= 3:
            r3 += p
        if r <= 5:
            r5 += p
            ndcg5 += p / math.log2(r + 1.0)
        if r <= 10:
            r10 += p
            ndcg10 += p / math.log2(r + 1.0)
        if j < m - c:
            p = p * float(m - c - j) / float(m - 1 - j)

    n_pos = len(pos_set)
    idcg10 = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, n_pos) + 1))
    ndcg10_multi = exp_dcg10_multi / idcg10 if idcg10 > 0 else 0.0
    set_rec10 = exp_hits10_count_multi / float(n_pos)
    exp_gold_rank = lo + (m - c) / float(c + 1.0)

    out: dict[str, Any] = {
        "mrr": mrr,
        "ndcg5": ndcg5,
        "ndcg10": ndcg10,
        "r1": r1,
        "r3": r3,
        "r5": r5,
        "r10": r10,
        "ndcg_at_10_multipos": ndcg10_multi,
        "set_recall_at_10": set_rec10,
        "gold_rank": exp_gold_rank,
        "gold_rank_lo": lo,
        "gold_rank_hi": hi,
    }

    if materialize:
        score_map = {int(it): float(sc) for it, sc in zip(cands, scores)}
        ranked_items: list[int] = []
        ranked_scores: list[float] = []
        for _, _, _, bitems in blocks:
            if len(bitems) == 1:
                it = bitems[0]
                ranked_items.append(it)
                ranked_scores.append(score_map[it])
            else:
                tied = sorted(
                    bitems,
                    key=lambda it: hashlib.sha256(f"{seed}:{session_id}:{it}".encode("utf-8")).digest(),
                )
                for it in tied:
                    ranked_items.append(it)
                    ranked_scores.append(score_map[it])
        jitter_rk = next(idx for idx, it in enumerate(ranked_items, start=1) if it in pos_set)
        out["gold_rank_jitter"] = jitter_rk
        out["first_positive_rank"] = jitter_rk
        out["best_positive_rank"] = jitter_rk
        out["ranked_candidate_keys"] = ranked_items
        out["ranked_candidate_scores"] = ranked_scores
    return out


def cluster_bootstrap_matrix(
    user_keys: list[str],
    mat: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Vectorized 1,000x `user_key`-clustered session-weighted bootstrap 95% CI.

    Identical to `english_bench/eval_baselines_v1.py::cluster_bootstrap_matrix`
    and `baselines/repeatnet/metrics.py::user_clustered_bootstrap_ci`.
    """
    n_rows, n_cols = mat.shape
    if n_rows == 0:
        z = np.zeros(n_cols, dtype=np.float64)
        return z, z, z, 0, 0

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
    draws = rng.integers(0, n_u, size=(n_boot, n_u))
    samp_cnt = u_cnt[draws].sum(axis=1, keepdims=True)
    samp_sum = u_sum[draws].sum(axis=1)
    boot_means = samp_sum / samp_cnt
    lo, hi = np.percentile(boot_means, [2.5, 97.5], axis=0)
    return point, lo, hi, n_rows, n_u


def summarize_instacart_records(
    records: list[dict[str, Any]],
    ref_baselines: dict[str, np.ndarray] | None = None,
    compute_ci: bool = True,
    n_boot: int = N_BOOTSTRAP,
    boot_seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, Any]]:
    """Aggregates per-session rank records across ALL, TRAP, non_trap_explore, and all 6 classes.

    Includes all 6 classes (`repurchase`, `reclick`, `new_in_bought_category`,
    `new_in_clicked_category`, `new_category`, `no_history`) in the returned dictionary,
    recording `n=0` cleanly for purchase-only empty classes so downstream tables have
    exact 6-class completeness.
    """
    n_tot = len(records)
    cls_arr = np.array([str(r["cls"]) for r in records])
    trap_arr = np.array([bool(r["trap"]) for r in records], dtype=bool)
    uk_arr = np.array([str(r["user_key"]) for r in records])

    # Shape [n_tot, 7] in METRIC_SHORT_KEYS order
    model_mat = np.array(
        [[float(r[mk]) for mk in METRIC_SHORT_KEYS] for r in records],
        dtype=np.float64,
    ) if n_tot > 0 else np.zeros((0, len(METRIC_SHORT_KEYS)), dtype=np.float64)

    extra_mat = np.array(
        [[float(r["ndcg_at_10_multipos"]), float(r["set_recall_at_10"])] for r in records],
        dtype=np.float64,
    ) if n_tot > 0 else np.zeros((0, 2), dtype=np.float64)

    gates_arr = np.array([float(r["p_repeat_gate"]) for r in records], dtype=np.float64)
    has_rep_arr = np.array([bool(r.get("has_repeat_cand", False)) for r in records], dtype=bool)

    def _slice_mask(sl: str) -> np.ndarray:
        if n_tot == 0:
            return np.zeros(0, dtype=bool)
        if sl == "ALL":
            return np.ones(n_tot, dtype=bool)
        if sl == "TRAP":
            return trap_arr
        if sl == "non_trap_explore":
            return (cls_arr != "repurchase") & (cls_arr != "reclick") & (~trap_arr)
        return cls_arr == sl

    out: dict[str, dict[str, Any]] = {}
    for sl in SLICE_ORDER:
        mask = _slice_mask(sl)
        n_sl = int(mask.sum())
        if n_sl == 0:
            out[sl] = {
                "n": 0,
                "n_users": 0,
                "pct_of_total": 0.0,
                "note": "0 sessions in purchase-only Instacart v1 benchmark (>3 prior orders/user)",
            }
            continue

        u_sl = uk_arr[mask].tolist()
        n_u = int(len(set(u_sl)))
        sub_mat = model_mat[mask]
        sub_ext = extra_mat[mask].mean(axis=0)
        sub_gates = gates_arr[mask]
        sub_has_rep = has_rep_arr[mask]

        pt = sub_mat.mean(axis=0)
        d: dict[str, Any] = {
            "n": n_sl,
            "n_users": n_u,
            "pct_of_total": round(100.0 * n_sl / float(max(1, n_tot)), 2),
        }

        for m_i, mk in enumerate(METRIC_SHORT_KEYS):
            val_r = round(float(pt[m_i]), 4)
            d[mk] = val_r
            long_k = METRIC_LONG_ALIASES[mk]
            if long_k != mk:
                d[long_k] = val_r
        d["mrr_exact"] = round(float(pt[0]), 6)
        d["ndcg_at_10_multipos"] = round(float(sub_ext[0]), 4)
        d["set_recall_at_10"] = round(float(sub_ext[1]), 4)

        if compute_ci:
            _, lo, hi, _, _ = cluster_bootstrap_matrix(u_sl, sub_mat, n_boot=n_boot, seed=boot_seed)
            metrics_ci_struct: dict[str, dict[str, float]] = {}
            for m_i, mk in enumerate(METRIC_SHORT_KEYS):
                ci_pair = [round(float(lo[m_i]), 4), round(float(hi[m_i]), 4)]
                d[f"{mk}_ci"] = ci_pair
                metrics_ci_struct[METRIC_LONG_ALIASES[mk]] = {
                    "point": round(float(pt[m_i]), 4),
                    "ci_lo": ci_pair[0],
                    "ci_hi": ci_pair[1],
                }
            d["metrics_95ci"] = metrics_ci_struct

        if ref_baselines:
            paired_struct: dict[str, Any] = {}
            for ref_name, ref_mat in ref_baselines.items():
                ref_sub = ref_mat[mask]
                ref_means = ref_sub.mean(axis=0)
                diff_sub = sub_mat - ref_sub
                diff_means = diff_sub.mean(axis=0)

                d[f"{ref_name}_mrr"] = round(float(ref_means[0]), 4)
                d[f"vs_{ref_name}"] = round(float(diff_means[0]), 4)

                if compute_ci:
                    _, d_lo, d_hi, _, _ = cluster_bootstrap_matrix(
                        u_sl, diff_sub, n_boot=n_boot, seed=boot_seed
                    )
                    d[f"vs_{ref_name}_ci"] = [round(float(d_lo[0]), 4), round(float(d_hi[0]), 4)]
                    paired_struct[f"vs_{ref_name}"] = {
                        METRIC_LONG_ALIASES[mk]: {
                            "ref_point": round(float(ref_means[m_i]), 4),
                            "diff": round(float(diff_means[m_i]), 4),
                            "ci_lo": round(float(d_lo[m_i]), 4),
                            "ci_hi": round(float(d_hi[m_i]), 4),
                            "rel_pct": round(
                                100.0 * float(diff_means[m_i]) / max(1e-9, float(ref_means[m_i])), 2
                            ),
                        }
                        for m_i, mk in enumerate(METRIC_SHORT_KEYS)
                    }
            if compute_ci and paired_struct:
                d["paired_diffs_95ci"] = paired_struct

        d["mean_p_repeat_gate"] = round(float(np.mean(sub_gates)), 4)
        d["frac_has_repeat_cand"] = round(float(np.mean(sub_has_rep)), 4)
        d["mean_p_repeat_gate_when_active"] = (
            round(float(np.mean(sub_gates[sub_has_rep])), 4) if bool(np.any(sub_has_rep)) else 0.0
        )
        out[sl] = d
    return out


def aggregate_instacart_seed_mean_std(
    seed_summaries: list[dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Computes 3-seed mean +/- std across seeds for every active slice and metric."""
    metric_keys = METRIC_SHORT_KEYS + (
        "vs_mem_cnt_pop",
        "vs_mem_pop",
        "vs_pop",
        "vs_bm25",
        "mean_p_repeat_gate",
        "mean_p_repeat_gate_when_active",
    )
    out: dict[str, dict[str, Any]] = {}
    for sname in SLICE_ORDER:
        if not all(sname in sm for sm in seed_summaries):
            continue
        n_val = int(seed_summaries[0][sname].get("n", 0))
        if n_val == 0:
            out[sname] = dict(seed_summaries[0][sname])
            continue
        row_out: dict[str, Any] = {
            "n": n_val,
            "n_users": seed_summaries[0][sname].get("n_users", 0),
            "pct_of_total": seed_summaries[0][sname].get("pct_of_total", 0.0),
        }
        for ref_k in ("mem_cnt_pop_mrr", "mem_pop_mrr", "pop_mrr", "bm25_mrr"):
            if ref_k in seed_summaries[0][sname]:
                row_out[ref_k] = seed_summaries[0][sname][ref_k]
        for mk in metric_keys:
            if all(mk in sm[sname] for sm in seed_summaries):
                vals = np.array([float(sm[sname][mk]) for sm in seed_summaries], dtype=np.float64)
                row_out[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
                row_out[f"{mk}_std"] = round(float(np.std(vals, ddof=0)), 4)
        out[sname] = row_out
    return out


def write_instacart_ranks_parquet(
    records: list[dict[str, Any]],
    path: str,
    expected_sids: list[int] | None = None,
) -> pa.Table:
    """Writes strictly schema-validated Parquet rank table for Instacart v1."""
    cols: dict[str, Any] = {
        "session_id": pa.array([int(r["session_id"]) for r in records], type=pa.int64()),
        "user_key": pa.array([str(r["user_key"]) for r in records], type=pa.string()),
        "part": pa.array([str(r["part"]) for r in records], type=pa.string()),
        "release_split": pa.array([str(r["release_split"]) for r in records], type=pa.string()),
        "time_index": pa.array([int(r["time_index"]) for r in records], type=pa.int64()),
        "in_memory": pa.array([bool(r["in_memory"]) for r in records], type=pa.bool_()),
        "cls": pa.array([str(r["cls"]) for r in records], type=pa.string()),
        "trap": pa.array([bool(r["trap"]) for r in records], type=pa.bool_()),
        "n_candidates": pa.array([int(r["n_candidates"]) for r in records], type=pa.int32()),
        "first_positive_rank": pa.array([int(r["first_positive_rank"]) for r in records], type=pa.int64()),
        "best_positive_rank": pa.array([int(r["first_positive_rank"]) for r in records], type=pa.int64()),
        "gold_rank_jitter": pa.array([int(r["gold_rank_jitter"]) for r in records], type=pa.int32()),
        "gold_rank": pa.array([float(r["gold_rank"]) for r in records], type=pa.float64()),
        "gold_rank_lo": pa.array([int(r["gold_rank_lo"]) for r in records], type=pa.int32()),
        "gold_rank_hi": pa.array([int(r["gold_rank_hi"]) for r in records], type=pa.int32()),
        "missing": pa.array([bool(r.get("missing", False)) for r in records], type=pa.bool_()),
        "rr": pa.array([float(r["mrr"]) for r in records], type=pa.float64()),
        "ndcg_at_5": pa.array([float(r["ndcg5"]) for r in records], type=pa.float64()),
        "ndcg_at_10": pa.array([float(r["ndcg10"]) for r in records], type=pa.float64()),
        "ndcg_at_10_multipos": pa.array([float(r["ndcg_at_10_multipos"]) for r in records], type=pa.float64()),
        "hits_at_1": pa.array([float(r["r1"]) for r in records], type=pa.float64()),
        "hits_at_3": pa.array([float(r["r3"]) for r in records], type=pa.float64()),
        "hits_at_5": pa.array([float(r["r5"]) for r in records], type=pa.float64()),
        "hits_at_10": pa.array([float(r["r10"]) for r in records], type=pa.float64()),
        "set_recall_at_10": pa.array([float(r["set_recall_at_10"]) for r in records], type=pa.float64()),
        "p_repeat_gate": pa.array([np.float32(r["p_repeat_gate"]) for r in records], type=pa.float32()),
        "ranked_candidate_keys": pa.array(
            [[int(x) for x in r["ranked_candidate_keys"]] for r in records],
            type=pa.list_(pa.int64()),
        ),
        "ranked_candidate_scores": pa.array(
            [[float(x) for x in r["ranked_candidate_scores"]] for r in records],
            type=pa.list_(pa.float64()),
        ),
    }
    table = pa.table(cols, schema=INSTACART_RANKS_ARROW_SCHEMA)
    if any(table["missing"].to_pylist()):
        raise AssertionError(f"Exported ranks table {path} contains missing=True rows")
    if expected_sids is not None:
        actual_sids = table["session_id"].to_pylist()
        if actual_sids != expected_sids:
            raise AssertionError(
                f"Session ID ordering mismatch when writing {path}: "
                f"len_actual={len(actual_sids)} vs len_expected={len(expected_sids)}"
            )
    pq.write_table(table, path, compression="zstd")
    return table
