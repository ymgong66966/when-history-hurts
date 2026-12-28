"""Strict `first_positive_rank` multi-metric evaluation, 1000x user-clustered bootstrap CIs,
seed ensembling (`ens3`), `TRAP` `log(|New|/|Old|)` dose-response analysis, and canonical
7-column `ranks_*.parquet` writer/verifier for Instacart English Benchmark v2.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

BENCHMARK_SEED = 20261221
BOOTSTRAP_SEED = 0
N_BOOTSTRAP = 1000
TIE_TOL = 1e-9

METRIC_KEYS_7: tuple[str, ...] = ("mrr", "ndcg5", "ndcg10", "r1", "r3", "r5", "r10")
SIX_CLASSES: tuple[str, ...] = (
    "repurchase",
    "reclick",
    "new_in_bought_category",
    "new_in_clicked_category",
    "new_category",
    "no_history",
)
INSTACART_SLICES: tuple[str, ...] = ("ALL", "TRAP", "non_trap_explore") + SIX_CLASSES

RANKS_PARQUET_SCHEMA = pa.schema(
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


def eval_single_session_first_positive(
    session_id: int,
    cands: np.ndarray,
    scores: np.ndarray,
    first_gold_idx: int,
    tol: float = TIE_TOL,
) -> tuple[int, bool, np.ndarray]:
    """Compute SHA-256 tie-broken `first_positive_rank` + exact uniform tie expectation."""
    g_idx = int(first_gold_idx)
    if g_idx < 0 or g_idx >= len(cands):
        raise ValueError(f"Invalid first_gold_idx={g_idx} for session {session_id} (len={len(cands)})")
    gold_ik = int(cands[g_idx])
    g_sc = float(scores[g_idx])

    strictly_greater = 0
    tied_iks: list[int] = []
    for j in range(len(scores)):
        sj = float(scores[j])
        if sj > g_sc + tol:
            strictly_greater += 1
        elif abs(sj - g_sc) <= tol:
            tied_iks.append(int(cands[j]))

    m = len(tied_iks)
    assert m >= 1 and gold_ik in tied_iks
    had_tie = m > 1
    lo = 1 + strictly_greater
    hi = lo + m - 1

    if not had_tie:
        first_rk = lo
    else:
        tied_sorted = sorted(
            tied_iks,
            key=lambda it: hashlib.sha256(f"{BENCHMARK_SEED}:{session_id}:{it}".encode("utf-8")).digest(),
        )
        first_rk = lo + tied_sorted.index(gold_ik)

    inv_m = 1.0 / float(m)
    mrr = ndcg5 = ndcg10 = r1 = r3 = r5 = r10 = 0.0
    for r in range(lo, hi + 1):
        mrr += inv_m / float(r)
        if r <= 1:
            r1 += inv_m
        if r <= 3:
            r3 += inv_m
        if r <= 5:
            r5 += inv_m
            ndcg5 += inv_m / math.log2(r + 1.0)
        if r <= 10:
            r10 += inv_m
            ndcg10 += inv_m / math.log2(r + 1.0)

    analytic_vec = np.array([mrr, ndcg5, ndcg10, r1, r3, r5, r10], dtype=np.float64)
    return int(first_rk), bool(had_tie), analytic_vec


def per_session_metrics_from_ranks(ranks: np.ndarray) -> np.ndarray:
    r = np.asarray(ranks, dtype=np.float64)
    inv_log2 = 1.0 / np.log2(r + 1.0)
    return np.column_stack(
        [
            1.0 / r,
            np.where(r <= 5.0, inv_log2, 0.0),
            np.where(r <= 10.0, inv_log2, 0.0),
            (r <= 1.0).astype(np.float64),
            (r <= 3.0).astype(np.float64),
            (r <= 5.0).astype(np.float64),
            (r <= 10.0).astype(np.float64),
        ]
    )


def compute_session_ranks_and_analytic_matrices(
    sids: np.ndarray,
    cands: np.ndarray,
    first_gold_idx: np.ndarray,
    scores: np.ndarray,
    tol: float = TIE_TOL,
) -> dict[str, Any]:
    """Vectorized `first_positive_rank` fast-path + exact tie-block fallback (`first_gold_idx` ONLY)."""
    sc = np.asarray(scores, dtype=np.float64)
    if sc.shape != cands.shape:
        raise ValueError(f"Scores shape {sc.shape} != candidates shape {cands.shape}")
    if not bool(np.isfinite(sc).all()):
        sc = np.where(np.isfinite(sc), sc, -1e30)

    n_sess = sc.shape[0]
    row_arange = np.arange(n_sess, dtype=np.int64)
    gold_sc = sc[row_arange, first_gold_idx][:, None]

    tied_with_gold_cnt = (np.abs(sc - gold_sc) <= tol).sum(axis=1)
    tie_mask = tied_with_gold_cnt > 1

    first_ranks = (1 + (sc > (gold_sc + tol)).sum(axis=1)).astype(np.int64)
    mat_metrics = per_session_metrics_from_ranks(first_ranks)
    analytic_metrics = mat_metrics.copy()

    tied_indices = np.flatnonzero(tie_mask)
    for idx_i in tied_indices:
        i = int(idx_i)
        f_rk, _, ana_vec = eval_single_session_first_positive(
            session_id=int(sids[i]),
            cands=cands[i],
            scores=sc[i],
            first_gold_idx=int(first_gold_idx[i]),
            tol=tol,
        )
        first_ranks[i] = f_rk
        analytic_metrics[i] = ana_vec

    if tied_indices.size > 0:
        mat_metrics = per_session_metrics_from_ranks(first_ranks)

    return dict(
        first_positive_ranks=first_ranks,
        n_tied_sessions=int(tied_indices.size),
        materialized_mat=mat_metrics,
        analytic_mat=analytic_metrics,
    )


def cluster_bootstrap_matrix(
    user_keys: np.ndarray | list[str],
    mat: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Vectorized 1,000x `user_key`-clustered session-weighted bootstrap 95% percentile CIs (`seed=0`)."""
    n_rows, n_cols = mat.shape
    if n_rows == 0:
        z = np.zeros(n_cols, dtype=np.float64)
        return z, z, z, 0, 0

    u_to_i: dict[str, int] = {}
    u_idx = np.empty(n_rows, dtype=np.int64)
    for r_i, u in enumerate(user_keys):
        u_s = str(u)
        idx = u_to_i.get(u_s)
        if idx is None:
            idx = len(u_to_i)
            u_to_i[u_s] = idx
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


def get_slice_mask(clss: np.ndarray, traps: np.ndarray, slice_name: str) -> np.ndarray:
    n = clss.shape[0]
    if slice_name == "ALL":
        return np.ones(n, dtype=bool)
    if slice_name == "TRAP":
        return traps
    if slice_name == "non_trap_explore":
        return (clss != "repurchase") & (clss != "reclick") & (~traps)
    return clss == slice_name


def evaluate_instacart_split(
    split: Any,
    scores: np.ndarray,
    compute_ci: bool = False,
    reference_mats: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Full 7-metric + 6-class + TRAP evaluation strictly under `first_positive_rank`.

    NOTE: `split.clss` and `split.traps` are accessed HERE post-prediction ONLY for metric slicing;
    they are NEVER passed into model forward or training loss.
    """
    comp = compute_session_ranks_and_analytic_matrices(
        sids=split.sids,
        cands=split.cands,
        first_gold_idx=split.first_gold_idx,
        scores=scores,
    )
    first_ranks = comp["first_positive_ranks"]
    mat_m = comp["materialized_mat"]
    ana_m = comp["analytic_mat"]

    if reference_mats is None:
        reference_mats = {
            "pop": compute_session_ranks_and_analytic_matrices(
                split.sids, split.cands, split.first_gold_idx, split.pop_scores
            )["analytic_mat"],
            "bm25": compute_session_ranks_and_analytic_matrices(
                split.sids, split.cands, split.first_gold_idx, split.bm25_scores
            )["analytic_mat"],
            "mem_pop": compute_session_ranks_and_analytic_matrices(
                split.sids, split.cands, split.first_gold_idx, split.mem_pop_scores
            )["analytic_mat"],
            "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(
                split.sids, split.cands, split.first_gold_idx, split.mem_cnt_pop_scores
            )["analytic_mat"],
        }

    summary: dict[str, dict[str, Any]] = {}
    analytic_summary: dict[str, dict[str, Any]] = {}
    n_total = int(split.sids.shape[0])

    for sl in INSTACART_SLICES:
        mask = get_slice_mask(split.clss, split.traps, sl)
        n_sl = int(mask.sum())
        if n_sl == 0:
            empty_rec = {
                "n": 0,
                "n_users": 0,
                "pct_of_split": 0.0,
                "empty_slice": True,
                "note": "0 sessions in this class on Instacart purchase-only benchmark (>=3 prior orders/user)",
            }
            summary[sl] = empty_rec
            analytic_summary[sl] = dict(empty_rec)
            continue

        u_sl = split.users[mask]
        n_users_sl = int(len(set(str(u) for u in u_sl)))
        pct_sl = round(100.0 * n_sl / float(n_total), 2)

        sub_mat = mat_m[mask]
        sub_ana = ana_m[mask]

        if compute_ci:
            pt, lo, hi, _, _ = cluster_bootstrap_matrix(u_sl, sub_mat)
            pt_a, lo_a, hi_a, _, _ = cluster_bootstrap_matrix(u_sl, sub_ana)
        else:
            pt = lo = hi = sub_mat.mean(axis=0)
            pt_a = lo_a = hi_a = sub_ana.mean(axis=0)

        rec: dict[str, Any] = {
            "n": n_sl,
            "n_users": n_users_sl,
            "pct_of_split": pct_sl,
            "rank_convention": "first_positive_rank",
        }
        rec_a: dict[str, Any] = {
            "n": n_sl,
            "n_users": n_users_sl,
            "pct_of_split": pct_sl,
            "rank_convention": "first_positive_rank_analytic_tie",
        }

        for m_i, mk in enumerate(METRIC_KEYS_7):
            rec[mk] = round(float(pt[m_i]), 4)
            rec_a[mk] = round(float(pt_a[m_i]), 4)
            if compute_ci:
                rec[f"{mk}_ci95"] = [round(float(lo[m_i]), 4), round(float(hi[m_i]), 4)]
                rec_a[f"{mk}_ci95"] = [round(float(lo_a[m_i]), 4), round(float(hi_a[m_i]), 4)]

        for ref_name, ref_full_mat in reference_mats.items():
            ref_sub = ref_full_mat[mask]
            ref_mrr = round(float(ref_sub[:, 0].mean()), 4)
            diff_mat = sub_mat - ref_sub
            rec[f"{ref_name}_mrr"] = ref_mrr
            rec[f"vs_{ref_name}"] = round(float(diff_mat[:, 0].mean()), 4)
            if compute_ci:
                d_pt, d_lo, d_hi, _, _ = cluster_bootstrap_matrix(u_sl, diff_mat)
                rec[f"vs_{ref_name}_ci95"] = [round(float(d_lo[0]), 4), round(float(d_hi[0]), 4)]
                rec[f"paired_vs_{ref_name}"] = {
                    mk: {
                        "diff": round(float(d_pt[m_i]), 4),
                        "ci95": [round(float(d_lo[m_i]), 4), round(float(d_hi[m_i]), 4)],
                        "rel_pct": round(
                            100.0 * float(d_pt[m_i]) / max(1e-9, float(ref_sub[:, m_i].mean())),
                            2,
                        ),
                    }
                    for m_i, mk in enumerate(METRIC_KEYS_7)
                }

        summary[sl] = rec
        analytic_summary[sl] = rec_a

    records = [
        dict(
            session_id=int(split.sids[i]),
            user_key=str(split.users[i]),
            best_positive_rank=int(first_ranks[i]),
            missing=False,
            rr=1.0 / float(first_ranks[i]),
            cls=str(split.clss[i]),
            trap=bool(split.traps[i]),
        )
        for i in range(n_total)
    ]

    return dict(
        summary=summary,
        analytic_tie_metrics=analytic_summary,
        records=records,
        first_positive_ranks=first_ranks,
        materialized_mat=mat_m,
        analytic_mat=ana_m,
        n_ties=int(comp["n_tied_sessions"]),
    )


def ensemble_seed_scores(scores_by_seed: list[np.ndarray]) -> np.ndarray:
    """Within-session inner z-norm + seed mean + outer z-norm."""
    if not scores_by_seed:
        raise ValueError("scores_by_seed cannot be empty")
    shape0 = scores_by_seed[0].shape
    acc = np.zeros(shape0, dtype=np.float64)
    for sc in scores_by_seed:
        arr = np.asarray(sc, dtype=np.float64)
        if arr.shape != shape0:
            raise ValueError(f"Mismatched seed score shape {arr.shape} vs {shape0}")
        mean = arr.mean(axis=1, keepdims=True)
        std = arr.std(axis=1, keepdims=True)
        normed = np.where(std > 1e-12, (arr - mean) / (std + 1e-6), arr - mean)
        acc += normed
    ens = acc / float(len(scores_by_seed))
    ens_mean = ens.mean(axis=1, keepdims=True)
    ens_std = ens.std(axis=1, keepdims=True)
    ens_outer = np.where(ens_std > 1e-12, (ens - ens_mean) / (ens_std + 1e-6), ens - ens_mean)
    return ens_outer.astype(np.float32)


def summarize_3seed_mean_std(seed_summaries: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    extra_keys = ("vs_mem_pop", "vs_pop", "vs_bm25", "vs_mem_cnt_pop")
    for sl in INSTACART_SLICES:
        present = [s[sl] for s in seed_summaries if sl in s]
        if not present:
            continue
        if present[0].get("empty_slice"):
            out[sl] = dict(present[0])
            continue
        rec: dict[str, Any] = {
            "n": int(present[0]["n"]),
            "n_users": int(present[0]["n_users"]),
            "pct_of_split": float(present[0]["pct_of_split"]),
            "pop_mrr": float(present[0]["pop_mrr"]),
            "bm25_mrr": float(present[0]["bm25_mrr"]),
            "mem_pop_mrr": float(present[0]["mem_pop_mrr"]),
            "mem_cnt_pop_mrr": float(present[0]["mem_cnt_pop_mrr"]),
        }
        for mk in METRIC_KEYS_7 + extra_keys:
            vals = np.array([float(p[mk]) for p in present], dtype=np.float64)
            mean_v = round(float(vals.mean()), 4)
            std_v = round(float(vals.std(ddof=0)), 4)
            rec[mk] = mean_v
            rec[f"{mk}_std"] = std_v
            rec[f"{mk}_mean_pm_std"] = f"{mean_v:.4f} +- {std_v:.4f}"
        out[sl] = rec
    return out


def compute_cross_model_paired_ci(
    users: np.ndarray,
    clss: np.ndarray,
    traps: np.ndarray,
    mat_a: np.ndarray,
    mat_b: np.ndarray,
) -> dict[str, Any]:
    """1,000x user-clustered paired bootstrap 95% CIs for Model A minus Model B across all 7 metrics & slices."""
    out: dict[str, Any] = {}
    diff_full = mat_a - mat_b
    for sl in INSTACART_SLICES:
        mask = get_slice_mask(clss, traps, sl)
        n_sl = int(mask.sum())
        if n_sl == 0:
            out[sl] = {"n": 0, "empty_slice": True}
            continue
        u_sl = users[mask]
        pt, lo, hi, _, n_u = cluster_bootstrap_matrix(u_sl, diff_full[mask])
        base_b = mat_b[mask].mean(axis=0)
        out[sl] = {
            "n": n_sl,
            "n_users": n_u,
            "diff_mrr": round(float(pt[0]), 4),
            "ci95_mrr": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
            "metrics": {
                mk: {
                    "diff": round(float(pt[m_i]), 4),
                    "ci95": [round(float(d_lo), 4), round(float(d_hi), 4)],
                    "rel_pct": round(100.0 * float(pt[m_i]) / max(1e-9, float(base_b[m_i])), 2),
                }
                for m_i, (mk, d_lo, d_hi) in enumerate(zip(METRIC_KEYS_7, lo.tolist(), hi.tolist()))
            },
        }
    return out


def compute_trap_dose_response(
    users: np.ndarray,
    traps: np.ndarray,
    x37: np.ndarray,
    rr_vec: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """User-clustered OLS slope + 95% bootstrap CI of `rr` vs `log(|New|/|Old|)` on TRAP sessions."""
    t_mask = traps.astype(bool)
    n_trap = int(t_mask.sum())
    if n_trap == 0:
        return {"n": 0}
    is_old_t = x37[t_mask, :, 0] > 0.5
    n_old = is_old_t.sum(axis=1).astype(np.float64)
    n_new = (~is_old_t).sum(axis=1).astype(np.float64)
    x = np.log(np.maximum(n_new, 1.0) / np.maximum(n_old, 1.0))
    y = np.asarray(rr_vec[t_mask], dtype=np.float64)
    u_sub = users[t_mask]

    def _ols(xv: np.ndarray, yv: np.ndarray) -> tuple[float, float]:
        xm = float(xv.mean())
        ym = float(yv.mean())
        vx = float(((xv - xm) ** 2).sum())
        if vx <= 1e-12:
            return 0.0, ym
        slope = float(((xv - xm) * (yv - ym)).sum()) / vx
        return slope, ym - slope * xm

    slope_pt, inter_pt = _ols(x, y)

    u_to_rows: dict[str, list[int]] = {}
    for idx, uk in enumerate(u_sub):
        u_to_rows.setdefault(str(uk), []).append(idx)
    uniq_u = list(u_to_rows.keys())
    n_u = len(uniq_u)
    rng = np.random.default_rng(seed)
    slopes_b = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw_u = rng.integers(0, n_u, size=n_u)
        rows = [r for ui in draw_u.tolist() for r in u_to_rows[uniq_u[ui]]]
        r_arr = np.asarray(rows, dtype=np.int64)
        slopes_b[b], _ = _ols(x[r_arr], y[r_arr])
    lo, hi = np.percentile(slopes_b, [2.5, 97.5])

    return {
        "n": n_trap,
        "n_users": n_u,
        "log_new_over_old_mean": round(float(x.mean()), 4),
        "log_new_over_old_std": round(float(x.std()), 4),
        "slope": round(float(slope_pt), 5),
        "slope_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "intercept": round(float(inter_pt), 5),
    }


def write_and_verify_ranks_parquet(
    records: list[dict[str, Any]],
    out_path: str | Path,
    expected_sids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Writes canonical 7-column `ranks_*.parquet` and verifies row count, schema, and RR consistency."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.parquet")
    tbl = pa.Table.from_pylist(records, schema=RANKS_PARQUET_SCHEMA)
    pq.write_table(tbl, str(tmp), compression="snappy")
    tmp.replace(p)

    rt = pq.read_table(str(p))
    if rt.schema != RANKS_PARQUET_SCHEMA:
        raise AssertionError(f"Schema mismatch in {p}: {rt.schema} != {RANKS_PARQUET_SCHEMA}")
    n = rt.num_rows
    sids = rt["session_id"].to_numpy().astype(np.int64)
    rks = rt["best_positive_rank"].to_numpy().astype(np.int64)
    rrs = rt["rr"].to_numpy().astype(np.float64)
    if expected_sids is not None and not np.array_equal(sids, expected_sids):
        raise AssertionError(f"session_id mismatch in {p}")
    if bool(np.any(rks < 1)) or bool(np.any(rks > 50)):
        raise AssertionError(f"Out-of-bounds ranks in {p}: min={rks.min()}, max={rks.max()}")
    if float(np.max(np.abs(rrs - 1.0 / rks.astype(np.float64)))) > 1e-9:
        raise AssertionError(f"rr != 1/rank in {p}")
    return {
        "path": str(p),
        "bytes": int(p.stat().st_size),
        "n_rows": int(n),
        "mrr": round(float(rrs.mean()), 4),
    }
