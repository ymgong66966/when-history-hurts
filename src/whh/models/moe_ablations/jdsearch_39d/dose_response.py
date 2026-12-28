"""TRAP log(|New|/|Old|) partition-cardinality dose-response curve & compact test meta I/O."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .data import JDSplitArrays, compute_session_old_new_counts, load_jd39_npz
from .metrics import user_clustered_bootstrap_ci


def compute_trap_dose_response(
    pack: JDSplitArrays,
    n_old: np.ndarray,
    n_new: np.ndarray,
    rr_a: np.ndarray,
    rr_b: np.ndarray,
    B: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Computes log(|New|/|Old|) OLS slope + 1000x user_key bootstrap 95% CI & bucketed CIs on mixed TRAP."""
    mask = pack.trap & (n_old >= 1) & (n_new >= 1)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n_mixed_trap": 0}
    x = np.log(n_new[idx].astype(np.float64) / n_old[idx].astype(np.float64))
    ra = rr_a[idx].astype(np.float64)
    rb = rr_b[idx].astype(np.float64)
    delta = ra - rb
    users = pack.users[idx]

    def _ols_slope(xv: np.ndarray, yv: np.ndarray) -> float:
        xm = xv - float(xv.mean())
        denom = float((xm * xm).sum())
        if denom <= 1e-12:
            return 0.0
        return float((xm * (yv - float(yv.mean()))).sum() / denom)

    slope = _ols_slope(x, delta)
    intercept = float(delta.mean()) - slope * float(x.mean())

    rng = np.random.default_rng(seed)
    u_uniq, inv = np.unique(users, return_inverse=True)
    n_u = len(u_uniq)
    bs_slopes = np.empty(B, dtype=np.float64)
    if n_u == idx.size:
        for b in range(B):
            ix = rng.integers(0, n_u, size=n_u)
            bs_slopes[b] = _ols_slope(x[ix], delta[ix])
    else:
        for b in range(B):
            u_counts = np.bincount(rng.integers(0, n_u, size=n_u), minlength=n_u).astype(np.float64)
            w = u_counts[inv]
            w_sum = max(float(w.sum()), 1e-12)
            xw = float((w * x).sum() / w_sum)
            yw = float((w * delta).sum() / w_sum)
            dx = x - xw
            denom = float((w * dx * dx).sum())
            bs_slopes[b] = float((w * dx * (delta - yw)).sum() / denom) if denom > 1e-12 else 0.0

    fixed_defs = [
        ("log<3", x < 3.0),
        ("3-4", (x >= 3.0) & (x < 4.0)),
        ("4-4.7", (x >= 4.0) & (x < 4.7)),
        (">=4.7", x >= 4.7),
    ]
    fixed_buckets: dict[str, Any] = {}
    for bname, bm in fixed_defs:
        bi = np.flatnonzero(bm)
        if bi.size == 0:
            fixed_buckets[bname] = {"n": 0}
            continue
        fixed_buckets[bname] = {
            "n": int(bi.size),
            "mean_log_new_over_old": round(float(x[bi].mean()), 4),
            "arm_a_mrr": round(float(ra[bi].mean()), 4),
            "arm_b_mrr": round(float(rb[bi].mean()), 4),
            "delta_mrr": round(float(delta[bi].mean()), 4),
            "ci_95": user_clustered_bootstrap_ci(users[bi], delta[bi], B=B, seed=seed),
        }

    q25, q50, q75 = [float(np.quantile(x, q)) for q in (0.25, 0.50, 0.75)]
    quart_defs = [
        ("Q1", x <= q25),
        ("Q2", (x > q25) & (x <= q50)),
        ("Q3", (x > q50) & (x <= q75)),
        ("Q4", x > q75),
    ]
    quartile_buckets: dict[str, Any] = {}
    for qname, qm in quart_defs:
        qi = np.flatnonzero(qm)
        if qi.size == 0:
            continue
        quartile_buckets[qname] = {
            "n": int(qi.size),
            "mean_log_new_over_old": round(float(x[qi].mean()), 4),
            "arm_a_mrr": round(float(ra[qi].mean()), 4),
            "arm_b_mrr": round(float(rb[qi].mean()), 4),
            "delta_mrr": round(float(delta[qi].mean()), 4),
            "ci_95": user_clustered_bootstrap_ci(users[qi], delta[qi], B=B, seed=seed),
        }

    return {
        "n_total_trap": int(pack.trap.sum()),
        "n_mixed_trap": int(idx.size),
        "slope_vs_log_new_over_old": round(float(slope), 5),
        "slope_ci_95": [
            round(float(np.percentile(bs_slopes, 2.5)), 5),
            round(float(np.percentile(bs_slopes, 97.5)), 5),
        ],
        "intercept": round(float(intercept), 5),
        "overall_mixed_trap_delta_mrr": round(float(delta.mean()), 4),
        "overall_mixed_trap_ci_95": user_clustered_bootstrap_ci(users, delta, B=B, seed=seed),
        "buckets": fixed_buckets,
        "quartiles": quartile_buckets,
    }


def save_test_eval_meta_npz(npz_path: str | Path, out_meta_npz: str | Path) -> None:
    """Exports compact test split metadata + (n_old, n_new) (~3 MB) for fast root aggregation."""
    te = load_jd39_npz(npz_path, splits=("test",))["test"]
    n_old, n_new = compute_session_old_new_counts(te)
    out_p = Path(out_meta_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_p,
        labels=te.labels,
        offsets=te.offsets,
        lengths=te.lengths,
        sids=te.sids,
        users=te.users,
        cls=te.cls,
        trap=te.trap,
        has_purch=te.has_purch,
        cls_pur=te.cls_pur,
        trap_pur=te.trap_pur,
        v6_cls=te.v6_cls,
        rk_mp=te.rk_mp,
        rk_pop=te.rk_pop,
        rk_mp_pur=te.rk_mp_pur,
        rk_pop_pur=te.rk_pop_pur,
        n_old=n_old,
        n_new=n_new,
    )


def load_test_pack_and_counts(
    npz_path: str | Path | None,
    test_meta_npz: str | Path | None,
) -> tuple[JDSplitArrays, np.ndarray, np.ndarray]:
    if test_meta_npz and Path(test_meta_npz).exists():
        with np.load(str(test_meta_npz), allow_pickle=False) as m:
            tot = int(m["labels"].shape[0])
            te = JDSplitArrays(
                split="test",
                X=np.zeros((tot, 39), dtype=np.float32),
                base_prior=np.zeros((tot,), dtype=np.float32),
                labels=np.asarray(m["labels"], dtype=np.float32),
                offsets=np.asarray(m["offsets"], dtype=np.int64),
                lengths=np.asarray(m["lengths"], dtype=np.int32),
                sids=np.asarray(m["sids"], dtype=np.int64),
                users=np.asarray(m["users"]),
                cls=np.asarray(m["cls"]),
                trap=np.asarray(m["trap"], dtype=bool),
                has_purch=np.asarray(m["has_purch"], dtype=bool),
                cls_pur=np.asarray(m["cls_pur"]),
                trap_pur=np.asarray(m["trap_pur"], dtype=bool),
                v6_cls=np.asarray(m["v6_cls"]),
                rk_mp=np.asarray(m["rk_mp"], dtype=np.int32),
                rk_pop=np.asarray(m["rk_pop"], dtype=np.int32),
                rk_mp_pur=np.asarray(m["rk_mp_pur"], dtype=np.int32),
                rk_pop_pur=np.asarray(m["rk_pop_pur"], dtype=np.int32),
            )
            return te, np.asarray(m["n_old"], dtype=np.int32), np.asarray(m["n_new"], dtype=np.int32)
    if not npz_path:
        raise ValueError("Either --test-meta-npz or --npz must be provided")
    te = load_jd39_npz(npz_path, splits=("test",))["test"]
    n_old, n_new = compute_session_old_new_counts(te)
    return te, n_old, n_new
