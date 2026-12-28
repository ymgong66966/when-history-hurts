"""Canonical first_positive_rank evaluation, multi-metrics, 1000x user_key bootstrap CIs, & Parquet I/O."""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data import JDSplitArrays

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

SEVEN_CLASSES: tuple[str, ...] = (
    "repurchase",
    "repeat_cart_follow",
    "reclick",
    "new_in_bought",
    "new_in_clicked",
    "new_category",
    "no_history",
)

METRIC_KEYS: tuple[str, ...] = ("mrr", "ndcg5", "ndcg10", "r1", "r5", "r10")


def compute_first_positive_ranks(
    flat_scores: np.ndarray,
    labels: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Computes canonical 1-indexed `first_positive_rank` via stable argsort over pre-shuffled candidates."""
    n = int(lengths.shape[0])
    rks_all = np.empty(n, dtype=np.int32)
    rks_pur = np.zeros(n, dtype=np.int32)
    n_ties = 0
    for i in range(n):
        o = int(offsets[i])
        l = int(lengths[i])
        sc = flat_scores[o : o + l]
        y = labels[o : o + l]
        order = np.argsort(-sc, kind="stable")
        y_ord = y[order]
        pos_idx = np.flatnonzero(y_ord > 0.0)
        if pos_idx.size == 0:
            raise AssertionError(f"Session index {i} (offset={o}, len={l}) has zero label>0 candidates")
        first_pos = int(pos_idx[0])
        rks_all[i] = first_pos + 1
        top_pos_sc = sc[order[first_pos]]
        if np.any((y == 0.0) & (sc == top_pos_sc)):
            n_ties += 1
        if np.any(y >= 2.5):
            pur_idx = np.flatnonzero(y_ord >= 2.5)
            rks_pur[i] = int(pur_idx[0]) + 1
    return rks_all, rks_pur, n_ties


def compute_multi_metrics(rks: np.ndarray | Sequence[int]) -> dict[str, float]:
    r = np.asarray(rks, dtype=np.float64)
    if r.size == 0:
        return {k: 0.0 for k in METRIC_KEYS}
    return {
        "mrr": round(float(np.mean(1.0 / r)), 4),
        "ndcg5": round(float(np.mean(np.where(r <= 5, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "ndcg10": round(float(np.mean(np.where(r <= 10, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "r1": round(float(np.mean(r <= 1)), 4),
        "r5": round(float(np.mean(r <= 5)), 4),
        "r10": round(float(np.mean(r <= 10)), 4),
    }


def user_clustered_bootstrap_ci(
    users: Sequence[str] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    B: int = 1000,
    seed: int = 0,
    decimals: int = 4,
) -> list[float]:
    """1000-replicate user_key-clustered paired bootstrap 95% CI."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return [0.0, 0.0]
    usr = np.asarray(users)
    if usr.size == vals.size and len(np.unique(usr)) == vals.size:
        rng = np.random.default_rng(seed)
        n = vals.size
        bs = np.empty(B, dtype=np.float64)
        for b in range(B):
            ix = rng.integers(0, n, size=n)
            bs[b] = float(vals[ix].mean())
        return [
            round(float(np.percentile(bs, 2.5)), decimals),
            round(float(np.percentile(bs, 97.5)), decimals),
        ]

    by_user: dict[str, list[float]] = collections.defaultdict(list)
    for u, v in zip(usr, vals):
        by_user[str(u)].append(float(v))
    u_list = list(by_user.keys())
    m = np.array([np.sum(by_user[u]) for u in u_list], dtype=np.float64)
    w = np.array([len(by_user[u]) for u in u_list], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_u = len(u_list)
    bs = np.empty(B, dtype=np.float64)
    for b in range(B):
        ix = rng.integers(0, n_u, size=n_u)
        bs[b] = float(m[ix].sum() / w[ix].sum())
    return [
        round(float(np.percentile(bs, 2.5)), decimals),
        round(float(np.percentile(bs, 97.5)), decimals),
    ]


def evaluate_split_ranks(
    pack: JDSplitArrays,
    rks_all: np.ndarray,
    rks_pur: np.ndarray,
    compute_ci: bool = False,
    B: int = 1000,
    v6_cls_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluates ALL, TRAP, NON_TRAP, PURCH, PURCH_TRAP, 7 official classes, and optional v6 7-class slices."""
    rr_all = 1.0 / rks_all.astype(np.float64)
    mp_rr_all = 1.0 / pack.rk_mp.astype(np.float64)
    pop_rr_all = 1.0 / pack.rk_pop.astype(np.float64)

    def _eval_mask(mask: np.ndarray, use_purch: bool = False) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return {"n": 0, **{k: 0.0 for k in METRIC_KEYS}}
        if use_purch:
            r_sub = rks_pur[idx]
            rr_sub = 1.0 / r_sub.astype(np.float64)
            mp_sub = 1.0 / pack.rk_mp_pur[idx].astype(np.float64)
            pop_sub = 1.0 / pack.rk_pop_pur[idx].astype(np.float64)
        else:
            r_sub = rks_all[idx]
            rr_sub = rr_all[idx]
            mp_sub = mp_rr_all[idx]
            pop_sub = pop_rr_all[idx]
        u_sub = pack.users[idx]
        res: dict[str, Any] = {
            "n": int(idx.size),
            **compute_multi_metrics(r_sub),
            "mem24_pop_mrr": round(float(mp_sub.mean()), 4),
            "pop_mrr": round(float(pop_sub.mean()), 4),
            "vs_mem24_pop": round(float((rr_sub - mp_sub).mean()), 4),
            "vs_pop": round(float((rr_sub - pop_sub).mean()), 4),
        }
        if compute_ci:
            res["mrr_ci"] = user_clustered_bootstrap_ci(u_sub, rr_sub, B=B, seed=0)
            res["vs_mem24_pop_ci"] = user_clustered_bootstrap_ci(u_sub, rr_sub - mp_sub, B=B, seed=0)
            res["vs_pop_ci"] = user_clustered_bootstrap_ci(u_sub, rr_sub - pop_sub, B=B, seed=0)
        return res

    n = pack.n_sessions
    slices: dict[str, Any] = {
        "ALL": _eval_mask(np.ones(n, dtype=bool)),
        "TRAP": _eval_mask(pack.trap),
        "NON_TRAP": _eval_mask(~pack.trap),
        "PURCH": _eval_mask(pack.has_purch, use_purch=True),
        "PURCH_TRAP": _eval_mask(pack.has_purch & pack.trap_pur, use_purch=True),
    }
    for c in SEVEN_CLASSES:
        slices[c] = _eval_mask(pack.cls == c)

    if v6_cls_override is not None:
        slices["v6_7classes"] = {c: _eval_mask(v6_cls_override == c) for c in SEVEN_CLASSES}
    return slices


def aggregate_seed_slice_tables(seed_tables: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not seed_tables:
        return {}
    all_keys = [k for k in seed_tables[0].keys() if k != "v6_7classes"]
    mean_out: dict[str, Any] = {}
    std_out: dict[str, Any] = {}
    for sk in all_keys:
        n_val = int(seed_tables[0][sk]["n"])
        m_d: dict[str, Any] = {"n": n_val}
        s_d: dict[str, Any] = {"n": n_val}
        for mk in (*METRIC_KEYS, "vs_mem24_pop", "vs_pop"):
            vals = np.array([float(t[sk][mk]) for t in seed_tables], dtype=np.float64)
            m_d[mk] = round(float(vals.mean()), 4)
            s_d[mk] = round(float(vals.std(ddof=0)), 4)
        mean_out[sk] = m_d
        std_out[sk] = s_d
    if "v6_7classes" in seed_tables[0]:
        sub = aggregate_seed_slice_tables([t["v6_7classes"] for t in seed_tables])
        mean_out["v6_7classes"] = sub["mean"]
        std_out["v6_7classes"] = sub["std"]
    return {"mean": mean_out, "std": std_out}


def ensemble_flat_scores(
    flat_scores_by_seed: Sequence[np.ndarray],
    offsets: np.ndarray,
    lengths: np.ndarray,
) -> np.ndarray:
    """Within-session z-score standardized mean across seeds."""
    if not flat_scores_by_seed:
        raise ValueError("flat_scores_by_seed cannot be empty")
    n_seeds = len(flat_scores_by_seed)
    tot = int(flat_scores_by_seed[0].shape[0])
    acc = np.zeros(tot, dtype=np.float64)
    n_sess = int(lengths.shape[0])
    for s_arr in flat_scores_by_seed:
        if s_arr.shape != (tot,):
            raise ValueError(f"Mismatched flat score shape {s_arr.shape} vs ({tot},)")
        for i in range(n_sess):
            o, l = int(offsets[i]), int(lengths[i])
            seg = s_arr[o : o + l].astype(np.float64)
            mu, sd = float(seg.mean()), float(seg.std())
            acc[o : o + l] += (seg - mu) / (sd + 1e-6) if sd > 1e-12 else (seg - mu)
    return (acc / float(n_seeds)).astype(np.float32)


def paired_bootstrap_mrr_diffs(
    pack: JDSplitArrays,
    rr_a: np.ndarray,
    rr_b: np.ndarray,
    rr_pur_a: np.ndarray | None = None,
    rr_pur_b: np.ndarray | None = None,
    B: int = 1000,
) -> dict[str, Any]:
    diff_all = rr_a.astype(np.float64) - rr_b.astype(np.float64)
    n = pack.n_sessions
    masks: list[tuple[str, np.ndarray]] = [
        ("ALL", np.ones(n, dtype=bool)),
        ("TRAP", pack.trap),
        ("NON_TRAP", ~pack.trap),
        *((c, pack.cls == c) for c in SEVEN_CLASSES),
    ]
    out: dict[str, Any] = {}
    for name, m in masks:
        idx = np.flatnonzero(m)
        if idx.size == 0:
            continue
        d_sub = diff_all[idx]
        out[name] = {
            "n": int(idx.size),
            "diff_mrr": round(float(d_sub.mean()), 4),
            "ci_95": user_clustered_bootstrap_ci(pack.users[idx], d_sub, B=B, seed=0),
        }
    if rr_pur_a is not None and rr_pur_b is not None:
        idx_p = np.flatnonzero(pack.has_purch)
        if idx_p.size > 0:
            dp = rr_pur_a[idx_p].astype(np.float64) - rr_pur_b[idx_p].astype(np.float64)
            out["PURCH"] = {
                "n": int(idx_p.size),
                "diff_mrr": round(float(dp.mean()), 4),
                "ci_95": user_clustered_bootstrap_ci(pack.users[idx_p], dp, B=B, seed=0),
            }
    return out


def write_ranks_parquet(pack: JDSplitArrays, rks_all: np.ndarray, out_path: str | Path) -> dict[str, Any]:
    n = pack.n_sessions
    if rks_all.shape != (n,) or np.any(rks_all < 1):
        raise AssertionError(f"Invalid rks_all shape={rks_all.shape}")
    rr = 1.0 / rks_all.astype(np.float64)
    table = pa.Table.from_arrays(
        [
            pa.array(pack.sids.astype(np.int64), type=pa.int64()),
            pa.array([str(u) for u in pack.users], type=pa.string()),
            pa.array(rks_all.astype(np.int64), type=pa.int64()),
            pa.array(np.zeros(n, dtype=bool), type=pa.bool_()),
            pa.array(rr, type=pa.float64()),
            pa.array([str(c) for c in pack.cls], type=pa.string()),
            pa.array(pack.trap.astype(bool), type=pa.bool_()),
        ],
        schema=RANKS_PARQUET_SCHEMA,
    )
    pq.write_table(table, str(out_path), compression="snappy")
    return verify_ranks_parquet(out_path, pack.sids)


def verify_ranks_parquet(parquet_path: str | Path, expected_sids: np.ndarray) -> dict[str, Any]:
    t = pq.read_table(str(parquet_path))
    if t.schema != RANKS_PARQUET_SCHEMA:
        raise AssertionError(f"Schema mismatch in {parquet_path}: {t.schema}")
    if not np.array_equal(t.column("session_id").to_numpy(), expected_sids.astype(np.int64)):
        raise AssertionError(f"session_id ordering mismatch in {parquet_path}")
    if bool(np.any(t.column("missing").to_numpy())):
        raise AssertionError(f"Found missing=True in {parquet_path}")
    rks = t.column("best_positive_rank").to_numpy()
    rr = t.column("rr").to_numpy()
    if np.any(rks < 1) or not np.allclose(rr, 1.0 / rks.astype(np.float64), atol=1e-12):
        raise AssertionError(f"Invalid rank/rr consistency in {parquet_path}")
    return {"path": str(parquet_path), "num_rows": int(t.num_rows), "mrr": round(float(rr.mean()), 4)}
