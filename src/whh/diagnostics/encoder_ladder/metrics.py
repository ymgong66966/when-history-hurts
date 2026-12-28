"""Locked dev5000 canonical evaluation metrics (`first_positive_rank`), 1,000x user_key bootstrap CIs, and Parquet I/O."""
from __future__ import annotations

import collections
import os
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ALL_SLICES: tuple[str, ...] = (
    "ALL",
    "TRAP",
    "repurchase",
    "reclick",
    "new_category",
    "new_in_bought_category",
    "new_in_clicked_category",
    "no_history",
)

RANKS_ARROW_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("best_positive_rank", pa.int64()),
        ("missing", pa.bool_()),
        ("rr", pa.float64()),
        ("cls", pa.string()),
        ("trap", pa.bool_()),
        ("p_repeat_gate", pa.float32()),
        ("mp_rk", pa.int64()),
        ("pb_rk", pa.int64()),
    ]
)


def cgroup_mem_gb() -> float:
    """Reads current container cgroup memory usage in GiB (cgroups v2 and v1 compatible)."""
    for p in (
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
    ):
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    return round(int(fh.read().strip()) / (1024 ** 3), 2)
            except Exception:
                pass
    return -1.0


def first_positive_rank_from_scores(scores: np.ndarray, gold_idx: int, tie_break_position: bool = False) -> int:
    """Canonical 1-indexed first_positive_rank on single canonical `gold_idx` (`1 + sum(sc > sc[gold_idx])`)."""
    sc = np.asarray(scores, dtype=np.float64)
    if sc.ndim != 1 or not (0 <= int(gold_idx) < sc.shape[0]):
        raise ValueError(f"Invalid scores shape {sc.shape} or gold_idx {gold_idx}")
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite candidate scores passed to first_positive_rank_from_scores")
    g_idx = int(gold_idx)
    g_sc = float(sc[g_idx])
    strictly_greater = int(np.sum(sc > g_sc))
    if tie_break_position:
        ties_other = int(np.sum(sc == g_sc)) - 1
        if ties_other > 0:
            ties_before = int(np.sum(sc[:g_idx] == g_sc))
            return int(1 + strictly_greater + ties_before)
    return int(1 + strictly_greater)


def compute_multi_metrics(ranks: list[int] | np.ndarray) -> dict[str, float]:
    """Computes MRR, exact MRR (6 decimals), NDCG@5/10, and Recall@1/3/5/10."""
    r = np.asarray(ranks, dtype=np.float64)
    if r.size == 0:
        return {
            "mrr": 0.0,
            "mrr_exact": 0.0,
            "ndcg5": 0.0,
            "ndcg10": 0.0,
            "r1": 0.0,
            "r3": 0.0,
            "r5": 0.0,
            "r10": 0.0,
        }
    if np.any(r < 1):
        raise ValueError("Ranks must be >= 1")
    rr = 1.0 / r
    return {
        "mrr": round(float(np.mean(rr)), 4),
        "mrr_exact": round(float(np.mean(rr)), 6),
        "ndcg5": round(float(np.mean(np.where(r <= 5, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "ndcg10": round(float(np.mean(np.where(r <= 10, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "r1": round(float(np.mean(r <= 1)), 4),
        "r3": round(float(np.mean(r <= 3)), 4),
        "r5": round(float(np.mean(r <= 5)), 4),
        "r10": round(float(np.mean(r <= 10)), 4),
    }


def paired_user_bootstrap_ci(
    pairs: list[tuple[str, float]],
    n_boot: int = 1000,
    seed: int = 0,
) -> list[float]:
    """1,000x user_key-clustered bootstrap 95% CI."""
    if not pairs:
        return [0.0, 0.0]
    by_u: dict[str, list[float]] = collections.defaultdict(list)
    for u, x in pairs:
        by_u[str(u)].append(float(x))
    us = list(by_u.keys())
    sums = np.array([np.sum(by_u[u]) for u in us], dtype=np.float64)
    counts = np.array([len(by_u[u]) for u in us], dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_u = len(us)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def compute_paired_diff_summary(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Computes paired MRR difference (A - B) and 1,000x user_key bootstrap 95% CI across all slices."""
    if len(records_a) != len(records_b):
        raise ValueError(f"Record length mismatch: {len(records_a)} vs {len(records_b)}")
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        pairs: list[tuple[str, float]] = []
        for ra, rb in zip(records_a, records_b):
            if int(ra["session_id"]) != int(rb["session_id"]):
                raise AssertionError(f"Session alignment mismatch: {ra['session_id']} != {rb['session_id']}")
            take = True if sn == "ALL" else (bool(ra["trap"]) if sn == "TRAP" else (str(ra["cls"]) == sn))
            if take:
                pairs.append((str(ra["user_key"]), float(ra["rr"]) - float(rb["rr"])))
        if not pairs:
            continue
        diffs = [d for _, d in pairs]
        out[sn] = {
            "n": len(pairs),
            "diff_mrr": round(float(np.mean(diffs)), 4),
            "diff_mrr_exact": round(float(np.mean(diffs)), 6),
            "ci_95": paired_user_bootstrap_ci(pairs, n_boot=n_boot, seed=seed),
        }
    return out


def summarize_dev5000_records(
    records: list[dict[str, Any]],
    compute_ci: bool = True,
    verify_anchors: bool = True,
) -> dict[str, dict[str, Any]]:
    """Summarizes locked dev5000 records across ALL, TRAP, and 6 behavioral target classes."""
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        if sn == "ALL":
            ps = records
        elif sn == "TRAP":
            ps = [p for p in records if bool(p["trap"])]
        else:
            ps = [p for p in records if p["cls"] == sn]
        if not ps:
            continue

        rks = np.array([int(p["rk"]) for p in ps], dtype=np.int64)
        rrs = 1.0 / rks.astype(np.float64)
        mp_rrs = np.array([float(p["mp_rr"]) for p in ps], dtype=np.float64)
        pb_rrs = np.array([float(p["pb_rr"]) for p in ps], dtype=np.float64)
        gates = np.array([float(p.get("p_repeat_gate", 0.0)) for p in ps], dtype=np.float64)
        mixed = np.array([bool(p.get("is_mixed", False)) for p in ps], dtype=bool)

        d: dict[str, Any] = {
            "n": len(ps),
            **compute_multi_metrics(rks),
            "mem_pop_mrr": round(float(np.mean(mp_rrs)), 4),
            "pop_bm25_mrr": round(float(np.mean(pb_rrs)), 4),
        }
        d["vs_mem_pop"] = round(d["mrr"] - d["mem_pop_mrr"], 4)
        d["vs_pop_bm25"] = round(d["mrr"] - d["pop_bm25_mrr"], 4)
        if compute_ci:
            d["mrr_ci"] = paired_user_bootstrap_ci([(str(p["user_key"]), float(rr)) for p, rr in zip(ps, rrs)])
            d["vs_mem_pop_ci"] = paired_user_bootstrap_ci(
                [(str(p["user_key"]), float(rr - mp_rr)) for p, rr, mp_rr in zip(ps, rrs, mp_rrs)]
            )
        d["mean_p_repeat_gate"] = round(float(np.mean(gates)), 4)
        d["frac_mixed_session"] = round(float(np.mean(mixed)), 4)
        d["mean_p_repeat_gate_when_mixed"] = round(float(np.mean(gates[mixed])), 4) if np.any(mixed) else 0.0
        out[sn] = d

    if verify_anchors and len(records) == 5000:
        all_mp = out["ALL"]["mem_pop_mrr"]
        all_pb = out["ALL"]["pop_bm25_mrr"]
        nh_mp = out["no_history"]["mem_pop_mrr"]
        if abs(all_mp - 0.3424) > 1e-4:
            raise AssertionError(f"Canonical dev5000 ALL mem_pop_mrr drift: expected 0.3424, got {all_mp}")
        if abs(all_pb - 0.3197) > 1e-4:
            raise AssertionError(f"Canonical dev5000 ALL pop_bm25_mrr drift: expected 0.3197, got {all_pb}")
        if abs(nh_mp - 0.3173) > 1e-4:
            raise AssertionError(f"Canonical dev5000 no_history mem_pop_mrr drift: expected 0.3173, got {nh_mp}")
    return out


def write_dev5000_ranks_parquet(
    records: list[dict[str, Any]],
    path: str,
    expected_sids: list[int] | None = None,
) -> pa.Table:
    """Writes strictly schema-validated dev5000_ranks.parquet using canonical first_positive_rank."""
    arrays = [
        pa.array([int(r["session_id"]) for r in records], type=pa.int64()),
        pa.array([str(r["user_key"]) for r in records], type=pa.string()),
        pa.array([int(r["rk"]) for r in records], type=pa.int64()),
        pa.array([False for _ in records], type=pa.bool_()),
        pa.array([float(r["rr"]) for r in records], type=pa.float64()),
        pa.array([str(r["cls"]) for r in records], type=pa.string()),
        pa.array([bool(r["trap"]) for r in records], type=pa.bool_()),
        pa.array([np.float32(r.get("p_repeat_gate", 0.0)) for r in records], type=pa.float32()),
        pa.array([int(r["mp_rk"]) for r in records], type=pa.int64()),
        pa.array([int(r["pb_rk"]) for r in records], type=pa.int64()),
    ]
    tbl = pa.Table.from_arrays(arrays, schema=RANKS_ARROW_SCHEMA)
    if expected_sids is not None:
        sids = tbl["session_id"].to_pylist()
        if sids != expected_sids:
            raise AssertionError(f"dev5000 session_id mismatch when writing {path}")
    pq.write_table(tbl, path, compression="zstd")
    return tbl


def aggregate_3seed_summaries(seed_summaries: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Computes 3-seed mean +/- std across seeds for every slice and metric."""
    metric_keys = (
        "mrr",
        "mrr_exact",
        "ndcg5",
        "ndcg10",
        "r1",
        "r3",
        "r5",
        "r10",
        "vs_mem_pop",
        "vs_pop_bm25",
        "mean_p_repeat_gate",
        "mean_p_repeat_gate_when_mixed",
    )
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        if not all(sn in sm for sm in seed_summaries):
            continue
        base = seed_summaries[0][sn]
        row: dict[str, Any] = {
            "n": base["n"],
            "mem_pop_mrr": base["mem_pop_mrr"],
            "pop_bm25_mrr": base["pop_bm25_mrr"],
        }
        for mk in metric_keys:
            if all(mk in sm[sn] for sm in seed_summaries):
                vals = np.array([float(sm[sn][mk]) for sm in seed_summaries], dtype=np.float64)
                prec = 6 if mk == "mrr_exact" else 4
                row[f"{mk}_mean"] = round(float(np.mean(vals)), prec)
                row[f"{mk}_std"] = round(float(np.std(vals, ddof=0)), prec)
                if len(vals) > 1:
                    row[f"{mk}_sample_std"] = round(float(np.std(vals, ddof=1)), prec)
        out[sn] = row
    return out


def build_records_from_flat_scores(
    session_ids: np.ndarray,
    user_keys: list[str],
    cls_list: list[str],
    trap: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    mp_rk: np.ndarray,
    pb_rk: np.ndarray,
    flat_scores: np.ndarray,
    gate_probs: np.ndarray | None = None,
    is_mixed: np.ndarray | None = None,
    verify_log_prob_sum: bool = False,
    tie_break_position: bool = False,
) -> list[dict[str, Any]]:
    """Reconstructs per-session evaluation records strictly using canonical `first_positive_rank`."""
    records: list[dict[str, Any]] = []
    n = len(session_ids)
    for i in range(n):
        cs = int(cand_indptr[i])
        ce = int(cand_indptr[i + 1])
        sc = flat_scores[cs:ce]
        if verify_log_prob_sum:
            p_sum = float(np.exp(sc.astype(np.float64)).sum())
            if abs(p_sum - 1.0) > 1e-3:
                raise AssertionError(f"Global softmax probability sum drift on sid={session_ids[i]}: {p_sum}")
        rk = first_positive_rank_from_scores(sc, int(gold_idx[i]), tie_break_position=tie_break_position)
        m_rk = int(mp_rk[i])
        p_rk = int(pb_rk[i])
        records.append(
            {
                "session_id": int(session_ids[i]),
                "user_key": str(user_keys[i]),
                "cls": str(cls_list[i]),
                "trap": bool(trap[i]),
                "rk": rk,
                "rr": 1.0 / float(rk),
                "mp_rk": m_rk,
                "mp_rr": 1.0 / float(m_rk),
                "pb_rk": p_rk,
                "pb_rr": 1.0 / float(p_rk),
                "p_repeat_gate": float(gate_probs[i]) if gate_probs is not None else 0.0,
                "is_mixed": bool(is_mixed[i]) if is_mixed is not None else False,
            }
        )
    return records
