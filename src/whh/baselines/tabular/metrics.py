"""Multi-metric evaluation, user-clustered paired bootstrap CIs, ensembling, and ranks.parquet I/O."""
from __future__ import annotations

import collections
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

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

CANONICAL_SLICES: tuple[str, ...] = (
    "ALL",
    "TRAP",
    "new_category",
    "new_in_bought_category",
    "new_in_clicked_category",
    "no_history",
    "reclick",
    "repurchase",
)


def rank_of_gold(scores: np.ndarray, gold_idx: int) -> tuple[int, bool]:
    """Compute 1-indexed rank of gold_idx.

    Since candidates are already shuffled deterministically via Random(f'v7-{sid}'),
    any exact float ties are broken uniformly without optimistic rank-1 bias by
    counting strict `sc > sc[gold_idx]` plus `sc == sc[gold_idx]` at indices `< gold_idx`.
    When all candidate scores are distinct, this is 100% identical to `1 + sum(sc > sc[gold_idx])`.
    """
    sc = np.asarray(scores, dtype=np.float64)
    g_sc = sc[gold_idx]
    strictly_greater = int(np.sum(sc > g_sc))
    ties_other = int(np.sum(sc == g_sc)) - 1
    had_tie = ties_other > 0
    if had_tie:
        ties_before = int(np.sum(sc[:gold_idx] == g_sc))
        return 1 + strictly_greater + ties_before, True
    return 1 + strictly_greater, False


def compute_multi_metrics(rks: list[int] | np.ndarray) -> dict[str, float]:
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


def user_clustered_bootstrap_ci(
    pairs: list[tuple[str, float]],
    B: int = 1000,
    seed: int = 0,
) -> list[float]:
    """Exact 1000-rep user-clustered paired bootstrap 95% CI matching run_v7_rich.py boot()."""
    if not pairs:
        return [0.0, 0.0]
    by_user: dict[str, list[float]] = collections.defaultdict(list)
    for u, x in pairs:
        by_user[u].append(float(x))
    users = list(by_user)
    rng = np.random.default_rng(seed)
    m = np.array([np.sum(by_user[u]) for u in users], dtype=np.float64)
    w = np.array([len(by_user[u]) for u in users], dtype=np.float64)
    bs = [
        float(m[ix].sum() / w[ix].sum())
        for ix in (rng.integers(0, len(users), len(users)) for _ in range(B))
    ]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def summarize_rank_records(
    records: list[dict[str, Any]],
    compute_ci: bool = False,
    v7_alwayson_rr_by_sid: dict[int, float] | None = None,
) -> dict[str, dict[str, Any]]:
    slice_preds: list[tuple[str, Any]] = [
        ("ALL", lambda p: True),
        ("TRAP", lambda p: bool(p["trap"])),
        ("new_category", lambda p: p["cls"] == "new_category"),
        ("new_in_bought_category", lambda p: p["cls"] == "new_in_bought_category"),
        ("new_in_clicked_category", lambda p: p["cls"] == "new_in_clicked_category"),
        ("no_history", lambda p: p["cls"] == "no_history"),
        ("reclick", lambda p: p["cls"] == "reclick"),
        ("repurchase", lambda p: p["cls"] == "repurchase"),
    ]
    out: dict[str, dict[str, Any]] = {}
    for sn, pred in slice_preds:
        ps = [p for p in records if pred(p)]
        if not ps:
            continue
        rks = [int(p["best_positive_rank"]) for p in ps]
        d: dict[str, Any] = {"n": len(ps), **compute_multi_metrics(rks)}
        mp_mrr = round(float(np.mean([float(p["mp_rr"]) for p in ps])), 4)
        d["mem_pop_mrr"] = mp_mrr
        d["vs_mem_pop"] = round(float(np.mean([float(p["rr"]) - float(p["mp_rr"]) for p in ps])), 4)
        if compute_ci:
            d["vs_mem_pop_ci"] = user_clustered_bootstrap_ci(
                [(str(p["user_key"]), float(p["rr"]) - float(p["mp_rr"])) for p in ps]
            )
            if v7_alwayson_rr_by_sid is not None:
                v7_diffs = [
                    (str(p["user_key"]), float(p["rr"]) - float(v7_alwayson_rr_by_sid[int(p["session_id"])]))
                    for p in ps
                ]
                d["v7_alwayson_mrr"] = round(
                    float(np.mean([float(v7_alwayson_rr_by_sid[int(p["session_id"])]) for p in ps])), 4
                )
                d["vs_v7_alwayson"] = round(float(np.mean([x for _, x in v7_diffs])), 4)
                d["vs_v7_alwayson_ci"] = user_clustered_bootstrap_ci(v7_diffs)
        out[sn] = d
    return out


def evaluate_scores_on_rows(
    rows: list[dict[str, Any]],
    scores_per_row: list[np.ndarray],
    compute_ci: bool = False,
    v7_alwayson_rr_by_sid: dict[int, float] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], int]:
    if len(rows) != len(scores_per_row):
        raise ValueError(f"rows len {len(rows)} != scores len {len(scores_per_row)}")
    records: list[dict[str, Any]] = []
    n_ties = 0
    for r, sc in zip(rows, scores_per_row):
        expected_n = int(r["n_cands"]) if "n_cands" in r else int(r["x37"].shape[0])
        if len(sc) != expected_n:
            raise ValueError(f"Score len {len(sc)} != candidate len {expected_n} for sid={r['sid']}")
        rk, had_tie = rank_of_gold(sc, int(r["gold_idx"]))
        if had_tie:
            n_ties += 1
        mp_rk = int(r["rk_mp_full"])
        records.append(
            dict(
                session_id=int(r["sid"]),
                user_key=str(r["user"]),
                best_positive_rank=int(rk),
                missing=False,
                rr=1.0 / float(rk),
                cls=str(r["cls"]),
                trap=bool(r["trap"]),
                mp_rk=mp_rk,
                mp_rr=1.0 / float(mp_rk),
            )
        )
    summary = summarize_rank_records(
        records,
        compute_ci=compute_ci,
        v7_alwayson_rr_by_sid=v7_alwayson_rr_by_sid,
    )
    return summary, records, n_ties


def pack_flat_scores(scores_per_row: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array([len(s) for s in scores_per_row], dtype=np.int32)
    flat = np.concatenate([np.asarray(s, dtype=np.float32) for s in scores_per_row], axis=0)
    return flat, lengths


def unpack_flat_scores(flat: np.ndarray, lengths: np.ndarray) -> list[np.ndarray]:
    offsets = np.cumsum(lengths[:-1])
    return [np.asarray(arr, dtype=np.float32) for arr in np.split(flat, offsets)]


def ensemble_seed_scores(scores_by_seed: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Within-session z-score standardized mean across seeds (shift & scale invariant)."""
    if not scores_by_seed:
        raise ValueError("scores_by_seed cannot be empty")
    n_seeds = len(scores_by_seed)
    n_rows = len(scores_by_seed[0])
    for s_list in scores_by_seed:
        if len(s_list) != n_rows:
            raise ValueError("All seeds must have identical session count")
    ens: list[np.ndarray] = []
    for i in range(n_rows):
        acc = None
        for k in range(n_seeds):
            sc = np.asarray(scores_by_seed[k][i], dtype=np.float64)
            std = float(sc.std())
            sc_norm = (sc - float(sc.mean())) / (std + 1e-6) if std > 1e-12 else (sc - float(sc.mean()))
            acc = sc_norm if acc is None else (acc + sc_norm)
        ens.append((acc / float(n_seeds)).astype(np.float32))
    return ens


def write_ranks_parquet(
    records: list[dict[str, Any]],
    out_path: str,
    expected_sids: list[int] | None = None,
) -> None:
    if expected_sids is not None:
        got_sids = [int(r["session_id"]) for r in records]
        if got_sids != expected_sids:
            raise AssertionError(
                f"Session ID ordering mismatch when writing {out_path}: "
                f"len={len(got_sids)} vs expected={len(expected_sids)}"
            )
    arrays = [
        pa.array([int(r["session_id"]) for r in records], type=pa.int64()),
        pa.array([str(r["user_key"]) for r in records], type=pa.string()),
        pa.array([int(r["best_positive_rank"]) for r in records], type=pa.int64()),
        pa.array([bool(r["missing"]) for r in records], type=pa.bool_()),
        pa.array([float(r["rr"]) for r in records], type=pa.float64()),
        pa.array([str(r["cls"]) for r in records], type=pa.string()),
        pa.array([bool(r["trap"]) for r in records], type=pa.bool_()),
    ]
    table = pa.Table.from_arrays(arrays, schema=RANKS_PARQUET_SCHEMA)
    pq.write_table(table, out_path, compression="snappy")


def verify_ranks_parquet(
    parquet_path: str,
    expected_sids: list[int],
) -> dict[str, Any]:
    t = pq.read_table(parquet_path)
    if t.schema != RANKS_PARQUET_SCHEMA:
        raise AssertionError(f"Schema mismatch in {parquet_path}: got {t.schema}, expected {RANKS_PARQUET_SCHEMA}")
    if t.num_rows != len(expected_sids):
        raise AssertionError(f"Row count mismatch in {parquet_path}: {t.num_rows} != {len(expected_sids)}")
    sids = t.column("session_id").to_pylist()
    if sids != expected_sids:
        raise AssertionError(f"session_id ordering mismatch in {parquet_path}")
    missing = t.column("missing").to_pylist()
    if any(missing):
        raise AssertionError(f"Found missing=True rows in {parquet_path}")
    rks = np.asarray(t.column("best_positive_rank").to_numpy(), dtype=np.int64)
    if np.any(rks < 1):
        raise AssertionError(f"Invalid rank < 1 in {parquet_path}")
    rrs = np.asarray(t.column("rr").to_numpy(), dtype=np.float64)
    if not np.allclose(rrs, 1.0 / rks, atol=1e-12):
        raise AssertionError(f"rr != 1.0 / best_positive_rank in {parquet_path}")
    return dict(path=parquet_path, num_rows=t.num_rows, mrr=round(float(rrs.mean()), 4))
