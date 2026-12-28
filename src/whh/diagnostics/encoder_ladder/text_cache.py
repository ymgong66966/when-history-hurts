"""Zero-leakage text bank & <T history CSR extractor + causal 7d/8d feature builders for Jina & Qwen3."""
from __future__ import annotations

import argparse
import bisect
import collections
import datetime
import json
import pickle
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import TEST_CUT, TRAIN_CUT
from .data_cache import (
    CleanCSRSplit,
    _SafeCoreUnpickler,
    _sanitize_raw_split,
    compute_dense_sim_features_7d,
    compute_train_matrix_zscore,
)
from .metrics import cgroup_mem_gb
from .paths import iter_parquet_batches_safe
from whh import config as whh_config


@dataclass
class CausalHistoryItemsCSR:
    """Compact CSR storing up to 20 most-recent unique `< T` prior purchases and clicks per session."""

    session_ids: np.ndarray
    buy_indptr: np.ndarray
    buy_local_item: np.ndarray
    buy_raw_key: np.ndarray
    clk_indptr: np.ndarray
    clk_local_item: np.ndarray


def _extract_split_history_csr(
    split: CleanCSRSplit,
    item_to_local: dict[int, int],
    ses_time_by_sid: dict[int, int],
    ue_by_user: dict[str, list[tuple[int, int, int, int]]],
) -> CausalHistoryItemsCSR:
    n = len(split)
    buy_indptr = np.zeros(n + 1, dtype=np.int64)
    clk_indptr = np.zeros(n + 1, dtype=np.int64)
    buy_lids_all: list[int] = []
    buy_raw_all: list[int] = []
    clk_lids_all: list[int] = []

    for row_i, sid_v in enumerate(split.session_ids.tolist()):
        sid = int(sid_v)
        u = split.user_keys[row_i]
        T = ses_time_by_sid[sid]
        hu = ue_by_user.get(u, [])
        end_i = bisect.bisect_left(hu, (T, -1, -1, -1))
        prior = [ev for ev in hu[:end_i] if ev[1] != sid]
        n_p = len(prior)
        if n_p > 0 and prior[-1][0] >= T:
            raise AssertionError(f"Causal history violation on sid={sid}: ev_t={prior[-1][0]} >= T={T}")

        hbuy_lids: list[int] = []
        hbuy_raw: list[int] = []
        hclk_lids: list[int] = []
        seen: set[int] = set()
        for _, _, ty_id, k in reversed(prior[max(0, n_p - 80) :]):
            if k in seen:
                continue
            seen.add(k)
            lid_k = item_to_local.get(k, 0)
            if lid_k > 0:
                if ty_id == 2 and len(hbuy_lids) < 20:
                    hbuy_lids.append(lid_k)
                    hbuy_raw.append(k)
                elif ty_id != 2 and len(hclk_lids) < 20:
                    hclk_lids.append(lid_k)

        buy_lids_all.extend(hbuy_lids)
        buy_raw_all.extend(hbuy_raw)
        clk_lids_all.extend(hclk_lids)
        buy_indptr[row_i + 1] = len(buy_lids_all)
        clk_indptr[row_i + 1] = len(clk_lids_all)

    return CausalHistoryItemsCSR(
        session_ids=split.session_ids.copy(),
        buy_indptr=buy_indptr,
        buy_local_item=np.array(buy_lids_all, dtype=np.int32),
        buy_raw_key=np.array(buy_raw_all, dtype=np.int64),
        clk_indptr=clk_indptr,
        clk_local_item=np.array(clk_lids_all, dtype=np.int32),
    )


def build_shared_text_cache(
    ks_dir: str | Path,
    splits_core_pkl_path: str | Path,
    dev_split_json_path: str | Path,
    out_dir: str | Path,
    log_fn=print,
) -> dict[str, Any]:
    """Extracts 1-indexed `item_titles` [N_items+1], `query_texts` [N_queries], and `< T` history CSRs
    with 100% `query_bank_idx` parity and ZERO touch of `test` (19,790), `dev_holdout` (15,738), or `product_key`.
    """
    t0 = time.time()
    ks_p = Path(ks_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    dev_splits = json.loads(Path(dev_split_json_path).read_text(encoding="utf-8"))
    locked_dev5000 = [int(x) for x in dev_splits["dev5000"]]
    dev_holdout_set = {int(x) for x in dev_splits["dev_holdout"]}
    assert len(locked_dev5000) == 5000 and len(dev_holdout_set) == 15738

    with open(splits_core_pkl_path, "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    train_split = _sanitize_raw_split(raw_core["train"])
    dev_split = _sanitize_raw_split(raw_core["dev5000"])
    item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    del raw_core

    assert dev_split.session_ids.tolist() == locked_dev5000
    target_sids = set(train_split.session_ids.tolist()) | set(dev_split.session_ids.tolist())
    assert target_sids.isdisjoint(dev_holdout_set), "FATAL: dev_holdout leaked into target_sids!"

    n_items = len(item_raw_key) - 1
    item_to_local = {int(ik): lid for lid, ik in enumerate(item_raw_key[1:].tolist(), start=1)}
    needed_users = set(train_split.user_keys) | set(dev_split.user_keys)

    log_fn(f"[text-cache] 1/4 Scanning sessions.parquet for {len(target_sids):,} permitted sessions...")
    ses_q_t: dict[int, tuple[int, str]] = {}
    for batch in iter_parquet_batches_safe(
        ks_p / "sessions.parquet",
        columns=["session_id", "time_index", "query"],
        batch_size=500_000,
    ):
        sids_col = batch.column("session_id").to_pylist()
        keep_idx = [i for i, s in enumerate(sids_col) if int(s) in target_sids]
        for idx_l in keep_idx:
            sid = int(sids_col[idx_l])
            t_v = int(batch.column("time_index")[idx_l].as_py())
            q_v = str(batch.column("query")[idx_l].as_py() or "")
            ses_q_t[sid] = (t_v, q_v)

    max_tr_t = max(ses_q_t[int(s)][0] for s in train_split.session_ids.tolist())
    min_dv_t = min(ses_q_t[int(s)][0] for s in dev_split.session_ids.tolist())
    max_dv_t = max(ses_q_t[int(s)][0] for s in dev_split.session_ids.tolist())
    assert max_tr_t < TRAIN_CUT <= min_dv_t and max_dv_t < TEST_CUT

    log_fn("[text-cache] 2/4 Reconstructing exact 1-indexed query bank & verifying 100% parity...")
    hist_q_target: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
    for batch in iter_parquet_batches_safe(
        ks_p / "history.parquet",
        columns=["session_id", "event_rank", "type", "time_index", "query"],
        batch_size=2_000_000,
    ):
        for s_r, er_r, ty_r, t_r, q_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("event_rank").to_pylist(),
            batch.column("type").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("query").to_pylist(),
        ):
            if ty_r == "query" and er_r is not None and int(er_r) < 40 and q_r:
                si = int(s_r)
                if si in target_sids and len(hist_q_target[si]) < 10:
                    hist_q_target[si].append((int(t_r), str(q_r)))

    unique_q_strings: dict[str, int] = {"": 0}
    for sid in target_sids:
        T_s, q_s = ses_q_t[sid]
        if q_s and q_s not in unique_q_strings:
            unique_q_strings[q_s] = len(unique_q_strings)
        for qt, qs in hist_q_target.get(sid, []):
            if qt < T_s and qs not in unique_q_strings:
                unique_q_strings[qs] = len(unique_q_strings)
    del hist_q_target

    n_queries = len(unique_q_strings)
    query_texts = [""] * n_queries
    for qs, qid in unique_q_strings.items():
        query_texts[qid] = qs
    for sp in (train_split, dev_split):
        for r_i, sid_v in enumerate(sp.session_ids.tolist()):
            _, q_s = ses_q_t[int(sid_v)]
            if unique_q_strings.get(q_s, 0) != int(sp.query_bank_idx[r_i]):
                raise AssertionError(f"query_bank_idx parity mismatch on {sp.name} sid={sid_v}")

    log_fn(f"[text-cache] 3/4 Streaming items.parquet (NO product_key!) for {n_items:,} item titles...")
    item_titles = [""] * (n_items + 1)
    for batch in iter_parquet_batches_safe(
        ks_p / "items.parquet",
        columns=["item_key", "title"],
        batch_size=1_000_000,
    ):
        for ik_r, ti_r in zip(batch.column("item_key").to_pylist(), batch.column("title").to_pylist()):
            lid = item_to_local.get(int(ik_r))
            if lid is not None:
                item_titles[lid] = " ".join((ti_r or "").split())

    log_fn("[text-cache] 4/4 Building <T causal history item CSRs from user_events.parquet...")
    ue_by_user: dict[str, list[tuple[int, int, int, int]]] = collections.defaultdict(list)
    for batch in iter_parquet_batches_safe(
        ks_p / "user_events.parquet",
        columns=["user_key", "session_id", "time_index", "type", "item_key"],
        batch_size=1_000_000,
    ):
        for u_r, esid_r, t_r, ty_r, ik_r in zip(
            batch.column("user_key").to_pylist(),
            batch.column("session_id").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("type").to_pylist(),
            batch.column("item_key").to_pylist(),
        ):
            if u_r in needed_users and ik_r is not None:
                ue_by_user[str(u_r)].append((int(t_r), int(esid_r), 2 if ty_r == "purchase" else 1, int(ik_r)))
    for u in ue_by_user:
        ue_by_user[u].sort(key=lambda x: x[0])

    ses_time_by_sid = {sid: t_v for sid, (t_v, _) in ses_q_t.items()}
    tr_hist_csr = _extract_split_history_csr(train_split, item_to_local, ses_time_by_sid, ue_by_user)
    dv_hist_csr = _extract_split_history_csr(dev_split, item_to_local, ses_time_by_sid, ue_by_user)

    with open(out_p / "text_banks.pkl", "wb") as fh:
        pickle.dump(
            {"item_titles": item_titles, "query_texts": query_texts, "item_raw_key": item_raw_key},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    np.savez_compressed(
        out_p / "causal_history_items.npz",
        train_session_ids=tr_hist_csr.session_ids,
        train_buy_indptr=tr_hist_csr.buy_indptr,
        train_buy_local_item=tr_hist_csr.buy_local_item,
        train_buy_raw_key=tr_hist_csr.buy_raw_key,
        train_clk_indptr=tr_hist_csr.clk_indptr,
        train_clk_local_item=tr_hist_csr.clk_local_item,
        dev_session_ids=dv_hist_csr.session_ids,
        dev_buy_indptr=dv_hist_csr.buy_indptr,
        dev_buy_local_item=dv_hist_csr.buy_local_item,
        dev_buy_raw_key=dv_hist_csr.buy_raw_key,
        dev_clk_indptr=dv_hist_csr.clk_indptr,
        dev_clk_local_item=dv_hist_csr.clk_local_item,
    )
    meta = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "n_items": n_items,
        "n_queries": n_queries,
        "nonempty_item_title_rate": round(float(sum(1 for s in item_titles[1:] if s)) / max(1, n_items), 5),
        "nonempty_query_rate": round(float(sum(1 for s in query_texts[1:] if s)) / max(1, n_queries - 1), 5),
        "hard_locks": {
            "test_19790_touched": False,
            "dev_holdout_15738_touched": False,
            "product_key_used": False,
            "query_bank_idx_100pct_parity": True,
        },
        "cgroup_mem_gb": cgroup_mem_gb(),
    }
    (out_p / "text_cache_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log_fn(f"[text-cache] Done in {meta['elapsed_sec']}s: items={n_items:,}, queries={n_queries:,}")
    return meta


def compute_split_dense7_from_banks(
    split: CleanCSRSplit,
    item_raw_key: np.ndarray,
    item_emb: np.ndarray,
    query_emb: np.ndarray,
    hist_csr: CausalHistoryItemsCSR,
) -> np.ndarray:
    """Computes `[C_tot, 7]` float16 strictly causal dense cosine features from L2-normalized banks."""
    if not np.array_equal(split.session_ids, hist_csr.session_ids):
        raise AssertionError(f"Session alignment mismatch on {split.name}")
    c_tot = int(split.cand_indptr[-1])
    out = np.zeros((c_tot, 7), dtype=np.float16)
    for row_i in range(len(split)):
        cs = int(split.cand_indptr[row_i])
        ce = int(split.cand_indptr[row_i + 1])
        c_lids = split.cand_local_item[cs:ce]
        c_raw = item_raw_key[c_lids]
        x37_seg = split.cand_x37[cs:ce]
        is_old = (x37_seg[:, 0] > 0.5) | (x37_seg[:, 1] > 0.5)
        q_bid = int(split.query_bank_idx[row_i])
        has_q = bool(q_bid > 0)

        bs, be = int(hist_csr.buy_indptr[row_i]), int(hist_csr.buy_indptr[row_i + 1])
        ks, ke = int(hist_csr.clk_indptr[row_i]), int(hist_csr.clk_indptr[row_i + 1])
        buy_u = item_emb[hist_csr.buy_local_item[bs:be]].astype(np.float32) if be > bs else None
        buy_rk = hist_csr.buy_raw_key[bs:be] if be > bs else None
        clk_u = item_emb[hist_csr.clk_local_item[ks:ke]].astype(np.float32) if ke > ks else None

        out[cs:ce] = compute_dense_sim_features_7d(
            q_unit=query_emb[q_bid].astype(np.float32),
            cand_unit=item_emb[c_lids].astype(np.float32),
            cand_raw_keys=c_raw,
            is_old=is_old,
            buy_unit=buy_u,
            buy_raw_keys=buy_rk,
            clk_unit=clk_u,
            has_query=has_q,
        ).astype(np.float16)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ks-dir", required=True)
    ap.add_argument("--splits-core-pkl", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    args = ap.parse_args(argv)

    build_shared_text_cache(
        ks_dir=args.ks_dir,
        splits_core_pkl_path=args.splits_core_pkl,
        dev_split_json_path=args.dev_split_json,
        out_dir=args.out_dir,
    )
    if args.artifact_out_dir:
        whh_config.sync_artifact_dir(str(Path(args.out_dir)) + "/", args.artifact_out_dir.rstrip("/") + "/", check=True)


if __name__ == "__main__":
    main()
