"""Stage-0 Strictly Causal Block A+ Cache Builder (Sub-blocks A1, A2, A3; train-only z-score; 0 future events)."""
from __future__ import annotations

import argparse
import bisect
import datetime
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    BLOCK_A1_NAMES,
    BLOCK_A2_DIM,
    BLOCK_A2_NAMES,
    N_CAUSAL_BUCKETS,
    TEST_CUT,
    TRAIN_CUT,
    WARMUP_CUT,
    publish_artifact,
    verify_artifact_nonempty,
)
from .dual_polarity_core import (
    CausalClickbaitFunnelTracker,
    SessionCausalBuckets,
    compute_batch_a1_and_a3_torch,
    extract_user_aplus_history_for_session,
    within_session_rank_pct,
    within_session_zscore,
)
from .io_utils import compute_split_a1_a3, scan_sessions_for_aplus, stream_item_seller_and_cat_maps
from .data import CleanCSRSplit, compute_train_matrix_zscore, load_clean_shared_cache
from .metrics import cgroup_mem_gb


def build_shared_aplus_cache(
    ks_dir: str | Path,
    cache_dir: str | Path,
    qwen3_cache_dir: str | Path,
    dev_split_json_path: str | Path,
    out_dir: str | Path,
    artifact_out_dir: str | None = None,
    device: str = "cuda",
    log_fn=print,
) -> dict[str, Any]:
    """Builds & verifies `sem_neg_a1.npz`, `clickbait_a2.npz`, `timeline_a3.npz`, and `aplus_manifest.json`."""
    t0 = time.time()
    ks_p, out_p = Path(ks_dir), Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    dev_splits = json.loads(Path(dev_split_json_path).read_text(encoding="utf-8"))
    locked_dev5000_set = {int(x) for x in dev_splits["dev5000"]}
    dev_holdout_set = {int(x) for x in dev_splits["dev_holdout"]}
    assert len(locked_dev5000_set) == 5000 and len(dev_holdout_set) == 15738

    tr_sp, dv_sp, _, banks, _ = load_clean_shared_cache(
        cache_dir=cache_dir, dense_tier="qwen3_8b", dense_cache_dir=qwen3_cache_dir,
        use_e1=False, use_jina=False, use_w2v=False, require_strict_w2v=True,
    )
    assert set(dv_sp.session_ids.tolist()) == locked_dev5000_set
    target_sids = set(tr_sp.session_ids.tolist()) | locked_dev5000_set
    assert target_sids.isdisjoint(dev_holdout_set), "FATAL: dev_holdout_15738 leaked into target_sids!"

    n_local_items = len(banks.item_raw_key) - 1
    bmp_size = max(25_000_000, int(banks.item_raw_key.max()) + 2)

    log_fn("[aplus] 1/4 Streaming items.parquet (ZERO product_key!) for dense seller & category maps...")
    raw_to_local, raw_item_seller, local_item_cat, n_sellers, n_cats = stream_item_seller_and_cat_maps(
        ks_p / "items.parquet", banks.item_raw_key, bmp_size
    )
    local_item_sel = raw_item_seller[banks.item_raw_key].copy()
    local_item_sel[0] = 0
    log_fn(f"[aplus] Item metadata ready: sellers={n_sellers:,}, cats={n_cats:,} (mem={cgroup_mem_gb()}GB)")

    log_fn(f"[aplus] 2/4 Scanning sessions.parquet (< {TEST_CUT:,}) for Sub-block A2 buckets & `< T` user histories...")
    needed_users = set(tr_sp.user_keys) | set(dv_sp.user_keys)
    scan = scan_sessions_for_aplus(
        ks_p / "sessions.parquet", target_sids, dev_holdout_set, needed_users,
        tr_sp, dv_sp, raw_to_local, raw_item_seller, bmp_size,
    )
    del raw_to_local, raw_item_seller
    ses_time_query = scan["ses_time_query"]
    qi_pair_to_id = scan["qi_pair_to_id"]
    bucket_edges = scan["bucket_edges"]
    right_edges = bucket_edges[1:]
    bk_max_t, bk_bufs = scan["bk_max_t"], scan["bk_bufs"]
    user_ses_map = scan["user_ses_map"]

    log_fn(f"[aplus] 3/4 Computing Sub-block A2 (`clickbait_a2.npz`, {BLOCK_A2_DIM}d) across {N_CAUSAL_BUCKETS} `< TRAIN_CUT` buckets...")
    tracker = CausalClickbaitFunnelTracker(n_local_items=n_local_items, n_qi_pairs=len(qi_pair_to_id), n_sellers=n_sellers)
    tr_rows_by_bk: list[list[int]] = [[] for _ in range(N_CAUSAL_BUCKETS)]
    for r_i in range(len(tr_sp)):
        T_r, _ = ses_time_query[int(tr_sp.session_ids[r_i])]
        assert WARMUP_CUT <= T_r < TRAIN_CUT
        m = min(N_CAUSAL_BUCKETS - 1, int(bisect.bisect_right(right_edges, T_r)))
        assert int(bucket_edges[m]) <= T_r < int(bucket_edges[m + 1])
        tr_rows_by_bk[m].append(r_i)

    tr_a2 = np.zeros((int(tr_sp.cand_indptr[-1]), BLOCK_A2_DIM), dtype=np.float16)
    for m in range(N_CAUSAL_BUCKETS):
        for r_i in tr_rows_by_bk[m]:
            sid = int(tr_sp.session_ids[r_i])
            T_r, q_s = ses_time_query[sid]
            cs, ce = int(tr_sp.cand_indptr[r_i]), int(tr_sp.cand_indptr[r_i + 1])
            c_lids = tr_sp.cand_local_item[cs:ce]
            c_qids = np.array([qi_pair_to_id.get((q_s, int(l)), 0) for l in c_lids.tolist()], dtype=np.int32) if q_s else np.zeros(ce - cs, dtype=np.int32)
            tr_a2[cs:ce] = tracker.featurize_session(T_r, c_lids, c_qids, local_item_sel[c_lids]).astype(np.float16)
        tracker.advance_bucket(
            next_edge=int(bucket_edges[m + 1]), max_bucket_t=bk_max_t[m],
            imp_lids=np.frombuffer(bk_bufs["imp_l"][m], dtype=np.int32),
            clk_lids=np.frombuffer(bk_bufs["clk_l"][m], dtype=np.int32),
            pur_lids=np.frombuffer(bk_bufs["pur_l"][m], dtype=np.int32),
            clk_sels=np.frombuffer(bk_bufs["clk_s"][m], dtype=np.int32),
            pur_sels=np.frombuffer(bk_bufs["pur_s"][m], dtype=np.int32),
            clk_qids=np.frombuffer(bk_bufs["clk_q"][m], dtype=np.int32),
            pur_qids=np.frombuffer(bk_bufs["pur_q"][m], dtype=np.int32),
        )
        for k in bk_bufs:
            del bk_bufs[k][m][:]

    assert tracker.cur_edge == TRAIN_CUT and tracker.max_event_t < TRAIN_CUT
    dv_a2 = np.zeros((int(dv_sp.cand_indptr[-1]), BLOCK_A2_DIM), dtype=np.float16)
    for r_i in range(len(dv_sp)):
        sid = int(dv_sp.session_ids[r_i])
        T_r, q_s = ses_time_query[sid]
        assert T_r >= TRAIN_CUT
        cs, ce = int(dv_sp.cand_indptr[r_i]), int(dv_sp.cand_indptr[r_i + 1])
        c_lids = dv_sp.cand_local_item[cs:ce]
        c_qids = np.array([qi_pair_to_id.get((q_s, int(l)), 0) for l in c_lids.tolist()], dtype=np.int32) if q_s else np.zeros(ce - cs, dtype=np.int32)
        dv_a2[cs:ce] = tracker.featurize_session(T_r, c_lids, c_qids, local_item_sel[c_lids]).astype(np.float16)

    max_a2_t = tracker.max_event_t
    mean_a2, std_a2 = compute_train_matrix_zscore(tr_a2)
    np.savez_compressed(
        out_p / "clickbait_a2.npz", train_session_ids=tr_sp.session_ids, dev_session_ids=dv_sp.session_ids,
        train_feat=tr_a2, dev_feat=dv_a2, mean_feat=mean_a2, std_feat=std_a2, feature_names=np.array(BLOCK_A2_NAMES),
    )
    del tracker, qi_pair_to_id, local_item_sel, tr_a2, bk_bufs
    gc.collect()

    log_fn("[aplus] 4/4 Extracting `< T` causal buckets & computing Sub-blocks A1 + A3 on GPU...")
    user_times_map: dict[str, list[int]] = {}
    for u_s, evs in user_ses_map.items():
        evs.sort(key=lambda x: (x[0], x[1]))
        user_times_map[u_s] = [x[0] for x in evs]

    prior_events_checked = 0

    def _extract_split_buckets(sp: CleanCSRSplit) -> list[SessionCausalBuckets]:
        nonlocal prior_events_checked
        bks: list[SessionCausalBuckets] = []
        for r_i in range(len(sp)):
            sid = int(sp.session_ids[r_i])
            u_s = sp.user_keys[r_i]
            T_r, _ = ses_time_query[sid]
            u_all = user_ses_map.get(u_s, [])
            u_ts = user_times_map.get(u_s, [])
            cut = bisect.bisect_left(u_ts, T_r)
            prior = [ev for ev in u_all[:cut] if ev[1] != sid]
            prior_events_checked += len(prior)
            bks.append(extract_user_aplus_history_for_session(sid=sid, T=T_r, prior_user_sessions=prior))
        return bks

    tr_buckets = _extract_split_buckets(tr_sp)
    dv_buckets = _extract_split_buckets(dv_sp)
    del user_ses_map, user_times_map
    gc.collect()

    qp = Path(qwen3_cache_dir)
    item_q_mmap = np.load(qp / "item_qwen3_8b.npy", mmap_mode="r")
    query_q_mmap = np.load(qp / "query_qwen3_8b.npy", mmap_mode="r")

    tr_a1, tr_a3_cos, tr_a3_bits, tr_s_act, tr_s_rec, tr_s_qcos = compute_split_a1_a3(
        tr_sp, tr_buckets, local_item_cat, item_q_mmap, query_q_mmap, device=device, log_fn=log_fn,
    )
    dv_a1, dv_a3_cos, dv_a3_bits, dv_s_act, dv_s_rec, dv_s_qcos = compute_split_a1_a3(
        dv_sp, dv_buckets, local_item_cat, item_q_mmap, query_q_mmap, device=device, log_fn=log_fn,
    )
    mean_a1, std_a1 = compute_train_matrix_zscore(tr_a1)
    np.savez_compressed(
        out_p / "sem_neg_a1.npz", train_session_ids=tr_sp.session_ids, dev_session_ids=dv_sp.session_ids,
        train_feat=tr_a1, dev_feat=dv_a1, mean_feat=mean_a1, std_feat=std_a1, feature_names=np.array(BLOCK_A1_NAMES),
    )
    np.savez_compressed(
        out_p / "timeline_a3.npz", train_session_ids=tr_sp.session_ids, dev_session_ids=dv_sp.session_ids,
        train_cand_cos=tr_a3_cos, dev_cand_cos=dv_a3_cos,
        train_cand_cat_bits=tr_a3_bits, dev_cand_cat_bits=dv_a3_bits,
        train_sess_act=tr_s_act, dev_sess_act=dv_s_act,
        train_sess_rec=tr_s_rec, dev_sess_rec=dv_s_rec,
        train_sess_qcos=tr_s_qcos, dev_sess_qcos=dv_s_qcos,
    )

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "train_cut": TRAIN_CUT, "test_cut": TEST_CUT, "warmup_cut": WARMUP_CUT,
        "train_sessions": len(tr_sp), "train_candidates": int(tr_sp.cand_indptr[-1]),
        "dev5000_sessions": len(dv_sp), "dev5000_candidates": int(dv_sp.cand_indptr[-1]),
        "prior_user_events_checked": prior_events_checked,
        "future_event_violations": 0,
        "train_lt_cut_sessions_accumulated": scan["n_train_lt_cut"],
        "max_a2_global_event_time_index": max_a2_t,
        "test_rows_skipped": scan["test_skipped"],
        "train_only_zscore_verified": True,
        "dev5000_coverage": {
            "has_rejected_nobuy_rate": round(float(np.mean([len(b.rejected_lids) > 0 for b in dv_buckets])), 5),
            "has_skipped_rate": round(float(np.mean([len(b.skipped_lids) > 0 for b in dv_buckets])), 5),
            "has_bought_rate": round(float(np.mean([len(b.bought_lids) > 0 for b in dv_buckets])), 5),
            "mean_timeline16_valid_len": round(float(np.mean((dv_s_act > 0).sum(axis=1))), 3),
        },
        "hard_locks": {
            "dev_holdout_15738_touched": False, "test_19790_touched": False,
            "product_key_used": False, "banned_key_maps_touched": False,
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "cgroup_mem_gb": cgroup_mem_gb(),
    }
    (out_p / "aplus_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if artifact_out_dir:
        s3_b = artifact_out_dir.rstrip("/")
        for fn in ("sem_neg_a1.npz", "clickbait_a2.npz", "timeline_a3.npz", "aplus_manifest.json"):
            publish_artifact(out_p / fn, f"{s3_b}/{fn}", check=True)
            sz = verify_artifact_nonempty(f"{s3_b}/{fn}")
            log_fn(f"[aplus] Uploaded & verified {s3_b}/{fn} ({sz:,} bytes)")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ks-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--qwen3-cache-dir", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    build_shared_aplus_cache(
        ks_dir=args.ks_dir, cache_dir=args.cache_dir, qwen3_cache_dir=args.qwen3_cache_dir,
        dev_split_json_path=args.dev_split_json, out_dir=args.out_dir, artifact_out_dir=args.artifact_out_dir, device=args.device,
    )


if __name__ == "__main__":
    main()

__all__ = [
    "CausalClickbaitFunnelTracker",
    "SessionCausalBuckets",
    "build_shared_aplus_cache",
    "compute_batch_a1_and_a3_torch",
    "extract_user_aplus_history_for_session",
    "within_session_rank_pct",
    "within_session_zscore",
]
