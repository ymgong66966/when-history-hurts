"""Stage-0 `< T` (`ev_t < T`, `ev_sid != sid`) Signed Event-Stream & Query-Trajectory Cache Builder (`md-dp-prep`)."""
from __future__ import annotations

import argparse
import bisect
import datetime
import gc
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    ACT_BUY,
    ACT_CLICK_NOBUY,
    ACT_SKIP,
    L_EV_DEFAULT,
    L_Q_DEFAULT,
    ORIG_N_ITEMS,
    TEST_CUT,
    TRAIN_CUT,
    WARMUP_CUT,
    assert_not_banned_file,
    cgroup_mem_gb,
    format_cst_eta,
    publish_artifact,
    verify_artifact_nonempty,
)
from .market_prior import _SafeCoreUnpickler, verify_market_prior_whitelist_disjointness
from .stream_io import (
    UserSessionCSRTable,
    extract_single_session_signed_stream,
    scan_sessions_to_flat_csr,
    stream_catalog_relation_arrays,
)


def _extract_split_streams_from_csr(
    split_name: str,
    sids: np.ndarray,
    cls_list: list[str] | None,
    ses_meta: dict[int, tuple[int, str, int, int]],
    csr: UserSessionCSRTable,
    item_mrl256: np.ndarray,
    query_mrl256: np.ndarray,
    l_ev: int = L_EV_DEFAULT,
    l_q: int = L_Q_DEFAULT,
    log_fn=print,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    n = len(sids)
    ev_lid_mat = np.zeros((n, l_ev), dtype=np.int32)
    ev_act_mat = np.zeros((n, l_ev), dtype=np.uint8)
    ev_ldt_mat = np.zeros((n, l_ev), dtype=np.float16)
    ev_sq_mat = np.zeros((n, l_ev), dtype=np.uint8)
    qt_qidx_mat = np.zeros((n, l_q), dtype=np.int32)
    qt_ldt_mat = np.zeros((n, l_q), dtype=np.float16)
    qt_flg_mat = np.zeros((n, l_q), dtype=np.uint8)

    prior_sessions_checked = 0
    causal_violations = 0
    t0 = time.time()

    for r_i, sid_v in enumerate(sids.tolist()):
        sid = int(sid_v)
        T, u_s, cur_rq, cur_qm = ses_meta[sid]
        uid = csr.user_to_uid[u_s]
        us, ue = int(csr.user_indptr[uid]), int(csr.user_indptr[uid + 1])
        u_times = csr.ses_t[us:ue]
        cut_rel = int(bisect.bisect_left(u_times, T))
        prior_list: list[tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for idx_row in range(us, us + cut_rel):
            ev_sid = int(csr.ses_sid[idx_row])
            if ev_sid == sid:
                continue
            ev_t = int(csr.ses_t[idx_row])
            if ev_t >= T:
                causal_violations += 1
                raise AssertionError(f"HARD CAUSAL VIOLATION on {split_name} sid={sid}: ev_t={ev_t} >= T={T}")
            cs, ce = int(csr.cand_indptr[idx_row]), int(csr.cand_indptr[idx_row + 1])
            ks, ke = int(csr.clk_indptr[idx_row]), int(csr.clk_indptr[idx_row + 1])
            ps, pe = int(csr.pur_indptr[idx_row]), int(csr.pur_indptr[idx_row + 1])
            prior_list.append(
                (
                    ev_t,
                    ev_sid,
                    int(csr.ses_raw_qid[idx_row]),
                    int(csr.ses_q_mrl_idx[idx_row]),
                    csr.cand_ext_lid[cs:ce],
                    csr.clk_ext_lid[ks:ke],
                    csr.pur_ext_lid[ps:pe],
                )
            )
        prior_sessions_checked += len(prior_list)

        el, ea, edt, esq, qq, qdt, qf = extract_single_session_signed_stream(
            sid=sid, T=T, cur_raw_qid=cur_rq, cur_q_mrl_idx=cur_qm,
            prior_sessions=prior_list, item_mrl256=item_mrl256, query_mrl256=query_mrl256,
            l_ev=l_ev, l_q=l_q,
        )
        if cls_list is not None and cls_list[r_i] == "no_history":
            if bool(np.any(ea >= ACT_CLICK_NOBUY)):
                raise AssertionError(f"no_history session {sid} in {split_name} unexpectedly has CLICK/BUY events!")
        ev_lid_mat[r_i] = el
        ev_act_mat[r_i] = ea
        ev_ldt_mat[r_i] = edt
        ev_sq_mat[r_i] = esq
        qt_qidx_mat[r_i] = qq
        qt_ldt_mat[r_i] = qdt
        qt_flg_mat[r_i] = qf

        if (r_i + 1) % 100_000 == 0 or (r_i + 1) == n:
            el_s = max(1e-6, time.time() - t0)
            rate = (r_i + 1) / el_s
            log_fn(
                f"[stream-{split_name}] {r_i+1:,}/{n:,} ({rate:.0f} sess/s | "
                f"ETA={format_cst_eta((n - r_i - 1)/max(1e-6, rate))} | mem={cgroup_mem_gb()}GB)"
            )

    valid_m = ev_act_mat > 0
    mrl_cov = ((ev_lid_mat > 0) & (ev_lid_mat <= ORIG_N_ITEMS)) & valid_m
    qt_valid = (qt_flg_mat & 8) > 0
    stats = {
        "n_sessions": n,
        "prior_sessions_checked": prior_sessions_checked,
        "causal_violations": causal_violations,
        "has_any_event_rate": round(float(valid_m.any(axis=1).mean()), 5),
        "has_buy_rate": round(float((ev_act_mat == ACT_BUY).any(axis=1).mean()), 5),
        "has_cnb_rate": round(float((ev_act_mat == ACT_CLICK_NOBUY).any(axis=1).mean()), 5),
        "has_skip_rate": round(float((ev_act_mat == ACT_SKIP).any(axis=1).mean()), 5),
        "mean_valid_ev_tokens": round(float(valid_m.sum(axis=1).mean()), 3),
        "mean_buy_tokens": round(float((ev_act_mat == ACT_BUY).sum(axis=1).mean()), 3),
        "mean_cnb_tokens": round(float((ev_act_mat == ACT_CLICK_NOBUY).sum(axis=1).mean()), 3),
        "mean_skip_tokens": round(float((ev_act_mat == ACT_SKIP).sum(axis=1).mean()), 3),
        "event_qwen3_mrl256_coverage": round(float(mrl_cov.sum()) / float(max(1, valid_m.sum())), 5),
        "has_query_traj_rate": round(float(qt_valid.any(axis=1).mean()), 5),
        "mean_query_traj_len": round(float(qt_valid.sum(axis=1).mean()), 3),
    }
    arrays = {
        "session_ids": sids,
        "ev_ext_lid": ev_lid_mat,
        "ev_action": ev_act_mat,
        "ev_log_dt": ev_ldt_mat,
        "ev_same_query": ev_sq_mat,
        "qtraj_q_idx": qt_qidx_mat,
        "qtraj_log_dt": qt_ldt_mat,
        "qtraj_flags": qt_flg_mat,
    }
    return arrays, stats


def build_shared_stream_cache(
    ks_dir: str | Path,
    cache_dir: str | Path,
    click_cache_dir: str | Path,
    text_cache_dir: str | Path,
    qwen3_cache_dir: str | Path,
    dev_split_json_path: str | Path,
    out_dir: str | Path,
    artifact_out_dir: str | None = None,
    l_ev: int = L_EV_DEFAULT,
    l_q: int = L_Q_DEFAULT,
    log_fn=print,
) -> dict[str, Any]:
    """Builds strictly `< T` signed event-stream + query-trajectory cache for `train_138k`, `dev5000`, & `click_650k`."""
    t0 = time.time()
    ks_p = assert_not_banned_file(ks_dir)
    cp = assert_not_banned_file(cache_dir)
    kp = assert_not_banned_file(click_cache_dir)
    tp = assert_not_banned_file(text_cache_dir)
    qp = assert_not_banned_file(qwen3_cache_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    mkt_audit = verify_market_prior_whitelist_disjointness()
    (out_p / "market_prior_audit.json").write_text(json.dumps(mkt_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    dev_splits = json.loads(assert_not_banned_file(dev_split_json_path).read_text(encoding="utf-8"))
    locked_dev5000_set = {int(x) for x in dev_splits["dev5000"]}
    dev_holdout_set = {int(x) for x in dev_splits["dev_holdout"]}
    assert len(locked_dev5000_set) == 5000 and len(dev_holdout_set) == 15738

    with open(cp / "splits_core.pkl", "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    tr_d = raw_core["train"].__dict__ if hasattr(raw_core["train"], "__dict__") else dict(raw_core["train"])
    dv_d = raw_core["dev5000"].__dict__ if hasattr(raw_core["dev5000"], "__dict__") else dict(raw_core["dev5000"])
    tr_sids = np.asarray(tr_d["session_ids"], dtype=np.int64)
    dv_sids = np.asarray(dv_d["session_ids"], dtype=np.int64)
    tr_cls = [str(c) for c in tr_d["cls_list"]]
    dv_cls = [str(c) for c in dv_d["cls_list"]]
    item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    del raw_core, tr_d, dv_d
    gc.collect()

    clk_sids = np.load(kp / "session_ids.npy").astype(np.int64)
    delta_irk = np.load(kp / "delta_item_raw_key.npy").astype(np.int64)
    assert set(dv_sids.tolist()) == locked_dev5000_set
    target_sids_all = set(tr_sids.tolist()) | set(dv_sids.tolist()) | set(clk_sids.tolist())
    assert target_sids_all.isdisjoint(dev_holdout_set), "FATAL: dev_holdout_15738 leaked into target_sids!"

    n_orig_items = len(item_raw_key) - 1
    assert n_orig_items == ORIG_N_ITEMS, f"Expected {ORIG_N_ITEMS} orig items, got {n_orig_items}"
    ext_base_irk = np.concatenate([item_raw_key, delta_irk])
    bmp_size = max(25_000_000, int(ext_base_irk.max()) + 2)
    raw_to_ext_lid = np.zeros(bmp_size, dtype=np.int32)
    raw_to_ext_lid[ext_base_irk[1:]] = np.arange(1, len(ext_base_irk), dtype=np.int32)
    next_ext_lid = len(ext_base_irk)
    del item_raw_key, delta_irk, ext_base_irk

    with open(tp / "text_banks.pkl", "rb") as fh:
        tb = pickle.load(fh)
    q_to_mrl_idx: dict[str, int] = {str(qs): qid for qid, qs in enumerate(tb["query_texts"]) if qs}
    del tb
    gc.collect()

    ses_meta, csr, extra_hist_iks, scan_stats = scan_sessions_to_flat_csr(
        ks_p / "sessions.parquet", target_sids_all, dev_holdout_set,
        q_to_mrl_idx, raw_to_ext_lid, next_ext_lid_start=next_ext_lid, bmp_size=bmp_size, log_fn=log_fn,
    )
    del q_to_mrl_idx
    total_ext_items = next_ext_lid - 1 + len(extra_hist_iks)

    tr_ts = [ses_meta[int(s)][0] for s in tr_sids.tolist()]
    clk_ts = [ses_meta[int(s)][0] for s in clk_sids.tolist()]
    dv_ts = [ses_meta[int(s)][0] for s in dv_sids.tolist()]
    assert WARMUP_CUT <= min(tr_ts) and max(tr_ts) < TRAIN_CUT
    assert WARMUP_CUT <= min(clk_ts) and max(clk_ts) < TRAIN_CUT
    assert TRAIN_CUT <= min(dv_ts) and max(dv_ts) < TEST_CUT

    log_fn(f"[stream-cache] Streaming items.parquet (ZERO product_key!) for {total_ext_items:,} active items...")
    ext_cat, ext_br, ext_sel, rel_stats = stream_catalog_relation_arrays(
        ks_p / "items.parquet", raw_to_ext_lid, total_ext_items=total_ext_items, bmp_size=bmp_size,
    )
    del raw_to_ext_lid, extra_hist_iks
    np.savez_compressed(
        out_p / "catalog_relations.npz",
        ext_item_cat_id=ext_cat, ext_item_brand_id=ext_br, ext_item_seller_id=ext_sel,
    )
    del ext_cat, ext_br, ext_sel
    gc.collect()

    log_fn("[stream-cache] Loading frozen Qwen3-8B-MRL256 banks for `< T` skip relevance scoring...")
    item_mrl = np.load(qp / "item_qwen3_8b_mrl256.npy")
    query_mrl = np.load(qp / "query_qwen3_8b_mrl256.npy")

    split_specs = (
        ("train_138k", tr_sids, tr_cls, "train_138k_stream.npz"),
        ("dev5000", dv_sids, dv_cls, "dev5000_stream.npz"),
        ("click_650k", clk_sids, None, "click_650k_stream.npz"),
    )
    split_stats: dict[str, Any] = {}
    for sp_nm, sp_sids, sp_cls, fn in split_specs:
        arrs, st = _extract_split_streams_from_csr(
            sp_nm, sp_sids, sp_cls, ses_meta, csr, item_mrl, query_mrl, l_ev=l_ev, l_q=l_q, log_fn=log_fn,
        )
        np.savez_compressed(out_p / fn, **arrs)
        split_stats[sp_nm] = st
        del arrs
        gc.collect()

    del item_mrl, query_mrl, csr, ses_meta
    gc.collect()

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "l_ev": l_ev,
        "l_q": l_q,
        "mrl_dim": 256,
        "train_cut": TRAIN_CUT,
        "test_cut": TEST_CUT,
        "warmup_cut": WARMUP_CUT,
        "scan_stats": scan_stats,
        "catalog_relation_vocabs": rel_stats,
        "market_prior_audit": mkt_audit,
        "splits": split_stats,
        "hard_locks": {
            "dev_holdout_15738_touched": False,
            "test_19790_touched": False,
            "product_key_used": False,
            "banned_key_maps_touched": False,
            "raw_id_embeddings_used": False,
            "zero_handcrafted_personalization_in_market_prior": True,
            "causal_violations": 0,
            "max_train_time_index": max(tr_ts),
            "max_click_time_index": max(clk_ts),
            "min_dev5000_time_index": min(dv_ts),
            "max_dev5000_time_index": max(dv_ts),
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "cgroup_mem_gb": cgroup_mem_gb(),
    }
    (out_p / "stream_cache_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if artifact_out_dir:
        s3_b = artifact_out_dir.rstrip("/")
        for fn in (
            "market_prior_audit.json",
            "catalog_relations.npz",
            "train_138k_stream.npz",
            "dev5000_stream.npz",
            "click_650k_stream.npz",
            "stream_cache_manifest.json",
        ):
            publish_artifact(out_p / fn, f"{s3_b}/{fn}", check=True)
            sz = verify_artifact_nonempty(f"{s3_b}/{fn}")
            log_fn(f"[stream-cache] Uploaded & verified {s3_b}/{fn} ({sz:,} bytes)")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ks-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--click-cache-dir", required=True)
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--qwen3-cache-dir", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--l-ev", type=int, default=L_EV_DEFAULT)
    ap.add_argument("--l-q", type=int, default=L_Q_DEFAULT)
    args = ap.parse_args(argv)
    build_shared_stream_cache(
        ks_dir=args.ks_dir, cache_dir=args.cache_dir, click_cache_dir=args.click_cache_dir,
        text_cache_dir=args.text_cache_dir, qwen3_cache_dir=args.qwen3_cache_dir,
        dev_split_json_path=args.dev_split_json, out_dir=args.out_dir, artifact_out_dir=args.artifact_out_dir,
        l_ev=args.l_ev, l_q=args.l_q,
    )


if __name__ == "__main__":
    main()
