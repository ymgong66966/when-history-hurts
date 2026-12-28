"""Memory-bounded (`< 12 GiB` on 64Gi pod) Parquet CSR scanner & pure-causal `< T` stream packer."""
from __future__ import annotations

import array
import bisect
import math
import time
from dataclasses import dataclass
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
    cgroup_mem_gb,
    iter_parquet_batches_safe,
)

BAD_STR = frozenset(
    {"null", "none", "其他", "无", "无品牌", "others", "other", "品牌", "暂无", "不详", "-", "unknown", ""}
)


def clean_meta_str(val: Any, is_null_flag: Any = None) -> str:
    if is_null_flag is not None and str(is_null_flag).lower() == "true":
        return ""
    s = " ".join(str(val or "").split())
    return "" if s.lower() in BAD_STR else s


@dataclass
class UserSessionCSRTable:
    """Flat C-contiguous CSR representation of all `< TEST_CUT` sessions for target users (~400 MB RAM)."""

    user_to_uid: dict[str, int]
    user_indptr: np.ndarray       # [N_users + 1] int32
    ses_t: np.ndarray             # [M] int32
    ses_sid: np.ndarray           # [M] int64
    ses_raw_qid: np.ndarray       # [M] int32 (0 = empty query)
    ses_q_mrl_idx: np.ndarray     # [M] int32 (0 = unmapped/empty, 1..282285 in query_qwen3_8b_mrl256)
    cand_indptr: np.ndarray       # [M + 1] int64
    cand_ext_lid: np.ndarray      # [E_c] int32
    clk_indptr: np.ndarray        # [M + 1] int64
    clk_ext_lid: np.ndarray       # [E_k] int32
    pur_indptr: np.ndarray        # [M + 1] int64
    pur_ext_lid: np.ndarray       # [E_p] int32


def scan_sessions_to_flat_csr(
    sessions_parquet: Path,
    target_sids_all: set[int],
    dev_holdout_set: set[int],
    q_to_mrl_idx: dict[str, int],
    raw_to_ext_lid: np.ndarray,
    next_ext_lid_start: int,
    bmp_size: int = 25_000_000,
    log_fn=print,
) -> tuple[dict[int, tuple[int, str, int, int]], UserSessionCSRTable, list[int], dict[str, int]]:
    """Two-pass streaming scan of `sessions.parquet` (`< TEST_CUT`, ZERO holdout/test target touch)."""
    t0 = time.time()
    ses_meta: dict[int, tuple[int, str, int, int]] = {}  # sid -> (T, user_key, raw_qid, q_mrl_idx)
    raw_q_vocab: dict[str, int] = {}
    user_to_uid: dict[str, int] = {}
    test_skipped = 0
    n_train_lt_cut = 0

    for batch in iter_parquet_batches_safe(
        sessions_parquet,
        columns=["session_id", "user_key", "time_index", "part", "query"],
        batch_size=500_000,
    ):
        for sid_r, u_r, t_r, p_r, q_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("user_key").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("part").to_pylist(),
            batch.column("query").to_pylist(),
        ):
            t = int(t_r)
            if p_r == "test" or t >= TEST_CUT:
                test_skipped += 1
                continue
            if t < TRAIN_CUT:
                n_train_lt_cut += 1
            sid = int(sid_r)
            if sid in target_sids_all:
                if sid in dev_holdout_set:
                    raise AssertionError(f"HARD SEAL LOCK VIOLATION: dev_holdout sid={sid} in target_sids!")
                u_s = str(u_r)
                if u_s not in user_to_uid:
                    user_to_uid[u_s] = len(user_to_uid)
                q_s = " ".join(str(q_r or "").split())
                rq = 0
                qm = 0
                if q_s:
                    rq = raw_q_vocab.get(q_s, 0)
                    if rq == 0:
                        rq = len(raw_q_vocab) + 1
                        raw_q_vocab[q_s] = rq
                    qm = int(q_to_mrl_idx.get(q_s, 0))
                ses_meta[sid] = (t, u_s, rq, qm)

    if len(ses_meta) != len(target_sids_all):
        raise AssertionError(f"Target session lookup mismatch: found {len(ses_meta)} vs {len(target_sids_all)}")
    log_fn(
        f"[stream-io] Pass-1 sessions.parquet done in {time.time()-t0:.1f}s: "
        f"targets={len(ses_meta):,}, users={len(user_to_uid):,}, mem={cgroup_mem_gb()}GB"
    )

    buf_uid = array.array("i")
    buf_t = array.array("i")
    buf_sid = array.array("q")
    buf_rq = array.array("i")
    buf_qm = array.array("i")
    c_ptr = array.array("q", [0])
    k_ptr = array.array("q", [0])
    p_ptr = array.array("q", [0])
    c_flat = array.array("i")
    k_flat = array.array("i")
    p_flat = array.array("i")
    extra_hist_raw_iks: list[int] = []
    cur_next_lid = int(next_ext_lid_start)

    def _map_ik(ik_val: int) -> int:
        nonlocal cur_next_lid
        if not (0 <= ik_val < bmp_size):
            return 0
        lid = int(raw_to_ext_lid[ik_val])
        if lid == 0:
            lid = cur_next_lid
            raw_to_ext_lid[ik_val] = lid
            extra_hist_raw_iks.append(ik_val)
            cur_next_lid += 1
        return lid

    for batch in iter_parquet_batches_safe(
        sessions_parquet,
        columns=["session_id", "user_key", "time_index", "part", "query", "candidates", "clicked", "purchased"],
        batch_size=500_000,
    ):
        for sid_r, u_r, t_r, p_r, q_r, c_r, clk_r, pur_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("user_key").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("part").to_pylist(),
            batch.column("query").to_pylist(),
            batch.column("candidates").to_pylist(),
            batch.column("clicked").to_pylist(),
            batch.column("purchased").to_pylist(),
        ):
            t = int(t_r)
            if p_r == "test" or t >= TEST_CUT:
                continue
            uid = user_to_uid.get(str(u_r))
            if uid is None:
                continue
            q_s = " ".join(str(q_r or "").split())
            rq = 0
            qm = 0
            if q_s:
                rq = raw_q_vocab.get(q_s, 0)
                if rq == 0:
                    rq = len(raw_q_vocab) + 1
                    raw_q_vocab[q_s] = rq
                qm = int(q_to_mrl_idx.get(q_s, 0))
            buf_uid.append(uid)
            buf_t.append(t)
            buf_sid.append(int(sid_r))
            buf_rq.append(rq)
            buf_qm.append(qm)
            for src_l, flat_b, ptr_b in ((c_r, c_flat, c_ptr), (clk_r, k_flat, k_ptr), (pur_r, p_flat, p_ptr)):
                if src_l:
                    for x in src_l:
                        lid = _map_ik(int(x))
                        if lid > 0:
                            flat_b.append(lid)
                ptr_b.append(len(flat_b))

    m_tot = len(buf_uid)
    uid_np = np.frombuffer(buf_uid, dtype=np.int32).copy()
    t_np = np.frombuffer(buf_t, dtype=np.int32).copy()
    sid_np = np.frombuffer(buf_sid, dtype=np.int64).copy()
    rq_np = np.frombuffer(buf_rq, dtype=np.int32).copy()
    qm_np = np.frombuffer(buf_qm, dtype=np.int32).copy()
    c_ptr_np = np.frombuffer(c_ptr, dtype=np.int64)
    k_ptr_np = np.frombuffer(k_ptr, dtype=np.int64)
    p_ptr_np = np.frombuffer(p_ptr, dtype=np.int64)
    c_fl_np = np.frombuffer(c_flat, dtype=np.int32)
    k_fl_np = np.frombuffer(k_flat, dtype=np.int32)
    p_fl_np = np.frombuffer(p_flat, dtype=np.int32)

    order = np.lexsort((sid_np, t_np, uid_np))
    uid_s = uid_np[order]
    t_s = t_np[order]
    sid_s = sid_np[order]
    rq_s = rq_np[order]
    qm_s = qm_np[order]

    def _reorder_csr(indptr_old: np.ndarray, flat_old: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lens = indptr_old[order + 1] - indptr_old[order]
        new_ptr = np.zeros(m_tot + 1, dtype=np.int64)
        np.cumsum(lens, out=new_ptr[1:])
        new_flat = np.empty(int(new_ptr[-1]), dtype=np.int32)
        for new_i, old_i in enumerate(order.tolist()):
            s_o, e_o = int(indptr_old[old_i]), int(indptr_old[old_i + 1])
            if e_o > s_o:
                new_flat[int(new_ptr[new_i]) : int(new_ptr[new_i + 1])] = flat_old[s_o:e_o]
        return new_ptr, new_flat

    nc_ptr, nc_fl = _reorder_csr(c_ptr_np, c_fl_np)
    nk_ptr, nk_fl = _reorder_csr(k_ptr_np, k_fl_np)
    np_ptr, np_fl = _reorder_csr(p_ptr_np, p_fl_np)

    n_users = len(user_to_uid)
    u_counts = np.bincount(uid_s, minlength=n_users)
    u_indptr = np.zeros(n_users + 1, dtype=np.int32)
    np.cumsum(u_counts, out=u_indptr[1:])

    csr = UserSessionCSRTable(
        user_to_uid=user_to_uid, user_indptr=u_indptr, ses_t=t_s, ses_sid=sid_s,
        ses_raw_qid=rq_s, ses_q_mrl_idx=qm_s, cand_indptr=nc_ptr, cand_ext_lid=nc_fl,
        clk_indptr=nk_ptr, clk_ext_lid=nk_fl, pur_indptr=np_ptr, pur_ext_lid=np_fl,
    )
    stats = {
        "n_train_lt_cut_sessions": n_train_lt_cut,
        "test_rows_skipped": test_skipped,
        "user_csr_sessions": m_tot,
        "extra_hist_items": len(extra_hist_raw_iks),
    }
    log_fn(f"[stream-io] Pass-2 CSR built: sessions={m_tot:,}, cands={len(nc_fl):,}, mem={cgroup_mem_gb()}GB")
    return ses_meta, csr, extra_hist_raw_iks, stats


def stream_catalog_relation_arrays(
    items_parquet: Path, raw_to_ext_lid: np.ndarray, total_ext_items: int, bmp_size: int = 25_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Streams `items.parquet` (ZERO `product_key`!) to build `ext_item_{cat,brand,seller}_id` for boolean equality."""
    ext_cat = np.zeros(total_ext_items + 1, dtype=np.int32)
    ext_brand = np.zeros(total_ext_items + 1, dtype=np.int32)
    ext_seller = np.zeros(total_ext_items + 1, dtype=np.int32)
    cat_v: dict[str, int] = {}
    br_v: dict[str, int] = {}
    sel_v: dict[int, int] = {}

    for batch in iter_parquet_batches_safe(
        items_parquet,
        columns=["item_key", "category_l2", "category_l3", "category_key", "brand_name", "brand_is_null", "seller_key"],
        batch_size=1_000_000,
    ):
        iks = batch.column("item_key").to_numpy()
        in_b = (iks >= 0) & (iks < bmp_size)
        lids = np.zeros(len(iks), dtype=np.int32)
        lids[in_b] = raw_to_ext_lid[iks[in_b]]
        keep = np.flatnonzero(lids > 0)
        if keep.size == 0:
            continue
        sub = batch.take(keep)
        keep_lids = lids[keep].tolist()
        for lid, l2_r, l3_r, ck_r, br_r, bn_r, sk_r in zip(
            keep_lids,
            sub.column("category_l2").to_pylist(),
            sub.column("category_l3").to_pylist(),
            sub.column("category_key").to_pylist(),
            sub.column("brand_name").to_pylist(),
            sub.column("brand_is_null").to_pylist(),
            sub.column("seller_key").to_pylist(),
        ):
            ck_c = clean_meta_str(ck_r) or clean_meta_str(l3_r) or clean_meta_str(l2_r)
            if ck_c:
                cid = cat_v.get(ck_c)
                if cid is None:
                    cid = len(cat_v) + 1
                    cat_v[ck_c] = cid
                ext_cat[lid] = cid
            br_c = clean_meta_str(br_r, bn_r)
            if br_c:
                bid = br_v.get(br_c)
                if bid is None:
                    bid = len(br_v) + 1
                    br_v[br_c] = bid
                ext_brand[lid] = bid
            if sk_r is not None:
                sk_i = int(sk_r)
                sid_d = sel_v.get(sk_i)
                if sid_d is None:
                    sid_d = len(sel_v) + 1
                    sel_v[sk_i] = sid_d
                ext_seller[lid] = sid_d

    return ext_cat, ext_brand, ext_seller, {"n_cats": len(cat_v), "n_brands": len(br_v), "n_sellers": len(sel_v)}


def extract_single_session_signed_stream(
    sid: int,
    T: int,
    cur_raw_qid: int,
    cur_q_mrl_idx: int,
    prior_sessions: list[tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray]],
    item_mrl256: np.ndarray,
    query_mrl256: np.ndarray,
    l_ev: int = L_EV_DEFAULT,
    l_q: int = L_Q_DEFAULT,
    max_skip_pool: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-causal `< T` (`ev_t < T` and `ev_sid != sid`) signed event stream & query-trajectory builder.

    Each element of `prior_sessions` is `(ev_t, ev_sid, ev_raw_qid, ev_q_mrl_idx, ev_cands, ev_clk, ev_pur)`
    sorted chronologically ascending by `(ev_t, ev_sid)`.
    """
    ev_lid = np.zeros(l_ev, dtype=np.int32)
    ev_act = np.zeros(l_ev, dtype=np.uint8)
    ev_ldt = np.zeros(l_ev, dtype=np.float16)
    ev_sq = np.zeros(l_ev, dtype=np.uint8)

    qt_qidx = np.zeros(l_q, dtype=np.int32)
    qt_ldt = np.zeros(l_q, dtype=np.float16)
    qt_flg = np.zeros(l_q, dtype=np.uint8)

    if not prior_sessions:
        return ev_lid, ev_act, ev_ldt, ev_sq, qt_qidx, qt_ldt, qt_flg

    buys: list[tuple[int, int, int, int]] = []    # (ev_t, act, lid, same_q)
    cnbs: list[tuple[int, int, int, int]] = []
    q_events: list[tuple[int, int, int, int, int]] = []  # (ev_t, q_mrl, had_clk, had_buy, same_q)

    prev_t = -1
    for ev_t, ev_sid, ev_rq, ev_qm, ev_cands, ev_clk, ev_pur in prior_sessions:
        if ev_t >= T:
            raise AssertionError(f"HARD CAUSAL VIOLATION (sid={sid}, T={T}): ev_t={ev_t} >= T")
        if ev_sid == sid:
            raise AssertionError(f"HARD SAME-SESSION LEAKAGE (sid={sid}): ev_sid == sid")
        if ev_t < prev_t:
            raise AssertionError(f"Non-chronological prior sessions (sid={sid}): {ev_t} < {prev_t}")
        prev_t = ev_t

        same_q = 1 if (cur_raw_qid > 0 and ev_rq == cur_raw_qid) else 0
        p_set = {int(x) for x in ev_pur.tolist() if int(x) > 0}
        k_set = {int(x) for x in ev_clk.tolist() if int(x) > 0}
        if ev_rq > 0:
            q_events.append((ev_t, int(ev_qm), 1 if (k_set or p_set) else 0, 1 if p_set else 0, same_q))

        for lid in sorted(p_set):
            buys.append((ev_t, ACT_BUY, lid, same_q))
        for lid in sorted(k_set - p_set):
            cnbs.append((ev_t, ACT_CLICK_NOBUY, lid, same_q))

    for j, (qt_t, qm_i, hc, hb, sq) in enumerate(q_events[-l_q:]):
        dt_q = T - qt_t
        if dt_q <= 0:
            raise AssertionError(f"Non-positive query trajectory dt={dt_q} on sid={sid}")
        qt_qidx[j] = qm_i if (0 < qm_i < len(query_mrl256)) else 0
        qt_ldt[j] = np.float16(math.log1p(float(dt_q)))
        qt_flg[j] = np.uint8(8 | (1 if hc else 0) | (2 if hb else 0) | (4 if sq else 0))

    # Retain ALL BUY & CLICK_NO_BUY occurrences (if total > l_ev, prioritize BUY then most recent CNB)
    if len(buys) + len(cnbs) >= l_ev:
        keep_b = buys[-l_ev:]
        rem_c = max(0, l_ev - len(keep_b))
        kept = keep_b + (cnbs[-rem_c:] if rem_c > 0 else [])
    else:
        rem_s = l_ev - len(buys) - len(cnbs)
        skip_pool: list[tuple[int, int, int, int]] = []
        for ev_t, _, ev_rq, _, ev_cands, ev_clk, ev_pur in reversed(prior_sessions):
            if len(skip_pool) >= max_skip_pool:
                break
            same_q = 1 if (cur_raw_qid > 0 and ev_rq == cur_raw_qid) else 0
            eng = {int(x) for x in ev_pur.tolist()} | {int(x) for x in ev_clk.tolist()}
            seen_s: set[int] = set()
            cap_this = 24 if same_q else 12
            taken_this = 0
            for x in ev_cands.tolist():
                lx = int(x)
                if lx <= 0 or lx in eng or lx in seen_s:
                    continue
                seen_s.add(lx)
                skip_pool.append((ev_t, ACT_SKIP, lx, same_q))
                taken_this += 1
                if taken_this >= cap_this or len(skip_pool) >= max_skip_pool:
                    break

        if len(skip_pool) <= rem_s:
            kept_skips = skip_pool
        else:
            sp_lids = np.array([x[2] for x in skip_pool], dtype=np.int64)
            sp_dts = np.array([float(T - x[0]) for x in skip_pool], dtype=np.float32)
            sp_sq = np.array([float(x[3]) for x in skip_pool], dtype=np.float32)
            in_mrl = (sp_lids > 0) & (sp_lids <= min(ORIG_N_ITEMS, len(item_mrl256) - 1))
            cos_q = np.zeros(len(skip_pool), dtype=np.float32)
            if 0 < cur_q_mrl_idx < len(query_mrl256) and bool(np.any(in_mrl)):
                qv = query_mrl256[cur_q_mrl_idx].astype(np.float32)
                if float(np.linalg.norm(qv)) > 1e-6:
                    iv = item_mrl256[sp_lids[in_mrl]].astype(np.float32)
                    cos_q[in_mrl] = iv @ qv
            prio = 1.5 * sp_sq + 1.2 * cos_q + 1.0 / (1.0 + np.log1p(sp_dts) / 6.0) + 0.3 * in_mrl.astype(np.float32)
            top_idx = np.argpartition(-prio, rem_s - 1)[:rem_s]
            kept_skips = [skip_pool[int(i)] for i in top_idx.tolist()]
        kept = buys + cnbs + kept_skips

    kept.sort(key=lambda x: (x[0], -x[1], x[2]))
    for idx, (et, act, lid, sq) in enumerate(kept[:l_ev]):
        dt = T - et
        if dt <= 0:
            raise AssertionError(f"Non-positive event dt={dt} on sid={sid}")
        ev_lid[idx] = lid
        ev_act[idx] = np.uint8(act)
        ev_ldt[idx] = np.float16(math.log1p(float(dt)))
        ev_sq[idx] = np.uint8(sq)

    return ev_lid, ev_act, ev_ldt, ev_sq, qt_qidx, qt_ldt, qt_flg
