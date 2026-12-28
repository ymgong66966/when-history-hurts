"""Post-lock 37-dim `test` split builder using frozen `_cache_v2/stage0_global_stats.npz`.

HARD GOVERNANCE INVARIANT:
  - `load_or_build_locked_test_37d` REFUSES with `PermissionError` unless `selection_lock_json`
    already exists on disk, is valid JSON, and records `dev5000_selection_locked == True` across
    all 4 arms x 3 seeds!
  - Uses ONLY frozen train-only BM25 vocabulary/IDF/avgdl and frozen train-only co-purchase/item
    priors stored inside `stage0_global_stats.npz`.
  - Verifies 4-decimal parity on all 4 canonical `english_bench/build/v2` `test` anchors
    (`pop=0.1652`, `bm25=0.1252`, `mem_pop=0.5295`, `mem_cnt_pop=0.5851`).
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .metrics import compute_session_ranks_and_analytic_matrices

EXPECTED_V2_TEST_ANCHOR_MRRS: dict[str, float] = {
    "pop": 0.1652,
    "bm25": 0.1252,
    "mem_pop": 0.5295,
    "mem_cnt_pop": 0.5851,
}

BANNED_MAP_FILES: tuple[str, ...] = ("item_key_map.parquet", "seller_key_map.parquet")
FEATURE_WHITELIST_SESSION_COLS: tuple[str, ...] = (
    "session_id",
    "user_key",
    "time_index",
    "query",
    "candidates",
    "purchased",
)
BM25_K1 = 1.2
BM25_B = 0.75


def _tokenize_en(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _char_3grams(text: str) -> set[str]:
    cleaned = " ".join(_tokenize_en(text))
    if not cleaned:
        return set()
    padded = f" {cleaned} "
    if len(padded) <= 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def _augment_row_37(feats_34: np.ndarray, base_prior: np.ndarray) -> np.ndarray:
    f = np.asarray(feats_34, dtype=np.float32)
    bp = np.asarray(base_prior, dtype=np.float32)
    iso = (f[:, 0] > 0.5) | (f[:, 1] > 0.5)
    bpc = bp - np.float32(bp.mean())
    bpm = bp - np.float32(bp.max())
    bpo = (bp - np.float32(bp[iso].max())) if bool(iso.any()) else np.zeros_like(bp, dtype=np.float32)
    return np.column_stack([f, bpc, bpm, bpo]).astype(np.float32, copy=False)


def verify_selection_lock_exists(selection_lock_json: Path) -> dict[str, Any]:
    if not selection_lock_json.is_file() or selection_lock_json.stat().st_size <= 0:
        raise PermissionError(
            f"Refusing to access release_split=='test': selection lock {selection_lock_json} does not exist!"
        )
    lock = json.loads(selection_lock_json.read_text(encoding="utf-8"))
    if not lock.get("dev5000_selection_locked", False):
        raise PermissionError(
            f"Refusing to access release_split=='test': dev5000_selection_locked is not True in {selection_lock_json}"
        )
    if lock.get("dev_holdout_touched", True) is not False:
        raise PermissionError("Selection lock violated dev_holdout quarantine!")
    return lock


def build_locked_test_37d_npz(
    data_dir: Path,
    stage0_global_stats_npz: Path,
    selection_lock_json: Path,
    out_test_npz: Path,
    verify_anchors: bool = True,
) -> Path:
    """Builds `test_37d.npz` identically to `baselines.tabular_v2.instacart.features.build_locked_test_split`."""
    verify_selection_lock_exists(selection_lock_json)
    for banned in BANNED_MAP_FILES:
        if (data_dir / banned).exists():
            raise PermissionError(f"Banned map file {banned!r} found in {data_dir}!")

    if out_test_npz.is_file() and out_test_npz.stat().st_size > 0:
        return out_test_npz

    with np.load(str(stage0_global_stats_npz), allow_pickle=False) as gz:
        max_ik = int(gz["max_ik"].item())
        train_pop = gz["train_pop"].astype(np.int64)
        item_user_cnt = gz["item_user_cnt"].astype(np.int32)
        item_repeat_user_cnt = gz["item_repeat_user_cnt"].astype(np.int32)
        item_reorder_cnt = gz["item_reorder_cnt"].astype(np.int32)
        item_early_cart_cnt = gz["item_early_cart_cnt"].astype(np.int32)
        co_nbrs = gz["co_nbrs"].astype(np.int32)
        co_vals = gz["co_vals"].astype(np.float32)
        train_avgdl = float(gz["train_avgdl"].item())
        vocab_words = gz["train_vocab_words"].astype(str)
        vocab_idfs = gz["train_vocab_idfs"].astype(np.float64)
        vocab_char3 = gz["train_vocab_char3"].astype(str)

    cat_idf = {str(w): float(v) for w, v in zip(vocab_words.tolist(), vocab_idfs.tolist())}
    allowed_words = set(cat_idf.keys())
    allowed_c3 = {str(g) for g in vocab_char3.tolist()}

    sess_path = data_dir / "sessions.parquet"
    te_tbl = pq.read_table(
        str(sess_path),
        columns=list(FEATURE_WHITELIST_SESSION_COLS),
        filters=[("release_split", "=", "test")],
    )
    eval_tbl = pq.read_table(
        str(sess_path),
        columns=["session_id", "cls", "trap"],
        filters=[("release_split", "=", "test")],
    )
    eval_slice_map = {
        int(sid): (str(c), bool(tr))
        for sid, c, tr in zip(
            eval_tbl["session_id"].to_pylist(),
            eval_tbl["cls"].to_pylist(),
            eval_tbl["trap"].to_pylist(),
        )
    }

    labels_p = data_dir / "labels.parquet"
    lbl_schema = set(pq.read_schema(str(labels_p)).names)
    lbl_cols = ["session_id", "purchase_item_key"] + (["target_class_item"] if "target_class_item" in lbl_schema else [])
    lbl_filters = [("release_split", "=", "test")] if "release_split" in lbl_schema else None
    lbl_tbl = pq.read_table(str(labels_p), columns=lbl_cols, filters=lbl_filters)
    first_pos_by_sid: dict[int, tuple[int, str | None]] = {}
    for sid_r, pik_r, cls_r in zip(
        lbl_tbl["session_id"].to_pylist(),
        lbl_tbl["purchase_item_key"].to_pylist(),
        lbl_tbl["target_class_item"].to_pylist() if "target_class_item" in lbl_cols else [None] * lbl_tbl.num_rows,
    ):
        si = int(sid_r)
        if si not in first_pos_by_sid:
            first_pos_by_sid[si] = (int(pik_r), str(cls_r) if cls_r is not None else None)

    te_users_sorted = sorted({str(u) for u in te_tbl["user_key"].to_pylist()})
    ue_path = data_dir / "user_events.parquet"
    ue_schema = set(pq.read_schema(str(ue_path)).names)
    has_cart = "add_to_cart_order" in ue_schema
    ue_cols = ["user_key", "time_index", "item_key"] + (["add_to_cart_order"] if has_cart else [])
    ue_filters = [("part", "=", "test")] if "part" in ue_schema else None
    ue_tbl = pq.read_table(str(ue_path), columns=ue_cols, filters=ue_filters)
    users_pa = pa.array(te_users_sorted, type=pa.string())
    uid_pa = pc.index_in(ue_tbl["user_key"], value_set=users_pa)
    ue_sub = ue_tbl.filter(pc.is_valid(uid_pa))
    del ue_tbl

    uid_np = pc.index_in(ue_sub["user_key"], value_set=users_pa).to_numpy(zero_copy_only=False).astype(np.int32)
    ti_np = ue_sub["time_index"].to_numpy().astype(np.int32)
    ik_np = ue_sub["item_key"].to_numpy().astype(np.int32)
    cart_np = ue_sub["add_to_cart_order"].to_numpy().astype(np.int32) if has_cart else np.arange(len(ti_np), dtype=np.int32)
    del ue_sub

    order = np.lexsort((cart_np, ti_np, uid_np))
    uid_s = uid_np[order]
    u_ti = ti_np[order]
    u_ik = ik_np[order]
    del uid_np, ti_np, ik_np, cart_np, order
    u_counts = np.bincount(uid_s, minlength=len(te_users_sorted)).astype(np.int64)
    u_offsets = np.zeros(len(te_users_sorted) + 1, dtype=np.int64)
    u_offsets[1:] = np.cumsum(u_counts)
    u_to_idx = {u: i for i, u in enumerate(te_users_sorted)}

    needed_iks: set[int] = set()
    for c_row in te_tbl["candidates"].to_pylist():
        needed_iks.update(int(x) for x in c_row)
    if u_ik.size > 0:
        needed_iks.update(int(x) for x in np.unique(u_ik).tolist())

    items_tbl = pq.read_table(
        str(data_dir / "items.parquet"),
        columns=["item_key", "title", "category_l1", "category_l3"],
    )
    dept_vocab: dict[str, int] = {}
    aisle_vocab: dict[str, int] = {}
    ik_dept_id = np.zeros(max_ik + 1, dtype=np.int32)
    ik_aisle_id = np.zeros(max_ik + 1, dtype=np.int32)
    title_word_sets: list[frozenset[str]] = [frozenset()] * (max_ik + 1)
    cat_dl = np.zeros(max_ik + 1, dtype=np.float64)
    inv_word: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    inv_c3: dict[str, list[int]] = collections.defaultdict(list)
    word_lens = np.zeros(max_ik + 1, dtype=np.int32)
    c3_lens = np.zeros(max_ik + 1, dtype=np.int32)

    for ik_r, ti_r, d_r, a_r in zip(
        items_tbl["item_key"].to_pylist(),
        items_tbl["title"].to_pylist(),
        items_tbl["category_l1"].to_pylist(),
        items_tbl["category_l3"].to_pylist(),
    ):
        ik = int(ik_r)
        if ik not in needed_iks:
            continue
        ti = str(ti_r or "")
        d_s = str(d_r or "")
        a_s = str(a_r or "")
        if d_s:
            ik_dept_id[ik] = dept_vocab.setdefault(d_s, len(dept_vocab) + 1)
        if a_s:
            ik_aisle_id[ik] = aisle_vocab.setdefault(a_s, len(aisle_vocab) + 1)
        toks = [w for w in _tokenize_en(ti) if w in allowed_words]
        cat_dl[ik] = float(len(toks))
        tf: dict[str, int] = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        wset = frozenset(tf.keys())
        title_word_sets[ik] = wset
        word_lens[ik] = len(wset)
        for w, cnt in tf.items():
            inv_word[w].append((ik, cnt))
        c3s = frozenset(g for g in _char_3grams(ti) if g in allowed_c3)
        c3_lens[ik] = len(c3s)
        for g in c3s:
            inv_c3[g].append(ik)

    unique_queries = sorted({str(q or "") for q in te_tbl["query"].to_pylist()})
    n_q = len(unique_queries)
    q_to_id = {q: idx for idx, q in enumerate(unique_queries)}
    bm25_qmat = np.zeros((n_q, max_ik + 1), dtype=np.float64)
    tok_rec_qmat = np.zeros((n_q, max_ik + 1), dtype=np.float32)
    word_jac_qmat = np.zeros((n_q, max_ik + 1), dtype=np.float32)
    c3_jac_qmat = np.zeros((n_q, max_ik + 1), dtype=np.float32)
    dl_norm = BM25_K1 * (1.0 - BM25_B + BM25_B * cat_dl / train_avgdl)

    for q_idx, q_str in enumerate(unique_queries):
        q_toks = [w for w in _tokenize_en(q_str) if w in allowed_words]
        if q_toks:
            for qt in q_toks:
                idf = cat_idf.get(qt, 0.0)
                postings = inv_word.get(qt)
                if not postings or idf == 0.0:
                    continue
                p_iks = np.array([p[0] for p in postings], dtype=np.int32)
                p_tfs = np.array([p[1] for p in postings], dtype=np.float64)
                bm25_qmat[q_idx, p_iks] += idf * (p_tfs * (BM25_K1 + 1.0)) / (p_tfs + dl_norm[p_iks])
            q_wset = set(q_toks)
            hit_w = np.zeros(max_ik + 1, dtype=np.int32)
            for qw in q_wset:
                postings = inv_word.get(qw)
                if postings:
                    hit_w[np.array([p[0] for p in postings], dtype=np.int32)] += 1
            nz = np.flatnonzero(hit_w)
            if nz.size > 0:
                hw = hit_w[nz].astype(np.float32)
                tok_rec_qmat[q_idx, nz] = hw / float(len(q_wset))
                word_jac_qmat[q_idx, nz] = hw / np.maximum(1, len(q_wset) + word_lens[nz] - hit_w[nz]).astype(np.float32)
        q_c3 = {g for g in _char_3grams(q_str) if g in allowed_c3}
        if q_c3:
            hit_c3 = np.zeros(max_ik + 1, dtype=np.int32)
            for g in q_c3:
                p_list = inv_c3.get(g)
                if p_list:
                    hit_c3[np.asarray(p_list, dtype=np.int32)] += 1
            nz3 = np.flatnonzero(hit_c3)
            if nz3.size > 0:
                hc = hit_c3[nz3].astype(np.float32)
                c3_jac_qmat[q_idx, nz3] = hc / np.maximum(1, len(q_c3) + c3_lens[nz3] - hit_c3[nz3]).astype(np.float32)

    sids_raw = te_tbl["session_id"].to_numpy().astype(np.int64)
    sort_perm = np.argsort(sids_raw, kind="mergesort")
    if not bool(np.array_equal(sort_perm, np.arange(len(sids_raw)))):
        te_tbl = te_tbl.take(pa.array(sort_perm))

    sids = te_tbl["session_id"].to_numpy().astype(np.int64)
    users_list = [str(u) for u in te_tbl["user_key"].to_pylist()]
    tis = te_tbl["time_index"].to_numpy().astype(np.int32)
    queries = [str(q or "") for q in te_tbl["query"].to_pylist()]
    cands_list = te_tbl["candidates"].to_pylist()
    purch_list = te_tbl["purchased"].to_pylist()

    n_sess = len(sids)
    k_cands = len(cands_list[0])
    cands_mat = np.empty((n_sess, k_cands), dtype=np.int32)
    first_gold_idx_vec = np.empty(n_sess, dtype=np.int32)
    clss_out: list[str] = []
    traps_out = np.empty(n_sess, dtype=bool)
    x37_mat = np.empty((n_sess, k_cands, 37), dtype=np.float32)
    bp_mat = np.empty((n_sess, k_cands), dtype=np.float32)
    pop_sc_mat = np.empty((n_sess, k_cands), dtype=np.float64)
    bm25_sc_mat = np.empty((n_sess, k_cands), dtype=np.float64)
    mem_pop_sc_mat = np.empty((n_sess, k_cands), dtype=np.float64)
    mem_cnt_sc_mat = np.empty((n_sess, k_cands), dtype=np.float64)

    f13_pop = (np.log1p(train_pop.astype(np.float64)) / 10.0).astype(np.float32)
    f21_u = (np.log1p(item_user_cnt.astype(np.float64)) / 10.0).astype(np.float32)
    f22_ro = (np.log1p(item_reorder_cnt.astype(np.float64)) / 10.0).astype(np.float32)
    f23_urp = ((item_repeat_user_cnt.astype(np.float64) + 1.0) / (item_user_cnt.astype(np.float64) + 10.0)).astype(np.float32)
    f24_ers = ((item_reorder_cnt.astype(np.float64) + 1.0) / (train_pop.astype(np.float64) + 10.0)).astype(np.float32)
    f25_ec = ((item_early_cart_cnt.astype(np.float64) + 1.0) / (train_pop.astype(np.float64) + 10.0)).astype(np.float32)
    log1p_pop_f32 = np.log1p(train_pop.astype(np.float64)).astype(np.float32)

    cached_key: tuple[str, int] | None = None
    cached_hist: dict[str, Any] | None = None
    co_scratch = np.zeros(max_ik + 1, dtype=np.float32)

    for row_i in range(n_sess):
        sid = int(sids[row_i])
        uk = users_list[row_i]
        T = int(tis[row_i])
        q_str = queries[row_i]
        c_row = [int(x) for x in cands_list[row_i]]
        cands = np.asarray(c_row, dtype=np.int32)
        cands_mat[row_i] = cands

        p_row = [int(x) for x in (purch_list[row_i] or [])]
        first_gold_ik = first_pos_by_sid[sid][0] if sid in first_pos_by_sid else p_row[0]
        first_gold_idx_vec[row_i] = c_row.index(first_gold_ik)

        uk_key = (uk, T)
        if uk_key == cached_key and cached_hist is not None:
            uh = cached_hist
        else:
            uidx = u_to_idx.get(uk, -1)
            st, en = int(u_offsets[uidx]), int(u_offsets[uidx + 1])
            ev_tis = u_ti[st:en]
            ev_iks = u_ik[st:en]
            if ev_tis.size > 0 and int(ev_tis[-1]) >= T:
                cut = int(np.searchsorted(ev_tis, T, side="left"))
                ev_tis = ev_tis[:cut]
                ev_iks = ev_iks[:cut]
            n_ev = int(ev_iks.size)
            hcnt: dict[int, int] = {}
            hlast: dict[int, int] = {}
            hmin: dict[int, int] = {}
            recent3_cnt: dict[int, int] = {}
            aisle_cnt: dict[int, int] = {}
            recent3_dept_cnt: dict[int, int] = {}
            prev_ti = -1
            n_orders = 0
            n_recent3_ev = 0
            recent3_cut = T - 3
            for idx_e in range(n_ev):
                ik_e = int(ev_iks[idx_e])
                ti_e = int(ev_tis[idx_e])
                if ti_e != prev_ti:
                    n_orders += 1
                    prev_ti = ti_e
                hcnt[ik_e] = hcnt.get(ik_e, 0) + 1
                hlast[ik_e] = ti_e
                hmin[ik_e] = n_ev - 1 - idx_e
                aid_e = int(ik_aisle_id[ik_e])
                if aid_e > 0:
                    aisle_cnt[aid_e] = aisle_cnt.get(aid_e, 0) + 1
                if ti_e >= recent3_cut:
                    n_recent3_ev += 1
                    recent3_cnt[ik_e] = recent3_cnt.get(ik_e, 0) + 1
                    did_e = int(ik_dept_id[ik_e])
                    if did_e > 0:
                        recent3_dept_cnt[did_e] = recent3_dept_cnt.get(did_e, 0) + 1
            n_distinct = len(hcnt)
            u_rep = float(n_ev - n_distinct) / float(max(1, n_ev))
            u_aconc = float(max(aisle_cnt.values())) / float(max(1, n_ev)) if aisle_cnt else 0.0
            recent15: list[int] = []
            seen_r: set[int] = set()
            for idx_e in range(n_ev - 1, -1, -1):
                ik_e = int(ev_iks[idx_e])
                if ik_e not in seen_r:
                    seen_r.add(ik_e)
                    recent15.append(ik_e)
                    if len(recent15) >= 15:
                        break
            recent_wsets = tuple(title_word_sets[x] for x in recent15[:10] if title_word_sets[x])
            staple_sorted = sorted(hcnt.keys(), key=lambda x: (-hcnt[x], hmin[x]))[:10]
            staple_wsets = tuple(title_word_sets[x] for x in staple_sorted if title_word_sets[x])
            uh = dict(
                n_ev=n_ev,
                n_recent3_ev=n_recent3_ev,
                n_orders=n_orders,
                u_rep=u_rep,
                u_aisle_conc=u_aconc,
                hcnt=hcnt,
                hlast=hlast,
                hmin=hmin,
                recent3_cnt=recent3_cnt,
                aisle_cnt=aisle_cnt,
                recent3_dept_cnt=recent3_dept_cnt,
                recent_wsets=recent_wsets,
                staple_wsets=staple_wsets,
                recent15_iks=tuple(recent15),
            )
            cached_key = uk_key
            cached_hist = uh

        hcnt = uh["hcnt"]
        in_mem_arr = np.array([int(c) in hcnt for c in cands], dtype=bool)
        cnt_arr = np.array([hcnt.get(int(c), 0) for c in cands], dtype=np.int32)
        s_cls, s_trap = eval_slice_map[sid]
        clss_out.append(s_cls)
        traps_out[row_i] = s_trap

        qid = q_to_id[q_str]
        bm_sc = bm25_qmat[qid, cands]
        q_trec = tok_rec_qmat[qid, cands]
        q_wjac = word_jac_qmat[qid, cands]
        q_c3jac = c3_jac_qmat[qid, cands]

        pop_sc = train_pop[cands].astype(np.float64)
        pop_sc_mat[row_i] = pop_sc
        bm25_sc_mat[row_i] = bm_sc
        mem_pop_sc_mat[row_i] = np.where(in_mem_arr, 1e9, 0.0) + pop_sc
        mem_cnt_sc_mat[row_i] = np.where(in_mem_arr, 1e9 * cnt_arr.astype(np.float64), 0.0) + pop_sc

        rng_bm = random.Random(f"inst-bm25-{sid}")
        bm_order = sorted(range(k_cands), key=lambda idx: -float(bm_sc[idx]) - 1e-9 * rng_bm.random())
        bm_rk = np.empty(k_cands, dtype=np.float32)
        for rk_pos, ci in enumerate(bm_order, start=1):
            bm_rk[ci] = float(rk_pos)
        bm_f32 = bm_sc.astype(np.float32)
        bmm = float(bm_f32.mean())
        bms = float(bm_f32.std()) + 1e-6

        sc_base = log1p_pop_f32[cands] - 0.5 * np.log(bm_rk)
        bp = (sc_base - float(sc_base.mean())).astype(np.float32)
        bp_mat[row_i] = bp

        touched_iks: list[np.ndarray] = []
        for h_ik in uh["recent15_iks"]:
            nbr_row = co_nbrs[h_ik]
            val_row = co_vals[h_ik]
            nz_mask = nbr_row > 0
            if bool(nz_mask.any()):
                nb = nbr_row[nz_mask]
                vl = val_row[nz_mask]
                co_scratch[nb] = np.maximum(co_scratch[nb], vl)
                touched_iks.append(nb)
        cand_copurch = co_scratch[cands].copy()
        for nb in touched_iks:
            co_scratch[nb] = 0.0

        n_ev = int(uh["n_ev"])
        n_r3_ev = int(uh["n_recent3_ev"])
        n_orders = int(uh["n_orders"])
        inv_nev = 1.0 / float(n_ev) if n_ev > 0 else 0.0
        inv_nr3ev = 1.0 / float(n_r3_ev) if n_r3_ev > 0 else 0.0
        inv_nord = 1.0 / float(n_orders) if n_orders > 0 else 0.0

        feats = np.empty((k_cands, 34), dtype=np.float32)
        feats[:, 0] = in_mem_arr.astype(np.float32)
        feats[:, 1] = (cnt_arr >= 2).astype(np.float32)
        feats[:, 3] = np.log1p(cnt_arr.astype(np.float32)) / 3.0
        feats[:, 5] = cnt_arr.astype(np.float32) * inv_nord
        feats[:, 13] = f13_pop[cands]
        feats[:, 14] = -np.log(bm_rk) / 4.0
        feats[:, 15] = (bm_f32 - bmm) / bms
        feats[:, 16] = float(uh["u_rep"])
        feats[:, 17] = math.log1p(n_orders) / 4.5
        feats[:, 18] = float(uh["u_aisle_conc"])
        feats[:, 19] = math.log1p(n_ev) / 6.0
        feats[:, 20] = 1.0 if bool(in_mem_arr.any()) else 0.0
        feats[:, 21] = f21_u[cands]
        feats[:, 22] = f22_ro[cands]
        feats[:, 23] = f23_urp[cands]
        feats[:, 24] = f24_ers[cands]
        feats[:, 25] = f25_ec[cands]
        feats[:, 26] = q_trec
        feats[:, 27] = q_wjac
        feats[:, 28] = q_c3jac
        feats[:, 29] = bm_f32 / 10.0
        feats[:, 30] = f13_pop[cands] * q_c3jac
        feats[:, 33] = cand_copurch

        hlast = uh["hlast"]
        hmin = uh["hmin"]
        recent3_cnt = uh["recent3_cnt"]
        aisle_cnt = uh["aisle_cnt"]
        recent3_dept_cnt = uh["recent3_dept_cnt"]
        recent_wsets = uh["recent_wsets"]
        staple_wsets = uh["staple_wsets"]

        for i in range(k_cands):
            c = int(cands[i])
            in_m = bool(in_mem_arr[i])
            feats[i, 2] = (1.0 / (1.0 + float(hmin[c]))) if in_m else 0.0
            feats[i, 4] = (math.log1p(max(0, T - hlast[c])) / 4.0) if in_m else 1.0
            aid_c = int(ik_aisle_id[c])
            ac = aisle_cnt.get(aid_c, 0)
            feats[i, 6] = 1.0 if ac > 0 else 0.0
            feats[i, 7] = float(ac) * inv_nev
            did_c = int(ik_dept_id[c])
            r3_dc = recent3_dept_cnt.get(did_c, 0)
            feats[i, 8] = 1.0 if r3_dc > 0 else 0.0
            feats[i, 31] = float(r3_dc) * inv_nr3ev
            r3c = recent3_cnt.get(c, 0)
            feats[i, 32] = math.log1p(r3c) / 1.5 if r3c > 0 else 0.0
            cw = title_word_sets[c]
            mjr = max(len(cw & hw) / len(cw | hw) for hw in recent_wsets) if (cw and recent_wsets) else 0.0
            mjs = max(len(cw & hw) / len(cw | hw) for hw in staple_wsets) if (cw and staple_wsets) else 0.0
            feats[i, 9] = mjr
            feats[i, 10] = mjs
            feats[i, 11] = 0.0 if in_m else mjr
            feats[i, 12] = 0.0 if in_m else mjs

        x37_mat[row_i] = _augment_row_37(feats, bp)

    if verify_anchors:
        for name, sc_m in (
            ("pop", pop_sc_mat),
            ("bm25", bm25_sc_mat),
            ("mem_pop", mem_pop_sc_mat),
            ("mem_cnt_pop", mem_cnt_sc_mat),
        ):
            ana = compute_session_ranks_and_analytic_matrices(sids, cands_mat, first_gold_idx_vec, sc_m)["analytic_mat"]
            got = round(float(ana[:, 0].mean()), 4)
            exp = EXPECTED_V2_TEST_ANCHOR_MRRS[name]
            if got != exp:
                raise AssertionError(f"Locked test anchor {name} mismatch: got {got:.4f}, expected {exp:.4f}")

    out_test_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_test_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        str(tmp_p),
        split_name=np.array("test"),
        sids=sids,
        users=np.asarray(users_list, dtype="U32"),
        clss=np.asarray(clss_out, dtype="U32"),
        traps=traps_out,
        cands=cands_mat,
        first_gold_idx=first_gold_idx_vec,
        x37=x37_mat,
        base_prior=bp_mat,
        pop_scores=pop_sc_mat,
        bm25_scores=bm25_sc_mat,
        mem_pop_scores=mem_pop_sc_mat,
        mem_cnt_pop_scores=mem_cnt_sc_mat,
    )
    os.replace(str(tmp_p), str(out_test_npz))
    return out_test_npz
