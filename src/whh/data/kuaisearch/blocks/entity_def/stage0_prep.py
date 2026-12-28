"""Phase 1 Stage-0 Orchestrator (`rl-v12t2-prep` 1xL40S 128Gi): Builds Blocks D, E, F + `data_quality_audit.md` & `stats.json`."""
from __future__ import annotations

import argparse
import bisect
import collections
import datetime
import json
import math
import pickle
import subprocess
import time
from pathlib import Path
from typing import Any

import jieba
import numpy as np

from . import N_BUCKETS, TRAIN_CUT, WARMUP_BUCKETS, WARMUP_CUT
from .audit_report import (
    STORE_TYPE_LABELS,
    build_20_random_session_spot_checks,
    compute_gold_vs_neg_feature_separation,
    render_data_quality_audit_markdown,
    summarize_split_demographics,
)
from .block_d_behav_graph import (
    BLOCK_D_FEATURE_NAMES,
    build_chronological_behav_graph_block,
    save_block_d_npz,
)
from .block_e_user_demo import (
    BLOCK_E_FEATURE_NAMES,
    DemographicPriorAccumulator,
    build_sess_demo12_array,
    load_users_demographics_jsonl,
    save_block_e_npz,
)
from .block_f_seller_sem import (
    BLOCK_F_FEATURE_NAMES,
    build_seller_sem_features_for_split,
    char_bigrams_set,
    classify_store_type_flags,
    extract_seller_names_strict_no_raw_id,
    recover_strict_train_w2v_tokens_gpu,
    save_block_f_npz,
    strip_generic_store_terms,
)
from .data_cache import load_clean_shared_cache
from .metrics import cgroup_mem_gb
from .paths import iter_parquet_batches_safe, read_parquet_safe
from whh import config as whh_config

BAD_BRAND_STR = frozenset(
    {"null", "none", "其他", "其他/other", "无", "无品牌", "others", "other", "品牌", "暂无", "不详", "-", "unknown", ""}
)


def _clean_meta_str(val: Any, is_null_flag: Any = None) -> str:
    if is_null_flag and str(is_null_flag).strip().lower() not in ("", "false", "0", "none"):
        return ""
    s = " ".join(str(val or "").strip().split())
    return "" if s.lower() in BAD_BRAND_STR else s


def run_stage0_track2_prep(
    ks_dir: str | Path,
    users_jsonl_path: str | Path,
    items_jsonl_path: str | Path,
    item_key_map_path: str | Path,
    cache_dir: str | Path,
    supplement_dir: str | Path,
    text_cache_dir: str | Path,
    qwen3_cache_dir: str | Path,
    dev_split_json_path: str | Path,
    out_dir: str | Path,
    max_query_tokens: int = 80_000,
    min_extra_graph_item_freq: int = 2,
    user_timeline_window: int = 25,
    device_str: str = "cuda",
    log_fn=print,
) -> dict[str, Any]:
    t0 = time.time()
    ks_p = Path(ks_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    jieba.initialize()

    dev_splits = json.loads(Path(dev_split_json_path).read_text(encoding="utf-8"))
    locked_dev5000_set = {int(x) for x in dev_splits["dev5000"]}
    dev_holdout_set = {int(x) for x in dev_splits["dev_holdout"]}
    assert len(locked_dev5000_set) == 5000 and len(dev_holdout_set) == 15738

    log_fn(f"[Prep 1/7] Loading audited 138k train + locked dev5000 splits & text banks (mem={cgroup_mem_gb()}GB)...")
    tr_sp, dv_sp, _, banks, _ = load_clean_shared_cache(
        cache_dir=cache_dir,
        dense_tier="qwen3_8b",
        dense_cache_dir=qwen3_cache_dir,
        supplement_dir=supplement_dir,
        use_e1=True,
        use_jina=False,
        use_w2v=True,
    )
    assert set(dv_sp.session_ids.tolist()) == locked_dev5000_set
    n_orig_items = len(banks.item_raw_key) - 1
    orig_item_keys_list = banks.item_raw_key[1:].tolist()
    orig_item_to_local = {int(ik): lid for lid, ik in enumerate(orig_item_keys_list, start=1)}

    with open(Path(text_cache_dir) / "text_banks.pkl", "rb") as fh:
        tb = pickle.load(fh)
    orig_query_texts: list[str] = [str(x or "") for x in tb["query_texts"]]
    del tb

    tr_query_texts = [orig_query_texts[int(q)] if 0 <= int(q) < len(orig_query_texts) else "" for q in tr_sp.query_bank_idx.tolist()]
    dv_query_texts = [orig_query_texts[int(q)] if 0 <= int(q) < len(orig_query_texts) else "" for q in dv_sp.query_bank_idx.tolist()]

    log_fn(f"[Prep 2/7] Loading & hashing users_train.jsonl (`ks-v1:` SHA256[:16], zero raw user_id)...")
    user_map, user_raw_meta = load_users_demographics_jsonl(users_jsonl_path)
    tr_sess_demo, tr_sess_g, tr_sess_a, tr_sess_p = build_sess_demo12_array(tr_sp.user_keys, user_map)
    dv_sess_demo, dv_sess_g, dv_sess_a, dv_sess_p = build_sess_demo12_array(dv_sp.user_keys, user_map)

    # Reconstruct exact 10 chronological `< TRAIN_CUT` bucket boundaries matching splits_core.pkl
    tr_lab = read_parquet_safe(
        ks_p / "labels.parquet",
        columns=["session_id", "part", "row_type", "purchase_item_key"],
        filters=[("part", "=", "train"), ("row_type", "=", "purchase")],
    ).to_pylist()
    first_tr_pik: dict[int, int] = {}
    for r in tr_lab:
        first_tr_pik.setdefault(int(r["session_id"]), int(r["purchase_item_key"]))
    del tr_lab

    log_fn(f"[Prep 3/7] Scanning ALL <1,546,477 train sessions from sessions.parquet (mem={cgroup_mem_gb()}GB)...")
    pur_tr_time: dict[int, int] = {}
    interacted_item_cnt: collections.Counter[int] = collections.Counter()
    active_demo_items_set: set[int] = set(orig_item_to_local.keys())
    query_inter_cnt: collections.Counter[str] = collections.Counter()
    lt_train_sessions: list[tuple[int, int, str, str, list[int], list[int], list[int]]] = []
    n_2m_user_demo_hits = 0

    for batch in iter_parquet_batches_safe(
        ks_p / "sessions.parquet",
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
            if p_r != "train" or t >= TRAIN_CUT:
                continue
            sid = int(sid_r)
            if sid in locked_dev5000_set or sid in dev_holdout_set:
                raise AssertionError(f"HARD SEAL LOCK VIOLATION: holdout/dev5000 sid={sid} found in <TRAIN_CUT scan!")
            uk = str(u_r)
            if uk in user_map:
                n_2m_user_demo_hits += 1
            cands = [int(x) for x in (c_r or [])]
            clks = [int(x) for x in (clk_r or [])]
            purs = [int(x) for x in (pur_r or [])]
            qs = " ".join(str(q_r or "").strip().split())

            if sid in first_tr_pik and first_tr_pik[sid] in cands:
                pur_tr_time[sid] = t

            for x in clks:
                interacted_item_cnt[x] += 1
            for x in purs:
                interacted_item_cnt[x] += 2
            if qs and (clks or purs):
                query_inter_cnt[qs] += 1

            lt_train_sessions.append((t, sid, uk, qs, cands, clks, purs))

    valid_tr_sids = sorted(pur_tr_time.keys(), key=lambda s: (pur_tr_time[s], s))
    bucket_edges = [pur_tr_time[valid_tr_sids[int(i * len(valid_tr_sids) / N_BUCKETS)]] for i in range(N_BUCKETS)]
    bucket_edges.append(TRAIN_CUT)
    assert bucket_edges[WARMUP_BUCKETS] == WARMUP_CUT, f"Warmup cut drift: {bucket_edges[WARMUP_BUCKETS]} != {WARMUP_CUT}"
    sel_tr_verify = [s for s in valid_tr_sids if pur_tr_time[s] >= WARMUP_CUT]
    assert sel_tr_verify == tr_sp.session_ids.tolist(), "Chronological train_138k session reconstruction mismatch!"
    del first_tr_pik, valid_tr_sids, sel_tr_verify

    # Map every train_138k row to its exact chronological bucket `b in {2..9}`
    inner_cuts = bucket_edges[1:N_BUCKETS]  # 9 internal cuts -> bisect_right yields 0..9
    tr_row_buckets = np.array(
        [bisect.bisect_right(inner_cuts, pur_tr_time[int(s)]) for s in tr_sp.session_ids.tolist()],
        dtype=np.int32,
    )
    assert int(tr_row_buckets.min()) >= WARMUP_BUCKETS and int(tr_row_buckets.max()) < N_BUCKETS
    del pur_tr_time

    # Also include `< TRAIN_CUT` user_events items so pre-session `< T` user timelines connect into the graph
    ue_extra_by_user: dict[str, list[tuple[int, int, int, float]]] = collections.defaultdict(list)
    seen_sess_ids = {s for _, s, _, _, _, _, _ in lt_train_sessions}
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
            te = int(t_r)
            if te >= TRAIN_CUT or ik_r is None:
                continue
            esid = int(esid_r)
            if esid in locked_dev5000_set or esid in dev_holdout_set:
                raise AssertionError(f"HARD SEAL LOCK VIOLATION in user_events sid={esid}")
            iki = int(ik_r)
            interacted_item_cnt[iki] += 2 if ty_r == "purchase" else 1
            if esid not in seen_sess_ids:
                ue_extra_by_user[str(u_r)].append((te, esid, iki, 3.0 if ty_r == "purchase" else 1.0))
    del seen_sess_ids

    # Build unified graph item vocabulary: index 0 = pad, 1..n_orig_items = orig catalog items, then extra >=2-freq `< TRAIN_CUT` items
    extra_graph_items = sorted(
        ik for ik, cnt in interacted_item_cnt.items() if (ik not in orig_item_to_local and cnt >= min_extra_graph_item_freq)
    )
    n_graph_items = 1 + n_orig_items + len(extra_graph_items)
    item_key_to_gid: dict[int, int] = dict(orig_item_to_local)
    for off, ik in enumerate(extra_graph_items, start=1):
        item_key_to_gid[ik] = n_orig_items + off
    orig_local_to_gid = np.arange(n_orig_items + 1, dtype=np.int64)
    active_demo_items_set.update(extra_graph_items)

    # Build active query & query-token vocabularies strictly from `< TRAIN_CUT` interacted queries
    active_queries_sorted = [q for q, _ in sorted(query_inter_cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
    q_to_gid: dict[str, int] = {q: idx for idx, q in enumerate(active_queries_sorted, start=1)}
    n_graph_queries = len(q_to_gid) + 1

    tok_df: collections.Counter[str] = collections.Counter()
    q_tokenized_cache: dict[str, list[str]] = {}
    for qs, q_freq in query_inter_cnt.items():
        toks = [t for t in jieba.lcut(qs, cut_all=False) if t and not t.isspace()]
        if toks:
            q_tokenized_cache[qs] = toks
            for ut in set(toks):
                tok_df[ut] += q_freq
    top_q_toks = [t for t, _ in tok_df.most_common(max_query_tokens)]
    tok_to_tid = {t: idx for idx, t in enumerate(top_q_toks, start=1)}
    n_graph_tokens = len(tok_to_tid) + 1
    tot_q_docs = float(max(1, sum(query_inter_cnt.values())))
    tok_idf = {
        tok_to_tid[t]: math.log(1.0 + tot_q_docs / float(tok_df[t] + 1.0))
        for t in top_q_toks
    }
    del query_inter_cnt, tok_df, top_q_toks

    def _encode_split_queries(q_texts: list[str]) -> tuple[np.ndarray, list[list[int]], list[list[float]]]:
        q_gids = np.zeros(len(q_texts), dtype=np.int64)
        t_ids_out: list[list[int]] = []
        t_idfs_out: list[list[float]] = []
        for idx, qt in enumerate(q_texts):
            qs = " ".join((qt or "").strip().split())
            if not qs:
                t_ids_out.append([])
                t_idfs_out.append([])
                continue
            q_gids[idx] = q_to_gid.get(qs, 0)
            toks = q_tokenized_cache.get(qs)
            if toks is None:
                toks = [t for t in jieba.lcut(qs, cut_all=False) if t and not t.isspace()]
            seen_t: list[int] = []
            for t in toks:
                tid = tok_to_tid.get(t, 0)
                if tid > 0 and tid not in seen_t:
                    seen_t.append(tid)
            t_ids_out.append(seen_t)
            t_idfs_out.append([tok_idf[tid] for tid in seen_t])
        return q_gids, t_ids_out, t_idfs_out

    tr_q_gid, tr_q_tok_ids, tr_q_tok_idfs = _encode_split_queries(tr_query_texts)
    dv_q_gid, dv_q_tok_ids, dv_q_tok_idfs = _encode_split_queries(dv_query_texts)

    log_fn(
        f"[Prep 4/7] Reading permitted items.parquet metadata (NO product_key!) for {len(item_key_to_gid):,} active items "
        f"& streaming items_train.jsonl seller_name (mem={cgroup_mem_gb()}GB)..."
    )
    max_active_ik = max(item_key_to_gid.keys())
    active_bmp = np.zeros(max_active_ik + 1, dtype=np.bool_)
    for ik in item_key_to_gid:
        if ik >= 0:
            active_bmp[ik] = True

    item_to_cat = np.zeros(n_graph_items, dtype=np.int32)
    item_to_sel = np.zeros(n_graph_items, dtype=np.int32)
    item_to_brand = np.zeros(n_graph_items, dtype=np.int32)
    cat_vocab: dict[str, int] = {}
    sel_vocab: dict[int, int] = {}
    brand_vocab: dict[str, int] = {}

    local_item_titles = [""] * (n_orig_items + 1)
    local_item_cats = [""] * (n_orig_items + 1)
    local_item_brands = [""] * (n_orig_items + 1)
    local_item_w2v_texts = [""] * (n_orig_items + 1)
    strict_train_orig_mask = np.zeros(n_orig_items + 1, dtype=np.bool_)

    for batch in iter_parquet_batches_safe(
        ks_p / "items.parquet",
        columns=[
            "item_key", "title", "category_l1", "category_l2", "category_l3",
            "category_key", "brand_name", "brand_is_null", "seller_key",
        ],
        batch_size=500_000,
    ):
        iks_np = batch.column("item_key").to_numpy()
        in_b = (iks_np >= 0) & (iks_np <= max_active_ik)
        keep_m = np.zeros(len(iks_np), dtype=np.bool_)
        keep_m[in_b] = active_bmp[iks_np[in_b]]
        if not np.any(keep_m):
            continue
        import pyarrow as pa

        sub = batch.filter(pa.array(keep_m))
        for ik_r, ti_r, l1_r, l2_r, l3_r, ck_r, br_r, bn_r, sk_r in zip(
            sub.column("item_key").to_pylist(),
            sub.column("title").to_pylist(),
            sub.column("category_l1").to_pylist(),
            sub.column("category_l2").to_pylist(),
            sub.column("category_l3").to_pylist(),
            sub.column("category_key").to_pylist(),
            sub.column("brand_name").to_pylist(),
            sub.column("brand_is_null").to_pylist(),
            sub.column("seller_key").to_pylist(),
        ):
            ik = int(ik_r)
            gid = item_key_to_gid[ik]
            ck_c = _clean_meta_str(ck_r) or _clean_meta_str(l3_r) or _clean_meta_str(l2_r)
            br_c = _clean_meta_str(br_r, bn_r)
            if ck_c:
                cid = cat_vocab.get(ck_c)
                if cid is None:
                    cid = len(cat_vocab) + 1
                    cat_vocab[ck_c] = cid
                item_to_cat[gid] = cid
            if sk_r is not None:
                ski = int(sk_r)
                sid_c = sel_vocab.get(ski)
                if sid_c is None:
                    sid_c = len(sel_vocab) + 1
                    sel_vocab[ski] = sid_c
                item_to_sel[gid] = sid_c
            if br_c:
                bid = brand_vocab.get(br_c)
                if bid is None:
                    bid = len(brand_vocab) + 1
                    brand_vocab[br_c] = bid
                item_to_brand[gid] = bid

            if gid <= n_orig_items:
                ti_c = " ".join(str(ti_r or "").split())
                l1_c, l2_c, l3_c = _clean_meta_str(l1_r), _clean_meta_str(l2_r), _clean_meta_str(l3_r)
                local_item_titles[gid] = ti_c
                local_item_cats[gid] = ck_c
                local_item_brands[gid] = br_c
                local_item_w2v_texts[gid] = " ".join(x for x in (ti_c, l1_c, l2_c, l3_c) if x)
    del active_bmp

    # Extract `seller_name` via isolated raw-ID-free helper on all active `< TRAIN_CUT` + catalog items
    ik_to_sname, seller_join_stats = extract_seller_names_strict_no_raw_id(
        item_key_map_path=item_key_map_path,
        items_train_jsonl_path=items_jsonl_path,
        needed_item_keys=set(item_key_to_gid.keys()),
        log_fn=log_fn,
    )

    gid_store_type = np.zeros(n_graph_items, dtype=np.int32)
    local_item_flags5 = np.zeros((n_orig_items + 1, 5), dtype=np.float32)
    local_item_snames = [""] * (n_orig_items + 1)
    local_item_core_sname = [""] * (n_orig_items + 1)
    local_item_bigrams: list[set[str]] = [set() for _ in range(n_orig_items + 1)]
    sname_bigram_df: collections.Counter[str] = collections.Counter()

    for ik, gid in item_key_to_gid.items():
        sn = ik_to_sname.get(ik, "")
        br_s = local_item_brands[gid] if gid <= n_orig_items else ""
        f0, f1, f2, f3, f4, st_id = classify_store_type_flags(sn, br_s)
        gid_store_type[gid] = st_id
        if gid <= n_orig_items:
            local_item_snames[gid] = sn
            local_item_flags5[gid] = (f0, f1, f2, f3, f4)
            core_s = strip_generic_store_terms(sn)
            local_item_core_sname[gid] = core_s
            bgs = char_bigrams_set(core_s or sn)
            local_item_bigrams[gid] = bgs
    del ik_to_sname

    log_fn(f"[Prep 5/7] Chronologically binning 2.06M <TRAIN_CUT sessions across 10 buckets (mem={cgroup_mem_gb()}GB)...")
    # Sort `< TRAIN_CUT` sessions chronologically so user timelines & bucket assignments are strictly causal
    lt_train_sessions.sort(key=lambda x: (x[0], x[1]))

    ii_src_b: list[list[int]] = [[] for _ in range(N_BUCKETS)]
    ii_dst_b: list[list[int]] = [[] for _ in range(N_BUCKETS)]
    ii_wt_b: list[list[float]] = [[] for _ in range(N_BUCKETS)]

    qi_src_b: list[list[int]] = [[] for _ in range(N_BUCKETS)]
    qi_dst_b: list[list[int]] = [[] for _ in range(N_BUCKETS)]
    qi_wt_b: list[list[float]] = [[] for _ in range(N_BUCKETS)]

    ti_src_b: list[list[int]] = [[] for _ in range(N_BUCKETS)]
    ti_dst_b: list[list[int]] = [[] for _ in range(N_BUCKETS)]
    ti_wt_b: list[list[float]] = [[] for _ in range(N_BUCKETS)]

    demo_imp_b: list[tuple[list[int], list[int], list[int], list[int]]] = [([], [], [], []) for _ in range(N_BUCKETS)]
    demo_clk_b: list[tuple[list[int], list[int], list[int], list[int]]] = [([], [], [], []) for _ in range(N_BUCKETS)]
    demo_pur_b: list[tuple[list[int], list[int], list[int], list[int]]] = [([], [], [], []) for _ in range(N_BUCKETS)]

    stype_imp_b = np.zeros((N_BUCKETS, 6), dtype=np.float64)
    stype_clk_b = np.zeros((N_BUCKETS, 6), dtype=np.float64)
    stype_pur_b = np.zeros((N_BUCKETS, 6), dtype=np.float64)

    # Maintain per-user chronological deque of recent distinct `(gid, weight)` interactions
    user_recent: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
    for uk, evs in ue_extra_by_user.items():
        evs.sort(key=lambda x: x[0])
        for te, _, iki, wt in evs:
            gid = item_key_to_gid.get(iki, 0)
            if gid <= 0:
                continue
            b = bisect.bisect_right(inner_cuts, te)
            hist_u = user_recent[uk]
            for back_step, (prev_gid, prev_wt) in enumerate(reversed(hist_u[-user_timeline_window:]), start=1):
                if prev_gid == gid:
                    continue
                pair_w = float((prev_wt * wt) / math.sqrt(float(back_step)))
                ii_src_b[b].extend((prev_gid, gid))
                ii_dst_b[b].extend((gid, prev_gid))
                ii_wt_b[b].extend((pair_w, pair_w))
            hist_u.append((gid, wt))
            if len(hist_u) > user_timeline_window * 2:
                del hist_u[:-user_timeline_window]
    del ue_extra_by_user

    for t, _, uk, qs, cands, clks, purs in lt_train_sessions:
        b = bisect.bisect_right(inner_cuts, t)
        u_rec = user_map.get(uk)
        gi, ai, pi = (u_rec[0], u_rec[1], u_rec[2]) if u_rec is not None else (0, 0, 0)

        imp_l = demo_imp_b[b]
        for ci in cands:
            gid = item_key_to_gid.get(ci, 0)
            if gid > 0:
                if gid <= n_orig_items:
                    strict_train_orig_mask[gid] = True
                imp_l[0].append(gid)
                imp_l[1].append(gi)
                imp_l[2].append(ai)
                imp_l[3].append(pi)
                stype_imp_b[b, gid_store_type[gid]] += 1.0

        sess_item_wt: dict[int, float] = {}
        clk_l = demo_clk_b[b]
        for ci in clks:
            gid = item_key_to_gid.get(ci, 0)
            if gid > 0:
                sess_item_wt[gid] = max(sess_item_wt.get(gid, 0.0), 1.0)
                clk_l[0].append(gid)
                clk_l[1].append(gi)
                clk_l[2].append(ai)
                clk_l[3].append(pi)
                stype_clk_b[b, gid_store_type[gid]] += 1.0

        pur_l = demo_pur_b[b]
        for pi_ik in purs:
            gid = item_key_to_gid.get(pi_ik, 0)
            if gid > 0:
                sess_item_wt[gid] = 3.0
                pur_l[0].append(gid)
                pur_l[1].append(gi)
                pur_l[2].append(ai)
                pur_l[3].append(pi)
                stype_pur_b[b, gid_store_type[gid]] += 1.0

        if not sess_item_wt:
            continue

        sess_pairs = list(sess_item_wt.items())
        # Within-session co-click / click-to-purchase pairs
        if len(sess_pairs) > 1:
            for idx_a in range(len(sess_pairs)):
                ga, wa = sess_pairs[idx_a]
                for idx_b in range(idx_a + 1, len(sess_pairs)):
                    gb, wb = sess_pairs[idx_b]
                    pw = float(wa * wb)
                    ii_src_b[b].extend((ga, gb))
                    ii_dst_b[b].extend((gb, ga))
                    ii_wt_b[b].extend((pw, pw))

        # Cross-session `< T` user timeline co-interaction pairs
        hist_u = user_recent[uk]
        recent_slice = hist_u[-user_timeline_window:]
        for gid, wt in sess_pairs:
            if gid <= n_orig_items:
                strict_train_orig_mask[gid] = True
            for back_step, (prev_gid, prev_wt) in enumerate(reversed(recent_slice), start=1):
                if prev_gid == gid:
                    continue
                pw = float((prev_wt * wt) / math.sqrt(float(back_step)))
                ii_src_b[b].extend((prev_gid, gid))
                ii_dst_b[b].extend((gid, prev_gid))
                ii_wt_b[b].extend((pw, pw))
        for gid, wt in sess_pairs:
            hist_u.append((gid, wt))
        if len(hist_u) > user_timeline_window * 2:
            del hist_u[:-user_timeline_window]

        # Query-Item & QueryToken-Item bipartite edges
        if qs:
            q_gid = q_to_gid.get(qs, 0)
            toks = q_tokenized_cache.get(qs, [])
            t_ids = [tok_to_tid[tok] for tok in set(toks) if tok in tok_to_tid]
            for gid, wt in sess_pairs:
                if q_gid > 0:
                    qi_src_b[b].append(q_gid)
                    qi_dst_b[b].append(gid)
                    qi_wt_b[b].append(wt)
                for tid in t_ids:
                    ti_src_b[b].append(tid)
                    ti_dst_b[b].append(gid)
                    ti_wt_b[b].append(wt)

    n_lt_train_scanned = len(lt_train_sessions)
    del lt_train_sessions, user_recent, q_tokenized_cache

    bucket_ii_np = {
        b: (np.array(ii_src_b[b], dtype=np.int32), np.array(ii_dst_b[b], dtype=np.int32), np.array(ii_wt_b[b], dtype=np.float32))
        for b in range(N_BUCKETS)
        if ii_src_b[b]
    }
    bucket_qi_np = {
        b: (np.array(qi_src_b[b], dtype=np.int32), np.array(qi_dst_b[b], dtype=np.int32), np.array(qi_wt_b[b], dtype=np.float32))
        for b in range(N_BUCKETS)
        if qi_src_b[b]
    }
    bucket_ti_np = {
        b: (np.array(ti_src_b[b], dtype=np.int32), np.array(ti_dst_b[b], dtype=np.int32), np.array(ti_wt_b[b], dtype=np.float32))
        for b in range(N_BUCKETS)
        if ti_src_b[b]
    }
    del ii_src_b, ii_dst_b, ii_wt_b, qi_src_b, qi_dst_b, qi_wt_b, ti_src_b, ti_dst_b, ti_wt_b

    # ---- Execute Block D (SPPMI-SVD 128d + 2-hop PMI) ----
    log_fn(f"[Prep 6/7] Building Block D (`behav_graph.npz`) & Block E (`user_demo.npz`) (mem={cgroup_mem_gb()}GB)...")
    train_behav, dev_behav, block_d_stats = build_chronological_behav_graph_block(
        train_split=tr_sp,
        dev_split=dv_sp,
        train_row_buckets=tr_row_buckets,
        bucket_ii_edges=bucket_ii_np,
        bucket_qi_edges=bucket_qi_np,
        bucket_ti_edges=bucket_ti_np,
        n_graph_items=n_graph_items,
        n_graph_queries=n_graph_queries,
        n_graph_tokens=n_graph_tokens,
        orig_local_to_gid=orig_local_to_gid,
        train_q_gid=tr_q_gid,
        train_q_tok_ids=tr_q_tok_ids,
        train_q_tok_idfs=tr_q_tok_idfs,
        dev_q_gid=dv_q_gid,
        dev_q_tok_ids=dv_q_tok_ids,
        dev_q_tok_idfs=dv_q_tok_idfs,
        n_buckets=N_BUCKETS,
        warmup_buckets=WARMUP_BUCKETS,
        device_str=device_str,
        log_fn=log_fn,
    )
    del bucket_ii_np, bucket_qi_np, bucket_ti_np
    save_block_d_npz(str(out_p / "behav_graph.npz"), tr_sp, dv_sp, train_behav, dev_behav)

    # ---- Execute Block E (`user_demo.npz`) chronologically `< bucket` ----
    te0 = time.time()
    demo_acc = DemographicPriorAccumulator(
        n_items=n_graph_items,
        n_cats=len(cat_vocab) + 1,
        n_sellers=len(sel_vocab) + 1,
        n_brands=len(brand_vocab) + 1,
    )
    train_demo = np.zeros((int(tr_sp.cand_indptr[-1]), len(BLOCK_E_FEATURE_NAMES)), dtype=np.float16)
    dev_demo = np.zeros((int(dv_sp.cand_indptr[-1]), len(BLOCK_E_FEATURE_NAMES)), dtype=np.float16)

    def _add_demo_bucket(b_idx: int) -> None:
        im_t, cl_t, pu_t = demo_imp_b[b_idx], demo_clk_b[b_idx], demo_pur_b[b_idx]
        demo_acc.add_bucket_events(
            np.array(im_t[0], dtype=np.int32), np.array(im_t[1], dtype=np.int32), np.array(im_t[2], dtype=np.int32), np.array(im_t[3], dtype=np.int32),
            np.array(cl_t[0], dtype=np.int32), np.array(cl_t[1], dtype=np.int32), np.array(cl_t[2], dtype=np.int32), np.array(cl_t[3], dtype=np.int32),
            np.array(pu_t[0], dtype=np.int32), np.array(pu_t[1], dtype=np.int32), np.array(pu_t[2], dtype=np.int32), np.array(pu_t[3], dtype=np.int32),
            item_to_cat=item_to_cat, item_to_sel=item_to_sel, item_to_brand=item_to_brand,
        )

    for wb in range(WARMUP_BUCKETS):
        _add_demo_bucket(wb)
    for b in range(WARMUP_BUCKETS, N_BUCKETS):
        rows_b = np.nonzero(tr_row_buckets == b)[0]
        demo_acc.score_split_rows(
            tr_sp, rows_b, tr_sess_g, tr_sess_a, tr_sess_p,
            orig_local_to_gid, item_to_cat, item_to_sel, item_to_brand, train_demo,
        )
        _add_demo_bucket(b)
    demo_acc.score_split_rows(
        dv_sp, np.arange(len(dv_sp), dtype=np.int64), dv_sess_g, dv_sess_a, dv_sess_p,
        orig_local_to_gid, item_to_cat, item_to_sel, item_to_brand, dev_demo,
    )
    del demo_acc, demo_imp_b, demo_clk_b, demo_pur_b
    save_block_e_npz(str(out_p / "user_demo.npz"), tr_sp, dv_sp, train_demo, dev_demo, tr_sess_demo, dv_sess_demo)
    log_fn(f"[Block-E] Complete in {time.time()-te0:.1f}s")

    # ---- Execute Block F (`seller_sem.npz`) ----
    log_fn(f"[Prep 7/7] Building Block F (`seller_sem.npz`) + strict <1,546,477 W2V seller_name embeddings (mem={cgroup_mem_gb()}GB)...")
    tf0 = time.time()
    n_sn_docs = 0
    for lid in range(1, n_orig_items + 1):
        if strict_train_orig_mask[lid] and local_item_bigrams[lid]:
            n_sn_docs += 1
            sname_bigram_df.update(local_item_bigrams[lid])
    sn_idf = {
        g: math.log(1.0 + (max(1, n_sn_docs) - df_c + 0.5) / (df_c + 0.5))
        for g, df_c in sname_bigram_df.items()
    }
    del sname_bigram_df

    assert banks.item_w2v is not None and banks.query_w2v is not None
    w2v_train_rows = [lid for lid in range(1, n_orig_items + 1) if strict_train_orig_mask[lid] and local_item_w2v_texts[lid]]
    tr_q_bids = sorted({int(q) for q in tr_sp.query_bank_idx.tolist() if 0 < int(q) < len(orig_query_texts)})
    eq_texts = [local_item_w2v_texts[lid] for lid in w2v_train_rows] + [orig_query_texts[q] for q in tr_q_bids]
    eq_tgts = np.concatenate(
        [banks.item_w2v[np.array(w2v_train_rows, dtype=np.int64)], banks.query_w2v[np.array(tr_q_bids, dtype=np.int64)]],
        axis=0,
    )
    w2v_vocab, w2v_wtok, w2v_heldout_cos = recover_strict_train_w2v_tokens_gpu(eq_texts, eq_tgts, device_str=device_str)
    del eq_texts, eq_tgts, local_item_w2v_texts

    local_seller_w2v_u = np.zeros((n_orig_items + 1, banks.query_w2v.shape[1]), dtype=np.float32)
    local_has_seller_w2v = np.zeros(n_orig_items + 1, dtype=np.float32)
    for lid in range(1, n_orig_items + 1):
        sn = local_item_snames[lid]
        if not sn:
            continue
        tids = [w2v_vocab[t] for t in jieba.lcut(sn, cut_all=False) if t in w2v_vocab]
        if tids:
            vec = w2v_wtok[np.array(tids, dtype=np.int64)].mean(axis=0)
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-6:
                local_seller_w2v_u[lid] = vec / nrm
                local_has_seller_w2v[lid] = 1.0
    del w2v_vocab, w2v_wtok

    qw_f = banks.query_w2v.astype(np.float32)
    query_w2v_unit = qw_f / np.maximum(np.linalg.norm(qw_f, axis=1, keepdims=True), 1e-6)
    del qw_f

    # Chronological `< bucket` store-type log-CVR prior for train_138k & `< TRAIN_CUT` for dev5000
    tr_stype_lcvr = np.zeros((len(tr_sp), 6), dtype=np.float32)
    for b in range(WARMUP_BUCKETS, N_BUCKETS):
        imp_lt = stype_imp_b[:b].sum(axis=0)
        pur_lt = stype_pur_b[:b].sum(axis=0)
        base_r = float(pur_lt.sum() / max(1.0, imp_lt.sum()))
        cvr_vec = np.log1p(100.0 * (pur_lt + 50.0 * base_r) / np.maximum(imp_lt + 50.0, 1.0)).astype(np.float32)
        tr_stype_lcvr[tr_row_buckets == b] = cvr_vec

    full_st_imp = stype_imp_b.sum(axis=0)
    full_st_clk = stype_clk_b.sum(axis=0)
    full_st_pur = stype_pur_b.sum(axis=0)
    full_base_r = float(full_st_pur.sum() / max(1.0, full_st_imp.sum()))
    dv_cvr_vec = np.log1p(100.0 * (full_st_pur + 50.0 * full_base_r) / np.maximum(full_st_imp + 50.0, 1.0)).astype(np.float32)
    dv_stype_lcvr = np.broadcast_to(dv_cvr_vec[None, :], (len(dv_sp), 6)).copy()

    local_item_stype = gid_store_type[: n_orig_items + 1]
    train_seller = build_seller_sem_features_for_split(
        tr_sp, tr_query_texts, query_w2v_unit, local_item_flags5, local_item_stype,
        local_item_core_sname, local_item_bigrams, local_seller_w2v_u, local_has_seller_w2v,
        sn_idf, tr_stype_lcvr,
    )
    dev_seller = build_seller_sem_features_for_split(
        dv_sp, dv_query_texts, query_w2v_unit, local_item_flags5, local_item_stype,
        local_item_core_sname, local_item_bigrams, local_seller_w2v_u, local_has_seller_w2v,
        sn_idf, dv_stype_lcvr,
    )
    save_block_f_npz(str(out_p / "seller_sem.npz"), tr_sp, dv_sp, train_seller, dev_seller)
    log_fn(f"[Block-F] Complete in {time.time()-tf0:.1f}s (W2V CG heldout_cos={w2v_heldout_cos:.4f})")

    # ---- Build Mandatory Data Quality Audit Report (`stats.json` & `data_quality_audit.md`) ----
    store_funnel_rows: list[dict[str, Any]] = []
    for st_id in (1, 2, 3, 4, 5, 0):
        im_v = int(round(full_st_imp[st_id]))
        cl_v = int(round(full_st_clk[st_id]))
        pu_v = int(round(full_st_pur[st_id]))
        if im_v == 0:
            continue
        cvr_v = pu_v / float(im_v)
        ctr_v = cl_v / float(im_v)
        store_funnel_rows.append(
            {
                "store_type_id": st_id,
                "store_type": STORE_TYPE_LABELS[st_id],
                "impressions": im_v,
                "clicks": cl_v,
                "purchases": pu_v,
                "ctr": round(ctr_v, 6),
                "cvr": round(cvr_v, 6),
                "rel_cvr_vs_overall": round(cvr_v / max(1e-8, full_base_r), 4),
            }
        )

    dev_cand_has_sn = float(
        np.mean([bool(local_item_snames[int(lid)]) for lid in dv_sp.cand_local_item.tolist()])
    )
    spot_checks = build_20_random_session_spot_checks(
        dev_split=dv_sp,
        dev_query_texts=dv_query_texts,
        user_map=user_map,
        local_item_titles=local_item_titles,
        local_item_cats=local_item_cats,
        local_item_snames=local_item_snames,
        local_item_stypes=local_item_stype,
        dev_behav=dev_behav,
        dev_demo=dev_demo,
        dev_seller=dev_seller,
        n_samples=20,
    )

    stats: dict[str, Any] = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "lt_train_cut_sessions_scanned": n_lt_train_scanned,
        "hard_locks": {
            "train_cut": TRAIN_CUT,
            "warmup_cut": WARMUP_CUT,
            "dev_holdout_15738_touched": False,
            "test_19790_touched": False,
            "product_key_used": False,
            "raw_item_id_retained": False,
            "raw_seller_id_retained": False,
            "raw_user_id_retained": False,
            "strict_lt_bucket_causal_train_priors_and_graph": True,
        },
        "block_d_behav_graph": block_d_stats,
        "block_e_user_demo": {
            "feature_dim": len(BLOCK_E_FEATURE_NAMES),
            "feature_names": list(BLOCK_E_FEATURE_NAMES),
            "raw_meta": user_raw_meta,
            "lt_train_cut_2m_session_hit_rate": round(n_2m_user_demo_hits / max(1, n_lt_train_scanned), 6),
            "train_138k_coverage": summarize_split_demographics(tr_sp.user_keys, user_map),
            "dev5000_coverage": summarize_split_demographics(dv_sp.user_keys, user_map),
        },
        "block_f_seller_sem": {
            "feature_dim": len(BLOCK_F_FEATURE_NAMES),
            "feature_names": list(BLOCK_F_FEATURE_NAMES),
            "raw_join": seller_join_stats,
            "dev5000_cand_seller_name_coverage": round(dev_cand_has_sn, 6),
            "w2v_token_recovery_heldout_cos": round(w2v_heldout_cos, 5),
            "store_type_lt_train_cut_funnel": store_funnel_rows,
        },
        "dev5000_feature_separation": {
            "block_d": compute_gold_vs_neg_feature_separation(dv_sp, dev_behav, BLOCK_D_FEATURE_NAMES),
            "block_e": compute_gold_vs_neg_feature_separation(dv_sp, dev_demo, BLOCK_E_FEATURE_NAMES),
            "block_f": compute_gold_vs_neg_feature_separation(dv_sp, dev_seller, BLOCK_F_FEATURE_NAMES),
        },
        "spot_checks_20_dev5000_sessions": spot_checks,
    }
    (out_p / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = render_data_quality_audit_markdown(stats, spot_checks)
    (out_p / "data_quality_audit.md").write_text(md_text, encoding="utf-8")
    log_fn(f"[Prep DONE] Wrote behav_graph.npz, user_demo.npz, seller_sem.npz, stats.json, & data_quality_audit.md in {stats['total_elapsed_sec']}s")
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ks-dir", required=True)
    ap.add_argument("--users-jsonl", required=True)
    ap.add_argument("--items-jsonl", required=True)
    ap.add_argument("--item-key-map", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--supplement-dir", required=True)
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--qwen3-cache-dir", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    run_stage0_track2_prep(
        ks_dir=args.ks_dir,
        users_jsonl_path=args.users_jsonl,
        items_jsonl_path=args.items_jsonl,
        item_key_map_path=args.item_key_map,
        cache_dir=args.cache_dir,
        supplement_dir=args.supplement_dir,
        text_cache_dir=args.text_cache_dir,
        qwen3_cache_dir=args.qwen3_cache_dir,
        dev_split_json_path=args.dev_split_json,
        out_dir=args.out_dir,
        device_str=args.device,
    )
    if args.artifact_out_dir:
        base = args.artifact_out_dir.rstrip("/")
        for fn in ("behav_graph.npz", "user_demo.npz", "seller_sem.npz", "stats.json", "data_quality_audit.md"):
            whh_config.publish_artifact(str(Path(args.out_dir) / fn), f"{base}/{fn}", check=True)


if __name__ == "__main__":
    main()
