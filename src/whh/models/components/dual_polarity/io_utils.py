"""Parquet streaming & GPU batched cosine runners for V13 Block A+ (`features_aplus`)."""
from __future__ import annotations

import array
import bisect
import collections
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import (
    A3_TIMELINE_LEN,
    BLOCK_A1_DIM,
    N_CAUSAL_BUCKETS,
    TEST_CUT,
    TRAIN_CUT,
    format_cst_eta,
    iter_parquet_batches_safe,
)
from .dual_polarity_core import SessionCausalBuckets, compute_batch_a1_and_a3_torch
from .data import CleanCSRSplit
from .metrics import cgroup_mem_gb

BAD_STR = frozenset({"null", "none", "其他", "无", "无品牌", "others", "other", "品牌", "暂无", "不详", "-", "unknown", ""})


def clean_cat_str(val: Any) -> str:
    s = " ".join(str(val or "").split())
    return "" if s.lower() in BAD_STR else s


def stream_item_seller_and_cat_maps(
    items_parquet: Path, item_raw_key: np.ndarray, bmp_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    n_local = len(item_raw_key) - 1
    raw_to_local = np.zeros(bmp_size, dtype=np.int32)
    raw_to_local[item_raw_key[1:]] = np.arange(1, n_local + 1, dtype=np.int32)
    raw_item_seller = np.zeros(bmp_size, dtype=np.int32)
    local_item_cat = np.zeros(n_local + 1, dtype=np.int32)
    sel_vocab: dict[int, int] = {}
    cat_vocab: dict[str, int] = {}

    for batch in iter_parquet_batches_safe(
        items_parquet,
        columns=["item_key", "category_l2", "category_l3", "category_key", "seller_key"],
        batch_size=1_000_000,
    ):
        for ik_r, l2_r, l3_r, ck_r, sk_r in zip(
            batch.column("item_key").to_pylist(), batch.column("category_l2").to_pylist(),
            batch.column("category_l3").to_pylist(), batch.column("category_key").to_pylist(),
            batch.column("seller_key").to_pylist(),
        ):
            ik = int(ik_r)
            if not (0 <= ik < bmp_size):
                continue
            if sk_r is not None:
                sk_i = int(sk_r)
                sd = sel_vocab.get(sk_i)
                if sd is None:
                    sd = len(sel_vocab) + 1
                    sel_vocab[sk_i] = sd
                raw_item_seller[ik] = sd
            lid = int(raw_to_local[ik])
            if lid > 0:
                ck_c = clean_cat_str(ck_r) or clean_cat_str(l3_r) or clean_cat_str(l2_r)
                if ck_c:
                    cd = cat_vocab.get(ck_c)
                    if cd is None:
                        cd = len(cat_vocab) + 1
                        cat_vocab[ck_c] = cd
                    local_item_cat[lid] = cd
    return raw_to_local, raw_item_seller, local_item_cat, len(sel_vocab), len(cat_vocab)


def scan_sessions_for_aplus(
    sessions_parquet: Path,
    target_sids: set[int],
    dev_holdout_set: set[int],
    needed_users: set[str],
    tr_sp: CleanCSRSplit,
    dv_sp: CleanCSRSplit,
    raw_to_local: np.ndarray,
    raw_item_seller: np.ndarray,
    bmp_size: int,
) -> dict[str, Any]:
    ses_time_query: dict[int, tuple[int, str]] = {}
    for batch in iter_parquet_batches_safe(sessions_parquet, columns=["session_id", "time_index", "part", "query"], batch_size=500_000):
        for sid_r, t_r, p_r, q_r in zip(
            batch.column("session_id").to_pylist(), batch.column("time_index").to_pylist(),
            batch.column("part").to_pylist(), batch.column("query").to_pylist(),
        ):
            t = int(t_r)
            if p_r == "test" or t >= TEST_CUT:
                continue
            sid = int(sid_r)
            if sid in target_sids:
                assert sid not in dev_holdout_set
                ses_time_query[sid] = (t, " ".join(str(q_r or "").split()))
    assert len(ses_time_query) == len(target_sids)

    qi_pair_to_id: dict[tuple[str, int], int] = {}
    for sp in (tr_sp, dv_sp):
        for r_i in range(len(sp)):
            _, q_s = ses_time_query[int(sp.session_ids[r_i])]
            if not q_s:
                continue
            cs, ce = int(sp.cand_indptr[r_i]), int(sp.cand_indptr[r_i + 1])
            for lid in sp.cand_local_item[cs:ce].tolist():
                key = (q_s, int(lid))
                if key not in qi_pair_to_id:
                    qi_pair_to_id[key] = len(qi_pair_to_id) + 1

    bucket_edges = np.linspace(0, TRAIN_CUT, N_CAUSAL_BUCKETS + 1, dtype=np.int64)
    right_edges = bucket_edges[1:]
    bk_max_t = [-1] * N_CAUSAL_BUCKETS
    bk_bufs = {
        k: [array.array("i") for _ in range(N_CAUSAL_BUCKETS)]
        for k in ("imp_l", "clk_l", "pur_l", "clk_s", "pur_s", "clk_q", "pur_q")
    }
    user_ses_map: dict[str, list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]] = collections.defaultdict(list)
    n_train_lt_cut, test_skipped = 0, 0

    for batch in iter_parquet_batches_safe(
        sessions_parquet,
        columns=["session_id", "user_key", "time_index", "part", "query", "candidates", "clicked", "purchased"],
        batch_size=500_000,
    ):
        for sid_r, u_r, t_r, p_r, q_r, c_r, clk_r, pur_r in zip(
            batch.column("session_id").to_pylist(), batch.column("user_key").to_pylist(),
            batch.column("time_index").to_pylist(), batch.column("part").to_pylist(),
            batch.column("query").to_pylist(), batch.column("candidates").to_pylist(),
            batch.column("clicked").to_pylist(), batch.column("purchased").to_pylist(),
        ):
            t = int(t_r)
            if p_r == "test" or t >= TEST_CUT:
                test_skipped += 1
                continue
            sid, u_s = int(sid_r), str(u_r)
            if p_r == "train" and t < TRAIN_CUT:
                n_train_lt_cut += 1
                m = min(N_CAUSAL_BUCKETS - 1, int(bisect.bisect_right(right_edges, t)))
                if t > bk_max_t[m]:
                    bk_max_t[m] = t
                q_s = " ".join(str(q_r or "").split())
                p_set = {int(x) for x in (pur_r or []) if 0 <= int(x) < bmp_size}
                k_set = {int(x) for x in (clk_r or []) if 0 <= int(x) < bmp_size} | p_set
                i_set = {int(x) for x in (c_r or []) if 0 <= int(x) < bmp_size} | k_set
                for ik in i_set:
                    lid = int(raw_to_local[ik])
                    if lid > 0:
                        bk_bufs["imp_l"][m].append(lid)
                for ik in k_set:
                    lid = int(raw_to_local[ik])
                    if lid > 0:
                        bk_bufs["clk_l"][m].append(lid)
                        if q_s:
                            qid = qi_pair_to_id.get((q_s, lid), 0)
                            if qid > 0:
                                bk_bufs["clk_q"][m].append(qid)
                    sk = int(raw_item_seller[ik])
                    if sk > 0:
                        bk_bufs["clk_s"][m].append(sk)
                for ik in p_set:
                    lid = int(raw_to_local[ik])
                    if lid > 0:
                        bk_bufs["pur_l"][m].append(lid)
                        if q_s:
                            qid = qi_pair_to_id.get((q_s, lid), 0)
                            if qid > 0:
                                bk_bufs["pur_q"][m].append(qid)
                    sk = int(raw_item_seller[ik])
                    if sk > 0:
                        bk_bufs["pur_s"][m].append(sk)
            if u_s in needed_users:
                c_l = np.array([int(raw_to_local[int(x)]) for x in (c_r or []) if 0 <= int(x) < bmp_size and raw_to_local[int(x)] > 0], dtype=np.int32)
                k_l = np.array([int(raw_to_local[int(x)]) for x in (clk_r or []) if 0 <= int(x) < bmp_size and raw_to_local[int(x)] > 0], dtype=np.int32)
                p_l = np.array([int(raw_to_local[int(x)]) for x in (pur_r or []) if 0 <= int(x) < bmp_size and raw_to_local[int(x)] > 0], dtype=np.int32)
                user_ses_map[u_s].append((t, sid, c_l, k_l, p_l))

    return {
        "ses_time_query": ses_time_query, "qi_pair_to_id": qi_pair_to_id,
        "bucket_edges": bucket_edges, "bk_max_t": bk_max_t, "bk_bufs": bk_bufs,
        "user_ses_map": user_ses_map, "n_train_lt_cut": n_train_lt_cut, "test_skipped": test_skipped,
    }


def compute_split_a1_a3(
    split: CleanCSRSplit,
    buckets: list[SessionCausalBuckets],
    local_item_cat: np.ndarray,
    item_qwen3_mmap: np.ndarray,
    query_qwen3_mmap: np.ndarray,
    device: str,
    log_fn=print,
    outer_chunk: int = 2048,
    inner_batch: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_sess, c_tot = len(split), int(split.cand_indptr[-1])
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")
    np_dt = np.float16 if use_cuda else np.float32

    q_gpu = torch.from_numpy(np.asarray(query_qwen3_mmap, dtype=np_dt)).to(dev)
    a1_mat = np.zeros((c_tot, BLOCK_A1_DIM), dtype=np.float16)
    a3_cos = np.zeros((c_tot, A3_TIMELINE_LEN), dtype=np.float16)
    a3_bits = np.zeros(c_tot, dtype=np.uint16)
    s_act = np.stack([bk.tl_act for bk in buckets], axis=0).astype(np.uint8)
    s_rec = np.stack([bk.tl_rec for bk in buckets], axis=0).astype(np.float16)
    s_qcos = np.zeros((n_sess, A3_TIMELINE_LEN), dtype=np.float16)

    t0 = time.time()
    for st in range(0, n_sess, outer_chunk):
        en = min(n_sess, st + outer_chunk)
        cs0, ceN = int(split.cand_indptr[st]), int(split.cand_indptr[en])
        lids_parts = [np.array([0], dtype=np.int32), split.cand_local_item[cs0:ceN]]
        for r_i in range(st, en):
            bk = buckets[r_i]
            for arr in (bk.bought_lids, bk.clicked_lids, bk.rejected_lids, bk.skipped_lids, bk.tl_lids):
                if arr.size > 0:
                    lids_parts.append(arr)
        uniq_lids = np.unique(np.concatenate(lids_parts))
        sub_gpu = torch.from_numpy(np.asarray(item_qwen3_mmap[uniq_lids], dtype=np_dt)).to(dev)

        for b0 in range(st, en, inner_batch):
            b1 = min(en, b0 + inner_batch)
            c_list = [split.cand_local_item[int(split.cand_indptr[r]) : int(split.cand_indptr[r + 1])] for r in range(b0, b1)]
            a1_l, cos_l, bits_l, qcos_b = compute_batch_a1_and_a3_torch(
                cand_lids_list=c_list, q_bids=split.query_bank_idx[b0:b1], buckets_list=buckets[b0:b1],
                local_item_cat=local_item_cat, sub_lids_sorted=uniq_lids, sub_item_embs_gpu=sub_gpu, q_embs_gpu=q_gpu,
            )
            s_qcos[b0:b1] = qcos_b
            for loc_i, r in enumerate(range(b0, b1)):
                cs, ce = int(split.cand_indptr[r]), int(split.cand_indptr[r + 1])
                a1_mat[cs:ce], a3_cos[cs:ce], a3_bits[cs:ce] = a1_l[loc_i], cos_l[loc_i], bits_l[loc_i]
        del sub_gpu
        if ((st // outer_chunk) + 1) % 10 == 0 or en == n_sess:
            el = max(1e-6, time.time() - t0)
            log_fn(f"[aplus-{split.name}] {en:,}/{n_sess:,} ({en/el:.0f} sess/s | ETA={format_cst_eta((n_sess-en)/max(1e-6,en/el))} | mem={cgroup_mem_gb()}GB)")

    del q_gpu
    if use_cuda:
        torch.cuda.empty_cache()
    return a1_mat, a3_cos, a3_bits, s_act, s_rec, s_qcos
