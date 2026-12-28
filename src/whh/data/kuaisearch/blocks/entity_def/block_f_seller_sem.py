"""Block F (`seller_sem.npz`, 10 dims): `items_train.jsonl` `seller_name` Store-Type, Lexical/W2V, & History Loyalty."""
from __future__ import annotations

import collections
import json
import math
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from . import BLOCK_F_DIM
from .data_cache import CleanCSRSplit, compute_train_matrix_zscore
from .paths import assert_feature_names_clean, assert_seller_name_map_clean

BLOCK_F_FEATURE_NAMES: tuple[str, ...] = (
    "is_official_flagship",
    "is_factory_store",
    "is_specialty_store",
    "is_brand_direct",
    "seller_name_len_norm",
    "q_seller_lex_overlap",
    "q_seller_w2v_cos",
    "q_seller_align_z",
    "hist_bought_seller_match",
    "hist_seller_w2v_and_type_cvr",
)
assert len(BLOCK_F_FEATURE_NAMES) == BLOCK_F_DIM
assert_feature_names_clean(BLOCK_F_FEATURE_NAMES)

FLAGSHIP_TERMS: tuple[str, ...] = ("旗舰店", "旗舰", "官方", "自营")
FACTORY_TERMS: tuple[str, ...] = ("工厂", "源头", "厂家", "厂店", "批发", "产业带", "供应链")
SPECIALTY_TERMS: tuple[str, ...] = ("专卖", "专营", "严选", "优选", "精品", "甄选")
BRAND_DIRECT_TERMS: tuple[str, ...] = ("直营", "品牌")

GENERIC_STORE_SUFFIX_RE = re.compile(
    r"(官方旗舰店|旗舰店|专卖店|专营店|工厂店|源头工厂|直营店|自营店|小店|店铺|商行|百货|严选|优选)"
)
CLEAN_CHAR_RE = re.compile(r"[^\u4e00-\u9fff0-9a-zA-Z]+")


def char_bigrams_set(text: str) -> set[str]:
    s = CLEAN_CHAR_RE.sub("", (text or "").lower())
    if not s:
        return set()
    if len(s) == 1:
        return {s}
    return {s[i : i + 2] for i in range(len(s) - 1)}


def strip_generic_store_terms(seller_name: str) -> str:
    s = GENERIC_STORE_SUFFIX_RE.sub("", seller_name or "")
    return CLEAN_CHAR_RE.sub("", s.lower())


def classify_store_type_flags(seller_name: str, clean_brand_name: str = "") -> tuple[float, float, float, float, float, int]:
    """Returns `(flagship, factory, specialty, brand_direct, len_norm, primary_bucket_id)`.
    `primary_bucket_id`: 0=unknown/empty, 1=official_flagship, 2=brand_direct, 3=specialty, 4=factory, 5=general_merchant.
    """
    sn = " ".join((seller_name or "").strip().split())
    if not sn or sn.lower() in ("unknown", "unk", "null", "none", "-"):
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0

    is_flag = 1.0 if any(t in sn for t in FLAGSHIP_TERMS) else 0.0
    is_fact = 1.0 if any(t in sn for t in FACTORY_TERMS) else 0.0
    is_spec = 1.0 if any(t in sn for t in SPECIALTY_TERMS) else 0.0

    br = (clean_brand_name or "").strip()
    br_in_sn = bool(len(br) >= 2 and br.lower() in sn.lower())
    is_bdir = 1.0 if (any(t in sn for t in BRAND_DIRECT_TERMS) or br_in_sn) else 0.0
    len_norm = min(1.5, math.log1p(len(sn)) / 3.2)

    if is_flag > 0.5:
        b_id = 1
    elif is_bdir > 0.5:
        b_id = 2
    elif is_spec > 0.5:
        b_id = 3
    elif is_fact > 0.5:
        b_id = 4
    else:
        b_id = 5
    return is_flag, is_fact, is_spec, is_bdir, float(len_norm), b_id


def extract_seller_names_strict_no_raw_id(
    item_key_map_path: str | Path,
    items_train_jsonl_path: str | Path,
    needed_item_keys: set[int],
    log_fn=print,
) -> tuple[dict[int, str], dict[str, Any]]:
    """Streams `items_train.jsonl`, joins `item_id -> item_key` ONLY to extract `seller_name: str`,
    immediately discards all `raw_item_id` / `seller_id` structures, and asserts zero raw IDs remain.
    """
    t0 = time.time()
    if not needed_item_keys:
        return {}, {"n_needed_items": 0, "n_matched_items": 0, "coverage": 0.0, "raw_ids_retained": False}

    max_ik = max(needed_item_keys)
    need_bmp = np.zeros(max_ik + 1, dtype=np.bool_)
    need_arr = np.fromiter(needed_item_keys, dtype=np.int64, count=len(needed_item_keys))
    need_bmp[need_arr[need_arr >= 0]] = True
    del need_arr

    # Isolated join scope: load `raw_item_id -> item_key` ONLY for `needed_item_keys`, then delete table immediately.
    km_tbl = pq.read_table(item_key_map_path, columns=["raw_item_id", "item_key"])
    ik_col = km_tbl.column("item_key").to_numpy()
    raw_col = km_tbl.column("raw_item_id").to_numpy()
    del km_tbl
    in_bounds = (ik_col >= 0) & (ik_col <= max_ik)
    keep_mask = np.zeros(len(ik_col), dtype=np.bool_)
    keep_mask[in_bounds] = need_bmp[ik_col[in_bounds]]
    raw_to_item_key: dict[int, int] = dict(
        zip(raw_col[keep_mask].tolist(), ik_col[keep_mask].tolist())
    )
    del ik_col, raw_col, in_bounds, keep_mask, need_bmp
    log_fn(f"[Block-F] Isolated keymap join prepared for {len(raw_to_item_key):,} needed item_keys ({time.time()-t0:.1f}s)")

    item_key_to_seller_name: dict[int, str] = {}
    n_lines = 0
    with open(items_train_jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            n_lines += 1
            # Fast integer scan of leading `{"item_id": <int>,` with full json.loads fallback
            iid: int | None = None
            c_pos = line.find(":")
            if 0 < c_pos < 20 and '"item_id"' in line[:c_pos]:
                m_pos = line.find(",", c_pos)
                if m_pos > c_pos:
                    try:
                        iid = int(line[c_pos + 1 : m_pos])
                    except ValueError:
                        iid = None
            if iid is not None:
                if iid not in raw_to_item_key:
                    continue
                d = json.loads(line)
            else:
                d = json.loads(line)
                iid = int(d["item_id"])
                if iid not in raw_to_item_key:
                    continue

            ik = raw_to_item_key[iid]
            sname = " ".join(str(d.get("seller_name") or "").strip().split())
            item_key_to_seller_name[ik] = sname
            del d, iid

    # HARD COMPLIANCE: Immediately destroy temporary raw_item_id join dictionary and verify zero raw IDs remain.
    raw_to_item_key.clear()
    del raw_to_item_key
    assert "raw_to_item_key" not in locals()
    assert_seller_name_map_clean(item_key_to_seller_name, needed_item_keys)

    non_empty = sum(1 for v in item_key_to_seller_name.values() if v and v.lower() not in ("unknown", "null", "none"))
    stats = {
        "n_raw_jsonl_lines_streamed": n_lines,
        "n_needed_item_keys": len(needed_item_keys),
        "n_matched_item_keys": len(item_key_to_seller_name),
        "n_non_empty_seller_names": non_empty,
        "item_key_join_coverage": round(len(item_key_to_seller_name) / max(1, len(needed_item_keys)), 6),
        "non_empty_seller_name_rate": round(non_empty / max(1, len(needed_item_keys)), 6),
        "raw_item_id_discarded_and_asserted": True,
        "raw_seller_id_discarded_and_asserted": True,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    log_fn(
        f"[Block-F] Streamed {n_lines:,} lines in {stats['elapsed_sec']}s: "
        f"matched={len(item_key_to_seller_name):,}/{len(needed_item_keys):,} ({stats['item_key_join_coverage']:.2%})"
    )
    return item_key_to_seller_name, stats


def _jieba_tok_batch(texts: list[str]) -> list[list[str]]:
    import jieba

    return [[t for t in jieba.lcut(s, cut_all=False) if t and not t.isspace()] for s in texts]


def recover_strict_train_w2v_tokens_gpu(
    train_texts: list[str],
    train_targets: np.ndarray,
    min_freq: int = 3,
    cg_iters: int = 45,
    ridge: float = 1e-3,
    device_str: str = "cuda",
) -> tuple[dict[str, int], np.ndarray, float]:
    """Recovers 1-indexed jieba W2V token embeddings strictly from `< 1,546,477` train strings & audited W2V banks."""
    import jieba

    jieba.initialize()
    norms = np.linalg.norm(train_targets.astype(np.float32), axis=1)
    cand_idx = [i for i, s in enumerate(train_texts) if s and norms[i] > 1e-6]
    sub_texts = [train_texts[i] for i in cand_idx]

    if len(sub_texts) >= 40_000 and sys.platform == "linux":
        step = max(12_000, (len(sub_texts) + 31) // 32)
        chunks = [sub_texts[i : i + step] for i in range(0, len(sub_texts), step)]
        with mp.get_context("fork").Pool(processes=8) as pool:
            parts = pool.map(_jieba_tok_batch, chunks)
        raw_toks = [ts for p in parts for ts in p]
    else:
        raw_toks = _jieba_tok_batch(sub_texts)

    tok_lists: list[list[str]] = []
    cnt: collections.Counter[str] = collections.Counter()
    valid_rows: list[int] = []
    for i, ts in zip(cand_idx, raw_toks):
        if ts:
            tok_lists.append(ts)
            valid_rows.append(i)
            cnt.update(ts)

    vocab = {t: idx for idx, t in enumerate(sorted(k for k, c in cnt.items() if c >= min_freq), start=1)}
    v_size = len(vocab) + 1
    rows_sp, cols_sp, vals_sp, kept_y_idx = [], [], [], []
    cur_r = 0
    for r_orig, ts in zip(valid_rows, tok_lists):
        tids = [vocab[t] for t in ts if t in vocab]
        if not tids:
            continue
        tc = collections.Counter(tids)
        inv_l = 1.0 / float(len(tids))
        for tid, c_v in tc.items():
            rows_sp.append(cur_r)
            cols_sp.append(tid)
            vals_sp.append(c_v * inv_l)
        kept_y_idx.append(r_orig)
        cur_r += 1

    if cur_r < 10 or len(vocab) == 0:
        return vocab, np.zeros((v_size, train_targets.shape[1]), dtype=np.float32), 0.0

    n_eq = cur_r
    n_val = min(6000, max(20, n_eq // 50))
    n_fit = max(1, n_eq - n_val)
    dev = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    r_arr = np.array(rows_sp, dtype=np.int64)
    c_arr = np.array(cols_sp, dtype=np.int64)
    v_arr = np.array(vals_sp, dtype=np.float32)
    fit_m = r_arr < n_fit

    idx_fit = torch.from_numpy(np.vstack([r_arr[fit_m], c_arr[fit_m]])).to(dev)
    val_fit = torch.from_numpy(v_arr[fit_m]).to(dev)
    A = torch.sparse_coo_tensor(idx_fit, val_fit, size=(n_fit, v_size), device=dev).coalesce()
    AT = A.transpose(0, 1).coalesce()
    Y_all = torch.from_numpy(train_targets[np.array(kept_y_idx, dtype=np.int64)].astype(np.float32)).to(dev)
    Y_fit = Y_all[:n_fit]

    B = torch.sparse.mm(AT, Y_fit)
    W = torch.zeros((v_size, Y_fit.shape[1]), dtype=torch.float32, device=dev)
    R = B.clone()
    P = R.clone()
    rs_old = (R * R).sum(dim=0, keepdim=True)
    for _ in range(cg_iters):
        AP = torch.sparse.mm(A, P)
        ATP = torch.sparse.mm(AT, AP) + ridge * P
        denom = (P * ATP).sum(dim=0, keepdim=True).clamp(min=1e-12)
        alpha = rs_old / denom
        W = W + alpha * P
        R = R - alpha * ATP
        rs_new = (R * R).sum(dim=0, keepdim=True)
        if float(rs_new.max().item()) < 1e-8:
            break
        P = R + (rs_new / rs_old.clamp(min=1e-12)) * P
        rs_old = rs_new
    W[0] = 0.0

    heldout_cos = 0.0
    val_m = ~fit_m
    if bool(np.any(val_m)) and n_eq > n_fit:
        idx_val = torch.from_numpy(np.vstack([r_arr[val_m] - n_fit, c_arr[val_m]])).to(dev)
        val_val = torch.from_numpy(v_arr[val_m]).to(dev)
        A_val = torch.sparse_coo_tensor(idx_val, val_val, size=(n_eq - n_fit, v_size), device=dev).coalesce()
        pred_val = torch.sparse.mm(A_val, W)
        heldout_cos = float(torch.nn.functional.cosine_similarity(pred_val, Y_all[n_fit:], dim=-1).mean().item())

    w_np = W.detach().cpu().numpy().astype(np.float32)
    del A, AT, Y_all, Y_fit, B, W, R, P
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return vocab, w_np, heldout_cos


def build_seller_sem_features_for_split(
    split: CleanCSRSplit,
    split_query_texts: list[str],
    query_w2v_unit: np.ndarray,
    local_item_flags5: np.ndarray,
    local_item_store_type: np.ndarray,
    local_item_core_sname: list[str],
    local_item_bigrams: list[set[str]],
    local_item_seller_w2v_unit: np.ndarray,
    local_item_has_w2v: np.ndarray,
    bigram_idf: dict[str, float],
    row_store_type_log_cvr: np.ndarray,
) -> np.ndarray:
    """Computes `[C_tot, 10]` `seller_name` semantic, store-type, query overlap, & `< T` history loyalty features."""
    c_tot = int(split.cand_indptr[-1])
    out = np.zeros((c_tot, BLOCK_F_DIM), dtype=np.float16)

    for r in range(len(split)):
        cs, ce = int(split.cand_indptr[r]), int(split.cand_indptr[r + 1])
        cl = ce - cs
        lids = split.cand_local_item[cs:ce]
        seg = np.zeros((cl, BLOCK_F_DIM), dtype=np.float32)

        # [0..4] store-type indicators & seller_name length
        seg[:, :5] = local_item_flags5[lids]

        # [5] query-seller_name IDF char-bigram + exact core-name lexical overlap
        qt = split_query_texts[r]
        q_bg = char_bigrams_set(qt)
        q_clean = CLEAN_CHAR_RE.sub("", qt.lower())
        if q_bg:
            q_idf_sum = max(1e-6, sum(bigram_idf.get(g, 1.0) for g in q_bg))
            for j, lid in enumerate(lids.tolist()):
                s_bg = local_item_bigrams[lid]
                if s_bg:
                    inter_w = sum(bigram_idf.get(g, 1.0) for g in (q_bg & s_bg))
                    core = local_item_core_sname[lid]
                    exact_bonus = 0.35 if (len(core) >= 2 and (core in q_clean or (len(q_clean) >= 2 and q_clean in core))) else 0.0
                    seg[j, 5] = min(1.5, (inter_w / q_idf_sum) + exact_bonus)

        # [6] query_w2v - seller_name_w2v cosine (strict <1,546,477 W2V)
        q_bid = int(split.query_bank_idx[r])
        if 0 < q_bid < len(query_w2v_unit):
            qv = query_w2v_unit[q_bid]
            if float(np.linalg.norm(qv)) > 1e-6:
                sv = local_item_seller_w2v_unit[lids]
                seg[:, 6] = (sv @ qv) * local_item_has_w2v[lids]

        # [7] within-session z-score of query-seller alignment
        align = 0.55 * seg[:, 5] + 0.45 * seg[:, 6]
        if cl > 1 and float(align.std()) > 1e-6:
            seg[:, 7] = (align - float(align.mean())) / float(align.std())

        # [8..9] <T user bought/clicked seller_name loyalty + store-type <bucket CVR prior
        hs, he = int(split.hist_indptr[r]), int(split.hist_indptr[r + 1])
        hs_cap = max(hs, he - 50)
        buy_cores: set[str] = set()
        clk_cores: set[str] = set()
        buy_bgs: list[set[str]] = []
        buy_w2v_list: list[np.ndarray] = []

        for h_idx in range(hs_cap, he):
            hty = int(split.hist_type_id[h_idx])
            if hty == 3:
                continue
            hlid = int(split.hist_local_item[h_idx])
            h_core = local_item_core_sname[hlid]
            if hty == 2:
                if h_core:
                    buy_cores.add(h_core)
                if local_item_bigrams[hlid]:
                    buy_bgs.append(local_item_bigrams[hlid])
                if local_item_has_w2v[hlid] > 0.5:
                    buy_w2v_list.append(local_item_seller_w2v_unit[hlid])
            elif hty == 1 and h_core:
                clk_cores.add(h_core)

        if buy_cores or clk_cores or buy_bgs:
            for j, lid in enumerate(lids.tolist()):
                c_core = local_item_core_sname[lid]
                m_sc = 0.0
                if c_core and c_core in buy_cores:
                    m_sc = 1.0
                elif c_core and c_core in clk_cores:
                    m_sc = 0.55
                elif buy_bgs and local_item_bigrams[lid]:
                    cb = local_item_bigrams[lid]
                    best_jac = max(len(cb & hb) / max(1, len(cb | hb)) for hb in buy_bgs)
                    if best_jac >= 0.4:
                        m_sc = 0.75 * best_jac
                seg[j, 8] = m_sc

        st_cvr = row_store_type_log_cvr[r, local_item_store_type[lids]]
        if buy_w2v_list:
            bw_mat = np.stack(buy_w2v_list, axis=0)
            sv = local_item_seller_w2v_unit[lids]
            max_sw = (sv @ bw_mat.T).max(axis=1) * local_item_has_w2v[lids]
            seg[:, 9] = 0.65 * np.maximum(0.0, max_sw) + 0.35 * st_cvr
        else:
            seg[:, 9] = st_cvr

        out[cs:ce] = seg.astype(np.float16)
    return out


def save_block_f_npz(
    path: str,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    train_seller: np.ndarray,
    dev_seller: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = compute_train_matrix_zscore(train_seller)
    np.savez_compressed(
        path,
        train_session_ids=train_split.session_ids,
        dev_session_ids=dev_split.session_ids,
        train_seller=train_seller.astype(np.float16),
        dev_seller=dev_seller.astype(np.float16),
        mean=mu,
        std=sd,
        feature_names=np.array(BLOCK_F_FEATURE_NAMES),
    )
    return mu, sd
