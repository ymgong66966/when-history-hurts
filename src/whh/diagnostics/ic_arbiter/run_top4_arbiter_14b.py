"""Minimal single-file Track B Pivot trainer & evaluator: Focused Top-4 Close-Margin 14B Arbiter.

Design implemented:
  1. Reuses `v12_arm1b_abc` 5-fold user-disjoint OOF scores (`train_oof_logits.npy`, `dev5000_oof_logits.npy` == 0.382024).
  2. Strict 100% label-blind gating at BOTH train and eval:
       gated(session) <=> (n_cands >= 2) and ((s1_top1 - s1_top2) < gap12_thresh)   [locked gap12_thresh = 1.0]
     Non-gated (confident) sessions and candidates ranked >= 5th inside gated sessions keep `v12_arm1b_abc`'s
     original scores untouched; ONLY the blind Top-4 pool of gated sessions is re-scored.
  3. 100% label-blind Top-4 pool construction (`gold_idx` NEVER used to select candidates or gate sessions).
  4. Focused 4-way prompt (`[A][B][C][D]`, random permutation at train, 2-pass forward+reverse average at eval):
       - One-step query rewrite trajectory: immediately preceding `< T` query -> current query.
       - Strictly `< T` causal user history: 3 most recent purchased titles + 3 most recent clicked-not-purchased titles.
       - 4 blind candidates `[A][B][C][D]`: explicit leak-free `< T` user-state tag
         (`[未见过]` / `[曾购买]` / `[曾购买×k]` / `[曾点未买×k]` / `[未见过·同品牌曾买其他款]` /
          `[未见过·同品牌曾点未买]` / `[未见过·同品类曾买]` / `[未见过·同品类曾点未买]`)
         + brand & category (`items.parquet` excluding `product_key`) + 72-char title, with ZERO Stage-1 rank leakage.
  5. `Qwen2.5-14B-Instruct` LoRA (`r=32, alpha=64`) on 4xL40S DDP with 4-way OOF Prior-Anchored Residual Loss:
       L = -log(exp(tau * s1_oof(y) + delta(y)) / sum_{c in Top4} exp(tau * s1_oof(c) + delta(c)))
     where `delta = center(gamma * (s_adapt - s_frozen) + s_span)` in strict `float32`, `gamma_init = 0.25` (non-zero
     gradient at Step 1 while `LoRA_B == 0` and `span_head.fc2 == 0` guarantee exact `delta == 0` at Step 0).
"""
from __future__ import annotations

import argparse
import collections
import datetime
import gc
import json
import math
import os
import pickle
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

from whh.diagnostics.ic_arbiter import CANONICAL_DEV5000_MEM_POP_MRR
from whh.diagnostics.ic_arbiter.bgicl_model import (
    LoRALinear,
    SeenVsNewContrastiveSpanHead,
    _masked_zero_center,
    enable_safe_gradient_checkpointing,
    inject_lora_into_qwen25,
    load_qwen25_causal_lm,
)
from whh.diagnostics.ic_arbiter.bgicl_prompt import (
    TokenizedBGICLSession,
    _clean_inline_text,
    collate_tokenized_bgicl_batch,
    verify_single_token_letter_ids,
)
from whh.diagnostics.ic_arbiter.compliance import cgroup_mem_gb, format_cst_eta, now_utc_str, read_parquet_safe
from whh.diagnostics.ic_arbiter.data import (
    CleanCSRSplit,
    TextAndHistoryBanks,
    assign_user_key_hash_folds,
    build_unbiased_full_epoch_schedule,
    get_pure_session_query,
    load_clean_splits_and_text,
    load_stage1_oof_bundle,
)
from whh.diagnostics.ic_arbiter.metrics import ALL_SLICES, paired_user_bootstrap_ci
from whh import config as whh_config

LETTERS_4: tuple[str, ...] = ("A", "B", "C", "D")
DECISION_LINE_4WAY = "综合查询改写意图、用户已购与点未购偏好及4个候选细微差异，最可能购买的编号是:"


@dataclass
class ItemBrandCatBank:
    """1-indexed item brand/category strings & integer IDs (100% free of `product_key`)."""

    brand_names: list[str]
    cat_labels: list[str]
    brand_ids: np.ndarray  # int32 [N_items], 0 = unknown/generic brand
    cat_ids: np.ndarray  # int32 [N_items], 0 = unknown category


def load_or_build_item_brand_cat_bank(
    items_parquet_path: str | Path,
    item_ids6_path: str | Path | None,
    item_raw_key: np.ndarray,
    cache_pkl_path: str | Path,
    rank: int = 0,
    is_ddp: bool = False,
) -> ItemBrandCatBank:
    """Builds or loads compact 2.19M-item brand & category lookup strictly without `product_key`."""
    cp = Path(cache_pkl_path)
    n_items = int(len(item_raw_key))
    if rank == 0 and not cp.exists():
        brand_names = ["无品牌"] * n_items
        cat_labels = ["综合商品"] * n_items
        pq_p = Path(items_parquet_path)
        if pq_p.exists():
            tbl = read_parquet_safe(
                pq_p,
                columns=["item_key", "brand_name", "brand_is_null", "category_l1", "category_l2", "category_key"],
            )
            idx_list = pc.index_in(pa.array(item_raw_key, type=pa.int64()), value_set=tbl["item_key"]).to_pylist()
            b_col = tbl["brand_name"].to_pylist()
            bn_col = tbl["brand_is_null"].to_pylist()
            c1_col = tbl["category_l1"].to_pylist()
            c2_col = tbl["category_l2"].to_pylist()
            ck_col = tbl["category_key"].to_pylist()

            for lid in range(1, n_items):
                pos = idx_list[lid]
                if pos is None:
                    continue
                pi = int(pos)
                b_raw = (b_col[pi] or "").strip()
                bn_raw = (bn_col[pi] or "").strip()
                if b_raw and not bn_raw and b_raw not in ("无品牌", "其他/other", "其它/other", "other", "UNKNOWN"):
                    brand_names[lid] = _clean_inline_text(b_raw, 18)
                c1 = (c1_col[pi] or "").strip()
                ck = (ck_col[pi] or c2_col[pi] or "").strip()
                if c1 and ck and c1 != ck:
                    cat_labels[lid] = _clean_inline_text(f"{c1}>{ck}", 24)
                elif ck or c1:
                    cat_labels[lid] = _clean_inline_text(ck or c1, 24)

        if item_ids6_path is not None and Path(item_ids6_path).exists():
            ids6 = np.load(item_ids6_path)
            # Columns in item_ids6: [cat_l1, cat_l2, cat_l3, cat_key, brand, seller]
            cat_ids = np.asarray(ids6[:, 3], dtype=np.int32).copy()
            brand_ids = np.asarray(ids6[:, 4], dtype=np.int32).copy()
        else:
            b_vocab: dict[str, int] = {}
            c_vocab: dict[str, int] = {}
            brand_ids = np.zeros(n_items, dtype=np.int32)
            cat_ids = np.zeros(n_items, dtype=np.int32)
            for lid in range(1, n_items):
                bn = brand_names[lid]
                if bn != "无品牌":
                    brand_ids[lid] = b_vocab.setdefault(bn, len(b_vocab) + 1)
                cn = cat_labels[lid]
                if cn != "综合商品":
                    cat_ids[lid] = c_vocab.setdefault(cn, len(c_vocab) + 1)

        # Ensure generic brands never trigger false "same brand" tags
        for lid in range(1, n_items):
            if brand_names[lid] == "无品牌":
                brand_ids[lid] = 0

        tmp_p = cp.with_suffix(".tmp")
        with open(tmp_p, "wb") as fh:
            pickle.dump(
                {
                    "brand_names": brand_names,
                    "cat_labels": cat_labels,
                    "brand_ids": brand_ids,
                    "cat_ids": cat_ids,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        tmp_p.replace(cp)

    if is_ddp and dist.is_initialized():
        dist.barrier()

    with open(cp, "rb") as fh:
        d = pickle.load(fh)
    return ItemBrandCatBank(
        brand_names=d["brand_names"],
        cat_labels=d["cat_labels"],
        brand_ids=np.asarray(d["brand_ids"], dtype=np.int32),
        cat_ids=np.asarray(d["cat_ids"], dtype=np.int32),
    )


def select_gated_blind_top4_for_split(
    cand_indptr: np.ndarray,
    stage1_flat_logits: np.ndarray,
    gap12_thresh: float = 1.0,
    top_k: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """100% LABEL-BLIND Top-4 selector + close-margin gate `(s1_top1 - s1_top2) < gap12_thresh`.

    CRITICAL ZERO-LEAKAGE INVARIANT:
      `gold_idx` and `cand_is_pos` are NOT arguments to this function.
      For gated sessions (`gated_mask[i] == True`), the `min(4, N_i)` highest-scoring Stage-1 candidates
      are returned in ascending shuffled pool index order (`np.sort(top_local)`) so Stage-1 rank position
      is completely hidden. Non-gated sessions have `sel_indptr[i+1] == sel_indptr[i]` (0 selected).
    """
    indptr = np.asarray(cand_indptr, dtype=np.int64)
    s1 = np.asarray(stage1_flat_logits, dtype=np.float32)
    if s1.shape != (int(indptr[-1]),) or not np.all(np.isfinite(s1)):
        raise ValueError(f"Invalid stage1_flat_logits shape={s1.shape} or non-finite values")

    n_sess = len(indptr) - 1
    gated_mask = np.zeros(n_sess, dtype=np.bool_)
    gap12_arr = np.zeros(n_sess, dtype=np.float32)
    counts = np.zeros(n_sess, dtype=np.int64)

    for i in range(n_sess):
        cs, ce = int(indptr[i]), int(indptr[i + 1])
        m = ce - cs
        if m < 2:
            gap12_arr[i] = 999.0
            continue
        seg = s1[cs:ce]
        ord_idx = np.argsort(-seg, kind="mergesort")
        g12 = float(seg[ord_idx[0]]) - float(seg[ord_idx[1]])
        gap12_arr[i] = g12
        if g12 < float(gap12_thresh):
            gated_mask[i] = True
            counts[i] = min(int(top_k), m)

    sel_indptr = np.zeros(n_sess + 1, dtype=np.int64)
    np.cumsum(counts, out=sel_indptr[1:])
    sel_global = np.empty(int(sel_indptr[-1]), dtype=np.int64)

    for i in range(n_sess):
        if not gated_mask[i]:
            continue
        cs, ce = int(indptr[i]), int(indptr[i + 1])
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        k_eff = int(se - ss)
        if (ce - cs) <= k_eff:
            sel_global[ss:se] = np.arange(cs, ce, dtype=np.int64)
        else:
            top_local = np.argsort(-s1[cs:ce], kind="mergesort")[:k_eff]
            sel_global[ss:se] = cs + np.sort(top_local)

    return sel_indptr, sel_global, gated_mask, gap12_arr


def build_eligible_gated_top4_train_rows(
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    stage1_train_logits: np.ndarray,
    gap12_thresh: float = 1.0,
    top_k: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Selects gated training sessions (`gap12 < gap12_thresh`) where `gold_idx` falls inside the blind Top-4 pool."""
    sel_indptr, sel_global, gated_mask, _ = select_gated_blind_top4_for_split(
        cand_indptr=cand_indptr,
        stage1_flat_logits=stage1_train_logits,
        gap12_thresh=gap12_thresh,
        top_k=top_k,
    )
    n_sess = len(gold_idx)
    gold_sub = np.full(n_sess, -1, dtype=np.int32)
    eligible: list[int] = []
    for i in range(n_sess):
        if not gated_mask[i]:
            continue
        cs = int(cand_indptr[i])
        g_glob = cs + int(gold_idx[i])
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        hits = np.flatnonzero(sel_global[ss:se] == g_glob)
        if len(hits) == 1 and (se - ss) >= 2:
            gold_sub[i] = int(hits[0])
            eligible.append(i)
    return sel_indptr, sel_global, gated_mask, np.array(eligible, dtype=np.int64), gold_sub


def verify_dev5000_error_concentration_and_gate(
    dev_split: CleanCSRSplit,
    dev_s1_logits: np.ndarray,
    gated_mask: np.ndarray,
    gap12_thresh: float,
) -> dict[str, Any]:
    """Audits the protocol audit's 31.4% close-margin Top-4 error concentration stat and gated coverage on dev5000."""
    indptr = dev_split.cand_indptr
    gold = dev_split.gold_idx
    n = len(gold)
    assert n == 5000

    wrong = 0
    wrong_in_top4 = 0
    wrong_in_top4_goldgap_lt1 = 0
    gated_gold_rk1 = 0
    gated_gold_rk24 = 0
    gated_close_err_captured = 0

    for i in range(n):
        cs, ce = int(indptr[i]), int(indptr[i + 1])
        seg = dev_s1_logits[cs:ce].astype(np.float64)
        top1_sc = float(np.max(seg))
        g = int(gold[i])
        g_sc = float(seg[g])
        rk = 1 + int(np.sum(seg > g_sc))
        gold_gap = top1_sc - g_sc
        is_close_top4_err = False
        if rk > 1:
            wrong += 1
            if rk <= 4:
                wrong_in_top4 += 1
                if gold_gap < 1.0:
                    wrong_in_top4_goldgap_lt1 += 1
                    is_close_top4_err = True
        if gated_mask[i]:
            if rk == 1:
                gated_gold_rk1 += 1
            elif 2 <= rk <= 4:
                gated_gold_rk24 += 1
            if is_close_top4_err:
                gated_close_err_captured += 1

    n_gated = int(np.sum(gated_mask))
    return {
        "dev5000_total_sessions": n,
        "v12_top1_correct_sessions": n - wrong,
        "v12_top1_wrong_sessions": wrong,
        "wrong_with_gold_in_top4": wrong_in_top4,
        "wrong_with_gold_in_top4_frac_of_errors": round(wrong_in_top4 / max(1, wrong), 6),
        "wrong_with_gold_in_top4_and_top1_minus_gold_lt_1_0": wrong_in_top4_goldgap_lt1,
        "wrong_with_gold_in_top4_and_gap_lt_1_frac_of_errors": round(wrong_in_top4_goldgap_lt1 / max(1, wrong), 6),
        "wrong_with_gold_in_top4_and_gap_lt_1_frac_of_all_dev5000": round(wrong_in_top4_goldgap_lt1 / n, 6),
        "chosen_gate_rule": f"label_blind: (s1_top1 - s1_top2) < {gap12_thresh}",
        "gap12_thresh": float(gap12_thresh),
        "gated_dev5000_sessions": n_gated,
        "gated_dev5000_fraction": round(n_gated / n, 6),
        "untouched_confident_dev5000_sessions": n - n_gated,
        "gated_with_gold_at_rk1": gated_gold_rk1,
        "gated_with_gold_at_rk2_to_4": gated_gold_rk24,
        "gated_close_top4_errors_captured": gated_close_err_captured,
        "gated_close_top4_errors_capture_rate": round(
            gated_close_err_captured / max(1, wrong_in_top4_goldgap_lt1), 6
        ),
    }


@dataclass
class Top4ArbiterPromptInputs:
    """100% label-blind prompt inputs for a gated session's 4-candidate pool."""

    prev_query: str
    cur_query: str
    recent_buys_3: list[str]
    recent_clknobuy_3: list[str]
    cand_titles: list[str]
    cand_brands: list[str]
    cand_cats: list[str]
    cand_state_tags: list[str]
    cand_is_old: np.ndarray


def extract_top4_arbiter_prompt_inputs(
    split: CleanCSRSplit,
    row_i: int,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    banks: TextAndHistoryBanks,
    bc_bank: ItemBrandCatBank,
    is_dev: bool,
    max_hist_chars: int = 44,
    max_cand_chars: int = 72,
) -> Top4ArbiterPromptInputs:
    """Extracts 1-step query rewrite, 3 `< T` purchases + 3 `< T` clicked-not-bought items, and 4 blind candidates
    with explicit leak-free `< T` user-state tags (`gold_idx`, `cand_is_pos`, and Stage-1 rank NEVER read!).
    """
    cur_q_raw = get_pure_session_query(split, row_i, banks)
    cur_q = _clean_inline_text(cur_q_raw, 48) if cur_q_raw else "(空查询)"

    hs, he = int(split.hist_indptr[row_i]), int(split.hist_indptr[row_i + 1])
    prev_q = "(无前序改写)"
    for idx_h in range(he - 1, hs - 1, -1):
        qid = int(split.hist_query_idx[idx_h])
        if 0 < qid < len(banks.query_texts):
            qt = _clean_inline_text(banks.query_texts[qid], 36)
            if qt and qt != "商品" and qt != cur_q:
                prev_q = qt
                break

    hist_csr = banks.dev_hist_csr if is_dev else banks.train_hist_csr
    item_rk = banks.item_raw_key
    titles = banks.item_titles

    buy_counts: dict[int, int] = collections.defaultdict(int)
    clk_counts: dict[int, int] = collections.defaultdict(int)
    bought_brands: set[int] = set()
    clk_brands: set[int] = set()
    bought_cats: set[int] = set()
    clk_cats: set[int] = set()

    recent_buys: list[str] = []
    seen_buy_rk: set[int] = set()
    recent_clks_raw: list[tuple[int, str]] = []
    seen_clk_rk: set[int] = set()

    for idx_h in range(he - 1, hs - 1, -1):
        ty = int(split.hist_type_id[idx_h])
        lid = int(split.hist_local_item[idx_h])
        if lid <= 0 or lid >= len(titles):
            continue
        rk = int(item_rk[lid])
        bid = int(bc_bank.brand_ids[lid])
        cid = int(bc_bank.cat_ids[lid])
        if ty == 2:
            buy_counts[rk] += 1
            if bid > 0:
                bought_brands.add(bid)
            if cid > 0:
                bought_cats.add(cid)
            if rk not in seen_buy_rk and len(recent_buys) < 3:
                seen_buy_rk.add(rk)
                recent_buys.append(_clean_inline_text(titles[lid], max_hist_chars))
        elif ty == 1:
            clk_counts[rk] += 1
            if bid > 0:
                clk_brands.add(bid)
            if cid > 0:
                clk_cats.add(cid)
            if rk not in seen_clk_rk:
                seen_clk_rk.add(rk)
                recent_clks_raw.append((rk, _clean_inline_text(titles[lid], max_hist_chars)))

    if hist_csr is not None:
        bs, be = int(hist_csr.buy_indptr[row_i]), int(hist_csr.buy_indptr[row_i + 1])
        for lid_v in hist_csr.buy_local_item[bs:be].tolist():
            lid = int(lid_v)
            if 0 < lid < len(titles):
                rk = int(item_rk[lid])
                buy_counts[rk] = max(buy_counts[rk], 1)
                bid = int(bc_bank.brand_ids[lid])
                cid = int(bc_bank.cat_ids[lid])
                if bid > 0:
                    bought_brands.add(bid)
                if cid > 0:
                    bought_cats.add(cid)
                if rk not in seen_buy_rk and len(recent_buys) < 3:
                    seen_buy_rk.add(rk)
                    recent_buys.append(_clean_inline_text(titles[lid], max_hist_chars))

        ks, ke = int(hist_csr.clk_indptr[row_i]), int(hist_csr.clk_indptr[row_i + 1])
        for lid_v in hist_csr.clk_local_item[ks:ke].tolist():
            lid = int(lid_v)
            if 0 < lid < len(titles):
                rk = int(item_rk[lid])
                clk_counts[rk] = max(clk_counts[rk], 1)
                bid = int(bc_bank.brand_ids[lid])
                cid = int(bc_bank.cat_ids[lid])
                if bid > 0:
                    clk_brands.add(bid)
                if cid > 0:
                    clk_cats.add(cid)
                if rk not in seen_clk_rk:
                    seen_clk_rk.add(rk)
                    recent_clks_raw.append((rk, _clean_inline_text(titles[lid], max_hist_chars)))

    # Strictly clicked-but-NOT-purchased (< T)
    recent_clknobuy: list[str] = []
    for rk, ti in recent_clks_raw:
        if buy_counts.get(rk, 0) == 0:
            recent_clknobuy.append(ti)
            if len(recent_clknobuy) >= 3:
                break

    ss, se = int(sel_indptr[row_i]), int(sel_indptr[row_i + 1])
    g_idx = sel_global[ss:se]
    lids = split.cand_local_item[g_idx]
    x37 = split.cand_x37[g_idx]

    c_titles: list[str] = []
    c_brands: list[str] = []
    c_cats: list[str] = []
    c_tags: list[str] = []
    c_old: list[bool] = []

    for k, lid_v in enumerate(lids.tolist()):
        lid = int(lid_v)
        rk = int(item_rk[lid])
        bid = int(bc_bank.brand_ids[lid])
        cid = int(bc_bank.cat_ids[lid])
        xr = x37[k]

        b_cnt = buy_counts.get(rk, 0)
        c_cnt = clk_counts.get(rk, 0)
        is_bought = (b_cnt > 0) or (float(xr[0]) > 0.5)
        is_clicked = (c_cnt > 0) or (float(xr[1]) > 0.5)

        if is_bought:
            eff_b = max(1, b_cnt)
            tag = f"[曾购买×{eff_b}]" if eff_b >= 2 else "[曾购买]"
            c_old.append(True)
        elif is_clicked:
            eff_c = max(1, c_cnt)
            tag = f"[曾点未买×{eff_c}]"
            c_old.append(True)
        else:
            c_old.append(False)
            same_b_buy = (bid > 0 and bid in bought_brands) or (float(xr[5]) > 0.5 and float(xr[6]) > 0.5)
            same_b_clk = (bid > 0 and bid in clk_brands) or (float(xr[5]) > 0.5)
            same_c_buy = (cid > 0 and cid in bought_cats) or (float(xr[6]) > 0.5)
            same_c_clk = (cid > 0 and cid in clk_cats) or (float(xr[7]) > 0.5)
            if same_b_buy:
                tag = "[未见过·同品牌曾买其他款]"
            elif same_b_clk:
                tag = "[未见过·同品牌曾点未买]"
            elif same_c_buy:
                tag = "[未见过·同品类曾买]"
            elif same_c_clk:
                tag = "[未见过·同品类曾点未买]"
            else:
                tag = "[未见过]"

        c_titles.append(_clean_inline_text(titles[lid], max_cand_chars))
        c_brands.append(bc_bank.brand_names[lid])
        c_cats.append(bc_bank.cat_labels[lid])
        c_tags.append(tag)

    return Top4ArbiterPromptInputs(
        prev_query=prev_q,
        cur_query=cur_q,
        recent_buys_3=recent_buys,
        recent_clknobuy_3=recent_clknobuy,
        cand_titles=c_titles,
        cand_brands=c_brands,
        cand_cats=c_cats,
        cand_state_tags=c_tags,
        cand_is_old=np.array(c_old, dtype=np.bool_),
    )


def build_and_tokenize_top4_prompt(
    tokenizer: Any,
    inp: Top4ArbiterPromptInputs,
    perm_order: Sequence[int],
) -> TokenizedBGICLSession:
    """Serializes & tokenizes the blind 4-way arbiter prompt (ZERO Stage-1 rank/position revealed)."""
    k_eff = len(inp.cand_titles)
    assert 1 <= k_eff <= 4
    buys_str = " | ".join(inp.recent_buys_3) if inp.recent_buys_3 else "无"
    clks_str = " | ".join(inp.recent_clknobuy_3) if inp.recent_clknobuy_3 else "无"

    header_str = (
        "<|im_start|>system\n"
        "你是电商搜索细粒度选购裁决专家。给定用户一步查询改写轨迹、近期已购商品与点击未购商品，"
        "请在4个盲排候选商品中辨析规格、品类、品牌与用户状态差异，仅输出最可能购买的单个字母(A-D)。<|im_end|>\n"
        "<|im_start|>user\n"
        f"查询改写: {inp.prev_query} -> {inp.cur_query}\n"
        f"近期已购(至多3件): {buys_str}\n"
        f"近期点未买(至多3件): {clks_str}\n"
        "待裁决候选(盲排随机顺序):"
    )
    footer_str = f"\n{DECISION_LINE_4WAY}<|im_end|>\n<|im_start|>assistant\n"

    all_ids: list[int] = list(tokenizer.encode(header_str, add_special_tokens=False))
    span_end_pos: list[int] = []
    cand_lines: list[str] = []
    inv_perm = [0] * k_eff

    for slot_m, orig_i_raw in enumerate(perm_order):
        orig_i = int(orig_i_raw)
        inv_perm[orig_i] = slot_m
        letter = LETTERS_4[slot_m]
        line_str = (
            f"\n[{letter}] {inp.cand_state_tags[orig_i]} "
            f"品牌:{inp.cand_brands[orig_i]} | 类目:{inp.cand_cats[orig_i]} | 商品:{inp.cand_titles[orig_i]}"
        )
        cand_lines.append(line_str)
        seg_ids = tokenizer.encode(line_str, add_special_tokens=False)
        if not seg_ids:
            raise AssertionError(f"Empty candidate token segment: {line_str!r}")
        all_ids.extend(seg_ids)
        span_end_pos.append(len(all_ids) - 1)

    footer_ids = tokenizer.encode(footer_str, add_special_tokens=False)
    all_ids.extend(footer_ids)
    decision_pos = len(all_ids) - 1

    return TokenizedBGICLSession(
        prompt_text=header_str + "".join(cand_lines) + footer_str,
        input_ids=all_ids,
        decision_pos=decision_pos,
        span_end_pos=span_end_pos,
        inv_perm=inv_perm,
        cand_is_old=[bool(x) for x in inp.cand_is_old.tolist()],
        k_eff=k_eff,
    )


class Top4PriorAnchoredArbiter(nn.Module):
    """4-way Prior-Anchored Residual Arbiter (`Qwen2.5-14B-Instruct` LoRA).

    Strict float32 `lm_head` `[A,B,C,D]` readout BEFORE `F.linear` and BEFORE centering/softmax:
      `delta = center(gamma * (s_adapt - s_frozen) + s_span)`
    with `gamma_init = 0.25` (avoiding the gamma=0 saddle point while `LoRA_B == 0` and `span_head.fc2 == 0`
    preserve exact `delta == 0.0` at Step 0).
    """

    def __init__(
        self,
        qwen_causal_lm: nn.Module,
        letter_token_ids: Sequence[int],
        gamma_init: float = 0.25,
        tau_init: float = 1.0,
        first_logit_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.qwen = qwen_causal_lm
        self.first_logit_scale = float(first_logit_scale)
        hidden_size = int(qwen_causal_lm.config.hidden_size)
        self.register_buffer(
            "letter_token_ids",
            torch.tensor(list(letter_token_ids), dtype=torch.long),
            persistent=True,
        )
        self.span_head = SeenVsNewContrastiveSpanHead(hidden_size=hidden_size, mlp_dim=128, dropout=0.10)
        self.gamma_first = nn.Parameter(torch.tensor(float(gamma_init), dtype=torch.float32))
        self.tau = nn.Parameter(torch.tensor(float(tau_init), dtype=torch.float32))

    def set_lora_enabled(self, enabled: bool) -> None:
        for mod in self.qwen.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_enabled = enabled

    def effective_gamma(self) -> torch.Tensor:
        return self.gamma_first.float().clamp(0.0, 4.0)

    def effective_tau(self) -> torch.Tensor:
        return self.tau.float().clamp(0.25, 4.0)

    def _compute_s_first_f32(
        self,
        h_last: torch.Tensor,
        decision_pos: torch.Tensor,
        cand_valid: torch.Tensor,
        inv_perm: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device_type=h_last.device.type, enabled=False):
            bsz = h_last.shape[0]
            b_idx = torch.arange(bsz, device=h_last.device)
            h_dec_f32 = h_last[b_idx, decision_pos].to(torch.float32)
            w_letters_f32 = self.qwen.lm_head.weight.index_select(0, self.letter_token_ids).to(torch.float32)
            b_letters_f32 = (
                self.qwen.lm_head.bias.index_select(0, self.letter_token_ids).to(torch.float32)
                if self.qwen.lm_head.bias is not None
                else None
            )
            raw_slot_f32 = F.linear(h_dec_f32, w_letters_f32, b_letters_f32) * self.first_logit_scale
            assert raw_slot_f32.dtype == torch.float32
            s_slot = _masked_zero_center(raw_slot_f32, cand_valid)
            return _masked_zero_center(torch.gather(s_slot, dim=1, index=inv_perm), cand_valid)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        decision_pos = batch["decision_pos"]
        span_end_pos = batch["span_end_pos"]
        cand_valid = batch["cand_valid"].bool()
        cand_is_old = batch["cand_is_old"].bool()
        inv_perm = batch["inv_perm"]

        bsz = input_ids.shape[0]
        device = input_ids.device
        use_amp = device.type == "cuda"
        base_model = self.qwen.model if hasattr(self.qwen, "model") else self.qwen
        pos_ids = torch.arange(input_ids.shape[1], device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

        was_tr = base_model.training
        self.set_lora_enabled(False)
        base_model.eval()
        try:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out_frozen = base_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                )
                s_frozen = self._compute_s_first_f32(
                    out_frozen.last_hidden_state, decision_pos, cand_valid, inv_perm
                ).detach()
        finally:
            base_model.train(was_tr)
            self.set_lora_enabled(True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out_adapt = base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=pos_ids,
                use_cache=False,
            )
            h_last = out_adapt.last_hidden_state

        s_adapt = self._compute_s_first_f32(h_last, decision_pos, cand_valid, inv_perm)
        s_diff = _masked_zero_center(s_adapt - s_frozen, cand_valid)

        b_idx = torch.arange(bsz, device=device)
        h_spans_slot_f32 = h_last[b_idx.unsqueeze(1), span_end_pos].to(torch.float32)
        inv_exp = inv_perm.unsqueeze(-1).expand(-1, -1, h_spans_slot_f32.shape[-1])
        h_cand_unperm = torch.gather(h_spans_slot_f32, dim=1, index=inv_exp)
        raw_span_f32 = self.span_head(h_cand_unperm, cand_valid=cand_valid, cand_is_old=cand_is_old).to(torch.float32)
        s_span = _masked_zero_center(raw_span_f32, cand_valid)

        gamma_eff = self.effective_gamma()
        delta = _masked_zero_center(gamma_eff * s_diff + s_span, cand_valid)
        assert delta.dtype == torch.float32
        return {
            "delta": delta,
            "s_diff": s_diff,
            "s_span": s_span,
            "tau": self.effective_tau(),
            "gamma": gamma_eff,
        }


def compute_top4_prior_residual_loss(
    s1_top4: torch.Tensor,
    delta: torch.Tensor,
    tau: torch.Tensor,
    cand_valid: torch.Tensor,
    gold_sub: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """4-way OOF Prior-Anchored Residual Loss in strict float32."""
    assert delta.dtype == torch.float32 and s1_top4.dtype == torch.float32
    bsz = delta.shape[0]
    tau_f = tau.float()
    losses: list[torch.Tensor] = []
    for b in range(bsz):
        k_b = int(cand_valid[b].sum().item())
        g_b = int(gold_sub[b].item())
        d_b = delta[b, :k_b].float()
        d_b = d_b - d_b.mean()
        s1_b = s1_top4[b, :k_b].detach().float()
        logits_b = tau_f * s1_b + d_b
        losses.append(-F.log_softmax(logits_b, dim=-1)[g_b])
    tot = torch.stack(losses).mean()
    return tot, float(tot.detach().item())


def compose_gated_top4_blended_scores(
    cand_indptr: np.ndarray,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    gated_mask: np.ndarray,
    stage1_flat_logits: np.ndarray,
    sel_delta: np.ndarray,
    tau_val: float = 1.0,
    delta_weight: float = 1.0,
) -> np.ndarray:
    """Blends re-scored Top-4 of gated sessions while leaving non-gated sessions AND rank >= 5th scores untouched.

    Within a gated session, `top4_new = tau_val * s1[top4] + delta_weight * center(delta)` determines the exact
    4-way ordering and margins among Top-4. Non-gated sessions and candidates ranked >= 5th retain `s1` untouched;
    if `min(top4_new) <= max(s1[rk5:])`, a uniform positive constant shift is added to all 4 `top4_new` entries
    so `s1[rk5:]` remains untouched and strictly below Top-4 while preserving exact 4-way differences.
    """
    s1 = np.asarray(stage1_flat_logits, dtype=np.float64)
    dl = np.asarray(sel_delta, dtype=np.float64)
    out = s1.copy()
    n_sess = len(cand_indptr) - 1

    for i in range(n_sess):
        if not gated_mask[i]:
            continue
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        k_eff = se - ss
        if k_eff < 2:
            continue
        g_idx = sel_global[ss:se]
        d_seg = float(delta_weight) * (dl[ss:se] - float(dl[ss:se].mean()))
        top4_new = float(tau_val) * s1[g_idx] + d_seg
        if (ce - cs) > k_eff:
            mask_top = np.zeros(ce - cs, dtype=np.bool_)
            mask_top[g_idx - cs] = True
            rem_idx = cs + np.flatnonzero(~mask_top)
            max_rem = float(np.max(s1[rem_idx]))
            min_top = float(np.min(top4_new))
            if min_top <= max_rem + 1e-4:
                top4_new = top4_new + (max_rem + 1e-4 - min_top)
        out[g_idx] = top4_new

    return out.astype(np.float32)


def evaluate_exact_analytical_dev5000(
    dev_split: CleanCSRSplit,
    flat_scores: np.ndarray,
    gated_mask: np.ndarray,
    compute_ci: bool = True,
    max_tie_rate: float = 0.01,
) -> dict[str, Any]:
    """Exact analytical expected tie-breaking + canonical first_positive_rank + gated-subset & overall metrics."""
    sc_all = np.asarray(flat_scores, dtype=np.float64)
    if sc_all.shape != (int(dev_split.cand_indptr[-1]),) or not np.all(np.isfinite(sc_all)):
        raise ValueError(f"Invalid flat_scores shape={sc_all.shape} or non-finite values")
    n = len(dev_split)
    assert n == 5000

    exp_rr = np.empty(n, dtype=np.float64)
    exp_ndcg10 = np.empty(n, dtype=np.float64)
    exp_r1 = np.empty(n, dtype=np.float64)
    exp_r10 = np.empty(n, dtype=np.float64)
    first_pos_rk = np.empty(n, dtype=np.int64)
    has_tie = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        cs, ce = int(dev_split.cand_indptr[i]), int(dev_split.cand_indptr[i + 1])
        seg = sc_all[cs:ce]
        g = int(dev_split.gold_idx[i])
        g_sc = float(seg[g])
        better = int(np.sum(seg > g_sc))
        tied = int(np.sum(seg == g_sc))
        assert tied >= 1
        if tied > 1:
            has_tie[i] = True
            ks = np.arange(1, tied + 1, dtype=np.float64)
            r_vals = float(better) + ks
            exp_rr[i] = float(np.mean(1.0 / r_vals))
            exp_ndcg10[i] = float(np.mean(np.where(r_vals <= 10.0, 1.0 / np.log2(r_vals + 1.0), 0.0)))
            exp_r1[i] = float(np.mean(r_vals <= 1.0))
            exp_r10[i] = float(np.mean(r_vals <= 10.0))
        else:
            r_val = float(better + 1)
            exp_rr[i] = 1.0 / r_val
            exp_ndcg10[i] = (1.0 / math.log2(r_val + 1.0)) if r_val <= 10.0 else 0.0
            exp_r1[i] = 1.0 if r_val <= 1.0 else 0.0
            exp_r10[i] = 1.0 if r_val <= 10.0 else 0.0

        ties_before = int(np.sum(seg[:g] == g_sc))
        first_pos_rk[i] = 1 + better + ties_before

    tie_rate = float(np.mean(has_tie))
    mp_mrr = round(float(np.mean(1.0 / dev_split.mp_rk.astype(np.float64))), 4)
    if abs(mp_mrr - CANONICAL_DEV5000_MEM_POP_MRR) > 1e-4:
        raise AssertionError(f"dev5000 canonical mem_pop_mrr drift: expected {CANONICAL_DEV5000_MEM_POP_MRR}, got {mp_mrr}")
    if tie_rate >= max_tie_rate:
        raise AssertionError(f"TIE-RATE GUARDRAIL VIOLATION: tie_rate={tie_rate:.4%} >= {max_tie_rate:.2%}!")

    def summarize_mask(mask: np.ndarray, with_ci: bool) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        d: dict[str, Any] = {
            "n": int(len(idx)),
            "mrr_expected_exact": round(float(np.mean(exp_rr[idx])), 6),
            "mrr": round(float(np.mean(exp_rr[idx])), 4),
            "mrr_first_positive_rank_exact": round(float(np.mean(1.0 / first_pos_rk[idx].astype(np.float64))), 6),
            "ndcg10": round(float(np.mean(exp_ndcg10[idx])), 4),
            "r1": round(float(np.mean(exp_r1[idx])), 4),
            "r1_exact": round(float(np.mean(exp_r1[idx])), 6),
            "r10": round(float(np.mean(exp_r10[idx])), 4),
            "tie_rate": round(float(np.mean(has_tie[idx])), 6),
        }
        if with_ci and len(idx) > 0:
            pairs = [(str(dev_split.user_keys[int(i)]), float(exp_rr[int(i)])) for i in idx.tolist()]
            d["mrr_ci_95"] = paired_user_bootstrap_ci(pairs, n_boot=1000, seed=0, decimals=4)
        return d

    slices: dict[str, Any] = {}
    for sn in ALL_SLICES:
        if sn == "ALL":
            m = np.ones(n, dtype=np.bool_)
        elif sn == "TRAP":
            m = np.asarray(dev_split.trap, dtype=np.bool_)
        else:
            m = np.array([c == sn for c in dev_split.cls_list], dtype=np.bool_)
        if np.any(m):
            slices[sn] = summarize_mask(m, compute_ci and sn in ("ALL", "TRAP", "repurchase", "new_category"))

    gated_summary = summarize_mask(gated_mask, compute_ci)
    untouched_summary = summarize_mask(~gated_mask, False)

    return {
        "tie_rate": round(tie_rate, 6),
        "tie_rate_lt_1pct_verified": bool(tie_rate < 0.01),
        "canonical_mem_pop_mrr": mp_mrr,
        "ALL_mrr_expected_exact": slices["ALL"]["mrr_expected_exact"],
        "ALL_mrr_first_positive_rank_exact": slices["ALL"]["mrr_first_positive_rank_exact"],
        "ALL_mrr": slices["ALL"]["mrr"],
        "TRAP_mrr": slices.get("TRAP", {}).get("mrr", 0.0),
        "gated_subset": gated_summary,
        "untouched_subset": untouched_summary,
        "slices": slices,
        "per_session_expected_rr": exp_rr,
    }


def evaluate_5fold_user_oof_gated_top4_blend(
    dev_split: CleanCSRSplit,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    gated_mask: np.ndarray,
    stage1_flat_logits: np.ndarray,
    sel_delta: np.ndarray,
    tau_val: float,
    anchor_rr: np.ndarray,
) -> dict[str, Any]:
    """5-fold user-disjoint OOF residual scale calibration on gated Top-4 (`w in [0.0 .. 1.5]`), untouched elsewhere."""
    folds = assign_user_key_hash_folds(dev_split.user_keys, n_folds=5)
    w_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50]

    rr_by_w: dict[float, np.ndarray] = {}
    flat_by_w: dict[float, np.ndarray] = {}
    for w in w_grid:
        fl = compose_gated_top4_blended_scores(
            cand_indptr=dev_split.cand_indptr,
            sel_indptr=sel_indptr,
            sel_global=sel_global,
            gated_mask=gated_mask,
            stage1_flat_logits=stage1_flat_logits,
            sel_delta=sel_delta,
            tau_val=(tau_val if w > 0.0 else 1.0),
            delta_weight=w,
        )
        ev = evaluate_exact_analytical_dev5000(dev_split, fl, gated_mask, compute_ci=False)
        rr_by_w[w] = ev["per_session_expected_rr"]
        flat_by_w[w] = fl

    oof_flat = np.asarray(stage1_flat_logits, dtype=np.float32).copy()
    chosen_ws: list[float] = []
    for fk in range(5):
        tr_m = folds != fk
        best_w = 0.0
        best_tr = -1.0
        for w in w_grid:
            sc = float(np.mean(rr_by_w[w][tr_m]))
            if sc > best_tr + 1e-12:
                best_tr = sc
                best_w = w
        chosen_ws.append(best_w)
        for i in np.flatnonzero(folds == fk):
            cs, ce = int(dev_split.cand_indptr[i]), int(dev_split.cand_indptr[i + 1])
            oof_flat[cs:ce] = flat_by_w[best_w][cs:ce]

    oof_ev = evaluate_exact_analytical_dev5000(dev_split, oof_flat, gated_mask, compute_ci=False)
    oracle_w = max(w_grid, key=lambda w: float(np.mean(rr_by_w[w])))
    pairs_all = [
        (str(dev_split.user_keys[i]), float(oof_ev["per_session_expected_rr"][i] - anchor_rr[i]))
        for i in range(len(dev_split))
    ]
    ci_all = paired_user_bootstrap_ci(pairs_all, n_boot=1000, seed=0, decimals=6)
    g_idx = np.flatnonzero(gated_mask)
    pairs_gated = [
        (str(dev_split.user_keys[int(i)]), float(oof_ev["per_session_expected_rr"][int(i)] - anchor_rr[int(i)]))
        for i in g_idx.tolist()
    ]
    ci_gated = paired_user_bootstrap_ci(pairs_gated, n_boot=1000, seed=0, decimals=6)

    return {
        "oof_ALL_mrr_expected_exact": oof_ev["ALL_mrr_expected_exact"],
        "oof_gated_mrr_expected_exact": oof_ev["gated_subset"]["mrr_expected_exact"],
        "oof_TRAP_mrr": oof_ev["TRAP_mrr"],
        "oof_tie_rate": oof_ev["tie_rate"],
        "oof_5fold_weights": chosen_ws,
        "oracle_peak_w": oracle_w,
        "oracle_peak_ALL_mrr_exact": round(float(np.mean(rr_by_w[oracle_w])), 6),
        "diff_ALL_vs_v12_exact": round(float(np.mean([d for _, d in pairs_all])), 6),
        "ci_95_ALL_vs_v12": ci_all,
        "diff_gated_vs_v12_exact": round(float(np.mean([d for _, d in pairs_gated])), 6),
        "ci_95_gated_vs_v12": ci_gated,
    }


@torch.inference_mode()
def score_gated_dev5000_ddp_twopass(
    arbiter: nn.Module,
    tokenizer: Any,
    dev_split: CleanCSRSplit,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    gated_mask: np.ndarray,
    banks: TextAndHistoryBanks,
    bc_bank: ItemBrandCatBank,
    device: torch.device,
    pad_token_id: int,
    eval_batch_size: int = 24,
    rank: int = 0,
    world_size: int = 1,
    num_passes: int = 2,
) -> tuple[np.ndarray, float, float]:
    """100% label-blind 2-pass (forward + reverse) DDP float32 scorer ONLY over gated dev5000 Top-4 pools."""
    raw_mod: Top4PriorAnchoredArbiter = arbiter.module if isinstance(arbiter, DDP) else arbiter  # type: ignore[assignment]
    raw_mod.eval()
    tau_val = float(raw_mod.effective_tau().detach().cpu().item())
    gamma_val = float(raw_mod.effective_gamma().detach().cpu().item())

    n_sel_tot = int(sel_indptr[-1])
    sel_delta_local = np.zeros(n_sel_tot, dtype=np.float32)
    gated_rows = [int(x) for x in np.flatnonzero(gated_mask).tolist()]
    sess_counts_local = np.zeros(len(dev_split), dtype=np.int32)
    my_rows = gated_rows[rank::world_size]
    pass_w = 1.0 / float(num_passes)

    pending_prompts: list[TokenizedBGICLSession] = []
    pending_meta: list[tuple[int, int]] = []

    def flush() -> None:
        if not pending_prompts:
            return
        batch = collate_tokenized_bgicl_batch(pending_prompts, pad_token_id=pad_token_id, max_k=4, device=device)
        out = raw_mod(batch)
        assert out["delta"].dtype == torch.float32
        d_np = out["delta"].detach().cpu().numpy().astype(np.float32)
        for b_i, (r_i, k_eff) in enumerate(pending_meta):
            ss, se = int(sel_indptr[r_i]), int(sel_indptr[r_i + 1])
            sel_delta_local[ss:se] += pass_w * d_np[b_i, :k_eff]
            sess_counts_local[r_i] += 1
        pending_prompts.clear()
        pending_meta.clear()

    for r_i in my_rows:
        inp = extract_top4_arbiter_prompt_inputs(
            split=dev_split,
            row_i=r_i,
            sel_indptr=sel_indptr,
            sel_global=sel_global,
            banks=banks,
            bc_bank=bc_bank,
            is_dev=True,
        )
        k_eff = len(inp.cand_titles)
        if k_eff <= 1:
            sess_counts_local[r_i] += num_passes
            continue
        fwd = list(range(k_eff))
        orders = (fwd,) if num_passes == 1 else (fwd, list(reversed(fwd)))
        for order in orders:
            pending_prompts.append(build_and_tokenize_top4_prompt(tokenizer, inp, order))
            pending_meta.append((r_i, k_eff))
            if len(pending_prompts) >= eval_batch_size:
                flush()
    flush()

    if world_size > 1 and dist.is_initialized():
        t_d = torch.from_numpy(sel_delta_local).to(device)
        t_c = torch.from_numpy(sess_counts_local).to(device)
        dist.all_reduce(t_d, op=dist.ReduceOp.SUM)
        dist.all_reduce(t_c, op=dist.ReduceOp.SUM)
        sel_delta_all = t_d.cpu().numpy()
        sess_counts_all = t_c.cpu().numpy()
    else:
        sel_delta_all = sel_delta_local
        sess_counts_all = sess_counts_local

    checked = sess_counts_all[np.array(gated_rows, dtype=np.int64)]
    if not np.all(checked == num_passes):
        raise AssertionError(f"DDP gated eval mismatch: min={checked.min()} max={checked.max()} expected={num_passes}")

    return sel_delta_all, tau_val, gamma_val


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-name", default="top4_arbiter_14b")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--supplement-dir", default=None)
    ap.add_argument("--items-parquet", required=True)
    ap.add_argument("--item-ids6-npy", default=None)
    ap.add_argument("--oof-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", required=True)
    ap.add_argument("--gap12-thresh", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--gamma-init", type=float, default=0.25)
    ap.add_argument("--lr-lora", type=float, default=4e-5)
    ap.add_argument("--lr-lora-min", type=float, default=4e-6)
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--lr-scalar", type=float, default=1e-3)
    ap.add_argument("--max-train-examples", type=int, default=24576)
    ap.add_argument("--per-gpu-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum-steps", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=24)
    ap.add_argument("--eval-passes", type=int, default=2, choices=(1, 2))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    t0 = time.time()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1

    if is_ddp and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
            timeout=datetime.timedelta(minutes=30),
        )

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    op = Path(args.out_dir)
    if rank == 0:
        op.mkdir(parents=True, exist_ok=True)
        (op / "live.log").write_text("", encoding="utf-8")
    if is_ddp:
        dist.barrier()

    artifact_base = args.artifact_out_dir.rstrip("/")

    def push_artifact(local_p: Path, rel_name: str | None = None) -> None:
        if rank == 0 and local_p.exists():
            whh_config.publish_artifact(str(local_p), f"{artifact_base}/{rel_name or local_p.name}", check=False)

    def log(msg: str, push: bool = False) -> None:
        if rank != 0:
            return
        line = f"[{now_utc_str()} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(op / "live.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push:
            push_artifact(op / "live.log", "live.log")

    random.seed(20261224 + args.seed + rank)
    np.random.seed(20261224 + args.seed + rank)
    torch.manual_seed(20261224 + args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(20261224 + args.seed + rank)

    log(
        f"=== Track B Pivot [{args.arm_name}] world_size={world_size} gap12_thresh={args.gap12_thresh} "
        f"gamma_init={args.gamma_init} ===",
        push=True,
    )
    tr_sp, dv_sp, banks, cache_manifest = load_clean_splits_and_text(
        cache_dir=args.cache_dir,
        text_cache_dir=args.text_cache_dir,
        supplement_dir=args.supplement_dir,
        require_strict_w2v=True,
        expect_dev5000_len=5000,
    )
    hl = cache_manifest.get("hard_locks", {})
    assert hl.get("test_19790_touched") is False and hl.get("dev_holdout_15738_touched") is False
    assert hl.get("product_key_used") is not True

    # Free unused dense/ID feature matrices across 4 DDP processes to keep CPU RSS low
    for sp_obj in (tr_sp, dv_sp):
        sp_obj.cand_feat_id = np.empty((0, 0), dtype=np.float16)
        sp_obj.cand_feat_w2v8 = np.empty((0, 0), dtype=np.float16)
        sp_obj.cand_feat_dense7 = np.empty((0, 0), dtype=np.float16)
    gc.collect()

    bc_bank = load_or_build_item_brand_cat_bank(
        items_parquet_path=args.items_parquet,
        item_ids6_path=args.item_ids6_npy,
        item_raw_key=banks.item_raw_key,
        cache_pkl_path=Path(args.text_cache_dir) / "item_brand_cat_2m.pkl",
        rank=rank,
        is_ddp=is_ddp,
    )
    oof = load_stage1_oof_bundle(args.oof_dir, tr_sp, dv_sp)

    # 100% label-blind Top-4 selection + close-margin gating on train & dev5000
    tr_sel_ptr, tr_sel_glob, tr_gated_mask, tr_elig_rows, tr_gold_sub = build_eligible_gated_top4_train_rows(
        cand_indptr=tr_sp.cand_indptr,
        gold_idx=tr_sp.gold_idx,
        stage1_train_logits=oof.train_oof_logits,
        gap12_thresh=args.gap12_thresh,
        top_k=4,
    )
    dv_sel_ptr, dv_sel_glob, dv_gated_mask, dv_gap12 = select_gated_blind_top4_for_split(
        cand_indptr=dv_sp.cand_indptr,
        stage1_flat_logits=oof.dev5000_oof_logits,
        gap12_thresh=args.gap12_thresh,
        top_k=4,
    )

    gate_audit = verify_dev5000_error_concentration_and_gate(
        dev_split=dv_sp,
        dev_s1_logits=oof.dev5000_oof_logits,
        gated_mask=dv_gated_mask,
        gap12_thresh=args.gap12_thresh,
    )
    gate_audit["train_total_sessions"] = int(len(tr_sp))
    gate_audit["train_gated_sessions"] = int(np.sum(tr_gated_mask))
    gate_audit["train_gated_fraction"] = round(float(np.mean(tr_gated_mask)), 6)
    gate_audit["train_gated_gold_in_top4_eligible_sessions"] = int(len(tr_elig_rows))

    s1_anchor_eval = evaluate_exact_analytical_dev5000(dv_sp, oof.dev5000_oof_logits, dv_gated_mask, compute_ci=True)

    if rank == 0:
        np.save(op / "dev5000_gated_top4_sel_global.npy", dv_sel_glob.astype(np.int64))
        np.save(op / "dev5000_gated_top4_sel_indptr.npy", dv_sel_ptr.astype(np.int64))
        np.save(op / "dev5000_gated_mask.npy", dv_gated_mask)
        (op / "gating_verification.json").write_text(json.dumps(gate_audit, indent=2, ensure_ascii=False), encoding="utf-8")
        push_artifact(op / "dev5000_gated_top4_sel_global.npy")
        push_artifact(op / "dev5000_gated_top4_sel_indptr.npy")
        push_artifact(op / "dev5000_gated_mask.npy")
        push_artifact(op / "gating_verification.json")

        sample_r = int(np.flatnonzero(dv_gated_mask)[0])
        sample_inp = extract_top4_arbiter_prompt_inputs(
            dv_sp, sample_r, dv_sel_ptr, dv_sel_glob, banks, bc_bank, is_dev=True
        )
        log(
            f"Verified dev5000 stat: wrong={gate_audit['v12_top1_wrong_sessions']}/5000, "
            f"close_top4_err(gold<=4 & gap<1.0)={gate_audit['wrong_with_gold_in_top4_and_top1_minus_gold_lt_1_0']}/"
            f"{gate_audit['v12_top1_wrong_sessions']} "
            f"({gate_audit['wrong_with_gold_in_top4_and_gap_lt_1_frac_of_errors']:.2%} of errors, "
            f"{gate_audit['wrong_with_gold_in_top4_and_gap_lt_1_frac_of_all_dev5000']:.2%} of all dev5000)",
            push=False,
        )
        log(
            f"Gate [(s1_top1-s1_top2)<{args.gap12_thresh}]: dev_gated={gate_audit['gated_dev5000_sessions']}/5000 "
            f"({gate_audit['gated_dev5000_fraction']:.2%}), close_err_captured="
            f"{gate_audit['gated_close_top4_errors_captured']}/"
            f"{gate_audit['wrong_with_gold_in_top4_and_top1_minus_gold_lt_1_0']} | "
            f"train_gated={gate_audit['train_gated_sessions']:,}/{len(tr_sp):,}, "
            f"train_eligible_top4={len(tr_elig_rows):,}",
            push=False,
        )
        log(
            f"v12_arm1b_abc baseline: ALL_MRR={s1_anchor_eval['ALL_mrr_expected_exact']:.6f} "
            f"gated_MRR={s1_anchor_eval['gated_subset']['mrr_expected_exact']:.6f} "
            f"untouched_MRR={s1_anchor_eval['untouched_subset']['mrr_expected_exact']:.6f} "
            f"TRAP={s1_anchor_eval['TRAP_mrr']:.4f} tie_rate={s1_anchor_eval['tie_rate']:.6f} "
            f"mem_pop={s1_anchor_eval['canonical_mem_pop_mrr']:.4f}",
            push=True,
        )
        log(f"Sample blind 4-way tags={sample_inp.cand_state_tags} brands={sample_inp.cand_brands}", push=False)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = int(tokenizer.pad_token_id)
    letter_ids = verify_single_token_letter_ids(tokenizer, max_k=4)

    t_m0 = time.time()
    # Stagger 14B CPU->GPU load in waves of 2 ranks so peak pod RSS stays well under 192Gi
    raw_arbiter: Top4PriorAnchoredArbiter | None = None
    n_lora = 0
    n_waves = math.ceil(float(world_size) / 2.0) if is_ddp else 1
    for w_i in range(n_waves):
        if (not is_ddp) or (2 * w_i <= local_rank < 2 * (w_i + 1)):
            qwen_lm = load_qwen25_causal_lm(
                args.model_dir,
                dtype=torch.bfloat16,
                local_rank=0,
                world_size=1,
            )
            n_lora = inject_lora_into_qwen25(qwen_lm, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
            enable_safe_gradient_checkpointing(qwen_lm)
            raw_arbiter = Top4PriorAnchoredArbiter(
                qwen_causal_lm=qwen_lm,
                letter_token_ids=letter_ids,
                gamma_init=args.gamma_init,
                tau_init=1.0,
            ).to(device)
            gc.collect()
        if is_ddp:
            dist.barrier()
    assert raw_arbiter is not None

    # VRAM preflight check before DDP wrap
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    probe_len = 360
    raw_arbiter.train()
    raw_arbiter.zero_grad(set_to_none=True)
    d_out = raw_arbiter(
        {
            "input_ids": torch.full((args.per_gpu_batch_size, probe_len), pad_token_id, dtype=torch.long, device=device),
            "attention_mask": torch.ones((args.per_gpu_batch_size, probe_len), dtype=torch.long, device=device),
            "decision_pos": torch.full((args.per_gpu_batch_size,), probe_len - 1, dtype=torch.long, device=device),
            "span_end_pos": torch.linspace(80, probe_len - 20, steps=4, device=device)
            .long()
            .unsqueeze(0)
            .expand(args.per_gpu_batch_size, -1)
            .contiguous(),
            "cand_valid": torch.ones((args.per_gpu_batch_size, 4), dtype=torch.bool, device=device),
            "cand_is_old": torch.tensor([[True, False, False, False]], device=device).expand(args.per_gpu_batch_size, -1),
            "inv_perm": torch.arange(4, device=device).unsqueeze(0).expand(args.per_gpu_batch_size, -1).contiguous(),
        }
    )
    # Verify exact Step-0 zero delta on real GPU forward pass AND non-zero LoRA_B gradient!
    step0_max_abs_delta = float(d_out["delta"].detach().abs().max().item())
    if step0_max_abs_delta > 1e-6:
        raise AssertionError(f"Step-0 zero-init delta violation: max(|delta|)={step0_max_abs_delta}")
    d_loss, _ = compute_top4_prior_residual_loss(
        s1_top4=torch.zeros((args.per_gpu_batch_size, 4), dtype=torch.float32, device=device),
        delta=d_out["delta"],
        tau=d_out["tau"],
        cand_valid=torch.ones((args.per_gpu_batch_size, 4), dtype=torch.bool, device=device),
        gold_sub=torch.zeros((args.per_gpu_batch_size,), dtype=torch.long, device=device),
    )
    d_loss.backward()
    lora_b_grad_norm = float(
        sum(
            float(m.lora_b.grad.detach().float().norm().item() ** 2)
            for m in raw_arbiter.qwen.modules()
            if isinstance(m, LoRALinear) and m.lora_b.grad is not None
        )
        ** 0.5
    )
    if lora_b_grad_norm <= 0.0:
        raise AssertionError("FATAL SADDLE POINT: LoRA_B grad norm is 0 at Step 0!")
    raw_arbiter.zero_grad(set_to_none=True)
    probe_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
    torch.cuda.empty_cache()

    log(
        f"Loaded Qwen2.5-14B-Instruct LoRA ({n_lora} modules) in {time.time()-t_m0:.1f}s | "
        f"Step-0 max|delta|={step0_max_abs_delta:.2e} | Step-0 ||grad(LoRA_B)||={lora_b_grad_norm:.4f} (>0 verified!) | "
        f"probe_vram={probe_vram_gb}GB | cgroup_mem={cgroup_mem_gb()}GB",
        push=True,
    )

    arbiter: nn.Module = (
        DDP(raw_arbiter, device_ids=[local_rank], output_device=local_rank, gradient_as_bucket_view=True)
        if is_ddp
        else raw_arbiter
    )

    lora_params = [p for p in raw_arbiter.qwen.parameters() if p.requires_grad]
    head_params = list(raw_arbiter.span_head.parameters())
    scalar_params = [raw_arbiter.gamma_first, raw_arbiter.tau]

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "peak_lr": args.lr_lora, "weight_decay": 1e-2},
            {"params": head_params, "lr": args.lr_head, "peak_lr": args.lr_head, "weight_decay": 1e-2},
            {"params": scalar_params, "lr": args.lr_scalar, "peak_lr": args.lr_scalar, "weight_decay": 0.0},
        ]
    )

    global_batch_size = args.per_gpu_batch_size * args.grad_accum_steps * world_size
    target_examples = args.max_train_examples if args.max_train_examples > 0 else len(tr_elig_rows)
    total_steps = max(1, math.ceil(float(target_examples) / float(global_batch_size)))
    warmup_steps = min(32, max(4, total_steps // 16))
    min_lr_ratio = float(args.lr_lora_min) / max(1e-12, float(args.lr_lora))

    milestone_examples = [2048, 4096, 8192, 16384, 24576, 36864, 59305]
    ckpt_steps: dict[int, str] = {}
    for m_ex in milestone_examples:
        st_m = math.ceil(float(m_ex) / float(global_batch_size))
        if 1 <= st_m < total_steps:
            ckpt_steps[st_m] = f"ex{st_m * global_batch_size}"
    ckpt_steps[total_steps] = f"final_ex{total_steps * global_batch_size}"

    history_ckpts: list[dict[str, Any]] = []
    best_blended_mrr = -1.0
    best_tag = "step0"

    def run_eval_checkpoint(tag: str, seen_ex: int, step_num: int) -> None:
        nonlocal best_blended_mrr, best_tag
        t_ev = time.time()
        if tag == "step0":
            sel_delta = np.zeros(int(dv_sel_ptr[-1]), dtype=np.float32)
            tau_val = float(raw_arbiter.effective_tau().detach().cpu().item())
            gamma_val = float(raw_arbiter.effective_gamma().detach().cpu().item())
        else:
            sel_delta, tau_val, gamma_val = score_gated_dev5000_ddp_twopass(
                arbiter=arbiter,
                tokenizer=tokenizer,
                dev_split=dv_sp,
                sel_indptr=dv_sel_ptr,
                sel_global=dv_sel_glob,
                gated_mask=dv_gated_mask,
                banks=banks,
                bc_bank=bc_bank,
                device=device,
                pad_token_id=pad_token_id,
                eval_batch_size=args.eval_batch_size,
                rank=rank,
                world_size=world_size,
                num_passes=args.eval_passes,
            )
        ev_sec = round(time.time() - t_ev, 2)

        if rank == 0:
            blended_flat = compose_gated_top4_blended_scores(
                cand_indptr=dv_sp.cand_indptr,
                sel_indptr=dv_sel_ptr,
                sel_global=dv_sel_glob,
                gated_mask=dv_gated_mask,
                stage1_flat_logits=oof.dev5000_oof_logits,
                sel_delta=sel_delta,
                tau_val=tau_val,
                delta_weight=1.0,
            )

            # Verify non-gated sessions are bit-for-bit identical to v12_arm1b_abc
            for i in np.flatnonzero(~dv_gated_mask):
                cs, ce = int(dv_sp.cand_indptr[i]), int(dv_sp.cand_indptr[i + 1])
                if not np.array_equal(blended_flat[cs:ce], oof.dev5000_oof_logits[cs:ce]):
                    raise AssertionError(f"Non-gated session {i} was modified!")

            np.save(op / f"{tag}_top4_delta.npy", sel_delta.astype(np.float32))
            np.save(op / f"{tag}_raw_logits.npy", blended_flat.astype(np.float32))
            np.save(op / "raw_logits.npy", blended_flat.astype(np.float32))
            push_artifact(op / f"{tag}_top4_delta.npy")
            push_artifact(op / f"{tag}_raw_logits.npy")
            push_artifact(op / "raw_logits.npy")

            ev = evaluate_exact_analytical_dev5000(dv_sp, blended_flat, dv_gated_mask, compute_ci=True)
            s1_rr = s1_anchor_eval["per_session_expected_rr"]
            cur_rr = ev["per_session_expected_rr"]

            pairs_all = [(str(dv_sp.user_keys[i]), float(cur_rr[i] - s1_rr[i])) for i in range(len(dv_sp))]
            ci_all = paired_user_bootstrap_ci(pairs_all, n_boot=1000, seed=0, decimals=6)
            g_idx = np.flatnonzero(dv_gated_mask)
            pairs_gated = [
                (str(dv_sp.user_keys[int(i)]), float(cur_rr[int(i)] - s1_rr[int(i)])) for i in g_idx.tolist()
            ]
            ci_gated = paired_user_bootstrap_ci(pairs_gated, n_boot=1000, seed=0, decimals=6)

            oof_cal: dict[str, Any] = {}
            if float(np.max(np.abs(sel_delta))) > 1e-8:
                oof_cal = evaluate_5fold_user_oof_gated_top4_blend(
                    dev_split=dv_sp,
                    sel_indptr=dv_sel_ptr,
                    sel_global=dv_sel_glob,
                    gated_mask=dv_gated_mask,
                    stage1_flat_logits=oof.dev5000_oof_logits,
                    sel_delta=sel_delta,
                    tau_val=tau_val,
                    anchor_rr=s1_rr,
                )

            cur_mrr = float(ev["ALL_mrr_expected_exact"])
            if cur_mrr >= best_blended_mrr:
                best_blended_mrr = cur_mrr
                best_tag = tag
                np.save(op / "best_raw_logits.npy", blended_flat.astype(np.float32))
                np.save(op / "best_top4_delta.npy", sel_delta.astype(np.float32))
                push_artifact(op / "best_raw_logits.npy")
                push_artifact(op / "best_top4_delta.npy")

            diff_all = round(float(np.mean([d for _, d in pairs_all])), 6)
            diff_gated = round(float(np.mean([d for _, d in pairs_gated])), 6)

            entry = {
                "tag": tag,
                "step": step_num,
                "examples_seen": seen_ex,
                "eval_passes": (1 if tag == "step0" else args.eval_passes),
                "eval_sec": ev_sec,
                "tau": round(tau_val, 5),
                "gamma": round(gamma_val, 5),
                "delta_std": round(float(np.std(sel_delta)), 5),
                "blended_ALL_mrr_expected_exact": ev["ALL_mrr_expected_exact"],
                "blended_ALL_mrr_first_positive_rank_exact": ev["ALL_mrr_first_positive_rank_exact"],
                "blended_ALL_mrr": ev["ALL_mrr"],
                "blended_TRAP_mrr": ev["TRAP_mrr"],
                "blended_tie_rate": ev["tie_rate"],
                "blended_ALL_diff_vs_v12_exact": diff_all,
                "blended_ALL_ci_95_vs_v12": ci_all,
                "gated_subset_mrr_expected_exact": ev["gated_subset"]["mrr_expected_exact"],
                "gated_subset_r1_exact": ev["gated_subset"]["r1_exact"],
                "gated_subset_diff_vs_v12_exact": diff_gated,
                "gated_subset_ci_95_vs_v12": ci_gated,
                "untouched_subset_mrr_expected_exact": ev["untouched_subset"]["mrr_expected_exact"],
                "slices": ev["slices"],
                "oof_5fold_gated_calibration": oof_cal,
                "updated_utc": now_utc_str(),
            }
            history_ckpts.append(entry)

            partial = {
                "arm": args.arm_name,
                "model": "Qwen2.5-14B-Instruct LoRA (r=32, alpha=64) 4-Way Close-Margin Arbiter",
                "world_size": world_size,
                "gating_verification": gate_audit,
                "hard_locks": {
                    "dev5000_only_eval": True,
                    "canonical_dev5000_mem_pop_mrr": ev["canonical_mem_pop_mrr"],
                    "float32_before_lm_head_and_softmax": True,
                    "exact_analytical_expected_tie_break": True,
                    "first_positive_rank_reported": True,
                    "tie_rate_lt_1pct_verified": ev["tie_rate_lt_1pct_verified"],
                    "label_blind_gating_and_top4_pool": True,
                    "non_gated_and_rank5plus_untouched": True,
                    "gamma_init": args.gamma_init,
                    "step0_lora_b_grad_norm": round(lora_b_grad_norm, 6),
                    "product_key_used": False,
                    "test_19790_touched": False,
                    "dev_holdout_15738_touched": False,
                },
                "v12_arm1b_abc_baseline": {
                    "ALL_mrr_expected_exact": s1_anchor_eval["ALL_mrr_expected_exact"],
                    "gated_subset_mrr_expected_exact": s1_anchor_eval["gated_subset"]["mrr_expected_exact"],
                    "gated_subset_r1_exact": s1_anchor_eval["gated_subset"]["r1_exact"],
                    "untouched_subset_mrr_expected_exact": s1_anchor_eval["untouched_subset"]["mrr_expected_exact"],
                    "TRAP_mrr": s1_anchor_eval["TRAP_mrr"],
                },
                "best_tag": best_tag,
                "best_blended_ALL_mrr_expected_exact": best_blended_mrr,
                "checkpoints": history_ckpts,
                "updated_utc": now_utc_str(),
            }
            (op / "metrics_partial.json").write_text(
                json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            push_artifact(op / "metrics_partial.json")

            oof_msg = (
                f" | OOF5f_ALL={oof_cal['oof_ALL_mrr_expected_exact']:.6f}"
                f"(d={oof_cal['diff_ALL_vs_v12_exact']:+.6f},CI={oof_cal['ci_95_ALL_vs_v12']},"
                f"gated={oof_cal['oof_gated_mrr_expected_exact']:.6f},w={oof_cal['oof_5fold_weights']})"
                if oof_cal
                else ""
            )
            log(
                f"[EVAL {tag} | ex={seen_ex:,} | {ev_sec:.1f}s] "
                f"blended_ALL={ev['ALL_mrr_expected_exact']:.6f}(d={diff_all:+.6f},CI={ci_all}) "
                f"gated_4465={ev['gated_subset']['mrr_expected_exact']:.6f}(d={diff_gated:+.6f},R@1={ev['gated_subset']['r1_exact']:.4f}) "
                f"untouched_535={ev['untouched_subset']['mrr_expected_exact']:.6f} "
                f"TRAP={ev['TRAP_mrr']:.4f} tie={ev['tie_rate']:.6f} tau={tau_val:.4f} gamma={gamma_val:.4f} "
                f"std(d)={float(np.std(sel_delta)):.4f}{oof_msg}",
                push=True,
            )

        if is_ddp:
            dist.barrier()

    run_eval_checkpoint("step0", 0, 0)

    # Identical global schedule RNG across ranks; each rank slices its disjoint micro-batch shard
    sched_rng = np.random.default_rng(8801 + args.seed * 97)
    perm_rng = np.random.default_rng(9901 + args.seed * 131 + rank * 1009)
    schedule = build_unbiased_full_epoch_schedule(tr_elig_rows, sched_rng)
    cursor = 0
    macro_per_accum = args.per_gpu_batch_size * world_size

    def next_rank_micro_rows() -> list[int]:
        nonlocal schedule, cursor
        while cursor + macro_per_accum > len(schedule):
            rem = schedule[cursor:]
            more = build_unbiased_full_epoch_schedule(tr_elig_rows, sched_rng)
            schedule = np.concatenate([rem, more], axis=0)
            cursor = 0
        win = schedule[cursor : cursor + macro_per_accum]
        cursor += macro_per_accum
        my_slice = win[rank * args.per_gpu_batch_size : (rank + 1) * args.per_gpu_batch_size]
        return [int(x) for x in my_slice.tolist()]

    log(
        f"=== Starting [{args.arm_name}] 4xL40S DDP Training: total_steps={total_steps} "
        f"global_batch={global_batch_size} target_examples={total_steps * global_batch_size:,} "
        f"milestones={ckpt_steps} ===",
        push=True,
    )
    t_tr = time.time()
    seen_examples = 0

    for step in range(1, total_steps + 1):
        arbiter.train()
        if step <= warmup_steps:
            mult = float(step) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        opt.param_groups[0]["lr"] = opt.param_groups[0]["peak_lr"] * mult
        opt.param_groups[1]["lr"] = opt.param_groups[1]["peak_lr"] * mult
        opt.param_groups[2]["lr"] = opt.param_groups[2]["peak_lr"] * max(0.25, mult)
        opt.zero_grad(set_to_none=True)
        step_loss_local = 0.0

        for acc_i in range(args.grad_accum_steps):
            rows = next_rank_micro_rows()
            tok_items: list[TokenizedBGICLSession] = []
            s1_mat = torch.zeros((len(rows), 4), dtype=torch.float32)
            gold_vec = torch.zeros((len(rows),), dtype=torch.long)

            for b_i, r_i in enumerate(rows):
                inp = extract_top4_arbiter_prompt_inputs(
                    split=tr_sp,
                    row_i=r_i,
                    sel_indptr=tr_sel_ptr,
                    sel_global=tr_sel_glob,
                    banks=banks,
                    bc_bank=bc_bank,
                    is_dev=False,
                )
                k_eff = len(inp.cand_titles)
                perm = perm_rng.permutation(k_eff).tolist()
                tok_items.append(build_and_tokenize_top4_prompt(tokenizer, inp, perm))
                ss, se = int(tr_sel_ptr[r_i]), int(tr_sel_ptr[r_i + 1])
                g_idx = tr_sel_glob[ss:se]
                s1_mat[b_i, :k_eff] = torch.from_numpy(oof.train_oof_logits[g_idx].astype(np.float32))
                gold_vec[b_i] = int(tr_gold_sub[r_i])

            batch = collate_tokenized_bgicl_batch(tok_items, pad_token_id=pad_token_id, max_k=4, device=device)
            sync_ctx = (
                arbiter.no_sync()  # type: ignore[attr-defined]
                if (is_ddp and acc_i < args.grad_accum_steps - 1)
                else contextlib_null()
            )
            with sync_ctx:
                out = arbiter(batch)
                loss, l_val = compute_top4_prior_residual_loss(
                    s1_top4=s1_mat.to(device),
                    delta=out["delta"],
                    tau=out["tau"],
                    cand_valid=batch["cand_valid"],
                    gold_sub=gold_vec.to(device),
                )
                (loss / float(args.grad_accum_steps)).backward()
            step_loss_local += l_val / float(args.grad_accum_steps)

        torch.nn.utils.clip_grad_norm_(lora_params + head_params + scalar_params, 1.0)
        opt.step()
        seen_examples += global_batch_size

        if step in (1, 5, 16, 32) or step % 32 == 0 or step in ckpt_steps:
            loss_t = torch.tensor([step_loss_local], dtype=torch.float32, device=device)
            if is_ddp:
                dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
            el = max(1e-6, time.time() - t_tr)
            rate = seen_examples / el
            rem = max(0, total_steps - step) * (el / step)
            vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
            log(
                f"[{args.arm_name} step={step}/{total_steps} | ex={seen_examples:,}] "
                f"loss={float(loss_t.item()):.4f} tau={float(raw_arbiter.effective_tau().item()):.4f} "
                f"gamma={float(raw_arbiter.effective_gamma().item()):.4f} lr={opt.param_groups[0]['lr']:.2e} "
                f"({rate:.2f} sess/s | vram={vram}GB | mem={cgroup_mem_gb()}GB | ETA={format_cst_eta(rem)})",
                push=True,
            )

        if step in ckpt_steps:
            run_eval_checkpoint(ckpt_steps[step], seen_examples, step)

    if rank == 0:
        (op / "summary.json").write_text((op / "metrics_partial.json").read_text(encoding="utf-8"), encoding="utf-8")
        push_artifact(op / "summary.json")
        whh_config.sync_artifact_dir(str(op) + "/", artifact_base + "/", excludes=("*.tmp",), check=False)
        log(f"=== [{args.arm_name}] COMPLETE best={best_tag} best_blended_ALL={best_blended_mrr:.6f} ===", push=False)

    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


class contextlib_null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return False


if __name__ == "__main__":
    main()
