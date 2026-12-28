#!/usr/bin/env python3
"""`USRP-Signed + Pairformer (+SoftMRR)`: O(M^2) pairwise-bias attention over the Top-64 candidates.
  Arm P1: ESMM E1 (138k+650k CTR*CVR) + Pairwise-Biased Set Transformer (Pairformer Attention, Top-64 relational bias)
  Arm P2: P1 + Cross-Entity Demographic Log-Odds / <T Variety-Seeking / Title Price-Pack / 64d Bipartite Spectral Graph
  Arm P3: P2 + Direct Differentiable SoftMRR / ApproxNDCG / LambdaMRR Top-Rank Surrogate Loss
Strictly locked dev5000 ONLY; <TRAIN_CUT (1,546,477) & <T causal; ZERO product_key; ZERO raw item/seller/user IDs.
"""
from __future__ import annotations

import argparse, bisect, collections, datetime, hashlib, json, math, re, subprocess, sys, time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F


from whh.models.components.listwise_core import (
    TRAIN_CUT, assert_permitted_parquet_columns, assert_strict_train_cut_w2v_manifest,
    format_cst_eta, publish_artifact, verify_artifact_nonempty,
)
from whh.models.components.listwise_core.collator import V12ChampionGPUCollator
from whh.models.components.listwise_core.data import CleanCatalogBanks, CleanCSRSplit, CleanNormStats, compute_train_matrix_zscore, load_clean_shared_cache
from whh.models.components.listwise_core.evaluation import (
    make_unbiased_macro_batches, pack_sorted_indices_capped, precompute_v99t_teacher_on_train,
    set_global_seed, verify_global_softmax_outputs,
)
from whh.models.components.listwise_core.loss import compute_v12_moe_loss
from whh.models.components.listwise_core.metrics import ALL_SLICES, cgroup_mem_gb, paired_user_bootstrap_ci
from whh.models.components.listwise_core.models import (
    V12ChampionMoE, build_v12_config, masked_argmax_2d, masked_max_2d, masked_mean_2d,
    masked_mean_3d, masked_min_2d, safe_masked_attention,
)
from whh.models.esmm import (
    build_esmm_optimizer, build_exact_causal_labels, compute_click650k_esmm_loss,
    compute_purchase_esmm_aux_loss, evaluate_dev5000_exact_analytical,
    load_click_650k_and_extend_banks, slice_batch_labels,
)
from whh import config as whh_config

KNOW_DIM = 36
KNOW_FEATURE_NAMES: tuple[str, ...] = (
    "demo_lo_g_cat3", "demo_lo_g_brand", "demo_lo_g_sel", "demo_lo_a_cat3", "demo_lo_a_brand",
    "demo_lo_a_sel", "demo_lo_prov_cat2_sel", "demo_lo_ga_joint", "demo_lo_slate_z",
    "u_clk_buy_selectivity", "u_sku_repeat_rate", "u_brand_variety_rate", "cand_brand_bought",
    "cand_other_sku_same_brand", "cand_brand_variety_ratio", "cand_other_sku_same_cat3",
    "cand_cat3_variety_ratio", "cand_other_sku_same_sel", "cand_brand_cnb_fatigue", "cand_variety_vs_rep_adv",
    "cand_log_pack", "cand_pack_slate_z", "cand_qty_slate_z", "cand_price_val_tier",
    "user_pack_tier_align", "user_qty_price_align", "query_spec_num_match",
    "spec_cos_q_item", "spec_cos_q_brand_sel", "spec_cos_q_comp_z", "spec_cos_hbuy_item",
    "spec_cos_hbuy_ent", "spec_cos_hclk_item", "spec_cos_hist_z", "spec_q_ent_pmi", "spec_vs_old_gap",
)
assert len(KNOW_FEATURE_NAMES) == KNOW_DIM
for _fn in KNOW_FEATURE_NAMES:
    assert "product_key" not in _fn and "item_id" not in _fn and "seller_id" not in _fn and "user_id" not in _fn

BAD_META = frozenset({"null", "none", "其他", "其他/other", "无", "无品牌", "others", "other", "品牌", "暂无", "不详", "-", "unknown", ""})
UNK_DEMO = frozenset({"", "unknown", "unk", "null", "none", "-", "未知", "保密", "不详"})
N_G, N_A, N_P, N_GA = 3, 8, 40, 24
CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
RE_PRICE = re.compile(r"(?:¥|￥)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:元|块|rmb)", re.I)
RE_GIFT = re.compile(r"(?:买|拍)\s*(\d+|[一二两三四五六七八九十])\s*(?:送|发|得)\s*(\d+|[一二两三四五六七八九十])")
RE_PACK = re.compile(r"(\d+|[一二两三四五六七八九十])\s*(?:双|对|件|包|袋|盒|瓶|罐|片|条|只|个|支|枚|粒|颗|卷|本|册|套|组|箱|提|桶|贴|抽|张)")
RE_QTY = re.compile(r"(\d+(?:\.\d+)?)\s*(kg|千克|公斤|斤|两|g|克|ml|毫升|l|升)(?![a-zA-Z])", re.I)
RE_PROMO = re.compile(r"买\d+送\d+|拍\d+发\d+|组合|量贩|整箱|实惠|家庭装|批发|特价|福利|秒杀|多件")


def _to_num(s: str) -> float:
    return float(CN_NUM[s]) if s in CN_NUM else float(s)


def _parse_title_specs(txt: str) -> tuple[float, float, float, float, float]:
    """Returns (log_price_or_neg1, log_pack, log_qty_or_neg1, is_promo, raw_spec_code)."""
    if not txt:
        return -1.0, math.log1p(1.0), -1.0, 0.0, 0.0
    lp = -1.0
    mp = RE_PRICE.search(txt)
    if mp:
        pv = float(mp.group(1) or mp.group(2))
        if 0.5 <= pv <= 50000.0:
            lp = math.log1p(pv)
    pack = 1.0
    mg = RE_GIFT.search(txt)
    if mg:
        b_n, g_n = _to_num(mg.group(1)), _to_num(mg.group(2))
        pack = max(pack, (b_n + g_n) if "送" in mg.group(0) else max(b_n, g_n))
    mk = RE_PACK.search(txt)
    if mk:
        kv = _to_num(mk.group(1))
        if 1.0 <= kv <= 1000.0:
            pack = max(pack, kv)
    lq = -1.0
    mq = RE_QTY.search(txt)
    if mq:
        qv, u = float(mq.group(1)), mq.group(2).lower()
        mult = 1000.0 if u in ("kg", "千克", "公斤", "l", "升") else (500.0 if u == "斤" else (50.0 if u == "两" else 1.0))
        tot_q = qv * mult * (pack if pack <= 24.0 else 1.0)
        if 0.5 <= tot_q <= 5e6:
            lq = math.log1p(tot_q)
    promo = 1.0 if (mg or RE_PROMO.search(txt)) else 0.0
    spec_code = round(lq, 1) if lq > 0 else (1000.0 + pack if (mk or mg) else 0.0)
    return lp, math.log1p(pack), lq, promo, spec_code


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    if len(arr) <= 1:
        return np.zeros_like(arr, dtype=np.float32)
    sd = float(arr.std())
    return ((arr - float(arr.mean())) / sd).astype(np.float32) if sd > 1e-6 else np.zeros_like(arr, dtype=np.float32)


def load_catalog_relations_and_specs(items_parquet: str | Path, item_raw_key: np.ndarray) -> dict[str, np.ndarray]:
    """Reads permitted items.parquet columns (ZERO product_key!) aligned to ext_banks.item_raw_key."""
    cols = assert_permitted_parquet_columns(
        items_parquet, ["item_key", "title", "category_l2", "category_l3", "category_key", "brand_name", "brand_is_null", "seller_key"]
    )
    n_ext = len(item_raw_key)
    max_ik = int(item_raw_key.max())
    ik_to_lid = np.zeros(max_ik + 1, dtype=np.int32)
    valid_iks = item_raw_key[1:]
    ik_to_lid[np.maximum(valid_iks, 0)] = np.arange(1, n_ext, dtype=np.int32)

    cat2 = np.zeros(n_ext, dtype=np.int32)
    cat3 = np.zeros(n_ext, dtype=np.int32)
    brand = np.zeros(n_ext, dtype=np.int32)
    seller = np.zeros(n_ext, dtype=np.int32)
    specs = np.zeros((n_ext, 5), dtype=np.float32)
    specs[:, 0], specs[:, 1], specs[:, 2] = -1.0, math.log1p(1.0), -1.0
    c2_v: dict[str, int] = {}
    c3_v: dict[str, int] = {}
    br_v: dict[str, int] = {}
    sl_v: dict[int, int] = {}

    def _cln(v: Any, is_null: Any = None) -> str:
        if is_null is not None and str(is_null).strip().lower() in ("true", "1"):
            return ""
        s = " ".join(str(v or "").strip().split())
        return "" if s.lower() in BAD_META else s

    pf = pq.ParquetFile(str(items_parquet))
    for rb in pf.iter_batches(batch_size=500_000, columns=cols):
        iks = rb.column("item_key").to_numpy()
        in_b = (iks >= 0) & (iks <= max_ik)
        lids = np.zeros(len(iks), dtype=np.int32)
        lids[in_b] = ik_to_lid[iks[in_b]]
        keep = np.flatnonzero(lids > 0)
        if keep.size == 0:
            continue
        sub = rb.take(pa.array(keep))
        for lid, ti_r, l2_r, l3_r, ck_r, br_r, bn_r, sk_r in zip(
            lids[keep].tolist(), sub.column("title").to_pylist(), sub.column("category_l2").to_pylist(),
            sub.column("category_l3").to_pylist(), sub.column("category_key").to_pylist(),
            sub.column("brand_name").to_pylist(), sub.column("brand_is_null").to_pylist(), sub.column("seller_key").to_pylist(),
        ):
            s2 = _cln(l2_r)
            if s2:
                cat2[lid] = c2_v.setdefault(s2, len(c2_v) + 1)
            s3 = _cln(l3_r) or _cln(ck_r) or s2
            if s3:
                cat3[lid] = c3_v.setdefault(s3, len(c3_v) + 1)
            sb = _cln(br_r, bn_r)
            if sb:
                brand[lid] = br_v.setdefault(sb, len(br_v) + 1)
            if sk_r is not None:
                seller[lid] = sl_v.setdefault(int(sk_r), len(sl_v) + 1)
            specs[lid] = _parse_title_specs(str(ti_r or ""))

    return {
        "cat2": cat2, "cat3": cat3, "brand": brand, "seller": seller, "specs": specs,
        "ik_to_lid": ik_to_lid, "counts": np.array([len(c2_v), len(c3_v), len(br_v), len(sl_v)], dtype=np.int32),
    }


def _bayes_log_odds(mat: np.ndarray, e_ids: np.ndarray, d_ids: np.ndarray, p_d: np.ndarray, tau: float) -> np.ndarray:
    tot_e = mat.sum(axis=1)[e_ids]
    w_ed = mat[e_ids, d_ids]
    pd = np.maximum(p_d[d_ids], 1e-5)
    post = (w_ed + tau * pd) / np.maximum(tot_e + tau, 1e-5)
    lo = np.log(np.maximum(post / pd, 1e-3))
    return np.where((e_ids > 0) & (d_ids > 0), lo, 0.0).astype(np.float32)


def _fit_bipartite_svd64_gpu(
    q_idx: np.ndarray, col_idx: np.ndarray, wts: np.ndarray, n_rows: int, n_cols: int, device: torch.device, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    """64d GPU SPPMI SVD on strictly <bucket / <TRAIN_CUT Query-Token <-> [Item | Brand | Seller | Cat3] matrix."""
    if len(q_idx) == 0:
        return np.zeros((n_rows, 64), np.float32), np.zeros((n_cols, 64), np.float32), torch.zeros(0, dtype=torch.int64, device=device), torch.zeros(0, device=device)
    qt = torch.from_numpy(q_idx).to(device, dtype=torch.int64)
    ct = torch.from_numpy(col_idx).to(device, dtype=torch.int64)
    wt = torch.from_numpy(wts).to(device, dtype=torch.float32)
    keys = (qt << 32) | (ct & 0xFFFFFFFF)
    uk, inv = torch.unique(keys, sorted=True, return_inverse=True)
    aw = torch.zeros(uk.shape[0], dtype=torch.float32, device=device)
    aw.scatter_add_(0, inv, wt)
    ur, uc = (uk >> 32).to(torch.int64), (uk & 0xFFFFFFFF).to(torch.int64)
    assert int(ur.max().item()) < n_rows and int(uc.max().item()) < n_cols, f"SVD idx OOB: ur={ur.max()} vs {n_rows}, uc={uc.max()} vs {n_cols}"
    r_deg = torch.zeros(n_rows, dtype=torch.float32, device=device).scatter_add_(0, ur, aw)
    c_deg = torch.zeros(n_cols, dtype=torch.float32, device=device).scatter_add_(0, uc, aw)
    w_tot = float(aw.sum().item())
    pmi = torch.log((aw * max(1.0, w_tot)) / ((r_deg[ur] + 5.0) * (c_deg[uc] + 5.0)).clamp(min=1e-9))
    pmi_pos = F.relu(pmi)
    sppmi = F.relu(pmi - math.log(3.5))
    m = sppmi > 1e-5
    sp = torch.sparse_coo_tensor(torch.stack([ur[m], uc[m]], 0), sppmi[m], size=(n_rows, n_cols), device=device).coalesce()
    torch.manual_seed(seed)
    u_m, s_v, v_m = torch.svd_lowrank(sp, q=min(76, n_rows - 1, n_cols - 1), niter=4)
    s_sq = torch.sqrt(s_v[:64].clamp(min=1e-6)).unsqueeze(0)
    u64 = (F.normalize(u_m[:, :64] * s_sq, p=2, dim=-1, eps=1e-6) * (r_deg > 0).unsqueeze(1).float()).cpu().numpy().astype(np.float32)
    v64 = (F.normalize(v_m[:, :64] * s_sq, p=2, dim=-1, eps=1e-6) * (c_deg > 0).unsqueeze(1).float()).cpu().numpy().astype(np.float32)
    pm = pmi_pos > 1e-4
    return u64, v64, uk[pm], pmi_pos[pm]


def _extract_q_ngrams(qs: str) -> list[str]:
    s = "".join(qs.lower().split())
    if not s:
        return []
    out = [s[i : i + 2] for i in range(len(s) - 1)] if len(s) >= 2 else [s]
    if len(s) <= 4:
        out.extend(list(s))
    return list(dict.fromkeys(out))[:12]


def _norm_gender(val: Any) -> int:
    s = str(val or "").strip().upper()
    return 1 if s in ("F", "FEMALE", "女", "2") else (2 if s in ("M", "MALE", "男", "1") else 0)


def build_or_load_knowledge_profile36(
    cache_npz_path: str | Path,
    sessions_parquet: str | Path,
    users_jsonl: str | Path,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    cat_rel: dict[str, np.ndarray],
    device: torch.device,
    artifact_cache_dir: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Builds strictly <bucket/<TRAIN_CUT & <T 36d Knowledge + User-Preference Profile (cached to NPZ + S3)."""
    cp = Path(cache_npz_path)
    if not cp.exists() and artifact_cache_dir:
        whh_config.try_publish_artifact(artifact_cache_dir, str(cp))
    if cp.exists():
        with np.load(cp, allow_pickle=False) as z:
            if np.array_equal(z["tr_sids"], train_split.session_ids) and np.array_equal(z["dv_sids"], dev_split.session_ids):
                st = json.loads(str(z["stats_json"].item()))
                print(f"[Know36] Loaded cached Know36 profile from {cp}", flush=True)
                return z["tr_know36"], z["dv_know36"], z["mean_know36"], z["std_know36"], st

    t0 = time.time()
    # 1. Load users_train.jsonl via ks-v1 SHA256[:16] (zero raw user_id retained)
    raw_u: list[tuple[str, int, str, str]] = []
    a_cnt: collections.Counter[str] = collections.Counter()
    p_cnt: collections.Counter[str] = collections.Counter()
    with open(users_jsonl, "r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            d = json.loads(ln)
            uk = hashlib.sha256(f"ks-v1:{d.pop('user_id')}".encode("utf-8")).hexdigest()[:16]
            g = _norm_gender(d.get("gender"))
            a_s = " ".join(str(d.get("age_bucket") or "").strip().split())
            p_s = " ".join(str(d.get("fre_province") or "").strip().split())
            a_s = "" if a_s.lower() in UNK_DEMO else a_s
            p_s = "" if p_s.lower() in UNK_DEMO else p_s
            if a_s:
                a_cnt[a_s] += 1
            if p_s:
                p_cnt[p_s] += 1
            raw_u.append((uk, g, a_s, p_s))
    a_map = {k: i for i, k in enumerate(sorted([x for x, _ in a_cnt.most_common(N_A - 1)]), start=1)}
    p_map = {k: i for i, (k, _) in enumerate(p_cnt.most_common(N_P - 1), start=1)}
    u_demo: dict[str, tuple[int, int, int, int]] = {}
    for uk, g, a_s, p_s in raw_u:
        ai, pi = a_map.get(a_s, 0), p_map.get(p_s, 0)
        u_demo[uk] = (g, ai, pi, (g * N_A + ai) if (g > 0 and ai > 0) else 0)
    del raw_u

    # 2. Single streaming scan of sessions.parquet (<TRAIN_CUT train events + query string lookup for locked dev5000 ONLY)
    cols = assert_permitted_parquet_columns(
        sessions_parquet, ["session_id", "user_key", "time_index", "part", "query", "clicked", "purchased"]
    )
    tr_sid_map = {int(s): i for i, s in enumerate(train_split.session_ids.tolist())}
    dv_sid_map = {int(s): i for i, s in enumerate(dev_split.session_ids.tolist())}
    tr_q_str = [""] * len(train_split)
    dv_q_str = [""] * len(dev_split)
    tr_times = np.zeros(len(train_split), dtype=np.int32)

    ik_to_lid = cat_rel["ik_to_lid"]
    max_ik = len(ik_to_lid) - 1
    cat2_a, cat3_a, brand_a, seller_a, specs_a = cat_rel["cat2"], cat_rel["cat3"], cat_rel["brand"], cat_rel["seller"], cat_rel["specs"]
    n_c2, n_c3, n_br, n_sl = [int(x) + 2 for x in cat_rel["counts"].tolist()]

    # Compact event storage for 2.06M <TRAIN_CUT sessions
    lt_events: list[tuple[int, str, str, list[int], list[int]]] = []
    q_freq: collections.Counter[str] = collections.Counter()
    ng_freq: collections.Counter[str] = collections.Counter()
    item_freq: collections.Counter[int] = collections.Counter()
    cat3_price_sum = np.zeros(n_c3, dtype=np.float64)
    cat3_price_cnt = np.zeros(n_c3, dtype=np.float64)

    pf = pq.ParquetFile(str(sessions_parquet))
    for rb in pf.iter_batches(batch_size=500_000, columns=cols):
        for s_r, u_r, t_r, p_r, q_r, ck_r, pr_r in zip(
            rb.column("session_id").to_pylist(), rb.column("user_key").to_pylist(), rb.column("time_index").to_pylist(),
            rb.column("part").to_pylist(), rb.column("query").to_pylist(), rb.column("clicked").to_pylist(), rb.column("purchased").to_pylist(),
        ):
            si, ti = int(s_r), int(t_r)
            qs = " ".join(str(q_r or "").strip().split())
            if si in dv_sid_map:
                dv_q_str[dv_sid_map[si]] = qs
                continue
            if p_r != "train" or ti >= TRAIN_CUT:
                continue
            if si in tr_sid_map:
                idx_tr = tr_sid_map[si]
                tr_q_str[idx_tr] = qs
                tr_times[idx_tr] = ti
            cks = [int(ik_to_lid[int(x)]) for x in (ck_r or []) if 0 <= int(x) <= max_ik and ik_to_lid[int(x)] > 0]
            prs = [int(ik_to_lid[int(x)]) for x in (pr_r or []) if 0 <= int(x) <= max_ik and ik_to_lid[int(x)] > 0]
            if not cks and not prs:
                continue
            for lid in cks:
                item_freq[lid] += 1
            for lid in prs:
                item_freq[lid] += 2
                if specs_a[lid, 0] > 0 and cat3_a[lid] > 0:
                    cat3_price_sum[cat3_a[lid]] += float(specs_a[lid, 0])
                    cat3_price_cnt[cat3_a[lid]] += 1.0
            if qs:
                q_freq[qs] += 1
                for ng in _extract_q_ngrams(qs):
                    ng_freq[ng] += 1
            lt_events.append((ti, str(u_r), qs, cks, prs))

    global_mean_lp = float(cat3_price_sum.sum() / max(1.0, cat3_price_cnt.sum())) if cat3_price_cnt.sum() > 0 else math.log1p(35.0)
    cat3_mean_lp = (cat3_price_sum + 5.0 * global_mean_lp) / np.maximum(cat3_price_cnt + 5.0, 1.0)

    # 3. Build 8 chronological <TRAIN_CUT buckets (bucket 0 = <min(tr_times) warmup, buckets 1..7 partition train_138k)
    min_tr_t = int(tr_times.min())
    q_cuts = [min_tr_t] + [int(x) for x in np.quantile(tr_times, np.linspace(1 / 7, 6 / 7, 6))] + [TRAIN_CUT]
    inner_cuts = q_cuts[:-1]
    tr_bkt = np.array([bisect.bisect_right(inner_cuts, int(t)) for t in tr_times.tolist()], dtype=np.int32)

    q_vocab = {q: i for i, (q, c) in enumerate(q_freq.items(), start=1) if c >= 2}
    q_vocab = {q: idx for idx, q in enumerate(q_vocab, start=1)}
    ng_vocab = {ng: idx for idx, (ng, _) in enumerate(ng_freq.most_common(24000), start=1)}
    ng_off = 2 + len(q_vocab)
    n_q_rows = ng_off + len(ng_vocab) + 2

    act_items = [lid for lid, c in item_freq.items() if c >= 2]
    lid_to_scol = np.zeros(len(cat2_a), dtype=np.int32)
    for idx, lid in enumerate(act_items, start=1):
        lid_to_scol[lid] = idx
    br_off = 2 + len(act_items)
    sl_off = br_off + n_br + 1
    c3_off = sl_off + n_sl + 1
    n_s_cols = c3_off + n_c3 + 2

    # Group lt_events into buckets 0..7
    bkt_ev: list[list[tuple[str, str, list[int], list[int]]]] = [[] for _ in range(8)]
    for ti, uk, qs, cks, prs in lt_events:
        b = bisect.bisect_right(inner_cuts, ti)
        bkt_ev[min(7, max(0, b))].append((uk, qs, cks, prs))
    del lt_events

    # Running <bucket Demographic Affinity counters & Bipartite Graph edge buffers
    c3_g, br_g, sl_g = np.zeros((n_c3, N_G), np.float32), np.zeros((n_br, N_G), np.float32), np.zeros((n_sl, N_G), np.float32)
    c3_a, br_a, sl_a = np.zeros((n_c3, N_A), np.float32), np.zeros((n_br, N_A), np.float32), np.zeros((n_sl, N_A), np.float32)
    c3_ga, br_ga, sl_ga = np.zeros((n_c3, N_GA), np.float32), np.zeros((n_br, N_GA), np.float32), np.zeros((n_sl, N_GA), np.float32)
    c2_p, sl_p = np.zeros((n_c2, N_P), np.float32), np.zeros((n_sl, N_P), np.float32)
    g_tot, a_tot, p_tot, ga_tot = np.ones(N_G, np.float64), np.ones(N_A, np.float64), np.ones(N_P, np.float64), np.ones(N_GA, np.float64)
    g_r_buf: list[np.ndarray] = []
    g_c_buf: list[np.ndarray] = []
    g_w_buf: list[np.ndarray] = []

    def _ingest_bucket(b_idx: int) -> None:
        evs = bkt_ev[b_idx]
        if not evs:
            return
        lids_l, gs_l, as_l, ps_l, gas_l, wts_l = [], [], [], [], [], []
        er_l, ec_l, ew_l = [], [], []
        for uk, qs, cks, prs in evs:
            g, ai, pi, gai = u_demo.get(uk, (0, 0, 0, 0))
            p_set = set(prs)
            items_w = [(x, 3.0) for x in prs] + [(x, 0.5) for x in cks if x not in p_set]
            for lid, w in items_w:
                lids_l.append(lid); gs_l.append(g); as_l.append(ai); ps_l.append(pi); gas_l.append(gai); wts_l.append(w)
            if qs:
                qid = q_vocab.get(qs, 0)
                ngs = [ng_off + ng_vocab[ng] for ng in _extract_q_ngrams(qs) if ng in ng_vocab]
                for lid, w in items_w:
                    cols_here = []
                    if lid_to_scol[lid] > 0:
                        cols_here.append((int(lid_to_scol[lid]), w))
                    if brand_a[lid] > 0:
                        cols_here.append((br_off + int(brand_a[lid]), 0.85 * w))
                    if seller_a[lid] > 0:
                        cols_here.append((sl_off + int(seller_a[lid]), 0.85 * w))
                    if cat3_a[lid] > 0:
                        cols_here.append((c3_off + int(cat3_a[lid]), 0.60 * w))
                    if qid > 0:
                        for col_i, cw in cols_here:
                            er_l.append(qid); ec_l.append(col_i); ew_l.append(cw)
                    for ng_r in ngs[:6]:
                        for col_i, cw in cols_here[:3]:
                            er_l.append(ng_r); ec_l.append(col_i); ew_l.append(0.35 * cw)
        if lids_l:
            la = np.array(lids_l, np.int32)
            ga, aa, pa_, gaa, wa = np.array(gs_l, np.int32), np.array(as_l, np.int32), np.array(ps_l, np.int32), np.array(gas_l, np.int32), np.array(wts_l, np.float32)
            c2i, c3i, bri, sli = cat2_a[la], cat3_a[la], brand_a[la], seller_a[la]
            np.add.at(c3_g, (c3i, ga), wa); np.add.at(br_g, (bri, ga), wa); np.add.at(sl_g, (sli, ga), wa)
            np.add.at(c3_a, (c3i, aa), wa); np.add.at(br_a, (bri, aa), wa); np.add.at(sl_a, (sli, aa), wa)
            np.add.at(c3_ga, (c3i, gaa), wa); np.add.at(br_ga, (bri, gaa), wa); np.add.at(sl_ga, (sli, gaa), wa)
            np.add.at(c2_p, (c2i, pa_), wa); np.add.at(sl_p, (sli, pa_), wa)
            np.add.at(g_tot, ga, wa); np.add.at(a_tot, aa, wa); np.add.at(p_tot, pa_, wa); np.add.at(ga_tot, gaa, wa)
        if er_l:
            g_r_buf.append(np.array(er_l, np.int32)); g_c_buf.append(np.array(ec_l, np.int32)); g_w_buf.append(np.array(ew_l, np.float32))

    def _score_split_slice(split: CleanCSRSplit, rows: np.ndarray, q_strs: list[str], out_mat: np.ndarray) -> None:
        if len(rows) == 0:
            return
        all_r = np.concatenate(g_r_buf) if g_r_buf else np.zeros(0, np.int32)
        all_c = np.concatenate(g_c_buf) if g_c_buf else np.zeros(0, np.int32)
        all_w = np.concatenate(g_w_buf) if g_w_buf else np.zeros(0, np.float32)
        u64, v64, pmi_k, pmi_v = _fit_bipartite_svd64_gpu(all_r, all_c, all_w, n_q_rows, n_s_cols, device=device, seed=17 + len(g_r_buf))
        pmi_k_np = pmi_k.cpu().numpy()
        pmi_v_np = pmi_v.cpu().numpy()

        p_g = (g_tot / g_tot.sum()).astype(np.float32)
        p_a = (a_tot / a_tot.sum()).astype(np.float32)
        p_p = (p_tot / p_tot.sum()).astype(np.float32)
        p_ga = (ga_tot / ga_tot.sum()).astype(np.float32)
        c3_gt, br_gt, sl_gt = c3_g.sum(1), br_g.sum(1), sl_g.sum(1)
        c3_at, br_at, sl_at = c3_a.sum(1), br_a.sum(1), sl_a.sum(1)
        c3_gat, br_gat, sl_gat = c3_ga.sum(1), br_ga.sum(1), sl_ga.sum(1)
        c2_pt, sl_pt = c2_p.sum(1), sl_p.sum(1)

        def _lo(mat: np.ndarray, tot_1d: np.ndarray, eids: np.ndarray, did: int, pd_vec: np.ndarray, tau: float) -> np.ndarray:
            if did <= 0:
                return np.zeros(len(eids), dtype=np.float32)
            pd = max(float(pd_vec[did]), 1e-5)
            post = (mat[eids, did] + tau * pd) / np.maximum(tot_1d[eids] + tau, 1e-5)
            return np.where(eids > 0, np.log(np.maximum(post / pd, 1e-3)), 0.0).astype(np.float32)

        def _pmi_lookup(qid_i: int, cols_1d: np.ndarray) -> np.ndarray:
            if qid_i <= 0 or len(pmi_k_np) == 0:
                return np.zeros(len(cols_1d), dtype=np.float32)
            qk = (np.int64(qid_i) << 32) | (cols_1d.astype(np.int64) & 0xFFFFFFFF)
            pos = np.searchsorted(pmi_k_np, qk)
            clp = np.minimum(pos, len(pmi_k_np) - 1)
            hit = (pos < len(pmi_k_np)) & (pmi_k_np[clp] == qk)
            return np.where(hit, pmi_v_np[clp], 0.0).astype(np.float32)

        for r in rows.tolist():
            cs, ce = int(split.cand_indptr[r]), int(split.cand_indptr[r + 1])
            cl = ce - cs
            seg = np.zeros((cl, KNOW_DIM), dtype=np.float32)
            clids = np.asarray(split.cand_local_item[cs:ce], dtype=np.int32)
            cc2, cc3, cbr, csl = cat2_a[clids], cat3_a[clids], brand_a[clids], seller_a[clids]
            x37_s = split.cand_x37[cs:ce]
            is_old = (x37_s[:, 0] > 0.5) | (x37_s[:, 1] > 0.5)

            # 1A. Demographic Affinity Log-Odds (0..8)
            g, ai, pi, gai = u_demo.get(split.user_keys[r], (0, 0, 0, 0))
            seg[:, 0] = _lo(c3_g, c3_gt, cc3, g, p_g, 15.0)
            seg[:, 1] = _lo(br_g, br_gt, cbr, g, p_g, 10.0)
            seg[:, 2] = _lo(sl_g, sl_gt, csl, g, p_g, 10.0)
            seg[:, 3] = _lo(c3_a, c3_at, cc3, ai, p_a, 20.0)
            seg[:, 4] = _lo(br_a, br_at, cbr, ai, p_a, 15.0)
            seg[:, 5] = _lo(sl_a, sl_at, csl, ai, p_a, 15.0)
            seg[:, 6] = 0.6 * _lo(c2_p, c2_pt, cc2, pi, p_p, 30.0) + 0.4 * _lo(sl_p, sl_pt, csl, pi, p_p, 20.0)
            seg[:, 7] = 0.5 * _lo(c3_ga, c3_gat, cc3, gai, p_ga, 25.0) + 0.3 * _lo(br_ga, br_gat, cbr, gai, p_ga, 18.0) + 0.2 * _lo(sl_ga, sl_gat, csl, gai, p_ga, 18.0)
            demo_comb = (seg[:, 0] + 0.7 * seg[:, 1] + 0.5 * seg[:, 2]) + 0.7 * (seg[:, 3] + 0.7 * seg[:, 4]) + 0.5 * seg[:, 7] + 0.35 * seg[:, 6]
            seg[:, 8] = _zscore_1d(demo_comb)

            # 1B. Strictly <T User Behavioral Persona & Brand/Category/Seller Variety-Seeking State (9..19)
            hs, he = int(split.hist_indptr[r]), int(split.hist_indptr[r + 1])
            hlids = np.asarray(split.hist_local_item[hs:he], dtype=np.int32)
            htys = np.asarray(split.hist_type_id[hs:he], dtype=np.uint8)
            hrecs = np.asarray(split.hist_recency[hs:he], dtype=np.float32)
            b_mask, k_mask = (htys == 2) & (hlids > 0), (htys == 1) & (hlids > 0)
            b_lids, k_lids = hlids[b_mask], hlids[k_mask]
            n_b, n_k = len(b_lids), len(k_lids)
            seg[:, 9] = math.log((n_b + 1.0) / (n_b + n_k + 4.0)) - math.log(0.20)
            u_b_skus = set(b_lids.tolist())
            seg[:, 10] = (n_b - len(u_b_skus) + 0.5) / (n_b + 2.0)
            br_skus: dict[int, set[int]] = collections.defaultdict(set)
            c3_skus: dict[int, set[int]] = collections.defaultdict(set)
            sl_skus: dict[int, set[int]] = collections.defaultdict(set)
            br_bcnt: collections.Counter[int] = collections.Counter()
            c3_bcnt: collections.Counter[int] = collections.Counter()
            br_kcnt: collections.Counter[int] = collections.Counter()
            for bl in b_lids.tolist():
                bb, bc, bs = int(brand_a[bl]), int(cat3_a[bl]), int(seller_a[bl])
                if bb > 0: br_skus[bb].add(bl); br_bcnt[bb] += 1
                if bc > 0: c3_skus[bc].add(bl); c3_bcnt[bc] += 1
                if bs > 0: sl_skus[bs].add(bl)
            for kl in k_lids.tolist():
                kb = int(brand_a[kl])
                if kb > 0: br_kcnt[kb] += 1
            seg[:, 11] = (len(u_b_skus) - len(br_skus) + 0.5) / (n_b + 2.0)
            for j in range(cl):
                lid_j, bb, bc, bs = int(clids[j]), int(cbr[j]), int(cc3[j]), int(csl[j])
                if bb > 0 and bb in br_skus:
                    seg[j, 12] = 1.0
                    other_br = len(br_skus[bb] - {lid_j}) > 0
                    seg[j, 13] = 1.0 if (other_br and lid_j not in u_b_skus) else (0.5 if other_br else 0.0)
                    seg[j, 14] = float(len(br_skus[bb])) / float(br_bcnt[bb] + 0.5)
                if bc > 0 and bc in c3_skus:
                    other_c3 = len(c3_skus[bc] - {lid_j}) > 0
                    seg[j, 15] = 1.0 if (other_c3 and lid_j not in u_b_skus) else (0.5 if other_c3 else 0.0)
                    seg[j, 16] = float(len(c3_skus[bc])) / float(c3_bcnt[bc] + 0.5)
                if bs > 0 and bs in sl_skus and len(sl_skus[bs] - {lid_j}) > 0:
                    seg[j, 17] = 1.0
                if bb > 0:
                    seg[j, 18] = math.log1p(br_kcnt[bb]) - 1.5 * math.log1p(br_bcnt[bb])
            var_raw = np.where(~is_old, seg[:, 13] * (0.5 + seg[:, 14]) + 0.4 * seg[:, 15] * seg[:, 16], -(seg[:, 14] - 0.55) * seg[:, 12])
            seg[:, 19] = var_raw - float(var_raw.mean())

            # 1C. Title Numeric Value / Price-Pack Alignment (20..26)
            cspecs = specs_a[clids]  # [cl, 5]: (lp, lpack, lqty, promo, code)
            seg[:, 20] = cspecs[:, 1]
            seg[:, 21] = _zscore_1d(cspecs[:, 1])
            has_cq = cspecs[:, 2] > 0
            if int(has_cq.sum()) >= 2:
                qz = np.zeros(cl, np.float32)
                qz[has_cq] = _zscore_1d(cspecs[has_cq, 2])
                seg[:, 22] = qz
            c_ptier = np.where(cspecs[:, 0] > 0, cspecs[:, 0] - cat3_mean_lp[cc3], 0.0).astype(np.float32)
            seg[:, 23] = c_ptier + 0.35 * cspecs[:, 3]
            if n_b > 0:
                bspecs = specs_a[b_lids]
                u_mpack = float(bspecs[:, 1].mean())
                seg[:, 24] = -np.abs(cspecs[:, 1] - u_mpack)
                b_pt = np.where(bspecs[:, 0] > 0, bspecs[:, 0] - cat3_mean_lp[cat3_a[b_lids]], 0.0)
                u_mpt, u_mpr = float(b_pt.mean()), float(bspecs[:, 3].mean())
                seg[:, 25] = -np.abs(c_ptier - u_mpt) + 0.4 * (cspecs[:, 3] * u_mpr)
            qs = q_strs[r]
            if qs:
                _, q_lpk, q_lqt, _, q_code = _parse_title_specs(qs)
                if q_code > 0:
                    if q_lqt > 0:
                        seg[:, 26] = np.where(has_cq, np.where(np.abs(cspecs[:, 2] - q_lqt) < 0.18, 1.0, -0.75), 0.0)
                    elif q_lpk > math.log1p(1.1):
                        seg[:, 26] = np.where(cspecs[:, 1] > math.log1p(1.1), np.where(np.abs(cspecs[:, 1] - q_lpk) < 0.15, 1.0, -0.75), -0.25)

            # 1D. 64d Bipartite Query-Entity Spectral Graph Cosines (27..35)
            qid = q_vocab.get(qs, 0) if qs else 0
            ng_ids = [ng_off + ng_vocab[ng] for ng in _extract_q_ngrams(qs) if ng in ng_vocab] if qs else []
            uq = np.zeros(64, np.float32)
            if qid > 0:
                uq = u64[qid].copy()
            if ng_ids:
                ung = u64[ng_ids].mean(axis=0)
                nn_ng = float(np.linalg.norm(ung))
                if nn_ng > 1e-6:
                    ung = ung / nn_ng
                    uq = (0.75 * uq + 0.25 * ung) if float(np.linalg.norm(uq)) > 1e-6 else ung
            nq = float(np.linalg.norm(uq))
            if nq > 1e-6:
                uq /= nq
            scols_i = lid_to_scol[clids]
            vi = v64[scols_i]
            vbr = np.where((cbr > 0)[:, None], v64[br_off + cbr], 0.0)
            vsl = np.where((csl > 0)[:, None], v64[sl_off + csl], 0.0)
            vc3 = np.where((cc3 > 0)[:, None], v64[c3_off + cc3], 0.0)
            vent = 0.45 * vbr + 0.35 * vsl + 0.20 * vc3
            vent_n = np.linalg.norm(vent, axis=1, keepdims=True)
            vent = np.where(vent_n > 1e-6, vent / np.maximum(vent_n, 1e-6), 0.0)
            has_vi = (np.linalg.norm(vi, axis=1, keepdims=True) > 1e-6)
            vcomp = np.where(has_vi, 0.65 * vi + 0.35 * vent, vent)
            vc_n = np.linalg.norm(vcomp, axis=1, keepdims=True)
            vcomp = np.where(vc_n > 1e-6, vcomp / np.maximum(vc_n, 1e-6), 0.0)

            seg[:, 27] = vi @ uq
            seg[:, 28] = 0.55 * (vbr @ uq) + 0.45 * (vsl @ uq)
            q_comp = vcomp @ uq
            seg[:, 29] = _zscore_1d(q_comp)

            if n_b > 0:
                bw = 0.35 + 0.65 * np.clip(hrecs[b_mask][-30:], 0.0, 1.0)
                bl_sub = b_lids[-30:]
                b_vi = v64[lid_to_scol[bl_sub]]
                b_ve = 0.5 * np.where((brand_a[bl_sub] > 0)[:, None], v64[br_off + brand_a[bl_sub]], 0.0) + 0.5 * np.where((seller_a[bl_sub] > 0)[:, None], v64[sl_off + seller_a[bl_sub]], 0.0)
                b_vc = np.where(np.linalg.norm(b_vi, axis=1, keepdims=True) > 1e-6, 0.65 * b_vi + 0.35 * b_ve, b_ve)
                sim_bi = vcomp @ b_vc.T  # [cl, nb]
                diff_b = (clids[:, None] != bl_sub[None, :]).astype(np.float32) * bw[None, :]
                seg[:, 30] = (sim_bi * diff_b).sum(1) / np.maximum(diff_b.sum(1), 1e-5)
                ub_ent = (b_ve * bw[:, None]).sum(0)
                ne = float(np.linalg.norm(ub_ent))
                if ne > 1e-6:
                    seg[:, 31] = vent @ (ub_ent / ne)
            if n_k > 0:
                kw = 0.35 + 0.65 * np.clip(hrecs[k_mask][-30:], 0.0, 1.0)
                kl_sub = k_lids[-30:]
                k_vi = v64[lid_to_scol[kl_sub]]
                k_ve = 0.5 * np.where((brand_a[kl_sub] > 0)[:, None], v64[br_off + brand_a[kl_sub]], 0.0) + 0.5 * np.where((seller_a[kl_sub] > 0)[:, None], v64[sl_off + seller_a[kl_sub]], 0.0)
                k_vc = np.where(np.linalg.norm(k_vi, axis=1, keepdims=True) > 1e-6, 0.65 * k_vi + 0.35 * k_ve, k_ve)
                sim_ki = vcomp @ k_vc.T
                diff_k = (clids[:, None] != kl_sub[None, :]).astype(np.float32) * kw[None, :]
                seg[:, 32] = (sim_ki * diff_k).sum(1) / np.maximum(diff_k.sum(1), 1e-5)
            seg[:, 33] = _zscore_1d(0.60 * seg[:, 30] + 0.25 * seg[:, 31] + 0.15 * seg[:, 32])
            seg[:, 34] = 0.5 * np.where(cbr > 0, _pmi_lookup(qid, br_off + cbr), 0.0) + 0.5 * np.where(csl > 0, _pmi_lookup(qid, sl_off + csl), 0.0)
            seg[:, 35] = (q_comp - float(q_comp[is_old].max())) if bool(is_old.any()) else 0.0
            out_mat[cs:ce] = seg.astype(np.float16)

    tr_know = np.zeros((int(train_split.cand_indptr[-1]), KNOW_DIM), dtype=np.float16)
    dv_know = np.zeros((int(dev_split.cand_indptr[-1]), KNOW_DIM), dtype=np.float16)

    _ingest_bucket(0)
    for b in range(1, 8):
        rows_b = np.flatnonzero(tr_bkt == b)
        tb = time.time()
        _score_split_slice(train_split, rows_b, tr_q_str, tr_know)
        print(f"[Know36] Scored train bucket {b}/7 ({len(rows_b):,} sess) strictly on <bucket_{b} in {time.time()-tb:.1f}s", flush=True)
        _ingest_bucket(b)

    td = time.time()
    _score_split_slice(dev_split, np.arange(len(dev_split), dtype=np.int64), dv_q_str, dv_know)
    assert np.all(np.isfinite(tr_know)) and np.all(np.isfinite(dv_know)), "Non-finite values in Know36!"
    m_k, s_k = compute_train_matrix_zscore(tr_know)
    stats = {
        "know_dim": KNOW_DIM, "feature_names": list(KNOW_FEATURE_NAMES),
        "n_users_demo": len(u_demo), "n_q_graph": len(q_vocab), "n_act_items_graph": len(act_items),
        "dev_svd_score_sec": round(time.time() - td, 2), "total_build_sec": round(time.time() - t0, 2),
        "strict_lt_bucket_train_and_lt_train_cut_dev": True, "strict_lt_T_user_variety_and_tier": True,
        "product_key_used": False, "raw_ids_in_features": False,
    }
    cp.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cp, tr_sids=train_split.session_ids, dv_sids=dev_split.session_ids,
        tr_know36=tr_know, dv_know36=dv_know, mean_know36=m_k, std_know36=s_k, stats_json=np.array(json.dumps(stats)),
    )
    if artifact_cache_dir:
        publish_artifact(cp, artifact_cache_dir, check=False)
    print(f"[Know36] Built & cached {cp} in {stats['total_build_sec']}s", flush=True)
    return tr_know, dv_know, m_k, s_k, stats


class PairformerGPUCollator:
    """Extends V12ChampionGPUCollator with Qwen3-8B MRL256 unit vectors, discrete entity IDs (for boolean equality ONLY), & Know36."""

    def __init__(
        self, base_collator: V12ChampionGPUCollator, item_qwen_mrl256: np.ndarray, cat_rel: dict[str, np.ndarray],
        know_mat: np.ndarray | None = None, mean_know: np.ndarray | None = None, std_know: np.ndarray | None = None,
    ) -> None:
        self.base = base_collator
        self.dev = base_collator.device
        self.item_mrl = item_qwen_mrl256
        self.n_mrl = int(item_qwen_mrl256.shape[0])
        self.cat2_t = torch.from_numpy(cat_rel["cat2"]).to(self.dev)
        self.cat3_t = torch.from_numpy(cat_rel["cat3"]).to(self.dev)
        self.brand_t = torch.from_numpy(cat_rel["brand"]).to(self.dev)
        self.seller_t = torch.from_numpy(cat_rel["seller"]).to(self.dev)
        self.know_mat = know_mat
        self.mean_know = torch.from_numpy(mean_know).to(self.dev) if mean_know is not None else None
        self.std_know = torch.from_numpy(std_know).to(self.dev) if std_know is not None else None

    def collate(self, split: CleanCSRSplit, indices: np.ndarray) -> dict[str, torch.Tensor]:
        out = self.base.collate(split, indices)
        bsz, max_c = out["cand_valid"].shape
        c_starts, c_ends = split.cand_indptr[indices], split.cand_indptr[indices + 1]
        c_lid_np = np.zeros((bsz, max_c), dtype=np.int32)
        k_np = np.zeros((bsz, max_c, KNOW_DIM), dtype=np.float32) if self.know_mat is not None else None
        for b in range(bsz):
            cs, ce = int(c_starts[b]), int(c_ends[b])
            cl = ce - cs
            c_lid_np[b, :cl] = split.cand_local_item[cs:ce]
            if k_np is not None and self.know_mat is not None:
                k_np[b, :cl] = self.know_mat[cs:ce]

        in_mrl = (c_lid_np > 0) & (c_lid_np < self.n_mrl)
        safe_mrl_idx = np.where(in_mrl, c_lid_np, 0)
        qwen_raw = torch.from_numpy(np.asarray(self.item_mrl[safe_mrl_idx], dtype=np.float32)).to(self.dev)
        qwen_u = F.normalize(qwen_raw, p=2, dim=-1, eps=1e-6) * torch.from_numpy(in_mrl).to(self.dev).unsqueeze(-1).float()

        c_lid_t = torch.from_numpy(c_lid_np).to(self.dev, dtype=torch.long)
        cv = out["cand_valid"]
        cv_f = cv.unsqueeze(-1).float()
        out["cand_qwen_u"] = qwen_u * cv_f
        out["cand_cat2_id"] = torch.where(cv, self.cat2_t[c_lid_t], torch.zeros_like(c_lid_t, dtype=torch.int32))
        out["cand_cat3_id"] = torch.where(cv, self.cat3_t[c_lid_t], torch.zeros_like(c_lid_t, dtype=torch.int32))
        out["cand_brand_id"] = torch.where(cv, self.brand_t[c_lid_t], torch.zeros_like(c_lid_t, dtype=torch.int32))
        out["cand_seller_id"] = torch.where(cv, self.seller_t[c_lid_t], torch.zeros_like(c_lid_t, dtype=torch.int32))
        if k_np is not None and self.mean_know is not None and self.std_know is not None:
            rk = torch.from_numpy(k_np).to(self.dev) * cv_f
            out["cand_raw_know36"] = rk
            out["cand_know36_norm"] = torch.clamp((rk - self.mean_know) / self.std_know, -8.0, 8.0) * cv_f
        return out


class V14PairformerModel(nn.Module):
    """Pairwise-Biased Set Transformer (Pairformer) + Multi-Relational Knowledge/User-Profile + ESMM CTR*CVR."""

    PAIR_CAP = 64
    PAIR_FEAT_DIM = 11

    def __init__(self, arm_mode: str = "P1") -> None:
        super().__init__()
        assert arm_mode in ("P1", "P1_toprank", "P2", "P3", "P2_res", "P3_res"), f"Unknown arm_mode={arm_mode}"
        self.arm_mode = arm_mode
        self.use_know = arm_mode in ("P2", "P3", "P2_res", "P3_res")
        self.know_tiny_res = arm_mode in ("P2_res", "P3_res")
        self.cfg = build_v12_config("v12_arm1b_abc")
        self.base = V12ChampionMoE(self.cfg)

        d = self.cfg.d_model
        s_dim = self.base.shared_eff_dim
        b_dim = self.base.jina_total_dim + self.base.v12_cand_dim

        # Pairformer Relational Bias MLP -> 24 heads (8 heads x [listwise_l0, listwise_l1, jina_bypass_l0])
        self.pair_bias_mlp = nn.Sequential(
            nn.Linear(self.PAIR_FEAT_DIM, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 24)
        )
        nn.init.zeros_(self.pair_bias_mlp[-1].weight)
        nn.init.zeros_(self.pair_bias_mlp[-1].bias)

        # Antisymmetric Top-64 Head-to-Head Competitor Tournament Readout
        self.pair_tok_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32), nn.GELU())
        self.pair_tourney_mlp = nn.Sequential(nn.Linear(32 + self.PAIR_FEAT_DIM, 32), nn.GELU(), nn.Linear(32, 2))
        nn.init.zeros_(self.pair_tourney_mlp[-1].weight)
        nn.init.zeros_(self.pair_tourney_mlp[-1].bias)

        # ESMM Click Head & Post-Click CVR Competition Head (matching winning Arm E1)
        self.alpha_clk_base = nn.Parameter(torch.tensor(1.0))
        self.alpha_clk_dense = nn.Parameter(torch.tensor(0.22))
        self.alpha_clk_w2v = nn.Parameter(torch.tensor(0.18))
        self.alpha_clk_bi = nn.Parameter(torch.tensor(0.25))
        self.alpha_clk_jina = nn.Parameter(torch.tensor(0.25))
        self.clk_shared_head = nn.Linear(d, 1)
        self.clk_shared_direct = nn.Linear(s_dim, 1)
        self.clk_old_mlp = nn.Sequential(nn.Linear(6, 24), nn.GELU(), nn.Linear(24, 1))
        self.clk_pur_head = nn.Linear(d, 1)
        self.clk_pur_direct = nn.Linear(b_dim, 1)
        self.clk_ptr_scale = nn.Parameter(torch.tensor(0.35))
        self.clk_bce_bias = nn.Parameter(torch.tensor(-2.65))

        cvr_in_dim = d + s_dim + 10
        self.cvr_shared_proj = nn.Sequential(
            nn.LayerNorm(cvr_in_dim), nn.Linear(cvr_in_dim, 128), nn.GELU(), nn.Dropout(self.cfg.dropout), nn.Linear(128, 64), nn.GELU()
        )
        self.cvr_comp_out = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))
        self.cvr_shared_direct = nn.Linear(s_dim, 1)
        self.cvr_shared_ptr_scale = nn.Parameter(torch.tensor(0.50))
        self.raw_lambda_cvr = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.raw_tau_cvr = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.cvr_bce_bias = nn.Parameter(torch.tensor(-1.25))

        if self.use_know:
            self.know_bypass_proj = nn.Sequential(nn.LayerNorm(KNOW_DIM), nn.Linear(KNOW_DIM, 64), nn.GELU(), nn.Linear(64, d))
            nn.init.zeros_(self.know_bypass_proj[-1].weight)
            nn.init.zeros_(self.know_bypass_proj[-1].bias)
            self.know_res_mlp = nn.Sequential(
                nn.LayerNorm(KNOW_DIM + 9), nn.Linear(KNOW_DIM + 9, 96), nn.GELU(),
                nn.Dropout(self.cfg.dropout), nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 3),
            )
            self.know_direct = nn.Linear(KNOW_DIM, 3)
            self.know_gate_mlp = nn.Sequential(nn.LayerNorm(8 + 128), nn.Linear(8 + 128, 48), nn.GELU(), nn.Linear(48, 1))
            for zm in (self.know_res_mlp[-1], self.know_direct, self.know_gate_mlp[-1]):
                nn.init.zeros_(zm.weight)
                nn.init.zeros_(zm.bias)

        for lin in (
            self.clk_shared_head, self.clk_shared_direct, self.clk_old_mlp[-1],
            self.clk_pur_head, self.clk_pur_direct, self.cvr_comp_out[-1], self.cvr_shared_direct,
        ):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def load_pretrained_v12_trunk(self, ckpt_path: str | Path, device: str) -> int:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_sd = ck["state_dict"] if "state_dict" in ck else ck
        trunk_names = self.base.shared_trunk_parameter_names()
        filtered = {k: v for k, v in raw_sd.items() if k in trunk_names}
        missing, _ = self.base.load_state_dict(filtered, strict=False)
        assert not (set(missing) & trunk_names), f"Missing trunk keys: {sorted(set(missing) & trunk_names)}"
        return len(filtered)

    def lambda_cvr(self) -> torch.Tensor:
        return F.softplus(self.raw_lambda_cvr).clamp(0.15, 3.0)

    def tau_cvr(self) -> torch.Tensor:
        return F.softplus(self.raw_tau_cvr).clamp(0.25, 4.0)

    def _compute_pair_tensors(self, batch: dict[str, torch.Tensor], cand_valid: torch.Tensor, is_old: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Builds Top-64 pairwise relational features [B, M, M, 11] & 24-head attention biases [B, 24, M, M]."""
        bsz, max_c = cand_valid.shape
        dev = cand_valid.device
        m = min(max_c, self.PAIR_CAP)
        if max_c <= self.PAIR_CAP:
            top_idx = torch.arange(max_c, device=dev).unsqueeze(0).expand(bsz, -1)
        else:
            bp_masked = torch.where(cand_valid, batch["cand_bp"].float(), torch.full_like(batch["cand_bp"].float(), -1e9))
            top_idx = torch.topk(bp_masked, k=m, dim=1, sorted=True).indices

        def _g1(t: torch.Tensor) -> torch.Tensor:
            return t if max_c <= self.PAIR_CAP else t.gather(1, top_idx)

        v_top = _g1(cand_valid)
        pair_v = v_top.unsqueeze(2) & v_top.unsqueeze(1)
        qu = _g1(batch["cand_qwen_u"].float()) if max_c <= self.PAIR_CAP else batch["cand_qwen_u"].float().gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 256))
        cos_qwen = torch.bmm(qu, qu.transpose(1, 2))

        br, sl, c3, c2 = _g1(batch["cand_brand_id"]), _g1(batch["cand_seller_id"]), _g1(batch["cand_cat3_id"]), _g1(batch["cand_cat2_id"])
        same_br = ((br.unsqueeze(2) == br.unsqueeze(1)) & (br.unsqueeze(2) > 0)).float()
        same_sl = ((sl.unsqueeze(2) == sl.unsqueeze(1)) & (sl.unsqueeze(2) > 0)).float()
        same_c3 = ((c3.unsqueeze(2) == c3.unsqueeze(1)) & (c3.unsqueeze(2) > 0)).float()
        same_c2 = ((c2.unsqueeze(2) == c2.unsqueeze(1)) & (c2.unsqueeze(2) > 0)).float()

        has_j = batch.get("has_jina", torch.zeros(bsz, device=dev)).float().view(bsz, 1, 1)
        if "cand_raw_jina8" in batch:
            jz = _g1(batch["cand_raw_jina8"][..., 1].float())
            d_jina = has_j * torch.clamp((jz.unsqueeze(2) - jz.unsqueeze(1)) / 2.0, -3.0, 3.0)
        else:
            d_jina = torch.zeros_like(cos_qwen)
        qz = _g1(batch["cand_raw_dense7"][..., 1].float())
        d_qwen = torch.clamp((qz.unsqueeze(2) - qz.unsqueeze(1)) / 2.0, -3.0, 3.0)
        bp = _g1(batch["cand_bp"].float())
        d_bp = torch.clamp((bp.unsqueeze(2) - bp.unsqueeze(1)) / 2.5, -3.0, 3.0)

        old_f = _g1(is_old.float())
        same_old = (old_f.unsqueeze(2) == old_f.unsqueeze(1)).float()
        old_vs_new = old_f.unsqueeze(2) - old_f.unsqueeze(1)
        eye = torch.eye(m, device=dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)

        p_feats = torch.stack([cos_qwen, same_br, same_sl, same_c3, same_c2, d_jina, d_qwen, d_bp, same_old, old_vs_new, eye], dim=-1)
        p_feats = p_feats * pair_v.unsqueeze(-1).float()
        bias_24 = torch.tanh(self.pair_bias_mlp(p_feats) / 3.0) * 3.0 * pair_v.unsqueeze(-1).float()
        bias_24 = bias_24.permute(0, 3, 1, 2).contiguous()  # [B, 24, M, M]
        return p_feats, bias_24, top_idx, pair_v

    def _run_pairformer_layer(
        self, layer: nn.TransformerEncoderLayer, x: torch.Tensor, bias_top: torch.Tensor, top_idx: torch.Tensor, cand_valid: torch.Tensor
    ) -> torch.Tensor:
        bsz, max_c, d = x.shape
        m = bias_top.shape[-1]
        if max_c <= self.PAIR_CAP:
            p_full = bias_top
        else:
            row_b = bias_top.new_zeros((bsz, 8, m, max_c)).scatter(3, top_idx[:, None, None, :].expand(bsz, 8, m, m), bias_top)
            p_full = bias_top.new_zeros((bsz, 8, max_c, max_c)).scatter(2, top_idx[:, None, :, None].expand(bsz, 8, m, max_c), row_b)
        k_pad = torch.where(cand_valid[:, None, None, :], 0.0, -1e9)
        xn = layer.norm1(x)
        q, k, v = F.linear(xn, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, dim=-1)
        q = q.view(bsz, max_c, 8, d // 8).transpose(1, 2)
        k = k.view(bsz, max_c, 8, d // 8).transpose(1, 2)
        v = v.view(bsz, max_c, 8, d // 8).transpose(1, 2)
        tot_b = (p_full + k_pad).to(q.dtype)
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=tot_b, dropout_p=(layer.self_attn.dropout if self.training else 0.0))
        ao = F.linear(ao.transpose(1, 2).contiguous().view(bsz, max_c, d), layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias)
        x = x + layer.dropout1(ao)
        yn = layer.norm2(x)
        y = layer.linear2(layer.dropout(layer.activation(layer.linear1(yn))))
        return (x + layer.dropout2(y)) * cand_valid.unsqueeze(-1).float()

    def _forward_shared_pairformer_trunk(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Runs W2V + GRU <T history + E1 + pt_trunk + 2-Layer Pairwise-Biased Set Transformer."""
        b = self.base
        cand_valid = batch["cand_valid"].bool()
        cand_valid_f = cand_valid.unsqueeze(-1).float()
        raw_x37 = batch["cand_raw_x37"].float()
        bsz, max_c = cand_valid.shape
        dev = cand_valid.device
        is_old = cand_valid & ((raw_x37[..., 0] > 0.5) | (raw_x37[..., 1] > 0.5))
        is_new = cand_valid & (~is_old)
        is_mixed = is_old.any(dim=1) & is_new.any(dim=1)

        hist_valid = batch["hist_valid"].bool()
        hist_type, hist_rec, hist_lens = batch["hist_type_id"], batch["hist_recency"].float(), batch["hist_lengths"]
        seq_len = hist_valid.shape[1]
        is_hist_item = hist_valid & (hist_type != 3)
        is_hist_buy = hist_valid & (hist_type == 2)

        u_c_w = F.normalize(b.cand_w2v_proj(batch["cand_w2v"].float()), p=2, dim=-1, eps=1e-6) * cand_valid_f
        pool_w = F.normalize(masked_mean_3d(u_c_w, cand_valid), p=2, dim=-1, eps=1e-6)
        u_q_w = F.normalize(b.query_w2v_proj(torch.cat([batch["query_w2v"].float(), pool_w], dim=-1)), p=2, dim=-1, eps=1e-6)
        mod_cos = (u_c_w * u_q_w.unsqueeze(1)).sum(dim=-1)
        u_c = F.normalize(b.cand_fuse(u_c_w), p=2, dim=-1, eps=1e-6) * cand_valid_f
        u_q = F.normalize(b.query_fuse(u_q_w), p=2, dim=-1, eps=1e-6)
        u_pool = F.normalize(masked_mean_3d(u_c, cand_valid), p=2, dim=-1, eps=1e-6)

        pos_idx = torch.arange(seq_len, device=dev, dtype=torch.float32).unsqueeze(0)
        denom_l = hist_lens.clamp(min=1).float().unsqueeze(1)
        rel_age = ((denom_l - 1.0 - pos_idx) / denom_l).clamp(0.0, 1.0)
        is_buy_f, is_item_f = is_hist_buy.float(), is_hist_item.float()
        rec_emb = b.recency_mlp(torch.stack([hist_rec, rel_age, is_buy_f, is_item_f], dim=-1))
        x_hist = b.hist_in_proj(torch.cat([batch["hist_w2v"].float(), b.type_emb(hist_type), rec_emb], dim=-1))
        h_seq, _ = b.hist_gru(x_hist * hist_valid.unsqueeze(-1).float())
        h_seq = h_seq * hist_valid.unsqueeze(-1).float()

        b_ar = torch.arange(bsz, device=dev)
        h_last = torch.where((hist_lens > 0).unsqueeze(-1), h_seq[b_ar, (hist_lens - 1).clamp(min=0)], b.empty_hist_state.unsqueeze(0).expand(bsz, -1))
        attn_h = torch.tanh(b.attn_W(h_seq) + b.attn_U(h_last).unsqueeze(1) + b.attn_Q(u_q).unsqueeze(1))
        c_hist = safe_masked_attention(b.attn_v_all(attn_h).squeeze(-1), h_seq, hist_valid, b.empty_hist_state)
        c_hist_buy = safe_masked_attention(b.attn_v_buy(attn_h).squeeze(-1), h_seq, is_hist_buy, b.empty_buy_state)
        u_h = F.normalize(b.hist_ctx_proj(torch.cat([c_hist, h_last], dim=-1)), p=2, dim=-1, eps=1e-6)
        u_hb = F.normalize(b.hist_buy_proj(c_hist_buy), p=2, dim=-1, eps=1e-6)

        s_qc = (b.bi_q(u_q).unsqueeze(1) * u_c).sum(dim=-1)
        s_hc = (b.bi_h(u_h).unsqueeze(1) * u_c).sum(dim=-1)
        s_hbc = (b.bi_hb(u_hb).unsqueeze(1) * u_c).sum(dim=-1)
        s_pool = (u_pool.unsqueeze(1) * u_c).sum(dim=-1)
        has_old_col = is_old.any(dim=1, keepdim=True)
        s_qc_c = s_qc - masked_mean_2d(s_qc, cand_valid).unsqueeze(1)
        s_qc_vs_max = s_qc - masked_max_2d(s_qc, cand_valid).detach().unsqueeze(1)
        s_qc_vs_old = torch.where(has_old_col, s_qc - masked_max_2d(s_qc, is_old).detach().unsqueeze(1), torch.zeros_like(s_qc))
        s_hc_c = s_hc - masked_mean_2d(s_hc, cand_valid).unsqueeze(1)
        s_hc_vs_old = torch.where(has_old_col, s_hc - masked_max_2d(s_hc, is_old).detach().unsqueeze(1), torch.zeros_like(s_hc))

        s_qc_centered = s_qc_c * cand_valid.float()
        rel_scalars = torch.stack([s_qc, s_qc_c, s_qc_vs_max, s_qc_vs_old, s_hc, s_hc_c, s_hc_vs_old, s_hbc, s_pool, mod_cos], dim=-1) * cand_valid_f
        inter_vec = b.inter_proj(torch.cat([u_c * u_q.unsqueeze(1), u_c * u_h.unsqueeze(1), u_c - u_pool.unsqueeze(1)], dim=-1)) * cand_valid_f

        e1_z_cand = b.e1_q_cand_proj(torch.cat([u_c * u_q.unsqueeze(1), u_c - u_pool.unsqueeze(1)], dim=-1)) * cand_valid_f
        mem_hist_pool = b.e1_q_hist_proj(torch.cat([u_h, u_hb, u_h * u_q], dim=-1))
        mem_inpool = safe_masked_attention(s_qc + 0.5 * s_hc, e1_z_cand, is_old, b.e1_empty_mem)
        e1_mem_q = b.e1_mem_norm(torch.where(has_old_col, 0.65 * mem_inpool + 0.35 * mem_hist_pool, mem_hist_pool))
        mem_exp = e1_mem_q.unsqueeze(1).expand(-1, max_c, -1)
        e1_diff = b.e1_cand_diff_proj(torch.cat([e1_z_cand, mem_exp, e1_z_cand - mem_exp], dim=-1)) * cand_valid_f

        exact_match = (is_hist_item.unsqueeze(2) & cand_valid.unsqueeze(1)) & (batch["hist_item_key"].unsqueeze(2) == batch["cand_item_key"].unsqueeze(1))
        ptr_in = torch.cat([h_seq, h_last.unsqueeze(1).expand(-1, seq_len, -1), u_q.unsqueeze(1).expand(-1, seq_len, -1), torch.stack([is_buy_f, hist_rec, rel_age], dim=-1)], dim=-1)
        ev_str = F.softplus(b.ptr_scorer(ptr_in).squeeze(-1)) * is_item_f
        ptr_exact_logit = b.ptr_scale_exact * torch.log1p((ev_str.unsqueeze(2) * exact_match.float()).sum(dim=1))
        gate_seq_ctx = b.gate_ctx_proj(torch.cat([u_h, u_q], dim=-1))

        p16 = b.persona_proj(batch["sess_persona12_norm"].float()).unsqueeze(1).expand(-1, max_c, -1)
        f_num = torch.cat([batch["cand_x37_norm"].float(), batch["cand_feat_w2v8_norm"].float(), batch["cand_feat_dense7_norm"].float(), p16 * cand_valid_f, (p16 * is_old.unsqueeze(-1).float()) * cand_valid_f, e1_diff], dim=-1) * cand_valid_f
        f_eff = torch.cat([f_num, rel_scalars], dim=-1) * cand_valid_f
        h_pt = b.pt_trunk(torch.cat([f_eff, inter_vec], dim=-1)) * cand_valid_f

        p_feats, bias_24, top_idx, pair_v = self._compute_pair_tensors(batch, cand_valid, is_old)
        h_tf = self._run_pairformer_layer(b.listwise_tf.layers[0], h_pt, bias_24[:, 0:8], top_idx, cand_valid)
        h_tf = self._run_pairformer_layer(b.listwise_tf.layers[1], h_tf, bias_24[:, 8:16], top_idx, cand_valid)
        if b.listwise_tf.norm is not None:
            h_tf = b.listwise_tf.norm(h_tf) * cand_valid_f
        h_ctx = (h_pt + b.ctx_scale * h_tf) * cand_valid_f

        return {
            "cand_valid": cand_valid, "cand_valid_f": cand_valid_f, "raw_x37": raw_x37,
            "is_old": is_old, "is_new": is_new, "is_mixed": is_mixed,
            "h_ctx_shared": h_ctx, "f_eff_shared": f_eff, "s_qc_centered": s_qc_centered,
            "ptr_exact_logit": ptr_exact_logit, "gate_seq_ctx": gate_seq_ctx,
            "e1_z_cand": e1_z_cand, "e1_mem_q": e1_mem_q,
            "p_feats": p_feats, "bias_bypass": bias_24[:, 16:24], "top_idx": top_idx, "pair_v": pair_v,
        }

    def _compute_tournament_delta(
        self, h_pur: torch.Tensor, prior_score: torch.Tensor, p_feats: torch.Tensor, top_idx: torch.Tensor, pair_v: torch.Tensor, cand_valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Antisymmetric Top-64 head-to-head competitor tournament score [B, C] for (clk_tourney, cvr_tourney)."""
        bsz, max_c, d = h_pur.shape
        m = top_idx.shape[1]
        h_top = h_pur if max_c <= self.PAIR_CAP else h_pur.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, d))
        s_top = prior_score if max_c <= self.PAIR_CAP else prior_score.gather(1, top_idx)
        v_top = cand_valid if max_c <= self.PAIR_CAP else cand_valid.gather(1, top_idx)
        u_t = self.pair_tok_proj(h_top)  # [B, M, 32]
        u_diff = u_t.unsqueeze(2) - u_t.unsqueeze(1)  # [B, M, M, 32]
        raw_ij = self.pair_tourney_mlp(torch.cat([u_diff, p_feats], dim=-1))
        # Exact antisymmetry: D_ij = 0.5 * (f(i,j) - f(j,i))
        dom_ij = 0.5 * (raw_ij - raw_ij.transpose(1, 2)) * pair_v.unsqueeze(-1).float()
        w_comp = F.softmax(torch.where(v_top, s_top.detach() / 1.5, torch.full_like(s_top, -1e9)), dim=-1) * v_top.float()
        t_top = torch.einsum("bmnk,bn->bmk", dom_ij, w_comp)  # [B, M, 2]
        if max_c <= self.PAIR_CAP:
            t_full = t_top
        else:
            t_full = t_top.new_zeros((bsz, max_c, 2)).scatter(1, top_idx.unsqueeze(-1).expand(-1, -1, 2), t_top)
        t_full = t_full * cand_valid.unsqueeze(-1).float()
        return t_full[..., 0], t_full[..., 1]

    def forward_click_only(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        st = self._forward_shared_pairformer_trunk(batch)
        cand_valid, cand_valid_f = st["cand_valid"], st["cand_valid_f"]
        raw_x37, is_old = st["raw_x37"], st["is_old"]
        h_ctx, f_eff, ptr_l = st["h_ctx_shared"], st["f_eff_shared"], st["ptr_exact_logit"]

        clk_anc = (
            self.alpha_clk_base * batch["cand_bp"].float()
            + self.alpha_clk_dense * batch["cand_raw_dense7"][..., 1].float()
            + self.alpha_clk_w2v * batch["cand_raw_w2v8"][..., 1].float()
            + self.alpha_clk_bi * st["s_qc_centered"]
        )
        old_in = torch.cat([is_old.unsqueeze(-1).float(), raw_x37[..., :5]], dim=-1)
        clk_raw = clk_anc + self.clk_shared_head(h_ctx).squeeze(-1) + self.clk_shared_direct(f_eff).squeeze(-1) + self.clk_old_mlp(old_in).squeeze(-1) + self.clk_ptr_scale * ptr_l
        clk_logits = torch.where(cand_valid, clk_raw, torch.full_like(clk_raw, float("-inf")))
        clk_lp = torch.where(cand_valid, F.log_softmax(clk_logits, dim=-1), torch.zeros_like(clk_raw))
        p_clk_det = torch.where(cand_valid, torch.exp(clk_lp).detach(), torch.zeros_like(clk_raw))

        cvr_in = torch.cat([h_ctx, f_eff, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float(), ptr_l.unsqueeze(-1)], dim=-1) * cand_valid_f
        z_cvr = self.cvr_shared_proj(cvr_in) * cand_valid_f
        c_comp = torch.bmm(p_clk_det.unsqueeze(1), z_cvr).squeeze(1)
        cvr_raw = self.cvr_comp_out(torch.cat([z_cvr, z_cvr - c_comp.unsqueeze(1)], dim=-1)).squeeze(-1) + self.cvr_shared_direct(f_eff).squeeze(-1) + self.cvr_shared_ptr_scale * ptr_l
        return {
            "clk_raw": torch.where(cand_valid, clk_raw, torch.zeros_like(clk_raw)),
            "clk_lp": clk_lp,
            "cvr_raw": torch.where(cand_valid, cvr_raw, torch.zeros_like(cvr_raw)),
        }

    def forward_purchase(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        b = self.base
        st = self._forward_shared_pairformer_trunk(batch)
        cand_valid, cand_valid_f = st["cand_valid"], st["cand_valid_f"]
        raw_x37, is_old, is_new, is_mixed = st["raw_x37"], st["is_old"], st["is_new"], st["is_mixed"]
        h_ctx, f_eff, ptr_l = st["h_ctx_shared"], st["f_eff_shared"], st["ptr_exact_logit"]
        bsz, max_c = cand_valid.shape
        dev = cand_valid.device
        has_j_row = batch.get("has_jina", torch.ones(bsz, device=dev)).float()
        has_j_2d, has_j_3d = has_j_row.unsqueeze(1), has_j_row.view(bsz, 1, 1)

        v12_norm = torch.cat([batch["cand_block_a_norm"].float(), batch["cand_block_b_norm"].float(), batch["cand_block_c_norm"].float()], dim=-1) * cand_valid_f
        j_feat = torch.cat([batch["cand_feat_jina8_norm"].float(), b.cand_jina_proj(batch["cand_jina_emb"].float()) * cand_valid_f], dim=-1) * has_j_3d * cand_valid_f
        b_feat = torch.cat([j_feat, v12_norm], dim=-1) * cand_valid_f
        j_in = b.jina_bypass_in(torch.cat([h_ctx, b_feat], dim=-1)) * cand_valid_f
        if self.use_know and not self.know_tiny_res:
            kn_norm = batch["cand_know36_norm"].float()
            j_in = (j_in + self.know_bypass_proj(kn_norm)) * cand_valid_f
        j_tf = self._run_pairformer_layer(b.jina_bypass_tf.layers[0], j_in, st["bias_bypass"], st["top_idx"], cand_valid)
        if b.jina_bypass_tf.norm is not None:
            j_tf = b.jina_bypass_tf.norm(j_tf) * cand_valid_f
        h_pur = (h_ctx + b.jina_bypass_scale * (b.jina_bypass_out(j_in + 0.5 * j_tf) * cand_valid_f)) * cand_valid_f
        f_pur = torch.cat([f_eff, b_feat], dim=-1) * cand_valid_f

        clk_anc = (
            self.alpha_clk_base * batch["cand_bp"].float()
            + self.alpha_clk_dense * batch["cand_raw_dense7"][..., 1].float()
            + self.alpha_clk_w2v * batch["cand_raw_w2v8"][..., 1].float()
            + self.alpha_clk_bi * st["s_qc_centered"]
            + has_j_2d * self.alpha_clk_jina * batch["cand_raw_jina8"][..., 1].float()
        )
        t_clk, t_cvr = self._compute_tournament_delta(h_pur, clk_anc, st["p_feats"], st["top_idx"], st["pair_v"], cand_valid)

        know_clk = know_exp = know_rep = 0.0
        if self.use_know:
            kn_norm = F.dropout(batch["cand_know36_norm"].float(), p=0.30, training=self.training)
            kn_res_in = torch.cat([kn_norm, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float()], dim=-1) * cand_valid_f
            if self.know_tiny_res:
                kn_out = 0.16 * torch.tanh(self.know_res_mlp(kn_res_in)) * cand_valid_f
                know_exp, know_rep = kn_out[..., 1], kn_out[..., 2]
            else:
                kn_out = (self.know_res_mlp(kn_res_in) + self.know_direct(kn_norm)) * cand_valid_f
                know_clk, know_exp, know_rep = kn_out[..., 0], kn_out[..., 1], kn_out[..., 2]

        old_in = torch.cat([is_old.unsqueeze(-1).float(), raw_x37[..., :5]], dim=-1)
        clk_raw = (
            clk_anc + self.clk_shared_head(h_ctx).squeeze(-1) + self.clk_shared_direct(f_eff).squeeze(-1)
            + self.clk_old_mlp(old_in).squeeze(-1) + self.clk_ptr_scale * ptr_l
            + self.clk_pur_head(h_pur).squeeze(-1) + self.clk_pur_direct(b_feat).squeeze(-1) + t_clk + know_clk
        )
        clk_logits = torch.where(cand_valid, clk_raw, torch.full_like(clk_raw, float("-inf")))
        clk_lp = torch.where(cand_valid, F.log_softmax(clk_logits, dim=-1), torch.zeros_like(clk_raw))
        p_clk_det = torch.where(cand_valid, torch.exp(clk_lp).detach(), torch.zeros_like(clk_raw))

        cvr_in = torch.cat([h_ctx, f_eff, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float(), ptr_l.unsqueeze(-1)], dim=-1) * cand_valid_f
        z_cvr = self.cvr_shared_proj(cvr_in) * cand_valid_f
        c_comp = torch.bmm(p_clk_det.unsqueeze(1), z_cvr).squeeze(1)
        cvr_shared = self.cvr_comp_out(torch.cat([z_cvr, z_cvr - c_comp.unsqueeze(1)], dim=-1)).squeeze(-1) + self.cvr_shared_direct(f_eff).squeeze(-1)

        res_in = torch.cat([v12_norm, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float()], dim=-1) * cand_valid_f
        res_out = b.v12_res_scale * b.v12_res_mlp(res_in)
        exp_delta = b.exp_head(h_pur).squeeze(-1) + b.exp_direct(f_pur).squeeze(-1) + cvr_shared + res_out[..., 0] + t_cvr + know_exp
        rep_delta = b.rep_head(h_pur).squeeze(-1) + b.rep_direct(f_pur).squeeze(-1) + ptr_l + res_out[..., 1] + know_rep

        lam = self.lambda_cvr()
        tot_exp_l = clk_raw.detach() + lam.detach() * exp_delta
        tot_rep_l = tot_exp_l + lam.detach() * rep_delta

        n_old_f, n_new_f = is_old.float().sum(dim=1), is_new.float().sum(dim=1)
        n_tot_f = cand_valid.float().sum(dim=1).clamp(min=1.0)
        max_old_rep, max_old_exp, max_new_exp = masked_max_2d(tot_rep_l, is_old), masked_max_2d(tot_exp_l, is_old), masked_max_2d(tot_exp_l, is_new)
        rw, rd, rj = batch["cand_raw_w2v8"], batch["cand_raw_dense7"], batch["cand_raw_jina8"]
        rba, rbb, rbc = batch["cand_raw_block_a"].float(), batch["cand_raw_block_b"].float(), batch["cand_raw_block_c"].float()
        gsc_list = [
            masked_max_2d(raw_x37[..., 0], is_old), masked_max_2d(raw_x37[..., 1], is_old),
            masked_max_2d(raw_x37[..., 2], is_old), masked_max_2d(raw_x37[..., 3], is_old),
            masked_min_2d(raw_x37[..., 4], is_old), torch.log1p(n_old_f) / 3.0, torch.log1p(n_new_f) / 4.0,
            n_old_f / n_tot_f, torch.log((n_new_f + 1.0) / (n_old_f + 1.0)) / 5.0,
            max_old_rep, max_old_exp, max_new_exp, max_new_exp - max_old_rep, max_new_exp - max_old_exp,
            masked_max_2d(raw_x37[..., 15], is_new) - masked_max_2d(raw_x37[..., 15], is_old),
            masked_max_2d(raw_x37[..., 30], is_new) - masked_max_2d(raw_x37[..., 30], is_old),
            masked_max_2d(raw_x37[..., 11], is_new), masked_mean_3d(raw_x37[..., 16:17], cand_valid).squeeze(-1),
            masked_max_2d(rw[..., 0], is_new) - masked_max_2d(rw[..., 0], is_old),
            masked_max_2d(rd[..., 0], is_new) - masked_max_2d(rd[..., 0], is_old),
            masked_max_2d(st["s_qc_centered"], is_new) - masked_max_2d(st["s_qc_centered"], is_old),
            has_j_row * (masked_max_2d(rj[..., 0], is_new) - masked_max_2d(rj[..., 0], is_old)),
            masked_max_2d(rba[..., 2], is_old), masked_max_2d(rba[..., 1], is_old),
            masked_min_2d(rba[..., 3], is_old), masked_max_2d(rba[..., 7], is_old), masked_max_2d(rba[..., 15], is_old),
            masked_max_2d(rbb[..., 6], is_new) - masked_max_2d(rbb[..., 6], is_old),
            masked_max_2d(rbb[..., 0], is_new) - masked_max_2d(rbb[..., 0], is_old),
            masked_max_2d(rbb[..., 11], is_new) - masked_max_2d(rbb[..., 11], is_old),
            rbc[:, 0, 0], rbc[:, 0, 1], rbc[:, 0, 2], rbc[:, 0, 3], rbc[:, 0, 8],
            masked_max_2d(rbc[..., 5], is_new) - masked_max_2d(rbc[..., 5], is_old), masked_max_2d(rbc[..., 11], is_old),
        ]
        c_q = safe_masked_attention(tot_exp_l.detach(), st["e1_z_cand"], is_new, b.e1_empty_c)
        c_u, m_u = F.normalize(c_q, p=2, dim=-1, eps=1e-6), F.normalize(st["e1_mem_q"], p=2, dim=-1, eps=1e-6)
        gsc_list.extend([(c_u * m_u).sum(dim=-1), (c_q - st["e1_mem_q"]).norm(p=2, dim=-1) / 8.0])
        e1_trip = torch.cat([c_q, st["e1_mem_q"], c_q - st["e1_mem_q"]], dim=-1)

        b_idx = torch.arange(bsz, device=dev)
        hn = b.gate_emb(h_pur[b_idx, masked_argmax_2d(tot_exp_l, is_new)])
        ho = b.gate_emb(h_pur[b_idx, masked_argmax_2d(tot_rep_l, is_old)])
        gl = b.gate_net(torch.cat([torch.stack(gsc_list, dim=-1), hn, ho, hn - ho, st["gate_seq_ctx"], batch["sess_persona12_norm"].float(), e1_trip], dim=-1)).squeeze(-1)
        if self.use_know:
            rk = batch["cand_raw_know36"].float()
            kg8 = torch.stack([
                masked_max_2d(rk[..., 8], is_new) - masked_max_2d(rk[..., 8], is_old),
                masked_max_2d(rk[..., 13], is_new),
                masked_max_2d(rk[..., 14], is_old),
                rk[:, 0, 10],
                rk[:, 0, 9],
                masked_max_2d(rk[..., 29], is_new) - masked_max_2d(rk[..., 29], is_old),
                masked_max_2d(rk[..., 24], is_new) - masked_max_2d(rk[..., 24], is_old),
                masked_max_2d(rk[..., 26], is_new) - masked_max_2d(rk[..., 26], is_old),
            ], dim=-1)
            g_kn = self.know_gate_mlp(torch.cat([kg8, hn, ho], dim=-1)).squeeze(-1)
            gl = gl + (0.20 * torch.tanh(g_kn) if self.know_tiny_res else g_kn)

        p_repeat_gate = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl))
        bonus = b.gate_scale * (torch.sigmoid(gl) - 0.5)
        cvr_mixed = torch.where(is_old, exp_delta + rep_delta + bonus.unsqueeze(1), exp_delta - bonus.unsqueeze(1))
        cvr_raw = torch.where(is_mixed.unsqueeze(1), cvr_mixed, exp_delta)

        raw_buy = clk_raw + lam * cvr_raw
        logits = torch.where(cand_valid, raw_buy, torch.full_like(raw_buy, float("-inf")))
        log_probs = F.log_softmax(logits, dim=-1)
        finite_lp = torch.where(cand_valid, log_probs, torch.zeros_like(log_probs))
        probs = torch.where(cand_valid, torch.exp(finite_lp), torch.zeros_like(finite_lp))

        esmm_sig = F.logsigmoid(clk_raw + self.clk_bce_bias) + F.logsigmoid(self.tau_cvr() * cvr_raw + self.cvr_bce_bias)
        esmm_lp = torch.where(cand_valid, F.log_softmax(torch.where(cand_valid, esmm_sig, torch.full_like(esmm_sig, float("-inf"))), dim=-1), torch.zeros_like(esmm_sig))
        sem_z = torch.where(has_j_2d > 0.5, 0.5 * rj[..., 1].float() + 0.5 * rd[..., 1].float(), rd[..., 1].float())
        return {
            "logits": logits, "raw_logits_valid": torch.where(cand_valid, raw_buy, torch.zeros_like(raw_buy)),
            "log_probs": log_probs, "finite_log_probs": finite_lp, "probs": probs,
            "gate_logit": gl, "p_repeat_gate": p_repeat_gate, "is_mixed": is_mixed,
            "is_old": is_old, "is_new": is_new, "sem_qc_z": sem_z * cand_valid.float(),
            "exp_delta": torch.where(cand_valid, exp_delta, torch.zeros_like(exp_delta)),
            "clk_raw": torch.where(cand_valid, clk_raw, torch.zeros_like(clk_raw)),
            "clk_lp": clk_lp, "cvr_raw": torch.where(cand_valid, cvr_raw, torch.zeros_like(cvr_raw)),
            "esmm_direct_lp": esmm_lp,
        }


def compute_top_rank_surrogate_loss(
    out: dict[str, torch.Tensor], cand_valid: torch.Tensor, gold_idx: torch.Tensor,
    cand_is_pos: torch.Tensor | None, y_clk: torch.Tensor, macro_denom: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable Multi-Temp SoftMRR + ApproxNDCG + Detached-Rank LambdaMRR Top-Swap Surrogate Loss (Arm P3)."""
    s = out["raw_logits_valid"]
    bsz, max_c = s.shape
    dev = s.device
    b_idx = torch.arange(bsz, device=dev)
    pos_mask = (cand_is_pos.bool() & cand_valid).clone() if cand_is_pos is not None else torch.zeros_like(cand_valid)
    pos_mask[b_idx, gold_idx] = True
    neg_mask = cand_valid & (~pos_mask)
    neg_f = neg_mask.float()
    has_neg = neg_mask.any(dim=1).float()

    s_g = s[b_idx, gold_idx].unsqueeze(1)
    diff = torch.clamp(s - s_g, -15.0, 15.0)
    r_s1 = 1.0 + (torch.sigmoid(diff / 0.35) * neg_f).sum(dim=1)
    r_s2 = 1.0 + (torch.sigmoid(diff / 0.85) * neg_f).sum(dim=1)
    soft_mrr = (0.55 * (1.0 - 1.0 / r_s1) + 0.45 * (1.0 - 1.0 / r_s2)) * has_neg
    approx_ndcg = (0.55 * (1.0 - 1.0 / torch.log2(1.0 + r_s1)) + 0.45 * (1.0 - 1.0 / torch.log2(1.0 + r_s2))) * has_neg

    s_det = torch.where(cand_valid, s.detach(), torch.full_like(s, -1e9))
    ord_idx = torch.argsort(s_det, dim=1, descending=True)
    ranks_det = torch.empty_like(s_det)
    ranks_det.scatter_(1, ord_idx, torch.arange(1, max_c + 1, device=dev, dtype=s.dtype).unsqueeze(0).expand(bsz, -1))
    rg_det = ranks_det[b_idx, gold_idx].unsqueeze(1)
    w_swap = ((1.0 / ranks_det - 1.0 / rg_det).abs() + 0.35 / (ranks_det * rg_det)).clamp(max=1.2) * neg_f
    lam_hinge = F.softplus((0.25 + diff) / 0.50) * 0.50
    lam_mrr = ((w_swap * lam_hinge).sum(dim=1) / (w_swap.sum(dim=1) + 0.25)) * has_neg

    y_cnb = (y_clk & cand_valid) & (~pos_mask)
    cvr_s = out["cvr_raw"]
    cvr_diff = torch.clamp(cvr_s - cvr_s[b_idx, gold_idx].unsqueeze(1), -15.0, 15.0)
    r_cvr = 1.0 + (torch.sigmoid(cvr_diff / 0.45) * y_cnb.float()).sum(dim=1)
    cnb_smrr = (1.0 - 1.0 / r_cvr) * y_cnb.any(dim=1).float()

    per_row = 0.45 * soft_mrr + 0.25 * approx_ndcg + 0.30 * lam_mrr + 0.15 * cnb_smrr
    tot = (0.35 * per_row).sum() / macro_denom
    sc = macro_denom / float(max(1, bsz))
    return tot, {"soft_mrr": float(((soft_mrr.sum() / macro_denom) * sc).detach().item()), "lam_mrr": float(((lam_mrr.sum() / macro_denom) * sc).detach().item())}


@torch.inference_mode()
def evaluate_pairformer_on_dev5000(
    model: V14PairformerModel, collator: PairformerGPUCollator, dev_split: CleanCSRSplit, compute_ci: bool = False
) -> dict[str, Any]:
    model.eval()
    c_tot = int(dev_split.cand_indptr[-1])
    order = np.argsort(dev_split.cand_counts, kind="mergesort")
    flat_buy_lp = np.empty(c_tot, dtype=np.float32)
    flat_clk_raw = np.empty(c_tot, dtype=np.float32)
    flat_cvr_raw = np.empty(c_tot, dtype=np.float32)
    flat_esmm_lp = np.empty(c_tot, dtype=np.float32)

    for idx in pack_sorted_indices_capped(order, counts=dev_split.cand_counts, max_batch_size=256):
        batch = collator.collate(dev_split, idx)
        out = model.forward_purchase(batch)
        verify_global_softmax_outputs(out, batch["cand_valid"], atol=1e-3)
        lp_np = out["finite_log_probs"].detach().cpu().numpy().astype(np.float32)
        ck_np = out["clk_raw"].detach().cpu().numpy().astype(np.float32)
        cv_np = out["cvr_raw"].detach().cpu().numpy().astype(np.float32)
        es_np = out["esmm_direct_lp"].detach().cpu().numpy().astype(np.float32)
        for b_loc, row_i in enumerate(idx.tolist()):
            cs, ce = int(dev_split.cand_indptr[row_i]), int(dev_split.cand_indptr[row_i + 1])
            cl = ce - cs
            flat_buy_lp[cs:ce] = lp_np[b_loc, :cl]
            flat_clk_raw[cs:ce] = ck_np[b_loc, :cl]
            flat_cvr_raw[cs:ce] = cv_np[b_loc, :cl]
            flat_esmm_lp[cs:ce] = es_np[b_loc, :cl]

    slices, records, tie_diag = evaluate_dev5000_exact_analytical(dev_split, flat_buy_lp, compute_ci=compute_ci)
    sm_clk, _, _ = evaluate_dev5000_exact_analytical(dev_split, flat_clk_raw, compute_ci=False)
    sm_cvr, _, _ = evaluate_dev5000_exact_analytical(dev_split, flat_cvr_raw, compute_ci=False)
    sm_esmm, _, _ = evaluate_dev5000_exact_analytical(dev_split, flat_esmm_lp, compute_ci=False)
    diag = {
        "lambda_cvr": round(float(model.lambda_cvr().item()), 4),
        "tau_cvr": round(float(model.tau_cvr().item()), 4),
        "click_head_only_mrr_exact": sm_clk["ALL"]["mrr_exact"],
        "cvr_head_only_mrr_exact": sm_cvr["ALL"]["mrr_exact"],
        "direct_logsigmoid_esmm_mrr_exact": sm_esmm["ALL"]["mrr_exact"],
    }
    return {"slices": slices, "records": records, "flat_lp": flat_buy_lp, "tie_diag": tie_diag, "pair_diag": diag}


def sync_pairformer_artifacts(artifact_root: str, arm_key: str, arm_payload: dict[str, Any], out_dir: Path, best_lp: np.ndarray) -> None:
    artifact_base = artifact_root.rstrip("/")
    arm_artifact_dir = f"{artifact_base}/{arm_key}"
    lp_p, mt_p = out_dir / "dev5000_log_probs.npy", out_dir / "dev5000_metrics.json"
    np.save(lp_p, best_lp.astype(np.float32))
    mt_p.write_text(json.dumps(arm_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(lp_p, f"{arm_artifact_dir}/dev5000_log_probs.npy", check=True)
    publish_artifact(mt_p, f"{arm_artifact_dir}/dev5000_metrics.json", check=True)

    part_local = out_dir / "_merged_metrics_partial.json"
    existing: dict[str, Any] = {"experiment": "rl_v14_pairformer", "eval_split": "dev5000_only", "product_key_used": False, "raw_ids_used": False, "arms": {}}
    fetched = whh_config.try_publish_artifact(f"{artifact_base}/metrics_partial.json", str(part_local))
    if fetched and part_local.exists():
        try:
            existing = json.loads(part_local.read_text(encoding="utf-8"))
        except Exception:
            pass
    existing.setdefault("arms", {})[arm_key] = {
        "arm": arm_payload["arm"], "seed": arm_payload["seed"], "status": arm_payload.get("status", "completed"),
        "step": arm_payload["steps_run"], "best_mrr_exact": arm_payload["best_mrr_exact"],
        "ALL": arm_payload["slices"]["ALL"], "TRAP": arm_payload["slices"].get("TRAP", {}),
        "new_category": arm_payload["slices"].get("new_category", {}),
        "new_in_bought_category": arm_payload["slices"].get("new_in_bought_category", {}),
        "repurchase": arm_payload["slices"].get("repurchase", {}), "reclick": arm_payload["slices"].get("reclick", {}),
        "no_history": arm_payload["slices"].get("no_history", {}),
        "tie_diag": arm_payload["tie_diag"], "pair_diag": arm_payload["pair_diag"],
        "vs_v12_diff_mrr_exact": arm_payload.get("vs_v12_diff_mrr_exact"), "vs_v12_ci_95": arm_payload.get("vs_v12_ci_95"),
        "vs_e1_diff_mrr_exact": arm_payload.get("vs_e1_diff_mrr_exact"), "vs_e1_ci_95": arm_payload.get("vs_e1_ci_95"),
        "elapsed_sec": arm_payload["elapsed_sec"], "artifact_log_probs": f"{arm_artifact_dir}/dev5000_log_probs.npy",
    }
    best_key = max(existing["arms"], key=lambda k: float(existing["arms"][k]["best_mrr_exact"]))
    existing["best_arm_so_far"] = best_key
    existing["best_mrr_exact_so_far"] = existing["arms"][best_key]["best_mrr_exact"]
    existing["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    part_local.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(part_local, f"{artifact_base}/metrics_partial.json", check=True)
    if best_key == arm_key:
        publish_artifact(lp_p, f"{artifact_base}/dev5000_log_probs.npy", check=True)
    verify_artifact_nonempty(f"{artifact_base}/metrics_partial.json")


def run_arm(
    arm: str, seed: int, train_split: CleanCSRSplit, click_split: CleanCSRSplit, dev_split: CleanCSRSplit,
    norm: CleanNormStats, ext_banks: CleanCatalogBanks, item_qwen_mrl256: np.ndarray, cat_rel: dict[str, np.ndarray],
    know_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None,
    tr_y_clk: np.ndarray, tr_y_buy: np.ndarray, clk_y_clk: np.ndarray, label_stats: dict[str, Any],
    out_dir: Path, artifact_root: str, pretrained_trunk_ckpt: str, anchor_v12_lp: str | None, anchor_e1_lp: str | None,
    epochs: int = 5, batch_size: int = 512, click_batch_size: int = 512, lr: float = 1e-3, max_steps: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    live_log = out_dir / "live.log"
    live_log.write_text("", encoding="utf-8")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    arm_key = f"{arm}_seed{seed}"

    def log(msg: str, push: bool = False) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(live_log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push:
            publish_artifact(live_log, f"{artifact_root.rstrip('/')}/{arm_key}/live.log", check=False)

    set_global_seed(seed)
    model = V14PairformerModel(arm_mode=arm).to(device)
    n_tr_loaded = model.load_pretrained_v12_trunk(pretrained_trunk_ckpt, device=device)

    base_pur_col = V12ChampionGPUCollator(
        banks=ext_banks, norm=norm, use_w2v=True, use_e1=True, use_jina=True, use_jina_emb=True,
        use_block_a=True, use_block_b=True, use_block_c=True, device=device,
    )
    base_clk_col = V12ChampionGPUCollator(
        banks=ext_banks, norm=norm, use_w2v=True, use_e1=True, use_jina=False, use_jina_emb=False,
        use_block_a=False, use_block_b=False, use_block_c=False, device=device,
    )
    tr_k = dv_k = mk = sk = None
    know_stats: dict[str, Any] = {}
    if model.use_know:
        assert know_pack is not None
        tr_k, dv_k, mk, sk, know_stats = know_pack
    tr_collator = PairformerGPUCollator(base_pur_col, item_qwen_mrl256, cat_rel, tr_k, mk, sk)
    dv_collator = PairformerGPUCollator(base_pur_col, item_qwen_mrl256, cat_rel, dv_k, mk, sk)
    clk_collator = PairformerGPUCollator(base_clk_col, item_qwen_mrl256, cat_rel)

    use_toprank = arm in ("P3", "P1_toprank", "P3_res")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"=== Starting {arm_key} params={n_params:,} trunk_loaded={n_tr_loaded} know={model.use_know} toprank={use_toprank} ===", push=True)

    pur_macros = [make_unbiased_macro_batches(train_split, macro_batch_size=batch_size, seed=seed * 100 + ep) for ep in range(1, epochs + 1)]
    total_steps = sum(len(m) for m in pur_macros)
    planned_steps = min(max_steps, total_steps) if max_steps is not None else total_steps
    warmup_steps = min(90, max(4, planned_steps // 14))
    optimizer = build_esmm_optimizer(model, lr=lr, lr_trunk_mult=0.35)

    clk_macros_flat: list[list[np.ndarray]] = []
    c_ep = 0
    while len(clk_macros_flat) < planned_steps + 5:
        c_ep += 1
        clk_macros_flat.extend(make_unbiased_macro_batches(click_split, macro_batch_size=click_batch_size, seed=seed * 1000 + 37 * c_ep))

    best_mrr_exact = -1.0
    best_eval: dict[str, Any] | None = None
    eval_history: list[dict[str, Any]] = []
    global_step, t_tr0, stop_early = 0, time.time(), False

    for ep in range(1, epochs + 1):
        model.train()
        macros = pur_macros[ep - 1]
        mid_m = max(1, len(macros) // 2)
        for m_i, micro_chunks in enumerate(macros, start=1):
            mult = float(global_step + 1) / float(warmup_steps) if global_step < warmup_steps else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(global_step - warmup_steps) / float(max(1, planned_steps - warmup_steps))))))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["peak_lr"] * mult * (min(1.0, (global_step + 1) / 60.0) if pg.get("is_trunk") else 1.0)

            optimizer.zero_grad(set_to_none=True)
            macro_f = float(max(1, sum(len(mc) for mc in micro_chunks)))
            st_pur = st_cvr = st_top = st_c650 = 0.0

            for mc_i, mc_idx in enumerate(micro_chunks):
                batch = tr_collator.collate(train_split, mc_idx)
                out = model.forward_purchase(batch)
                if global_step == 0 and mc_i == 0:
                    verify_global_softmax_outputs(out, batch["cand_valid"], atol=1e-4)
                loss_v12, lv_st = compute_v12_moe_loss(
                    out, cand_valid=batch["cand_valid"], gold_idx=batch["gold_idx"], is_trap=batch["trap"],
                    cand_is_pos=batch["cand_is_pos"], cand_raw_x37=batch.get("cand_raw_x37"),
                    cand_raw_block_a=batch.get("cand_raw_block_a"), v99t_kl_weight=0.50,
                    teacher_log_probs=batch.get("teacher_log_probs"), teacher_gate_probs=batch.get("teacher_gate_probs"),
                    is_repeat_sess=batch.get("is_repeat_sess"), macro_denom=macro_f,
                )
                y_clk_t, y_buy_t = slice_batch_labels(train_split, mc_idx, tr_y_clk, tr_y_buy, batch["cand_valid"].shape[1], batch["cand_valid"].device)
                assert y_buy_t is not None
                loss_aux, ax_st = compute_purchase_esmm_aux_loss(
                    model, out, batch["cand_valid"], batch["gold_idx"], y_clk_t, y_buy_t, macro_denom=macro_f, use_cnb_margin=False
                )
                tot_mc = loss_v12 + loss_aux
                w_mc = float(len(mc_idx)) / macro_f
                st_pur += lv_st["loss"] * w_mc
                st_cvr += ax_st["cvr_cond"] * w_mc
                if use_toprank:
                    loss_top, tp_st = compute_top_rank_surrogate_loss(
                        out, batch["cand_valid"], batch["gold_idx"], batch["cand_is_pos"], y_clk_t, macro_denom=macro_f
                    )
                    tot_mc = tot_mc + loss_top
                    st_top += tp_st["soft_mrr"] * w_mc
                tot_mc.backward()

            clk_chunks = clk_macros_flat[global_step]
            clk_macro_f = float(max(1, sum(len(cc) for cc in clk_chunks)))
            for cc_idx in clk_chunks:
                cbatch = clk_collator.collate(click_split, cc_idx)
                cout = model.forward_click_only(cbatch)
                cy_clk_t, _ = slice_batch_labels(click_split, cc_idx, clk_y_clk, None, cbatch["cand_valid"].shape[1], cbatch["cand_valid"].device)
                closs, cst = compute_click650k_esmm_loss(model, cout, cbatch["cand_valid"], cy_clk_t, macro_denom=clk_macro_f)
                closs.backward()
                st_c650 += cst["clk650_neg_cvr"] * (float(len(cc_idx)) / clk_macro_f)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            global_step += 1

            if global_step in (20, 150):
                el = max(1e-6, time.time() - t_tr0)
                rem_s = (planned_steps - global_step) * (el / global_step)
                log(f"[step {global_step}/{planned_steps}] pur={st_pur:.4f} cvr={st_cvr:.4f} smrr={st_top:.4f} c650={st_c650:.4f} ({global_step/el:.2f} step/s | ETA={format_cst_eta(rem_s)} | mem={cgroup_mem_gb()}GB)", push=True)

            hit_max = max_steps is not None and global_step >= max_steps
            if m_i == mid_m or m_i == len(macros) or hit_max:
                ev = evaluate_pairformer_on_dev5000(model, dv_collator, dev_split, compute_ci=False)
                sm = ev["slices"]
                mrr_ex = float(sm["ALL"]["mrr_exact"])
                tag = f"ep{ep}_step{global_step}"
                eval_history.append({"tag": tag, "step": global_step, "ALL": sm["ALL"], "TRAP": sm["TRAP"], "new_category": sm["new_category"], "pair_diag": ev["pair_diag"]})
                is_best = mrr_ex > best_mrr_exact
                if is_best:
                    best_mrr_exact = mrr_ex
                    best_eval = ev
                    torch.save({"state_dict": model.state_dict(), "arm": arm, "seed": seed, "step": global_step}, out_dir / "best.pt")
                    # Continuous flush of partial best to S3!
                    part_payload = {
                        "arm": arm, "seed": seed, "status": f"running_{tag}", "best_mrr_exact": best_mrr_exact,
                        "steps_run": global_step, "elapsed_sec": round(time.time() - t0, 2),
                        "tie_diag": ev["tie_diag"], "pair_diag": ev["pair_diag"], "slices": sm,
                    }
                    sync_pairformer_artifacts(artifact_root, arm_key, part_payload, out_dir, ev["flat_lp"])
                el = max(1e-6, time.time() - t_tr0)
                rem_s = (planned_steps - global_step) * (el / max(1, global_step))
                log(
                    f"[{tag}] dev5000 ALL={sm['ALL']['mrr']:.4f} ({mrr_ex:.6f}) TRAP={sm['TRAP']['mrr']:.4f} "
                    f"new_cat={sm['new_category']['mrr']:.4f} nib={sm['new_in_bought_category']['mrr']:.4f} "
                    f"rep={sm['repurchase']['mrr']:.4f} reclick={sm['reclick']['mrr']:.4f} {'*BEST*' if is_best else ''} | ETA={format_cst_eta(rem_s)}",
                    push=True,
                )
                model.train()
            if hit_max:
                stop_early = True
                break
        if stop_early:
            break

    assert best_eval is not None
    final_slices, final_recs, tie_diag = evaluate_dev5000_exact_analytical(dev_split, best_eval["flat_lp"], compute_ci=True)

    def _ci_vs(lp_path: str | None) -> tuple[float | None, list[float] | None]:
        if not lp_path or not Path(lp_path).exists():
            return None, None
        _, a_recs, _ = evaluate_dev5000_exact_analytical(dev_split, np.load(lp_path).astype(np.float32), compute_ci=False)
        pairs = [(r["user_key"], r["rr"] - a["rr"]) for r, a in zip(final_recs, a_recs)]
        return round(float(np.mean([d for _, d in pairs])), 6), paired_user_bootstrap_ci(pairs, n_boot=1000, seed=0)

    vs_v12_d, vs_v12_ci = _ci_vs(anchor_v12_lp)
    vs_e1_d, vs_e1_ci = _ci_vs(anchor_e1_lp)

    payload = {
        "arm": arm, "seed": seed, "status": "completed", "best_mrr_exact": float(final_slices["ALL"]["mrr_exact"]),
        "steps_run": global_step, "elapsed_sec": round(time.time() - t0, 2),
        "gpu_peak_mem_gb": round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3) if device == "cuda" else 0.0,
        "cgroup_mem_gb": cgroup_mem_gb(), "label_stats": label_stats, "know_stats": know_stats,
        "tie_diag": tie_diag, "pair_diag": best_eval["pair_diag"],
        "vs_v12_diff_mrr_exact": vs_v12_d, "vs_v12_ci_95": vs_v12_ci,
        "vs_e1_diff_mrr_exact": vs_e1_d, "vs_e1_ci_95": vs_e1_ci,
        "slices": final_slices, "eval_history": eval_history, "product_key_used": False, "raw_ids_used": False,
    }
    sync_pairformer_artifacts(artifact_root, arm_key, payload, out_dir, best_eval["flat_lp"])
    publish_artifact(live_log, f"{artifact_root.rstrip('/')}/{arm_key}/live.log", check=False)
    log(f"=== Finished {arm_key}: best_mrr_exact={payload['best_mrr_exact']:.6f} vs_E1={vs_e1_d} {vs_e1_ci} vs_V12={vs_v12_d} {vs_v12_ci} ===", push=True)
    return payload


def finalize_and_sync_ensembles(
    cache_dir: str, supplement_dir: str, dense_cache_dir: str, anchor_dir: str, out_root: str, artifact_root: str
) -> None:
    """Downloads all completed arm/seed dev5000_log_probs.npy from S3, builds 3-seed & cross-arm ensembles + CIs, & flushes S3."""
    _, dv_sp, _, _, _ = load_clean_shared_cache(
        cache_dir=cache_dir, dense_tier="qwen3_8b", dense_cache_dir=dense_cache_dir,
        supplement_dir=supplement_dir, use_e1=True, use_jina=False, use_w2v=False,
    )
    artifact_base = artifact_root.rstrip("/")
    out_p = Path(out_root) / "_final_ens"
    out_p.mkdir(parents=True, exist_ok=True)
    part_p = out_p / "metrics_partial.json"
    whh_config.publish_artifact(f"{artifact_base}/metrics_partial.json", str(part_p), check=True)
    meta = json.loads(part_p.read_text(encoding="utf-8"))

    # Download E1_ens3_prob & V12_ens3_logit anchors for exact paired bootstrap CIs
    e1_prob_p = Path(anchor_dir) / "e1_ens3_prob.npy"
    if not e1_prob_p.exists():
        whh_config.publish_artifact(
            whh_config.output_path("runs", "rl_v14_esmm", "E1_ens3_prob_log_probs.npy"),
            str(e1_prob_p),
            check=False,
        )
    v12_ens_p = Path(anchor_dir) / "v12_arm1b_abc_ens3_logit.npy"

    anc_recs_map: dict[str, list[dict[str, Any]]] = {}
    for tag, ap in (("v12_ens3", v12_ens_p), ("e1_ens3", e1_prob_p)):
        if ap.exists():
            _, ar, _ = evaluate_dev5000_exact_analytical(dv_sp, np.load(ap).astype(np.float32), compute_ci=False)
            anc_recs_map[tag] = ar

    def _norm_slate_lp(raw_scores: np.ndarray) -> np.ndarray:
        out_lp = np.empty_like(raw_scores, dtype=np.float32)
        ptr = dv_sp.cand_indptr
        for i in range(len(dv_sp)):
            cs, ce = int(ptr[i]), int(ptr[i + 1])
            seg = raw_scores[cs:ce].astype(np.float64)
            mx = float(seg.max())
            lse = mx + math.log(float(np.exp(seg - mx).sum()))
            out_lp[cs:ce] = (seg - lse).astype(np.float32)
        return out_lp

    arm_lps: dict[str, dict[int, np.ndarray]] = collections.defaultdict(dict)
    for k, info in list(meta.get("arms", {}).items()):
        if "_seed" not in k or str(info.get("status", "completed")) != "completed":
            continue
        a_nm, s_str = k.rsplit("_seed", 1)
        lp_loc = out_p / f"{k}_lp.npy"
        if whh_config.try_publish_artifact(f"{artifact_base}/{k}/dev5000_log_probs.npy", str(lp_loc)):
            arm_lps[a_nm][int(s_str)] = _norm_slate_lp(np.load(lp_loc).astype(np.float32))
    if "P1" in arm_lps and "P1_toprank" in arm_lps and set(arm_lps["P1"].keys()) == set(arm_lps["P1_toprank"].keys()) and len(arm_lps["P1"]) >= 2:
        comb_idx = 0
        for s_k, lp_v in sorted(arm_lps["P1"].items()):
            arm_lps["P1_plus_P1_toprank"][comb_idx] = lp_v
            comb_idx += 1
        for s_k, lp_v in sorted(arm_lps["P1_toprank"].items()):
            arm_lps["P1_plus_P1_toprank"][comb_idx] = lp_v
            comb_idx += 1
    if "P1_toprank" in arm_lps and "P3_res" in arm_lps and set(arm_lps["P1_toprank"].keys()) == set(arm_lps["P3_res"].keys()) and len(arm_lps["P3_res"]) >= 2:
        comb_idx = 0
        for a_src in ("P1_toprank", "P3_res"):
            for _, lp_v in sorted(arm_lps[a_src].items()):
                arm_lps["P1_toprank_plus_P3_res"][comb_idx] = lp_v
                comb_idx += 1
    if all(a in arm_lps and len(arm_lps[a]) == 3 for a in ("P1", "P1_toprank", "P3_res")):
        comb_idx = 0
        for a_src in ("P1", "P1_toprank", "P3_res"):
            for _, lp_v in sorted(arm_lps[a_src].items()):
                arm_lps["Pairformer_all9"][comb_idx] = lp_v
                comb_idx += 1

    ens_summaries: dict[str, Any] = {}
    best_overall_mrr = float(meta.get("best_mrr_exact_so_far", -1.0))
    best_overall_lp: np.ndarray | None = None
    best_overall_name = str(meta.get("best_arm_so_far", ""))

    for a_nm, s_dict in sorted(arm_lps.items()):
        if len(s_dict) < 2:
            continue
        seeds_sorted = sorted(s_dict.keys())
        lps = [s_dict[s] for s in seeds_sorted]
        per_seed_evals = [evaluate_dev5000_exact_analytical(dv_sp, lp, compute_ci=False)[0] for lp in lps]
        per_seed_mrrs = [ev_s["ALL"]["mrr_exact"] for ev_s in per_seed_evals]
        slice_mean_std: dict[str, Any] = {}
        for sn in ALL_SLICES:
            if all(sn in ev_s for ev_s in per_seed_evals):
                vals = [float(ev_s[sn]["mrr_exact"]) for ev_s in per_seed_evals]
                nd5s = [float(ev_s[sn]["ndcg5"]) for ev_s in per_seed_evals]
                r1s = [float(ev_s[sn]["r1"]) for ev_s in per_seed_evals]
                r3s = [float(ev_s[sn]["r3"]) for ev_s in per_seed_evals]
                slice_mean_std[sn] = {
                    "n": per_seed_evals[0][sn]["n"],
                    "mrr_exact_mean": round(float(np.mean(vals)), 6),
                    "mrr_exact_std": round(float(np.std(vals)), 6),
                    "ndcg5_mean": round(float(np.mean(nd5s)), 4),
                    "r1_mean": round(float(np.mean(r1s)), 4),
                    "r3_mean": round(float(np.mean(r3s)), 4),
                }
        logit_lp = _norm_slate_lp(np.mean(np.stack(lps, axis=0), axis=0))
        prob_lp = _norm_slate_lp(np.log(np.maximum(np.mean(np.exp(np.stack(lps, axis=0).astype(np.float64)), axis=0), 1e-12)).astype(np.float32))

        for mode_nm, ens_lp in (("logit_ens", logit_lp), ("prob_ens", prob_lp)):
            sl, recs, td = evaluate_dev5000_exact_analytical(dv_sp, ens_lp, compute_ci=True)
            key_ens = f"{a_nm}_{len(lps)}seed_{mode_nm}"
            if a_nm == "P1" and len(lps) == 3 and mode_nm == "prob_ens":
                anc_recs_map["p1_ens3"] = recs
            fn_ens = f"{key_ens}_log_probs.npy"
            np.save(out_p / fn_ens, ens_lp)
            publish_artifact(out_p / fn_ens, f"{artifact_base}/{fn_ens}", check=True)
            cis: dict[str, Any] = {}
            for tag, ar in anc_recs_map.items():
                if a_nm == "P1" and tag == "p1_ens3":
                    continue
                pairs = [(r["user_key"], r["rr"] - a["rr"]) for r, a in zip(recs, ar)]
                cis[f"vs_{tag}_diff"] = round(float(np.mean([d for _, d in pairs])), 6)
                cis[f"vs_{tag}_ci95"] = paired_user_bootstrap_ci(pairs, n_boot=1000, seed=0)
            ens_summaries[key_ens] = {
                "seeds": seeds_sorted, "per_seed_mrr_exact": per_seed_mrrs,
                "mean_seed_mrr_exact": round(float(np.mean(per_seed_mrrs)), 6),
                "std_seed_mrr_exact": round(float(np.std(per_seed_mrrs)), 6),
                "slice_mean_std": slice_mean_std,
                "ens_mrr_exact": sl["ALL"]["mrr_exact"], "tie_diag": td, **cis, "slices": sl,
                "artifact_log_probs": f"{artifact_base}/{fn_ens}",
            }
            if float(sl["ALL"]["mrr_exact"]) > best_overall_mrr:
                best_overall_mrr = float(sl["ALL"]["mrr_exact"])
                best_overall_lp = ens_lp
                best_overall_name = key_ens
            print(f"[ens] {key_ens}: mean_seed={np.mean(per_seed_mrrs):.6f} ens_mrr={sl['ALL']['mrr_exact']:.6f} {cis}", flush=True)

        # Also check cross-family blend with E1_ens3_prob if available (strictly simplex-normalized)
        if e1_prob_p.exists() and len(s_dict) >= 3:
            e1_lp = _norm_slate_lp(np.load(e1_prob_p).astype(np.float32))
            for w_p in (0.50, 0.65, 0.75):
                blend_lp = _norm_slate_lp(np.log(np.maximum(w_p * np.exp(prob_lp.astype(np.float64)) + (1.0 - w_p) * np.exp(e1_lp.astype(np.float64)), 1e-12)).astype(np.float32))
                bsl, brecs, btd = evaluate_dev5000_exact_analytical(dv_sp, blend_lp, compute_ci=True)
                bkey = f"{a_nm}_plus_E1_blend_{int(w_p*100)}"
                bfn = f"{bkey}_log_probs.npy"
                np.save(out_p / bfn, blend_lp)
                publish_artifact(out_p / bfn, f"{artifact_base}/{bfn}", check=True)
                bcis: dict[str, Any] = {}
                for tag, ar in anc_recs_map.items():
                    pairs = [(r["user_key"], r["rr"] - a["rr"]) for r, a in zip(brecs, ar)]
                    bcis[f"vs_{tag}_diff"] = round(float(np.mean([d for _, d in pairs])), 6)
                    bcis[f"vs_{tag}_ci95"] = paired_user_bootstrap_ci(pairs, n_boot=1000, seed=0)
                ens_summaries[bkey] = {"ens_mrr_exact": bsl["ALL"]["mrr_exact"], "tie_diag": btd, **bcis, "slices": bsl, "artifact_log_probs": f"{artifact_base}/{bfn}"}
                if float(bsl["ALL"]["mrr_exact"]) > best_overall_mrr:
                    best_overall_mrr = float(bsl["ALL"]["mrr_exact"])
                    best_overall_lp = blend_lp
                    best_overall_name = bkey
                print(f"[blend] {bkey}: mrr={bsl['ALL']['mrr_exact']:.6f} {bcis}", flush=True)

    meta["ensembles"] = ens_summaries
    meta["best_arm_so_far"] = best_overall_name
    meta["best_mrr_exact_so_far"] = best_overall_mrr
    meta["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    part_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(part_p, f"{artifact_base}/metrics_partial.json", check=True)
    if best_overall_lp is not None:
        top_lp_p = out_p / "dev5000_log_probs.npy"
        np.save(top_lp_p, best_overall_lp)
        publish_artifact(top_lp_p, f"{artifact_base}/dev5000_log_probs.npy", check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="P1", help="Comma-separated arms: P1, P2, P3")
    ap.add_argument("--finalize-ens", action="store_true")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--cache-dir", default="/tmp/v12_shared_cache")
    ap.add_argument("--supplement-dir", default="/tmp/v12_e1_supplement")
    ap.add_argument("--dense-cache-dir", default="/tmp/v12_qwen3_8b_cache")
    ap.add_argument("--jina-cache-dir", default="/tmp/v12_jina_cache")
    ap.add_argument("--track1-dir", default="/tmp/v12_track1_blocks")
    ap.add_argument("--click-cache-dir", default="/tmp/v12_click_cache")
    ap.add_argument("--sessions-parquet", default="/tmp/kuaisearch_raw/sessions.parquet")
    ap.add_argument("--items-parquet", default="/tmp/kuaisearch_raw/items.parquet")
    ap.add_argument("--users-jsonl", default="/tmp/kuaisearch_raw/users_train.jsonl")
    ap.add_argument("--know-cache-npz", default="/tmp/pair_know_cache_v1.npz")
    ap.add_argument("--ckpt-root", default="/tmp/v12_ckpts")
    ap.add_argument("--anchor-dir", default="/tmp/v12_anchors")
    ap.add_argument("--out-root", default="/tmp/pair_runs")
    ap.add_argument("--artifact-out-dir", default=str(whh_config.output_path("runs", "rl_v14_pairformer")))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--click-batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    if args.finalize_ens:
        finalize_and_sync_ensembles(args.cache_dir, args.supplement_dir, args.dense_cache_dir, args.anchor_dir, args.out_root, args.artifact_out_dir)
        return

    tr_sp, dv_sp, norm, banks, manifest = load_clean_shared_cache(
        cache_dir=args.cache_dir, dense_tier="qwen3_8b", dense_cache_dir=args.dense_cache_dir,
        supplement_dir=args.supplement_dir, use_e1=True, jina_cache_dir=args.jina_cache_dir,
        use_jina=True, use_jina_emb=True, use_w2v=True, track1_dir=args.track1_dir,
        use_block_a=True, use_block_b=True, use_block_c=True,
    )
    assert_strict_train_cut_w2v_manifest(manifest)
    clk_sp, ext_banks, _ = load_click_650k_and_extend_banks(args.click_cache_dir, banks)
    tr_y_clk, tr_y_buy, clk_y_clk, label_stats = build_exact_causal_labels(args.sessions_parquet, tr_sp, clk_sp, dv_sp, ext_banks)
    print(f"[init] Causal labels ready; loading catalog relations & Qwen3-8B MRL256...", flush=True)

    cat_rel = load_catalog_relations_and_specs(args.items_parquet, ext_banks.item_raw_key)
    item_qwen_mrl = np.load(Path(args.dense_cache_dir) / "item_qwen3_8b_mrl256.npy", mmap_mode="r")

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    know_pack = None
    if any(a in ("P2", "P3", "P2_res", "P3_res") for a in arms):
        know_pack = build_or_load_knowledge_profile36(
            args.know_cache_npz, args.sessions_parquet, args.users_jsonl, tr_sp, dv_sp, cat_rel,
            torch.device(device_str), artifact_cache_dir=f"{args.artifact_out_dir.rstrip('/')}/cache/pair_know_cache_v1.npz",
        )

    publish_artifact(Path(__file__).resolve(), f"{args.artifact_out_dir.rstrip('/')}/code/train_pairformer.py", check=False)
    cached_teacher_seed: int | None = None
    for seed in seeds:
        if cached_teacher_seed != seed:
            precompute_v99t_teacher_on_train(Path(args.ckpt_root) / f"seed_{seed}" / "teacher.pt", tr_sp, dv_sp, ext_banks, norm, device=device_str, verify_anchors=True)
            cached_teacher_seed = seed
        pt_ckpt = str(Path(args.ckpt_root) / f"seed_{seed}" / "pretrained_trunk_ep2.pt")
        anc_v12 = str(Path(args.anchor_dir) / f"v12_arm1b_abc_s{seed}.npy")
        anc_e1 = str(Path(args.anchor_dir) / f"e1_s{seed}.npy")
        for arm in arms:
            run_arm(
                arm=arm, seed=seed, train_split=tr_sp, click_split=clk_sp, dev_split=dv_sp, norm=norm, ext_banks=ext_banks,
                item_qwen_mrl256=item_qwen_mrl, cat_rel=cat_rel, know_pack=know_pack,
                tr_y_clk=tr_y_clk, tr_y_buy=tr_y_buy, clk_y_clk=clk_y_clk, label_stats=label_stats,
                out_dir=Path(args.out_root) / f"{arm}_seed{seed}", artifact_root=args.artifact_out_dir,
                pretrained_trunk_ckpt=pt_ckpt, anchor_v12_lp=anc_v12, anchor_e1_lp=anc_e1,
                epochs=args.epochs, batch_size=args.batch_size, click_batch_size=args.click_batch_size,
                lr=args.lr, max_steps=args.max_steps,
            )


if __name__ == "__main__":
    main()


