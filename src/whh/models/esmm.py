#!/usr/bin/env python3
"""`USRP-Signed + ESMM`: entire-space factorization P(buy|imp) = P(click|imp) * P(buy|click)
on KuaiSearch (STRICTLY locked dev5000 ONLY; train_138k + click_650k < TRAIN_CUT = 1,546,477; ZERO product_key).

Arms:
  E0: Exact V12 v12_arm1b_abc baseline reproduction (~0.3804 seed0 / ~0.3814 3-seed)
  E1: Explicit CTR + Post-Click CVR Factorization jointly trained on 138k purchase + 650k click-only sessions
  E2: E1 + Same-Session Clicked-Not-Bought Hard-Negative Margin Loss (clickbait-inversion-weighted CVR + buy margin)
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F


from whh.models.components.listwise_core import (
    TRAIN_CUT,
    assert_permitted_parquet_columns,
    assert_strict_train_cut_w2v_manifest,
    format_cst_eta,
    publish_artifact,
    verify_artifact_nonempty,
)
from whh.models.components.listwise_core.collator import V12ChampionGPUCollator
from whh.models.components.listwise_core.data import CleanCatalogBanks, CleanCSRSplit, CleanNormStats, load_clean_shared_cache
from whh.models.components.listwise_core.evaluation import (
    make_unbiased_macro_batches,
    pack_sorted_indices_capped,
    precompute_v99t_teacher_on_train,
    set_global_seed,
    verify_global_softmax_outputs,
)
from whh.models.components.listwise_core.forward import forward_shared_trunk_impl
from whh.models.components.listwise_core.loss import compute_v12_moe_loss
from whh.models.components.listwise_core.metrics import ALL_SLICES, cgroup_mem_gb, paired_user_bootstrap_ci
from whh.models.components.listwise_core.models import (
    V12ChampionMoE,
    build_v12_config,
    masked_argmax_2d,
    masked_max_2d,
    masked_mean_2d,
    masked_mean_3d,
    masked_min_2d,
    safe_masked_attention,
)
from whh import config as whh_config

CLS_ID_TO_NAME = {
    0: "repurchase",
    1: "reclick",
    2: "new_in_bought_category",
    3: "new_in_clicked_category",
    4: "new_category",
    5: "no_history",
}


def load_click_650k_and_extend_banks(
    click_cache_dir: str | Path, banks: CleanCatalogBanks
) -> tuple[CleanCSRSplit, CleanCatalogBanks, dict[str, Any]]:
    kp = Path(click_cache_dir)
    manifest = json.loads((kp / "click_cache_manifest.json").read_text(encoding="utf-8"))
    hl = manifest.get("hard_locks", {})
    assert hl.get("test_19790_touched") is False and hl.get("dev_holdout_15738_touched") is False
    assert hl.get("product_key_used") is False and int(hl.get("max_click_time_index", 10**9)) < TRAIN_CUT

    sids = np.load(kp / "session_ids.npy")
    cls_ids = np.load(kp / "cls_id.npy")
    n = len(sids)
    click_split = CleanCSRSplit(
        name="click_650k",
        session_ids=sids,
        user_keys=[""] * n,
        cls_list=[CLS_ID_TO_NAME[int(c)] for c in cls_ids.tolist()],
        trap=np.load(kp / "trap.npy"),
        gold_idx=np.load(kp / "gold_idx.npy"),
        mp_rk=np.ones(n, dtype=np.int32),
        pb_rk=np.ones(n, dtype=np.int32),
        query_bank_idx=np.load(kp / "query_bank_idx.npy"),
        query_cat_id=np.zeros(n, dtype=np.int32),
        hist_indptr=np.load(kp / "hist_indptr.npy"),
        hist_local_item=np.load(kp / "hist_local_item.npy", mmap_mode="r"),
        hist_query_idx=np.load(kp / "hist_query_idx.npy", mmap_mode="r"),
        hist_type_id=np.load(kp / "hist_type_id.npy", mmap_mode="r"),
        hist_recency=np.load(kp / "hist_recency.npy", mmap_mode="r"),
        cand_indptr=np.load(kp / "cand_indptr.npy"),
        cand_local_item=np.load(kp / "cand_local_item.npy", mmap_mode="r"),
        cand_is_pos=np.load(kp / "cand_is_pos.npy", mmap_mode="r"),
        cand_bp=np.load(kp / "cand_bp.npy", mmap_mode="r"),
        cand_x37=np.load(kp / "cand_x37.npy", mmap_mode="r"),
        cand_feat_id=None,
        cand_feat_w2v8=np.load(kp / "cand_feat_w2v8.npy", mmap_mode="r"),
        cand_feat_dense7=np.load(kp / "cand_feat_dense7.npy", mmap_mode="r"),
        sess_persona12=np.load(kp / "sess_persona12.npy").astype(np.float32),
        has_jina=False,
        is_repeat_sess=np.isin(cls_ids, [0, 1]),
    )
    d_irk = np.load(kp / "delta_item_raw_key.npy")
    ext_irk = np.concatenate([banks.item_raw_key, d_irk]) if len(d_irk) > 0 else banks.item_raw_key
    d_iw = np.load(kp / "delta_item_w2v.npy")
    ext_iw = np.concatenate([banks.item_w2v, d_iw], axis=0) if (banks.item_w2v is not None and len(d_iw) > 0) else banks.item_w2v
    d_qw = np.load(kp / "delta_query_w2v.npy")
    ext_qw = np.concatenate([banks.query_w2v, d_qw], axis=0) if (banks.query_w2v is not None and len(d_qw) > 0) else banks.query_w2v
    ext_banks = CleanCatalogBanks(
        vocab_sizes=banks.vocab_sizes, item_raw_key=ext_irk, dense_tier=banks.dense_tier, item_w2v=ext_iw, query_w2v=ext_qw
    )
    return click_split, ext_banks, manifest


def build_exact_causal_labels(
    sessions_parquet_path: str | Path,
    train_split: CleanCSRSplit,
    click_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    ext_banks: CleanCatalogBanks,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Matches sessions.parquet (< TRAIN_CUT, part=='train') by session_id & item_raw_key."""
    cols = assert_permitted_parquet_columns(
        sessions_parquet_path, ["session_id", "time_index", "part", "clicked", "purchased"]
    )
    dev_sids = set(int(s) for s in dev_split.session_ids.tolist())
    tr_sid_to_i = {int(s): i for i, s in enumerate(train_split.session_ids.tolist())}
    clk_sid_to_i = {int(s): i for i, s in enumerate(click_split.session_ids.tolist())}
    assert not (dev_sids & set(tr_sid_to_i)) and not (dev_sids & set(clk_sid_to_i))

    tr_c_tot = int(train_split.cand_indptr[-1])
    tr_y_buy = np.asarray(train_split.cand_is_pos, dtype=np.bool_).copy()
    for i in range(len(train_split)):
        tr_y_buy[int(train_split.cand_indptr[i]) + int(train_split.gold_idx[i])] = True
    tr_y_clk = tr_y_buy.copy()
    clk_y_clk = np.asarray(click_split.cand_is_pos, dtype=np.bool_).copy()

    tr_matched = clk_matched = max_ti_seen = 0
    pf = pq.ParquetFile(str(sessions_parquet_path))
    for rb in pf.iter_batches(batch_size=500_000, columns=cols):
        for s_r, t_r, p_r, ck_r, pr_r in zip(
            rb.column("session_id").to_pylist(),
            rb.column("time_index").to_pylist(),
            rb.column("part").to_pylist(),
            rb.column("clicked").to_pylist(),
            rb.column("purchased").to_pylist(),
        ):
            ti = int(t_r)
            if p_r != "train" or ti >= TRAIN_CUT:
                continue
            si = int(s_r)
            if si in tr_sid_to_i:
                i = tr_sid_to_i[si]
                max_ti_seen = max(max_ti_seen, ti)
                tr_matched += 1
                cs, ce = int(train_split.cand_indptr[i]), int(train_split.cand_indptr[i + 1])
                irks = ext_banks.item_raw_key[train_split.cand_local_item[cs:ce]]
                if pr_r:
                    tr_y_buy[cs:ce] |= np.isin(irks, [int(x) for x in pr_r])
                if ck_r:
                    tr_y_clk[cs:ce] |= np.isin(irks, [int(x) for x in ck_r])
                tr_y_clk[cs:ce] |= tr_y_buy[cs:ce]
            elif si in clk_sid_to_i:
                i = clk_sid_to_i[si]
                max_ti_seen = max(max_ti_seen, ti)
                clk_matched += 1
                if ck_r:
                    cs, ce = int(click_split.cand_indptr[i]), int(click_split.cand_indptr[i + 1])
                    irks = ext_banks.item_raw_key[click_split.cand_local_item[cs:ce]]
                    clk_y_clk[cs:ce] |= np.isin(irks, [int(x) for x in ck_r])

    assert tr_matched == len(train_split), f"Expected all {len(train_split)} train sessions matched, got {tr_matched}"
    assert clk_matched == len(click_split), f"Expected all {len(click_split)} click sessions matched, got {clk_matched}"
    assert max_ti_seen < TRAIN_CUT

    tr_y_cnb = tr_y_clk & (~tr_y_buy)
    n_ge2_clk = 0
    for i in range(len(train_split)):
        cs, ce = int(train_split.cand_indptr[i]), int(train_split.cand_indptr[i + 1])
        if int(tr_y_clk[cs:ce].sum()) >= 2 and bool(tr_y_cnb[cs:ce].any()):
            n_ge2_clk += 1

    stats = {
        "train_138k_sessions": len(train_split),
        "train_138k_cands": tr_c_tot,
        "train_138k_clicked_or_bought": int(tr_y_clk.sum()),
        "train_138k_bought": int(tr_y_buy.sum()),
        "train_138k_clicked_not_bought": int(tr_y_cnb.sum()),
        "train_138k_sessions_ge2_clk_with_cnb": n_ge2_clk,
        "click_650k_sessions": len(click_split),
        "click_650k_cands": int(click_split.cand_indptr[-1]),
        "click_650k_clicked_neg_cvr": int(clk_y_clk.sum()),
        "max_time_index_verified": max_ti_seen,
        "train_cut": TRAIN_CUT,
        "product_key_used": False,
    }
    return tr_y_clk, tr_y_buy, clk_y_clk, stats


def evaluate_dev5000_exact_analytical(
    dev_split: CleanCSRSplit, flat_scores: np.ndarray, compute_ci: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Float32 exact analytical uniform tie-breaking evaluation + <1% tie gate + gold shuffle check."""
    sc_all = np.asarray(flat_scores, dtype=np.float32)
    assert sc_all.dtype == np.float32 and np.all(np.isfinite(sc_all))
    ptr, gold = dev_split.cand_indptr, dev_split.gold_idx
    n_sess = len(dev_split)
    assert n_sess == 5000

    records: list[dict[str, Any]] = []
    n_tied = 0
    for i in range(n_sess):
        cs, ce = int(ptr[i]), int(ptr[i + 1])
        seg = sc_all[cs:ce].astype(np.float64)
        g = int(gold[i])
        gs = float(seg[g])
        gt = int(np.sum(seg > gs))
        ties = int(np.sum(seg == gs))
        if ties > 1:
            n_tied += 1
        tr = np.arange(gt + 1, gt + ties + 1, dtype=np.float64)
        records.append(
            {
                "session_id": int(dev_split.session_ids[i]),
                "user_key": str(dev_split.user_keys[i]),
                "cls": str(dev_split.cls_list[i]),
                "trap": bool(dev_split.trap[i]),
                "fpr": 1 + gt,
                "ties": ties,
                "rr": float(np.mean(1.0 / tr)),
                "rr_fpr": 1.0 / float(1 + gt),
                "ndcg5": float(np.mean(np.where(tr <= 5, 1.0 / np.log2(tr + 1.0), 0.0))),
                "ndcg10": float(np.mean(np.where(tr <= 10, 1.0 / np.log2(tr + 1.0), 0.0))),
                "r1": float(np.mean(tr <= 1)),
                "r3": float(np.mean(tr <= 3)),
                "r5": float(np.mean(tr <= 5)),
                "r10": float(np.mean(tr <= 10)),
                "mp_rr": 1.0 / float(dev_split.mp_rk[i]),
                "pb_rr": 1.0 / float(dev_split.pb_rk[i]),
            }
        )
    tie_rate = float(n_tied) / float(n_sess)
    assert tie_rate < 0.01, f"Tie-rate gate violation: {tie_rate:.4f} >= 0.01"

    slices: dict[str, Any] = {}
    for sn in ALL_SLICES:
        ps = records if sn == "ALL" else ([r for r in records if r["trap"]] if sn == "TRAP" else [r for r in records if r["cls"] == sn])
        if not ps:
            continue
        rrs = np.array([r["rr"] for r in ps], dtype=np.float64)
        mp_rrs = np.array([r["mp_rr"] for r in ps], dtype=np.float64)
        pb_rrs = np.array([r["pb_rr"] for r in ps], dtype=np.float64)
        row: dict[str, Any] = {
            "n": len(ps),
            "mrr": round(float(np.mean(rrs)), 4),
            "mrr_exact": round(float(np.mean(rrs)), 6),
            "mrr_fpr_exact": round(float(np.mean([r["rr_fpr"] for r in ps])), 6),
            "ndcg5": round(float(np.mean([r["ndcg5"] for r in ps])), 4),
            "ndcg10": round(float(np.mean([r["ndcg10"] for r in ps])), 4),
            "r1": round(float(np.mean([r["r1"] for r in ps])), 4),
            "r3": round(float(np.mean([r["r3"] for r in ps])), 4),
            "r5": round(float(np.mean([r["r5"] for r in ps])), 4),
            "r10": round(float(np.mean([r["r10"] for r in ps])), 4),
            "mem_pop_mrr": round(float(np.mean(mp_rrs)), 4),
            "pop_bm25_mrr": round(float(np.mean(pb_rrs)), 4),
        }
        row["vs_mem_pop"] = round(row["mrr"] - row["mem_pop_mrr"], 4)
        if compute_ci:
            row["mrr_ci"] = paired_user_bootstrap_ci([(r["user_key"], r["rr"]) for r in ps])
        slices[sn] = row
    assert abs(slices["ALL"]["mem_pop_mrr"] - 0.3424) < 1e-4 and abs(slices["ALL"]["pop_bm25_mrr"] - 0.3197) < 1e-4
    return slices, records, {"tie_rate": round(tie_rate, 6), "n_tied_gold": n_tied}


def slice_batch_labels(
    split: CleanCSRSplit, indices: np.ndarray, flat_clk: np.ndarray, flat_buy: np.ndarray | None, max_c: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz = len(indices)
    m_clk = np.zeros((bsz, max_c), dtype=np.bool_)
    m_buy = np.zeros((bsz, max_c), dtype=np.bool_) if flat_buy is not None else None
    for b, idx in enumerate(indices.tolist()):
        cs, ce = int(split.cand_indptr[idx]), int(split.cand_indptr[idx + 1])
        cl = ce - cs
        m_clk[b, :cl] = flat_clk[cs:ce]
        if m_buy is not None and flat_buy is not None:
            m_buy[b, :cl] = flat_buy[cs:ce]
    return torch.from_numpy(m_clk).to(device), (torch.from_numpy(m_buy).to(device) if m_buy is not None else None)


class V14ESMMModel(nn.Module):
    """V12 (v12_arm1b_abc) Backbone + Explicit Click Head P(click|imp) & Post-Click CVR Head P(buy|click,imp)."""

    def __init__(self, arm_mode: str = "E1") -> None:
        super().__init__()
        self.arm_mode = arm_mode
        self.cfg = build_v12_config("v12_arm1b_abc")
        self.base = V12ChampionMoE(self.cfg)
        if arm_mode == "E0":
            return

        d = self.cfg.d_model
        s_dim = self.base.shared_eff_dim
        b_dim = self.base.jina_total_dim + self.base.v12_cand_dim

        # Head 1: Explicit Click Head (shared across 788k + V12/Jina bypass refinement)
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

        # Head 2: Post-Click CVR Head (shared Click-Attentive Competition MLP across 788k + V12 MoE conversion branch)
        cvr_in_dim = d + s_dim + 10  # h_ctx + f_eff + [is_old, x37[:5], dense7[:3], ptr_exact]
        self.cvr_shared_proj = nn.Sequential(
            nn.LayerNorm(cvr_in_dim), nn.Linear(cvr_in_dim, 128), nn.GELU(), nn.Dropout(self.cfg.dropout), nn.Linear(128, 64), nn.GELU()
        )
        self.cvr_comp_out = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))
        self.cvr_shared_direct = nn.Linear(s_dim, 1)
        self.cvr_shared_ptr_scale = nn.Parameter(torch.tensor(0.50))
        self.raw_lambda_cvr = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.raw_tau_cvr = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.cvr_bce_bias = nn.Parameter(torch.tensor(-1.25))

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

    def forward_click_only(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        b = self.base
        st = forward_shared_trunk_impl(b, batch)
        cand_valid, cand_valid_f = st["cand_valid"], st["cand_valid_f"]
        raw_x37, is_old = st["raw_x37"], st["is_old"]
        h_ctx, f_eff = st["h_ctx_shared"], st["f_eff_shared"]
        ptr_l = st["ptr_exact_logit"] if st["ptr_exact_logit"] is not None else torch.zeros_like(batch["cand_bp"])

        clk_anc = (
            self.alpha_clk_base * batch["cand_bp"].float()
            + self.alpha_clk_dense * batch["cand_raw_dense7"][..., 1].float()
            + self.alpha_clk_w2v * batch["cand_raw_w2v8"][..., 1].float()
            + self.alpha_clk_bi * (st["s_qc_centered"] if st["s_qc_centered"] is not None else 0.0)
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
        if self.arm_mode == "E0":
            return self.base.forward_purchase(batch)

        b = self.base
        st = forward_shared_trunk_impl(b, batch)
        cand_valid, cand_valid_f = st["cand_valid"], st["cand_valid_f"]
        raw_x37, is_old, is_new, is_mixed = st["raw_x37"], st["is_old"], st["is_new"], st["is_mixed"]
        h_ctx, f_eff = st["h_ctx_shared"], st["f_eff_shared"]
        bsz, max_c = cand_valid.shape
        device = cand_valid.device
        ptr_l = st["ptr_exact_logit"] if st["ptr_exact_logit"] is not None else torch.zeros_like(batch["cand_bp"])
        has_j_row = batch.get("has_jina", torch.ones(bsz, device=device)).float()
        has_j_2d, has_j_3d = has_j_row.unsqueeze(1), has_j_row.view(bsz, 1, 1)

        v12_norm = torch.cat(
            [batch["cand_block_a_norm"].float(), batch["cand_block_b_norm"].float(), batch["cand_block_c_norm"].float()], dim=-1
        ) * cand_valid_f
        j_feat = torch.cat([batch["cand_feat_jina8_norm"].float(), b.cand_jina_proj(batch["cand_jina_emb"].float()) * cand_valid_f], dim=-1) * has_j_3d * cand_valid_f
        b_feat = torch.cat([j_feat, v12_norm], dim=-1) * cand_valid_f
        j_in = b.jina_bypass_in(torch.cat([h_ctx, b_feat], dim=-1)) * cand_valid_f
        j_tf = b.jina_bypass_tf(j_in, src_key_padding_mask=~cand_valid)
        h_pur = (h_ctx + b.jina_bypass_scale * (b.jina_bypass_out(j_in + 0.5 * j_tf) * cand_valid_f)) * cand_valid_f
        f_pur = torch.cat([f_eff, b_feat], dim=-1) * cand_valid_f

        # Head 1: Explicit Click Head P(click | imp)
        clk_anc = (
            self.alpha_clk_base * batch["cand_bp"].float()
            + self.alpha_clk_dense * batch["cand_raw_dense7"][..., 1].float()
            + self.alpha_clk_w2v * batch["cand_raw_w2v8"][..., 1].float()
            + self.alpha_clk_bi * (st["s_qc_centered"] if st["s_qc_centered"] is not None else 0.0)
            + has_j_2d * self.alpha_clk_jina * batch["cand_raw_jina8"][..., 1].float()
        )
        old_in = torch.cat([is_old.unsqueeze(-1).float(), raw_x37[..., :5]], dim=-1)
        clk_delta = (
            self.clk_shared_head(h_ctx).squeeze(-1)
            + self.clk_shared_direct(f_eff).squeeze(-1)
            + self.clk_old_mlp(old_in).squeeze(-1)
            + self.clk_ptr_scale * ptr_l
            + self.clk_pur_head(h_pur).squeeze(-1)
            + self.clk_pur_direct(b_feat).squeeze(-1)
        )
        clk_raw = clk_anc + clk_delta
        clk_logits = torch.where(cand_valid, clk_raw, torch.full_like(clk_raw, float("-inf")))
        clk_lp = torch.where(cand_valid, F.log_softmax(clk_logits, dim=-1), torch.zeros_like(clk_raw))
        p_clk_det = torch.where(cand_valid, torch.exp(clk_lp).detach(), torch.zeros_like(clk_raw))

        # Head 2: Post-Click CVR Head P(buy | click, imp)
        cvr_in = torch.cat([h_ctx, f_eff, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float(), ptr_l.unsqueeze(-1)], dim=-1) * cand_valid_f
        z_cvr = self.cvr_shared_proj(cvr_in) * cand_valid_f
        c_comp = torch.bmm(p_clk_det.unsqueeze(1), z_cvr).squeeze(1)
        cvr_shared = self.cvr_comp_out(torch.cat([z_cvr, z_cvr - c_comp.unsqueeze(1)], dim=-1)).squeeze(-1) + self.cvr_shared_direct(f_eff).squeeze(-1)

        exp_delta = b.exp_head(h_pur).squeeze(-1) + b.exp_direct(f_pur).squeeze(-1) + cvr_shared
        rep_delta = b.rep_head(h_pur).squeeze(-1) + b.rep_direct(f_pur).squeeze(-1) + ptr_l
        res_in = torch.cat([v12_norm, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float()], dim=-1) * cand_valid_f
        res_out = b.v12_res_scale * b.v12_res_mlp(res_in)
        exp_delta = exp_delta + res_out[..., 0]
        rep_delta = rep_delta + res_out[..., 1]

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

        b_idx = torch.arange(bsz, device=device)
        hn = b.gate_emb(h_pur[b_idx, masked_argmax_2d(tot_exp_l, is_new)])
        ho = b.gate_emb(h_pur[b_idx, masked_argmax_2d(tot_rep_l, is_old)])
        gl = b.gate_net(torch.cat([torch.stack(gsc_list, dim=-1), hn, ho, hn - ho, st["gate_seq_ctx"], batch["sess_persona12_norm"].float(), e1_trip], dim=-1)).squeeze(-1)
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
            "logits": logits,
            "raw_logits_valid": torch.where(cand_valid, raw_buy, torch.zeros_like(raw_buy)),
            "log_probs": log_probs,
            "finite_log_probs": finite_lp,
            "probs": probs,
            "gate_logit": gl,
            "p_repeat_gate": p_repeat_gate,
            "is_mixed": is_mixed,
            "is_old": is_old,
            "is_new": is_new,
            "sem_qc_z": sem_z * cand_valid.float(),
            "exp_delta": torch.where(cand_valid, exp_delta, torch.zeros_like(exp_delta)),
            "clk_raw": torch.where(cand_valid, clk_raw, torch.zeros_like(clk_raw)),
            "clk_lp": clk_lp,
            "cvr_raw": torch.where(cand_valid, cvr_raw, torch.zeros_like(cvr_raw)),
            "esmm_direct_lp": esmm_lp,
        }


def esmm_ctcvr_bce(z_clk: torch.Tensor, z_cvr: torch.Tensor, y_buy_f: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    log_p = F.logsigmoid(z_clk) + F.logsigmoid(z_cvr)
    neg_nll = -torch.log1p(-torch.exp(log_p).clamp(max=1.0 - 1e-6))
    nll = torch.where(y_buy_f > 0.5, -log_p, neg_nll)
    vf = valid.float()
    return (nll * vf).sum() / vf.sum().clamp(min=1.0)


def compute_purchase_esmm_aux_loss(
    model: V14ESMMModel,
    out: dict[str, torch.Tensor],
    cand_valid: torch.Tensor,
    gold_idx: torch.Tensor,
    y_clk: torch.Tensor,
    y_buy: torch.Tensor,
    macro_denom: float,
    use_cnb_margin: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    bsz = cand_valid.shape[0]
    b_idx = torch.arange(bsz, device=cand_valid.device)
    y_clk_v = (y_clk & cand_valid).clone()
    y_buy_v = (y_buy & cand_valid).clone()
    y_buy_v[b_idx, gold_idx] = True
    y_clk_v |= y_buy_v
    y_cnb_v = y_clk_v & (~y_buy_v)

    clk_raw, clk_lp, cvr_raw, buy_raw = out["clk_raw"], out["clk_lp"], out["cvr_raw"], out["raw_logits_valid"]
    z_clk_bce = clk_raw + model.clk_bce_bias
    z_cvr_bce = model.tau_cvr() * cvr_raw + model.cvr_bce_bias

    # 1. Click Head listwise multi-positive CE + pointwise BCE
    y_clk_f = y_clk_v.float()
    clk_list = (-(clk_lp * y_clk_f).sum(dim=1) / y_clk_f.sum(dim=1).clamp(min=1.0)).sum() / macro_denom
    vf = cand_valid.float()
    clk_bce = ((F.binary_cross_entropy_with_logits(z_clk_bce, y_clk_f, reduction="none") * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)).sum() / macro_denom

    # 2. Within-session Post-Click Conditional Listwise Softmax on sessions with >=2 clicks & >=1 CNB
    has_cnb = y_cnb_v.any(dim=1) & (y_clk_v.sum(dim=1) >= 2)
    cvr_cond = clk_list.new_zeros(())
    if bool(has_cnb.any()):
        safe_clk_m = torch.where(has_cnb.unsqueeze(1), y_clk_v, cand_valid)
        cvr_on_clk_lp = F.log_softmax(torch.where(safe_clk_m, cvr_raw, torch.full_like(cvr_raw, float("-inf"))), dim=-1)
        y_buy_f = y_buy_v.float()
        per_row_cond = -(torch.where(safe_clk_m, cvr_on_clk_lp, torch.zeros_like(cvr_raw)) * y_buy_f).sum(dim=1) / y_buy_f.sum(dim=1).clamp(min=1.0)
        cvr_cond = (per_row_cond * has_cnb.float()).sum() / macro_denom

    # 3. Post-click CVR BCE strictly on clicked items + entire-space CTCVR BCE
    cvr_bce_mat = F.binary_cross_entropy_with_logits(z_cvr_bce, y_buy_v.float(), reduction="none") * y_clk_f
    cvr_bce = (cvr_bce_mat.sum(dim=1) / y_clk_f.sum(dim=1).clamp(min=1.0)).sum() / macro_denom
    ctcvr_loss = esmm_ctcvr_bce(z_clk_bce, z_cvr_bce, y_buy_v.float(), cand_valid) * (float(bsz) / macro_denom)

    # 4. Arm E2: Same-Session Clicked-Not-Bought Hard-Negative Margin Loss (on raw_buy + clickbait-weighted cvr_raw)
    cnb_loss = clk_list.new_zeros(())
    if use_cnb_margin and bool(y_cnb_v.any()):
        act = y_cnb_v.any(dim=1)
        gold_buy = buy_raw[b_idx, gold_idx].unsqueeze(1)
        gold_cvr = cvr_raw[b_idx, gold_idx].unsqueeze(1)
        gold_clk = clk_raw[b_idx, gold_idx].unsqueeze(1)
        w_inv = 1.0 + (clk_raw - gold_clk).clamp(0.0, 1.5).detach()

        h_buy = torch.where(y_cnb_v, F.softplus(2.0 * (0.40 - (gold_buy - buy_raw))) / 2.0, torch.zeros_like(buy_raw))
        h_cvr = torch.where(y_cnb_v, w_inv * F.softplus(2.0 * (0.45 - (gold_cvr - cvr_raw))) / 2.0, torch.zeros_like(cvr_raw))
        row_buy = 0.70 * masked_max_2d(h_buy, y_cnb_v) + 0.30 * masked_mean_2d(h_buy, y_cnb_v)
        row_cvr = 0.70 * masked_max_2d(h_cvr, y_cnb_v) + 0.30 * masked_mean_2d(h_cvr, y_cnb_v)
        cnb_loss = ((0.32 * row_buy + 0.24 * row_cvr) * act.float()).sum() / macro_denom

    tot_aux = 0.20 * clk_list + 0.12 * clk_bce + 0.35 * cvr_cond + 0.22 * cvr_bce + 0.12 * ctcvr_loss + cnb_loss
    sc = macro_denom / float(max(1, bsz))
    return tot_aux, {
        "clk_list": float((clk_list * sc).detach().item()),
        "cvr_cond": float((cvr_cond * sc).detach().item()),
        "cvr_bce": float((cvr_bce * sc).detach().item()),
        "cnb_margin": float((cnb_loss * sc).detach().item()),
    }


def compute_click650k_esmm_loss(
    model: V14ESMMModel, out: dict[str, torch.Tensor], cand_valid: torch.Tensor, y_clk: torch.Tensor, macro_denom: float
) -> tuple[torch.Tensor, dict[str, float]]:
    bsz = cand_valid.shape[0]
    y_clk_v = y_clk & cand_valid
    y_clk_f = y_clk_v.float()
    has_clk = y_clk_v.any(dim=1).float()
    vf = cand_valid.float()

    z_clk_bce = out["clk_raw"] + model.clk_bce_bias
    z_cvr_bce = model.tau_cvr() * out["cvr_raw"] + model.cvr_bce_bias

    clk_list = ((-(out["clk_lp"] * y_clk_f).sum(dim=1) / y_clk_f.sum(dim=1).clamp(min=1.0)) * has_clk).sum() / macro_denom
    clk_bce = ((F.binary_cross_entropy_with_logits(z_clk_bce, y_clk_f, reduction="none") * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)).sum() / macro_denom
    # Clicked items in click-only sessions have y_buy_given_click == 0 explicitly!
    neg_cvr_mat = F.binary_cross_entropy_with_logits(z_cvr_bce, torch.zeros_like(z_cvr_bce), reduction="none") * y_clk_f
    neg_cvr = ((neg_cvr_mat.sum(dim=1) / y_clk_f.sum(dim=1).clamp(min=1.0)) * has_clk).sum() / macro_denom
    ctcvr_neg = esmm_ctcvr_bce(z_clk_bce, z_cvr_bce, torch.zeros_like(z_cvr_bce), cand_valid) * (float(bsz) / macro_denom)

    tot_clk = 0.22 * clk_list + 0.12 * clk_bce + 0.18 * neg_cvr + 0.08 * ctcvr_neg
    sc = macro_denom / float(max(1, bsz))
    return tot_clk, {"clk650_ce": float((clk_list * sc).detach().item()), "clk650_neg_cvr": float((neg_cvr * sc).detach().item())}


@torch.inference_mode()
def evaluate_esmm_on_dev5000(
    model: V14ESMMModel, collator: V12ChampionGPUCollator, dev_split: CleanCSRSplit, compute_ci: bool = False
) -> dict[str, Any]:
    model.eval()
    n, c_tot = len(dev_split), int(dev_split.cand_indptr[-1])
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
        if model.arm_mode != "E0":
            ck_np = out["clk_raw"].detach().cpu().numpy().astype(np.float32)
            cv_np = out["cvr_raw"].detach().cpu().numpy().astype(np.float32)
            es_np = out["esmm_direct_lp"].detach().cpu().numpy().astype(np.float32)
        for b_loc, row_i in enumerate(idx.tolist()):
            cs, ce = int(dev_split.cand_indptr[row_i]), int(dev_split.cand_indptr[row_i + 1])
            cl = ce - cs
            flat_buy_lp[cs:ce] = lp_np[b_loc, :cl]
            if model.arm_mode != "E0":
                flat_clk_raw[cs:ce] = ck_np[b_loc, :cl]
                flat_cvr_raw[cs:ce] = cv_np[b_loc, :cl]
                flat_esmm_lp[cs:ce] = es_np[b_loc, :cl]

    slices, records, tie_diag = evaluate_dev5000_exact_analytical(dev_split, flat_buy_lp, compute_ci=compute_ci)
    sub_diag: dict[str, Any] = {}
    if model.arm_mode != "E0":
        sm_clk, _, _ = evaluate_dev5000_exact_analytical(dev_split, flat_clk_raw, compute_ci=False)
        sm_cvr, _, _ = evaluate_dev5000_exact_analytical(dev_split, flat_cvr_raw, compute_ci=False)
        sm_esmm, _, _ = evaluate_dev5000_exact_analytical(dev_split, flat_esmm_lp, compute_ci=False)
        sub_diag = {
            "lambda_cvr": round(float(model.lambda_cvr().item()), 4),
            "tau_cvr": round(float(model.tau_cvr().item()), 4),
            "click_head_only_mrr_exact": sm_clk["ALL"]["mrr_exact"],
            "cvr_head_only_mrr_exact": sm_cvr["ALL"]["mrr_exact"],
            "direct_logsigmoid_esmm_mrr_exact": sm_esmm["ALL"]["mrr_exact"],
            "direct_logsigmoid_esmm_trap_mrr_exact": sm_esmm["TRAP"]["mrr_exact"],
        }
        for lam_g in (0.6, 0.8, 1.0, 1.25, 1.5):
            comb = (flat_clk_raw + np.float32(lam_g) * flat_cvr_raw).astype(np.float32)
            sm_g, _, _ = evaluate_dev5000_exact_analytical(dev_split, comb, compute_ci=False)
            sub_diag[f"lam_{lam_g:.2f}_mrr_exact"] = sm_g["ALL"]["mrr_exact"]

    return {"slices": slices, "records": records, "flat_lp": flat_buy_lp, "tie_diag": tie_diag, "esmm_diag": sub_diag}


def build_esmm_optimizer(model: V14ESMMModel, lr: float = 1e-3, lr_trunk_mult: float = 0.35, weight_decay: float = 1e-2) -> torch.optim.AdamW:
    trunk_set = {f"base.{k}" for k in model.base.shared_trunk_parameter_names()}
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {(True, True): [], (True, False): [], (False, True): [], (False, False): []}
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_tr = nm in trunk_set
        is_dec = not (p.ndim < 2 or nm.endswith(".bias") or "norm" in nm.lower() or "bce_bias" in nm or "raw_lambda" in nm or "raw_tau" in nm)
        groups[(is_tr, is_dec)].append(p)
    pgs = []
    for (is_tr, is_dec), ps in groups.items():
        if ps:
            glr = lr * (lr_trunk_mult if is_tr else 1.0)
            pgs.append({"params": ps, "lr": glr, "peak_lr": glr, "is_trunk": is_tr, "weight_decay": weight_decay if is_dec else 0.0})
    return torch.optim.AdamW(pgs)


def sync_metrics_partial(artifact_root: str, arm_key: str, arm_payload: dict[str, Any], out_dir: Path, best_lp: np.ndarray) -> None:
    artifact_base = artifact_root.rstrip("/")
    arm_artifact_dir = f"{artifact_base}/{arm_key}"
    lp_p = out_dir / "dev5000_log_probs.npy"
    mt_p = out_dir / "dev5000_metrics.json"
    np.save(lp_p, best_lp.astype(np.float32))
    mt_p.write_text(json.dumps(arm_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(lp_p, f"{arm_artifact_dir}/dev5000_log_probs.npy", check=True)
    publish_artifact(mt_p, f"{arm_artifact_dir}/dev5000_metrics.json", check=True)

    # Read-merge-write top-level metrics_partial.json and top-level best dev5000_log_probs.npy
    part_local = out_dir / "_merged_metrics_partial.json"
    existing: dict[str, Any] = {"experiment": "rl_v14_esmm", "eval_split": "dev5000_only", "product_key_used": False, "arms": {}}
    fetched = whh_config.try_publish_artifact(f"{artifact_base}/metrics_partial.json", str(part_local))
    if fetched and part_local.exists():
        try:
            existing = json.loads(part_local.read_text(encoding="utf-8"))
        except Exception:
            pass
    existing.setdefault("arms", {})[arm_key] = {
        "arm": arm_payload["arm"],
        "seed": arm_payload["seed"],
        "best_mrr_exact": arm_payload["best_mrr_exact"],
        "ALL": arm_payload["slices"]["ALL"],
        "TRAP": arm_payload["slices"].get("TRAP", {}),
        "new_category": arm_payload["slices"].get("new_category", {}),
        "repurchase": arm_payload["slices"].get("repurchase", {}),
        "reclick": arm_payload["slices"].get("reclick", {}),
        "no_history": arm_payload["slices"].get("no_history", {}),
        "tie_diag": arm_payload["tie_diag"],
        "esmm_diag": arm_payload["esmm_diag"],
        "vs_v12_s0_diff_mrr_exact": arm_payload.get("vs_v12_s0_diff_mrr_exact"),
        "vs_v12_s0_ci_95": arm_payload.get("vs_v12_s0_ci_95"),
        "elapsed_sec": arm_payload["elapsed_sec"],
        "artifact_log_probs": f"{arm_artifact_dir}/dev5000_log_probs.npy",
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
    arm: str,
    seed: int,
    train_split: CleanCSRSplit,
    click_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    norm: CleanNormStats,
    ext_banks: CleanCatalogBanks,
    tr_y_clk: np.ndarray,
    tr_y_buy: np.ndarray,
    clk_y_clk: np.ndarray,
    label_stats: dict[str, Any],
    out_dir: Path,
    artifact_root: str,
    pretrained_trunk_ckpt: str,
    anchor_v12_lp_path: str | None = None,
    epochs: int = 5,
    batch_size: int = 512,
    click_batch_size: int = 512,
    lr: float = 1e-3,
    max_steps: int | None = None,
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

    def log(msg: str, push: bool = False) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(live_log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push:
            publish_artifact(live_log, f"{artifact_root.rstrip('/')}/{arm}_seed{seed}/live.log", check=False)

    set_global_seed(seed)
    model = V14ESMMModel(arm_mode=arm).to(device)
    n_tr_loaded = model.load_pretrained_v12_trunk(pretrained_trunk_ckpt, device=device)
    pur_collator = V12ChampionGPUCollator(
        banks=ext_banks, norm=norm, use_w2v=True, use_e1=True, use_jina=True, use_jina_emb=True,
        use_block_a=True, use_block_b=True, use_block_c=True, device=device,
    )
    clk_collator = V12ChampionGPUCollator(
        banks=ext_banks, norm=norm, use_w2v=True, use_e1=True, use_jina=False, use_jina_emb=False,
        use_block_a=False, use_block_b=False, use_block_c=False, device=device,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"=== Starting Arm={arm} seed={seed} params={n_params:,} trunk_loaded={n_tr_loaded} pur={len(train_split):,} clk={len(click_split):,} ===", push=True)

    pur_macros = [make_unbiased_macro_batches(train_split, macro_batch_size=batch_size, seed=seed * 100 + ep) for ep in range(1, epochs + 1)]
    total_steps = sum(len(m) for m in pur_macros)
    planned_steps = min(max_steps, total_steps) if max_steps is not None else total_steps
    warmup_steps = min(90, max(4, planned_steps // 14))
    optimizer = build_esmm_optimizer(model, lr=lr, lr_trunk_mult=0.35)

    clk_macros_flat: list[list[np.ndarray]] = []
    if arm in ("E1", "E2"):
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
            if global_step < warmup_steps:
                mult = float(global_step + 1) / float(warmup_steps)
            else:
                prog = float(global_step - warmup_steps) / float(max(1, planned_steps - warmup_steps))
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                tr_ramp = min(1.0, (global_step + 1) / 60.0) if pg.get("is_trunk") else 1.0
                pg["lr"] = pg["peak_lr"] * mult * tr_ramp

            optimizer.zero_grad(set_to_none=True)
            macro_f = float(max(1, sum(len(mc) for mc in micro_chunks)))
            st_pur = st_cvr = st_cnb = st_c650 = 0.0

            for mc_i, mc_idx in enumerate(micro_chunks):
                batch = pur_collator.collate(train_split, mc_idx)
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
                tot_mc = loss_v12
                w_mc = float(len(mc_idx)) / macro_f
                st_pur += lv_st["loss"] * w_mc
                if arm in ("E1", "E2"):
                    y_clk_t, y_buy_t = slice_batch_labels(train_split, mc_idx, tr_y_clk, tr_y_buy, batch["cand_valid"].shape[1], batch["cand_valid"].device)
                    assert y_buy_t is not None
                    loss_aux, ax_st = compute_purchase_esmm_aux_loss(
                        model, out, batch["cand_valid"], batch["gold_idx"], y_clk_t, y_buy_t, macro_denom=macro_f, use_cnb_margin=(arm == "E2")
                    )
                    tot_mc = tot_mc + loss_aux
                    st_cvr += ax_st["cvr_cond"] * w_mc
                    st_cnb += ax_st["cnb_margin"] * w_mc
                tot_mc.backward()

            if arm in ("E1", "E2"):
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
                log(
                    f"[step {global_step}/{planned_steps}] pur={st_pur:.4f} cvr_cond={st_cvr:.4f} cnb={st_cnb:.4f} "
                    f"c650_negcvr={st_c650:.4f} ({global_step/el:.2f} step/s | ETA={format_cst_eta(rem_s)} | mem={cgroup_mem_gb()}GB)",
                    push=True,
                )

            hit_max = max_steps is not None and global_step >= max_steps
            if m_i == mid_m or m_i == len(macros) or hit_max:
                ev = evaluate_esmm_on_dev5000(model, pur_collator, dev_split, compute_ci=False)
                sm = ev["slices"]
                mrr_ex = float(sm["ALL"]["mrr_exact"])
                tag = f"ep{ep}_step{global_step}"
                eval_history.append({"tag": tag, "step": global_step, "ALL": sm["ALL"], "TRAP": sm["TRAP"], "new_category": sm["new_category"], "esmm_diag": ev["esmm_diag"]})
                is_best = mrr_ex > best_mrr_exact
                if is_best:
                    best_mrr_exact = mrr_ex
                    best_eval = ev
                    torch.save({"state_dict": model.state_dict(), "arm": arm, "seed": seed, "step": global_step}, out_dir / "best.pt")
                el = max(1e-6, time.time() - t_tr0)
                rem_s = (planned_steps - global_step) * (el / max(1, global_step))
                log(
                    f"[{tag}] dev5000 ALL={sm['ALL']['mrr']:.4f} ({mrr_ex:.6f}) TRAP={sm['TRAP']['mrr']:.4f} "
                    f"new_cat={sm['new_category']['mrr']:.4f} rep={sm['repurchase']['mrr']:.4f} reclick={sm['reclick']['mrr']:.4f} "
                    f"diag={ev['esmm_diag']} {'*BEST*' if is_best else ''} | ETA={format_cst_eta(rem_s)}",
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
    vs_v12_diff = None
    vs_v12_ci = None
    if anchor_v12_lp_path and Path(anchor_v12_lp_path).exists():
        _, anc_recs, _ = evaluate_dev5000_exact_analytical(dev_split, np.load(anchor_v12_lp_path).astype(np.float32), compute_ci=False)
        pairs = [(r["user_key"], r["rr"] - a["rr"]) for r, a in zip(final_recs, anc_recs)]
        vs_v12_diff = round(float(np.mean([d for _, d in pairs])), 6)
        vs_v12_ci = paired_user_bootstrap_ci(pairs, n_boot=1000, seed=0)

    payload = {
        "arm": arm,
        "seed": seed,
        "best_mrr_exact": float(final_slices["ALL"]["mrr_exact"]),
        "steps_run": global_step,
        "elapsed_sec": round(time.time() - t0, 2),
        "gpu_peak_mem_gb": round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3) if device == "cuda" else 0.0,
        "cgroup_mem_gb": cgroup_mem_gb(),
        "label_stats": label_stats,
        "tie_diag": tie_diag,
        "esmm_diag": best_eval["esmm_diag"],
        "vs_v12_s0_diff_mrr_exact": vs_v12_diff,
        "vs_v12_s0_ci_95": vs_v12_ci,
        "slices": final_slices,
        "eval_history": eval_history,
        "product_key_used": False,
    }
    arm_key = f"{arm}_seed{seed}"
    sync_metrics_partial(artifact_root, arm_key, payload, out_dir, best_eval["flat_lp"])
    publish_artifact(live_log, f"{artifact_root.rstrip('/')}/{arm_key}/live.log", check=False)
    log(f"=== Finished {arm_key}: best_mrr_exact={payload['best_mrr_exact']:.6f} vs_v12={vs_v12_diff} CI={vs_v12_ci} ===", push=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="Comma-separated arms, e.g. E1,E0 or E2")
    ap.add_argument("--seeds", default="0", help="Comma-separated seeds, e.g. 0 or 1,2")
    ap.add_argument("--cache-dir", default="/tmp/v12_shared_cache")
    ap.add_argument("--supplement-dir", default="/tmp/v12_e1_supplement")
    ap.add_argument("--dense-cache-dir", default="/tmp/v12_qwen3_8b_cache")
    ap.add_argument("--jina-cache-dir", default="/tmp/v12_jina_cache")
    ap.add_argument("--track1-dir", default="/tmp/v12_track1_blocks")
    ap.add_argument("--click-cache-dir", default="/tmp/v12_click_cache")
    ap.add_argument("--sessions-parquet", default="/tmp/kuaisearch_raw/sessions.parquet")
    ap.add_argument("--ckpt-root", default="/tmp/v12_ckpts")
    ap.add_argument("--anchor-dir", default="/tmp/v12_anchors")
    ap.add_argument("--out-root", default="/tmp/esmm_runs")
    ap.add_argument("--artifact-out-dir", default=str(whh_config.output_path("runs", "rl_v14_esmm")))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--click-batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    tr_sp, dv_sp, norm, banks, manifest = load_clean_shared_cache(
        cache_dir=args.cache_dir, dense_tier="qwen3_8b", dense_cache_dir=args.dense_cache_dir,
        supplement_dir=args.supplement_dir, use_e1=True, jina_cache_dir=args.jina_cache_dir,
        use_jina=True, use_jina_emb=True, use_w2v=True, track1_dir=args.track1_dir,
        use_block_a=True, use_block_b=True, use_block_c=True,
    )
    assert_strict_train_cut_w2v_manifest(manifest)
    clk_sp, ext_banks, _ = load_click_650k_and_extend_banks(args.click_cache_dir, banks)
    tr_y_clk, tr_y_buy, clk_y_clk, label_stats = build_exact_causal_labels(
        args.sessions_parquet, tr_sp, clk_sp, dv_sp, ext_banks
    )
    print(f"[labels] Exact causal multi-task labels built: {json.dumps(label_stats)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    cached_teacher_seed: int | None = None
    for seed in seeds:
        if cached_teacher_seed != seed:
            t_ckpt = Path(args.ckpt_root) / f"seed_{seed}" / "teacher.pt"
            precompute_v99t_teacher_on_train(t_ckpt, tr_sp, dv_sp, ext_banks, norm, device=device, verify_anchors=True)
            cached_teacher_seed = seed
        pt_ckpt = str(Path(args.ckpt_root) / f"seed_{seed}" / "pretrained_trunk_ep2.pt")
        anc_lp = str(Path(args.anchor_dir) / f"v12_arm1b_abc_s{seed}.npy")
        for arm in arms:
            run_arm(
                arm=arm, seed=seed, train_split=tr_sp, click_split=clk_sp, dev_split=dv_sp, norm=norm, ext_banks=ext_banks,
                tr_y_clk=tr_y_clk, tr_y_buy=tr_y_buy, clk_y_clk=clk_y_clk, label_stats=label_stats,
                out_dir=Path(args.out_root) / f"{arm}_seed{seed}", artifact_root=args.artifact_out_dir,
                pretrained_trunk_ckpt=pt_ckpt, anchor_v12_lp_path=anc_lp,
                epochs=args.epochs, batch_size=args.batch_size, click_batch_size=args.click_batch_size,
                lr=args.lr, max_steps=args.max_steps,
            )


if __name__ == "__main__":
    main()


