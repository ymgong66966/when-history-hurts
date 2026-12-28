"""Step 0: 5-Fold User-Disjoint Out-of-Fold (OOF) Stage-1 Trainer & Atomic Merger on Strongest `arm_e1_noid_jina_qwen3_8b` (1,930,458 params)."""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .compliance import cgroup_mem_gb, format_cst_eta, now_utc_str
from .data import (
    JINA_FEAT_DIM,
    PERSONA_DIM,
    CleanCatalogBanks,
    CleanCSRSplit,
    CleanNormStats,
    assert_zero_user_overlap,
    assign_user_key_hash_folds,
    load_stage1_jina_q8b_cache,
    recompute_fold_norm_stats,
    subset_csr_split_by_rows,
)
from .metrics import (
    build_records_from_flat_scores,
    compute_split_mrr_fast,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)
from whh import config as whh_config


def masked_mean_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.to(x.dtype)
    return (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)


def masked_mean_3d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.unsqueeze(-1).to(x.dtype)
    return (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)


def masked_max_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    res = torch.where(safe_mask, x, torch.full_like(x, -1e9)).max(dim=1).values
    return torch.where(has_any.squeeze(1), res, torch.zeros_like(res))


def masked_min_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    res = torch.where(safe_mask, x, torch.full_like(x, 1e9)).min(dim=1).values
    return torch.where(has_any.squeeze(1), res, torch.zeros_like(res))


def masked_argmax_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    return torch.where(safe_mask, x, torch.full_like(x, -1e9)).argmax(dim=1)


def safe_masked_attention(
    scores: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    fallback: torch.Tensor,
) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    weights = F.softmax(torch.where(safe_mask, scores, torch.full_like(scores, float("-inf"))), dim=-1)
    weights = torch.where(mask, weights, torch.zeros_like(weights))
    ctx = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
    fb = fallback.unsqueeze(0).expand(scores.shape[0], -1) if fallback.ndim == 1 else fallback
    return torch.where(has_any, ctx, fb)


class Stage1E1NoIDJinaQ8BMoE(nn.Module):
    """Exact `arm_e1_noid_jina_qwen3_8b` (1,930,458 params, zero ID embeddings, `< 1,546,477` W2V + Qwen3-8B 7d + Jina 8d & 512d + E1 gate)."""

    def __init__(
        self,
        d_model: int = 256,
        d_ctx: int = 128,
        d_mod: int = 64,
        nhead: int = 8,
        tf_layers: int = 2,
        dropout: float = 0.15,
        proj_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.persona_proj = nn.Sequential(nn.Linear(PERSONA_DIM, 16), nn.LayerNorm(16), nn.GELU())
        self.cand_jina_proj = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(proj_dropout),
            nn.Linear(512, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.cand_w2v_proj = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(proj_dropout),
            nn.Linear(128, d_mod),
            nn.GELU(),
            nn.Linear(d_mod, d_mod),
        )
        self.query_w2v_proj = nn.Sequential(
            nn.LayerNorm(128 + d_mod),
            nn.Dropout(proj_dropout),
            nn.Linear(128 + d_mod, d_mod),
            nn.GELU(),
            nn.Linear(d_mod, d_mod),
        )

        self.type_emb = nn.Embedding(4, 16, padding_idx=0)
        self.recency_mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 16))
        self.cand_fuse = nn.Sequential(
            nn.Linear(d_mod, d_ctx), nn.LayerNorm(d_ctx), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ctx, d_ctx)
        )
        self.query_fuse = nn.Sequential(
            nn.Linear(d_mod, d_ctx), nn.LayerNorm(d_ctx), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ctx, d_ctx)
        )
        self.hist_in_proj = nn.Sequential(
            nn.Linear(128 + 32, d_ctx), nn.LayerNorm(d_ctx), nn.GELU(), nn.Dropout(proj_dropout)
        )
        self.hist_gru = nn.GRU(input_size=d_ctx, hidden_size=d_ctx, num_layers=1, batch_first=True)
        self.empty_hist_state = nn.Parameter(torch.zeros(d_ctx))
        self.empty_buy_state = nn.Parameter(torch.zeros(d_ctx))
        self.attn_W = nn.Linear(d_ctx, d_ctx, bias=False)
        self.attn_U = nn.Linear(d_ctx, d_ctx, bias=False)
        self.attn_Q = nn.Linear(d_ctx, d_ctx, bias=True)
        self.attn_v_all = nn.Linear(d_ctx, 1, bias=False)
        self.attn_v_buy = nn.Linear(d_ctx, 1, bias=False)
        self.hist_ctx_proj = nn.Sequential(
            nn.Linear(2 * d_ctx, d_ctx), nn.LayerNorm(d_ctx), nn.GELU(), nn.Linear(d_ctx, d_ctx)
        )
        self.hist_buy_proj = nn.Sequential(
            nn.Linear(d_ctx, d_ctx), nn.LayerNorm(d_ctx), nn.GELU(), nn.Linear(d_ctx, d_ctx)
        )
        self.bi_q = nn.Linear(d_ctx, d_ctx, bias=False)
        self.bi_h = nn.Linear(d_ctx, d_ctx, bias=False)
        self.bi_hb = nn.Linear(d_ctx, d_ctx, bias=False)
        self.inter_proj = nn.Sequential(
            nn.Linear(3 * d_ctx, d_ctx), nn.LayerNorm(d_ctx), nn.GELU(), nn.Dropout(dropout)
        )
        self.ptr_scorer = nn.Sequential(nn.Linear(3 * d_ctx + 3, 64), nn.GELU(), nn.Linear(64, 1))
        self.ptr_scale_exact = nn.Parameter(torch.tensor(0.0))

        self.e1_q_cand_proj = nn.Sequential(nn.Linear(2 * d_ctx, 64), nn.LayerNorm(64), nn.GELU())
        self.e1_q_hist_proj = nn.Sequential(nn.Linear(3 * d_ctx, 64), nn.LayerNorm(64), nn.GELU())
        self.e1_mem_norm = nn.LayerNorm(64)
        self.e1_empty_mem = nn.Parameter(torch.zeros(64))
        self.e1_empty_c = nn.Parameter(torch.zeros(64))
        self.e1_cand_diff_proj = nn.Sequential(nn.Linear(192, 16), nn.LayerNorm(16), nn.GELU())

        self.num_dim = 37 + 8 + 7 + JINA_FEAT_DIM + 64 + 32 + 16
        self.rel_scalar_dim = 10
        self.eff_feat_dim = self.num_dim + self.rel_scalar_dim
        self.pt_trunk = nn.Sequential(
            nn.Linear(self.eff_feat_dim + d_ctx, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.listwise_tf = nn.TransformerEncoder(enc_layer, num_layers=tf_layers, enable_nested_tensor=False)
        self.ctx_scale = nn.Parameter(torch.tensor(0.25))

        self.exp_head = nn.Linear(d_model, 1)
        self.exp_direct = nn.Linear(self.eff_feat_dim, 1)
        self.rep_head = nn.Linear(d_model, 1)
        self.rep_direct = nn.Linear(self.eff_feat_dim, 1)

        self.alpha_base = nn.Parameter(torch.tensor(1.0))
        self.alpha_w2v = nn.Parameter(torch.tensor(0.18))
        self.alpha_dense = nn.Parameter(torch.tensor(0.22))
        self.alpha_bi = nn.Parameter(torch.tensor(0.25))
        self.alpha_jina = nn.Parameter(torch.tensor(0.25))

        self.gate_scalar_dim = 24
        self.gate_emb = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU())
        self.gate_ctx_proj = nn.Sequential(nn.LayerNorm(2 * d_ctx), nn.Linear(2 * d_ctx, 64), nn.GELU())
        self.gate_net = nn.Sequential(
            nn.Linear(self.gate_scalar_dim + 192 + 64 + PERSONA_DIM + 192, 160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.gate_scale = nn.Parameter(torch.tensor(2.0))
        for lin in (self.exp_head, self.exp_direct, self.rep_head, self.rep_direct, self.gate_net[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cand_valid = batch["cand_valid"].bool()
        cand_valid_f = cand_valid.unsqueeze(-1).float()
        cand_bp = batch["cand_bp"].float()
        raw_x37 = batch["cand_raw_x37"].float()
        bsz, max_c = cand_valid.shape
        device = cand_valid.device

        is_old = cand_valid & ((raw_x37[..., 0] > 0.5) | (raw_x37[..., 1] > 0.5))
        is_new = cand_valid & (~is_old)
        is_mixed = is_old.any(dim=1) & is_new.any(dim=1)
        has_old_col = is_old.any(dim=1, keepdim=True)

        hist_valid = batch["hist_valid"].bool()
        hist_type = batch["hist_type_id"]
        hist_rec = batch["hist_recency"].float()
        hist_lens = batch["hist_lengths"]
        seq_len = hist_valid.shape[1]
        is_hist_item = hist_valid & (hist_type != 3)
        is_hist_buy = hist_valid & (hist_type == 2)

        u_c_w = F.normalize(self.cand_w2v_proj(batch["cand_w2v"].float()), p=2, dim=-1, eps=1e-6) * cand_valid_f
        pool_w = F.normalize(masked_mean_3d(u_c_w, cand_valid), p=2, dim=-1, eps=1e-6)
        u_q_w = F.normalize(
            self.query_w2v_proj(torch.cat([batch["query_w2v"].float(), pool_w], dim=-1)), p=2, dim=-1, eps=1e-6
        )
        mod_cos = (u_c_w * u_q_w.unsqueeze(1)).sum(dim=-1)

        u_c = F.normalize(self.cand_fuse(u_c_w), p=2, dim=-1, eps=1e-6) * cand_valid_f
        u_q = F.normalize(self.query_fuse(u_q_w), p=2, dim=-1, eps=1e-6)
        u_pool = F.normalize(masked_mean_3d(u_c, cand_valid), p=2, dim=-1, eps=1e-6)

        pos_idx = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
        denom_l = hist_lens.clamp(min=1).to(torch.float32).unsqueeze(1)
        rel_age = ((denom_l - 1.0 - pos_idx) / denom_l).clamp(min=0.0, max=1.0)
        is_buy_f = is_hist_buy.to(torch.float32)
        is_item_f = is_hist_item.to(torch.float32)
        rec_emb = self.recency_mlp(torch.stack([hist_rec, rel_age, is_buy_f, is_item_f], dim=-1))

        x_hist = self.hist_in_proj(torch.cat([batch["hist_w2v"].float(), self.type_emb(hist_type), rec_emb], dim=-1))
        h_seq, _ = self.hist_gru(x_hist * hist_valid.unsqueeze(-1).float())
        h_seq = h_seq * hist_valid.unsqueeze(-1).float()

        b_arange = torch.arange(bsz, device=device)
        h_last = torch.where(
            (hist_lens > 0).unsqueeze(-1),
            h_seq[b_arange, (hist_lens - 1).clamp(min=0)],
            self.empty_hist_state.unsqueeze(0).expand(bsz, -1),
        )
        attn_h = torch.tanh(self.attn_W(h_seq) + self.attn_U(h_last).unsqueeze(1) + self.attn_Q(u_q).unsqueeze(1))
        c_hist = safe_masked_attention(self.attn_v_all(attn_h).squeeze(-1), h_seq, hist_valid, self.empty_hist_state)
        c_hist_buy = safe_masked_attention(
            self.attn_v_buy(attn_h).squeeze(-1), h_seq, is_hist_buy, self.empty_buy_state
        )
        u_h = F.normalize(self.hist_ctx_proj(torch.cat([c_hist, h_last], dim=-1)), p=2, dim=-1, eps=1e-6)
        u_hb = F.normalize(self.hist_buy_proj(c_hist_buy), p=2, dim=-1, eps=1e-6)

        s_qc = (self.bi_q(u_q).unsqueeze(1) * u_c).sum(dim=-1)
        s_hc = (self.bi_h(u_h).unsqueeze(1) * u_c).sum(dim=-1)
        s_hbc = (self.bi_hb(u_hb).unsqueeze(1) * u_c).sum(dim=-1)
        s_pool = (u_pool.unsqueeze(1) * u_c).sum(dim=-1)

        s_qc_c = s_qc - masked_mean_2d(s_qc, cand_valid).unsqueeze(1)
        s_qc_vs_max = s_qc - masked_max_2d(s_qc, cand_valid).detach().unsqueeze(1)
        s_qc_vs_old = torch.where(
            has_old_col, s_qc - masked_max_2d(s_qc, is_old).detach().unsqueeze(1), torch.zeros_like(s_qc)
        )
        s_hc_c = s_hc - masked_mean_2d(s_hc, cand_valid).unsqueeze(1)
        s_hc_vs_old = torch.where(
            has_old_col, s_hc - masked_max_2d(s_hc, is_old).detach().unsqueeze(1), torch.zeros_like(s_hc)
        )

        s_qc_centered = s_qc_c * cand_valid.float()
        rel_scalars = (
            torch.stack(
                [s_qc, s_qc_c, s_qc_vs_max, s_qc_vs_old, s_hc, s_hc_c, s_hc_vs_old, s_hbc, s_pool, mod_cos],
                dim=-1,
            )
            * cand_valid_f
        )
        inter_vec = (
            self.inter_proj(torch.cat([u_c * u_q.unsqueeze(1), u_c * u_h.unsqueeze(1), u_c - u_pool.unsqueeze(1)], dim=-1))
            * cand_valid_f
        )

        valid_pair = is_hist_item.unsqueeze(2) & cand_valid.unsqueeze(1)
        exact_match = valid_pair & (batch["hist_item_key"].unsqueeze(2) == batch["cand_item_key"].unsqueeze(1))
        ptr_in = torch.cat(
            [
                h_seq,
                h_last.unsqueeze(1).expand(-1, seq_len, -1),
                u_q.unsqueeze(1).expand(-1, seq_len, -1),
                torch.stack([is_buy_f, hist_rec, rel_age], dim=-1),
            ],
            dim=-1,
        )
        ev_strength = F.softplus(self.ptr_scorer(ptr_in).squeeze(-1)) * is_item_f
        ptr_exact_logit = self.ptr_scale_exact * torch.log1p(
            (ev_strength.unsqueeze(2) * exact_match.to(torch.float32)).sum(dim=1)
        )

        e1_z_cand = (
            self.e1_q_cand_proj(torch.cat([u_c * u_q.unsqueeze(1), u_c - u_pool.unsqueeze(1)], dim=-1)) * cand_valid_f
        )
        mem_hist_pool = self.e1_q_hist_proj(torch.cat([u_h, u_hb, u_h * u_q], dim=-1))
        mem_inpool = safe_masked_attention(s_qc + 0.5 * s_hc, e1_z_cand, is_old, self.e1_empty_mem)
        e1_mem_q = self.e1_mem_norm(
            torch.where(is_old.any(dim=1, keepdim=True), 0.65 * mem_inpool + 0.35 * mem_hist_pool, mem_hist_pool)
        )
        mem_exp = e1_mem_q.unsqueeze(1).expand(-1, max_c, -1)
        e1_cand_diff_feat = (
            self.e1_cand_diff_proj(torch.cat([e1_z_cand, mem_exp, e1_z_cand - mem_exp], dim=-1)) * cand_valid_f
        )
        gate_seq_ctx = self.gate_ctx_proj(torch.cat([u_h, u_q], dim=-1))

        p16 = self.persona_proj(batch["sess_persona12_norm"].float()).unsqueeze(1).expand(-1, max_c, -1)
        f_num = (
            torch.cat(
                [
                    batch["cand_x37_norm"].float(),
                    batch["cand_feat_w2v8_norm"].float(),
                    batch["cand_feat_dense7_norm"].float(),
                    batch["cand_feat_jina8_norm"].float(),
                    self.cand_jina_proj(batch["cand_jina_emb"].float()) * cand_valid_f,
                    p16 * cand_valid_f,
                    (p16 * is_old.unsqueeze(-1).float()) * cand_valid_f,
                    e1_cand_diff_feat,
                ],
                dim=-1,
            )
            * cand_valid_f
        )
        f_eff = torch.cat([f_num, rel_scalars], dim=-1) * cand_valid_f
        h_pt = self.pt_trunk(torch.cat([f_eff, inter_vec], dim=-1)) * cand_valid_f
        h_tf = self.listwise_tf(h_pt, src_key_padding_mask=~cand_valid)
        h_ctx = (h_pt + self.ctx_scale * h_tf) * cand_valid_f

        anchor = (
            self.alpha_base * cand_bp
            + self.alpha_w2v * batch["cand_raw_w2v8"][..., 1]
            + self.alpha_dense * batch["cand_raw_dense7"][..., 1]
            + self.alpha_bi * s_qc_centered
            + self.alpha_jina * batch["cand_raw_jina8"][..., 1]
        )
        exp_delta = self.exp_head(h_ctx).squeeze(-1) + self.exp_direct(f_eff).squeeze(-1)
        exp_l = anchor + exp_delta
        rep_delta = self.rep_head(h_ctx).squeeze(-1) + self.rep_direct(f_eff).squeeze(-1) + ptr_exact_logit
        rep_l = exp_l + rep_delta

        n_old_f = is_old.to(torch.float32).sum(dim=1)
        n_new_f = is_new.to(torch.float32).sum(dim=1)
        n_tot_f = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
        max_old_rep = masked_max_2d(rep_l, is_old)
        max_old_exp = masked_max_2d(exp_l, is_old)
        max_new_exp = masked_max_2d(exp_l, is_new)

        c_q = safe_masked_attention(exp_l.detach(), e1_z_cand, is_new, self.e1_empty_c)
        c_u = F.normalize(c_q, p=2, dim=-1, eps=1e-6)
        m_u = F.normalize(e1_mem_q, p=2, dim=-1, eps=1e-6)
        e1_diff_triplet = torch.cat([c_q, e1_mem_q, c_q - e1_mem_q], dim=-1)

        rw = batch["cand_raw_w2v8"]
        rd = batch["cand_raw_dense7"]
        rj = batch["cand_raw_jina8"]
        gsc_list = [
            masked_max_2d(raw_x37[..., 0], is_old),
            masked_max_2d(raw_x37[..., 1], is_old),
            masked_max_2d(raw_x37[..., 2], is_old),
            masked_max_2d(raw_x37[..., 3], is_old),
            masked_min_2d(raw_x37[..., 4], is_old),
            torch.log1p(n_old_f) / 3.0,
            torch.log1p(n_new_f) / 4.0,
            n_old_f / n_tot_f,
            torch.log((n_new_f + 1.0) / (n_old_f + 1.0)) / 5.0,
            max_old_rep,
            max_old_exp,
            max_new_exp,
            max_new_exp - max_old_rep,
            max_new_exp - max_old_exp,
            masked_max_2d(raw_x37[..., 15], is_new) - masked_max_2d(raw_x37[..., 15], is_old),
            masked_max_2d(raw_x37[..., 30], is_new) - masked_max_2d(raw_x37[..., 30], is_old),
            masked_max_2d(raw_x37[..., 11], is_new),
            masked_mean_3d(raw_x37[..., 16:17], cand_valid).squeeze(-1),
            masked_max_2d(rw[..., 0], is_new) - masked_max_2d(rw[..., 0], is_old),
            masked_max_2d(rd[..., 0], is_new) - masked_max_2d(rd[..., 0], is_old),
            masked_max_2d(s_qc_centered, is_new) - masked_max_2d(s_qc_centered, is_old),
            masked_max_2d(rj[..., 0], is_new) - masked_max_2d(rj[..., 0], is_old),
            (c_u * m_u).sum(dim=-1),
            (c_q - e1_mem_q).norm(p=2, dim=-1) / 8.0,
        ]

        hn = self.gate_emb(h_ctx[b_arange, masked_argmax_2d(exp_l, is_new)])
        ho = self.gate_emb(h_ctx[b_arange, masked_argmax_2d(rep_l, is_old)])
        gate_in = torch.cat(
            [
                torch.stack(gsc_list, dim=-1),
                hn,
                ho,
                hn - ho,
                gate_seq_ctx,
                batch["sess_persona12_norm"].float(),
                e1_diff_triplet,
            ],
            dim=-1,
        )
        gl = self.gate_net(gate_in).squeeze(-1)
        p_repeat_gate = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl))
        bonus = self.gate_scale * (torch.sigmoid(gl) - 0.5)
        mixed_logits = torch.where(is_old, rep_l + bonus.unsqueeze(1), exp_l - bonus.unsqueeze(1))
        raw_logits = torch.where(is_mixed.unsqueeze(1), mixed_logits, exp_l)

        logits = torch.where(cand_valid, raw_logits, torch.full_like(raw_logits, float("-inf")))
        log_probs = F.log_softmax(logits, dim=-1)
        finite_log_probs = torch.where(cand_valid, log_probs, torch.zeros_like(log_probs))
        probs = torch.where(cand_valid, torch.exp(finite_log_probs), torch.zeros_like(finite_log_probs))

        return {
            "logits": logits,
            "raw_logits_valid": torch.where(cand_valid, raw_logits, torch.zeros_like(raw_logits)),
            "finite_log_probs": finite_log_probs,
            "probs": probs,
            "gate_logit": gl,
            "p_repeat_gate": p_repeat_gate,
            "is_mixed": is_mixed,
            "exp_delta": torch.where(cand_valid, exp_delta, torch.zeros_like(exp_delta)),
        }


class Stage1JinaQ8BGPUCollator:
    """Fast GPU collator for `Stage1E1NoIDJinaQ8BMoE`."""

    def __init__(
        self,
        banks: CleanCatalogBanks,
        norm: CleanNormStats,
        history_limit: int = 50,
        device: str = "cpu",
    ) -> None:
        self.history_limit = int(history_limit)
        self.device = torch.device(device)

        self.mean_37 = torch.from_numpy(norm.mean_37).to(self.device)
        self.std_37 = torch.from_numpy(norm.std_37).to(self.device)
        self.mean_w2v8 = torch.from_numpy(norm.mean_w2v8).to(self.device)
        self.std_w2v8 = torch.from_numpy(norm.std_w2v8).to(self.device)
        self.mean_dense7 = torch.from_numpy(norm.mean_dense7).to(self.device)
        self.std_dense7 = torch.from_numpy(norm.std_dense7).to(self.device)
        if norm.mean_persona12 is None or norm.std_persona12 is None:
            raise ValueError("Stage1JinaQ8BGPUCollator requires persona12 norm stats")
        self.mean_persona12 = torch.from_numpy(norm.mean_persona12).to(self.device)
        self.std_persona12 = torch.from_numpy(norm.std_persona12).to(self.device)
        if norm.mean_jina8 is None or norm.std_jina8 is None:
            raise ValueError("Stage1JinaQ8BGPUCollator requires jina8 norm stats")
        self.mean_jina8 = torch.from_numpy(norm.mean_jina8).to(self.device)
        self.std_jina8 = torch.from_numpy(norm.std_jina8).to(self.device)

        if banks.item_w2v is None or banks.query_w2v is None:
            raise ValueError("Stage1JinaQ8BGPUCollator requires item_w2v and query_w2v")
        self.item_raw_key = torch.from_numpy(banks.item_raw_key).to(self.device)
        self.item_w2v = torch.from_numpy(banks.item_w2v).to(self.device)
        self.query_w2v = torch.from_numpy(banks.query_w2v).to(self.device)

    def collate(self, split: CleanCSRSplit, indices: np.ndarray) -> dict[str, torch.Tensor]:
        bsz = int(len(indices))
        dev = self.device
        L = self.history_limit

        c_starts = split.cand_indptr[indices]
        c_ends = split.cand_indptr[indices + 1]
        c_lens = c_ends - c_starts
        max_c = int(c_lens.max()) if bsz > 0 else 1

        c_item_mat = np.zeros((bsz, max_c), dtype=np.int32)
        c_pos_mat = np.zeros((bsz, max_c), dtype=np.bool_)
        c_bp_mat = np.zeros((bsz, max_c), dtype=np.float32)
        c_x37_mat = np.zeros((bsz, max_c, 37), dtype=np.float32)
        c_w2v8_mat = np.zeros((bsz, max_c, 8), dtype=np.float32)
        c_dense7_mat = np.zeros((bsz, max_c, 7), dtype=np.float32)
        c_jina8_mat = np.zeros((bsz, max_c, JINA_FEAT_DIM), dtype=np.float32)
        c_jina_emb_mat = np.zeros((bsz, max_c, 512), dtype=np.float32)
        c_valid_mat = np.zeros((bsz, max_c), dtype=np.bool_)

        h_starts = split.hist_indptr[indices]
        h_ends = split.hist_indptr[indices + 1]
        h_lens = np.minimum(h_ends - h_starts, L)
        h_item_mat = np.zeros((bsz, L), dtype=np.int32)
        h_qidx_mat = np.zeros((bsz, L), dtype=np.int32)
        h_type_mat = np.zeros((bsz, L), dtype=np.int64)
        h_rec_mat = np.zeros((bsz, L), dtype=np.float32)
        h_valid_mat = np.zeros((bsz, L), dtype=np.bool_)

        if split.cand_feat_jina8 is None or split.cand_jina_emb is None or split.sess_persona12 is None:
            raise RuntimeError("split requires cand_feat_jina8, cand_jina_emb, and sess_persona12")

        for b in range(bsz):
            cs, ce = int(c_starts[b]), int(c_ends[b])
            cl = ce - cs
            c_item_mat[b, :cl] = split.cand_local_item[cs:ce]
            c_pos_mat[b, :cl] = split.cand_is_pos[cs:ce]
            c_bp_mat[b, :cl] = split.cand_bp[cs:ce]
            c_x37_mat[b, :cl] = split.cand_x37[cs:ce]
            c_w2v8_mat[b, :cl] = split.cand_feat_w2v8[cs:ce]
            c_dense7_mat[b, :cl] = split.cand_feat_dense7[cs:ce]
            c_jina8_mat[b, :cl] = split.cand_feat_jina8[cs:ce]
            c_jina_emb_mat[b, :cl] = split.cand_jina_emb[cs:ce]
            c_valid_mat[b, :cl] = True

            hl = int(h_lens[b])
            if hl > 0:
                he = int(h_ends[b])
                hs = he - hl
                h_item_mat[b, :hl] = split.hist_local_item[hs:he]
                h_qidx_mat[b, :hl] = split.hist_query_idx[hs:he]
                h_type_mat[b, :hl] = split.hist_type_id[hs:he]
                h_rec_mat[b, :hl] = split.hist_recency[hs:he]
                h_valid_mat[b, :hl] = True

        c_valid_t = torch.from_numpy(c_valid_mat).to(dev)
        c_valid_f = c_valid_t.unsqueeze(-1).to(torch.float32)
        c_item_t = torch.from_numpy(c_item_mat).to(dev, dtype=torch.long)
        raw_x37_t = torch.from_numpy(c_x37_mat).to(dev)
        raw_w2v8 = torch.from_numpy(c_w2v8_mat).to(dev)
        raw_d7 = torch.from_numpy(c_dense7_mat).to(dev)
        raw_j8 = torch.from_numpy(c_jina8_mat).to(dev)
        raw_p12 = torch.from_numpy(split.sess_persona12[indices]).to(dev, dtype=torch.float32)

        h_item_t = torch.from_numpy(h_item_mat).to(dev, dtype=torch.long)
        h_qidx_t = torch.from_numpy(h_qidx_mat).to(dev, dtype=torch.long)
        h_type_t = torch.from_numpy(h_type_mat).to(dev, dtype=torch.long)
        h_valid_t = torch.from_numpy(h_valid_mat).to(dev)
        is_item_ev = h_valid_t & (h_type_t != 3)
        q_bank_t = torch.from_numpy(split.query_bank_idx[indices]).to(dev, dtype=torch.long)

        return {
            "cand_valid": c_valid_t,
            "cand_is_pos": torch.from_numpy(c_pos_mat).to(dev),
            "cand_bp": torch.from_numpy(c_bp_mat).to(dev) * c_valid_t.to(torch.float32),
            "cand_raw_x37": raw_x37_t * c_valid_f,
            "cand_x37_norm": ((raw_x37_t - self.mean_37) / self.std_37) * c_valid_f,
            "cand_raw_w2v8": raw_w2v8 * c_valid_f,
            "cand_feat_w2v8_norm": ((raw_w2v8 - self.mean_w2v8) / self.std_w2v8) * c_valid_f,
            "cand_raw_dense7": raw_d7 * c_valid_f,
            "cand_feat_dense7_norm": ((raw_d7 - self.mean_dense7) / self.std_dense7) * c_valid_f,
            "cand_raw_jina8": raw_j8 * c_valid_f,
            "cand_feat_jina8_norm": ((raw_j8 - self.mean_jina8) / self.std_jina8) * c_valid_f,
            "cand_jina_emb": torch.from_numpy(c_jina_emb_mat).to(dev) * c_valid_f,
            "sess_persona12_norm": (raw_p12 - self.mean_persona12) / self.std_persona12,
            "cand_item_key": torch.where(c_valid_t, self.item_raw_key[c_item_t], torch.full_like(c_item_t, -3)),
            "gold_idx": torch.from_numpy(split.gold_idx[indices]).to(dev, dtype=torch.long),
            "trap": torch.from_numpy(split.trap[indices]).to(dev, dtype=torch.bool),
            "hist_type_id": h_type_t,
            "hist_recency": torch.from_numpy(h_rec_mat).to(dev),
            "hist_valid": h_valid_t,
            "hist_lengths": torch.from_numpy(h_lens).to(dev, dtype=torch.long),
            "hist_item_key": torch.where(is_item_ev, self.item_raw_key[h_item_t], torch.full_like(h_item_t, -1)),
            "query_w2v": self.query_w2v[q_bank_t].float(),
            "cand_w2v": self.item_w2v[c_item_t].float() * c_valid_f,
            "hist_w2v": (
                torch.where((h_type_t == 3).unsqueeze(-1), self.query_w2v[h_qidx_t], self.item_w2v[h_item_t]).float()
                * h_valid_t.unsqueeze(-1).to(torch.float32)
            ),
        }


def compute_stage1_moe_loss(
    out: dict[str, torch.Tensor],
    cand_valid: torch.Tensor,
    gold_idx: torch.Tensor,
    is_trap: torch.Tensor,
    cand_is_pos: torch.Tensor | None = None,
    hn_weight: float = 0.05,
    gate_weight: float = 0.08,
    delta_l2: float = 1e-4,
    macro_denom: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    finite_lp = out["finite_log_probs"]
    bsz, max_c = finite_lp.shape
    b_idx = torch.arange(bsz, device=finite_lp.device)
    denom_f = float(macro_denom) if macro_denom is not None else float(max(1, bsz))

    primary_ce = -finite_lp[b_idx, gold_idx]
    if cand_is_pos is not None:
        pos_mask = (cand_is_pos.bool() & cand_valid).clone()
        pos_mask[b_idx, gold_idx] = True
        pos_f = pos_mask.to(finite_lp.dtype)
        multi_ce = -(finite_lp * pos_f).sum(dim=1) / pos_f.sum(dim=1).clamp(min=1.0)
        per_row_ce = 0.85 * primary_ce + 0.15 * multi_ce
    else:
        pos_mask = torch.zeros_like(cand_valid)
        pos_mask[b_idx, gold_idx] = True
        per_row_ce = primary_ce
    ce_scaled = per_row_ce.sum() / denom_f

    if max_c > 1 and hn_weight > 0.0:
        neg_mask = cand_valid & (~pos_mask)
        has_neg = neg_mask.any(dim=1)
        if bool(has_neg.any()):
            raw_lg = out["raw_logits_valid"]
            gold_lg = raw_lg[b_idx, gold_idx]
            neg_scores = torch.where(neg_mask, raw_lg, torch.full_like(raw_lg, -1e9))
            k = min(3, max_c - 1)
            topk_vals, topk_idx = torch.topk(neg_scores, k=k, dim=1)
            topk_valid = neg_mask.gather(1, topk_idx)
            margins = F.softplus(0.35 - (gold_lg.unsqueeze(1) - topk_vals)) * topk_valid.to(torch.float32)
            row_denom = topk_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
            hn_scaled = ((margins.sum(dim=1) / row_denom) * has_neg.to(torch.float32)).sum() / denom_f
        else:
            hn_scaled = ce_scaled.new_zeros(())
    else:
        hn_scaled = ce_scaled.new_zeros(())

    is_mixed = out["is_mixed"]
    if bool(is_mixed.any()) and gate_weight > 0.0:
        gate_targets = (~is_trap[is_mixed]).to(torch.float32)
        gl_vec = F.binary_cross_entropy_with_logits(out["gate_logit"][is_mixed], gate_targets, reduction="none")
        gl_scaled = gl_vec.sum() / denom_f
    else:
        gl_scaled = ce_scaled.new_zeros(())

    per_row_cands = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
    reg_scaled = (out["exp_delta"].square().sum(dim=1) / per_row_cands).sum() / denom_f
    total_scaled = ce_scaled + hn_weight * hn_scaled + gate_weight * gl_scaled + delta_l2 * reg_scaled
    scale_back = denom_f / float(max(1, bsz))
    return total_scaled, {
        "loss": float((total_scaled * scale_back).detach().item()),
        "ce": float((ce_scaled * scale_back).detach().item()),
    }


def _set_seed(seed: int) -> None:
    s = 20260 + int(seed) * 997
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _pack_sorted_indices_capped(
    sorted_indices: np.ndarray,
    counts: np.ndarray,
    max_batch_size: int = 256,
    max_tokens: int = 16_384,
    max_quad: int = 1_600_000,
) -> list[np.ndarray]:
    batches: list[np.ndarray] = []
    n = int(len(sorted_indices))
    st = 0
    while st < n:
        en = st + 1
        while en < n and (en - st) < max_batch_size:
            cand_c = int(counts[sorted_indices[en]])
            b_len = en - st + 1
            if b_len * cand_c > max_tokens or b_len * cand_c * cand_c > max_quad:
                break
            en += 1
        batches.append(sorted_indices[st:en])
        st = en
    return batches


def _make_macro_batches(split: CleanCSRSplit, macro_batch_size: int, seed: int) -> list[list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(split))
    counts = split.cand_counts
    out: list[list[np.ndarray]] = []
    for st in range(0, len(split), macro_batch_size):
        m_idx = perm[st : st + macro_batch_size]
        m_sorted = m_idx[np.argsort(counts[m_idx], kind="mergesort")]
        out.append(_pack_sorted_indices_capped(m_sorted, counts=counts, max_batch_size=min(256, macro_batch_size)))
    return out


def _build_optimizer(model: nn.Module, lr: float = 1e-3, weight_decay: float = 1e-2) -> torch.optim.AdamW:
    decay_p, no_decay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_p, "lr": lr, "peak_lr": lr, "weight_decay": weight_decay},
            {"params": no_decay_p, "lr": lr, "peak_lr": lr, "weight_decay": 0.0},
        ]
    )


@torch.inference_mode()
def score_stage1_split_uncapped(
    model: Stage1E1NoIDJinaQ8BMoE,
    collator: Stage1JinaQ8BGPUCollator,
    split: CleanCSRSplit,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Scores every uncapped session in `split` and returns `(flat_log_probs, gate_probs)`."""
    model.eval()
    n = len(split)
    order = np.argsort(split.cand_counts, kind="mergesort")
    flat_lp = np.empty(int(split.cand_indptr[-1]), dtype=np.float32)
    gate_p = np.empty(n, dtype=np.float32)
    for idx in _pack_sorted_indices_capped(order, counts=split.cand_counts, max_batch_size=batch_size):
        batch = collator.collate(split, idx)
        out = model(batch)
        probs = out["probs"]
        if not torch.all(torch.isfinite(probs)) or float((probs.sum(dim=-1) - 1.0).abs().max().item()) > 1e-3:
            raise AssertionError("Global softmax probability sum drift in Stage-1 scoring")
        lp_np = out["finite_log_probs"].detach().cpu().numpy().astype(np.float32)
        gp_np = out["p_repeat_gate"].detach().cpu().numpy().astype(np.float32)
        for b_loc, row_i in enumerate(idx.tolist()):
            cs, ce = int(split.cand_indptr[row_i]), int(split.cand_indptr[row_i + 1])
            flat_lp[cs:ce] = lp_np[b_loc, : ce - cs]
            gate_p[row_i] = gp_np[b_loc]
    return flat_lp, gate_p


def train_stage1_jina_q8b_model(
    train_split: CleanCSRSplit,
    norm: CleanNormStats,
    banks: CleanCatalogBanks,
    seed: int,
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 1e-3,
    max_steps: int | None = None,
    device: str | None = None,
    log_fn=print,
) -> tuple[Stage1E1NoIDJinaQ8BMoE, Stage1JinaQ8BGPUCollator, int]:
    """Trains `Stage1E1NoIDJinaQ8BMoE` (exact 1,930,458 params) with cosine LR + final-quarter EMA (100% validation-free)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    _set_seed(seed)
    model = Stage1E1NoIDJinaQ8BMoE().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params != 1_930_458:
        raise AssertionError(f"Expected exact 1,930,458 params for arm_e1_noid_jina_qwen3_8b, got {n_params}")
    collator = Stage1JinaQ8BGPUCollator(banks=banks, norm=norm, device=device)

    epoch_macros = [_make_macro_batches(train_split, batch_size, seed=seed * 100 + ep) for ep in range(1, epochs + 1)]
    total_steps = sum(len(m) for m in epoch_macros)
    planned_steps = min(max_steps, total_steps) if max_steps is not None else total_steps
    warmup_steps = min(80, max(4, planned_steps // 15))
    ema_start_step = int(planned_steps * 0.75)

    opt = _build_optimizer(model, lr=lr)
    ema_state: dict[str, torch.Tensor] | None = None
    ema_count = 0

    t0 = time.time()
    step = 0
    log_fn(
        f"[stage0] Training arm_e1_noid_jina_qwen3_8b seed={seed} rows={len(train_split):,} params={n_params:,} "
        f"planned_steps={planned_steps} cgroup={cgroup_mem_gb()}GB"
    )
    for ep in range(1, epochs + 1):
        model.train()
        for micro_chunks in epoch_macros[ep - 1]:
            if step < warmup_steps:
                mult = float(step + 1) / float(warmup_steps)
            else:
                prog = float(step - warmup_steps) / float(max(1, planned_steps - warmup_steps))
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = pg["peak_lr"] * mult

            opt.zero_grad(set_to_none=True)
            macro_f = float(max(1, sum(len(mc) for mc in micro_chunks)))
            step_loss = 0.0
            for mc_idx in micro_chunks:
                batch = collator.collate(train_split, mc_idx)
                out = model(batch)
                loss_sc, st = compute_stage1_moe_loss(
                    out,
                    cand_valid=batch["cand_valid"],
                    gold_idx=batch["gold_idx"],
                    is_trap=batch["trap"],
                    cand_is_pos=batch["cand_is_pos"],
                    macro_denom=macro_f,
                )
                loss_sc.backward()
                step_loss += st["loss"] * (float(len(mc_idx)) / macro_f)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            step += 1

            if step >= ema_start_step:
                ema_count += 1
                w = 1.0 / float(ema_count)
                if ema_state is None:
                    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        ema_state[k].mul_(1.0 - w).add_(v.detach().float(), alpha=w)

            if step == 1 or step % 250 == 0 or step == planned_steps:
                el = max(1e-6, time.time() - t0)
                rem = (planned_steps - step) * (el / step)
                log_fn(
                    f"[stage0 ep={ep} step={step}/{planned_steps}] loss={step_loss:.4f} "
                    f"({step/el:.1f} step/s, ETA={format_cst_eta(rem)})"
                )
            if max_steps is not None and step >= max_steps:
                break
        if max_steps is not None and step >= max_steps:
            break

    if ema_state is not None:
        cur = model.state_dict()
        model.load_state_dict({k: ema_state[k].to(dtype=cur[k].dtype, device=cur[k].device) for k in cur})

    return model, collator, n_params


def _publish_artifact(local_p: Path, artifact_uri: str | None) -> None:
    whh_config.publish_artifact(local_p, artifact_uri)


def run_stage0_fold_worker(
    fold: int,
    n_folds: int,
    cache_dir: str | Path,
    supplement_dir: str | Path,
    qwen8b_cache_dir: str | Path,
    jina_cache_dir: str | Path,
    out_dir: str | Path,
    artifact_stage1_dir: str | None = None,
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 1e-3,
    max_steps: int | None = None,
    require_strict_w2v: bool = True,
    expect_dev5000_len: int | None = 5000,
) -> dict[str, Any]:
    """Trains held-out fold model `f_{-k}` on `folds != k` (strict 0 user overlap) and exports OOF fold + dev5000 logits."""
    t0 = time.time()
    op = Path(out_dir)
    folds_dir = op / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    train_split, dev_split, _, banks, _ = load_stage1_jina_q8b_cache(
        cache_dir=cache_dir,
        supplement_dir=supplement_dir,
        qwen8b_cache_dir=qwen8b_cache_dir,
        jina_cache_dir=jina_cache_dir,
        use_w2v=True,
        use_jina_emb=True,
        require_strict_w2v=require_strict_w2v,
        expect_dev5000_len=expect_dev5000_len,
    )
    folds = assign_user_key_hash_folds(train_split.user_keys, n_folds=n_folds)
    tr_rows = np.flatnonzero(folds != fold)
    va_rows = np.flatnonzero(folds == fold)

    tr_users = {train_split.user_keys[int(r)] for r in tr_rows}
    va_users = {train_split.user_keys[int(r)] for r in va_rows}
    if not tr_users.isdisjoint(va_users):
        raise AssertionError(f"FATAL: user_key overlap in fold {fold}!")

    fold_train = subset_csr_split_by_rows(train_split, tr_rows, f"train_not_f{fold}")
    fold_val = subset_csr_split_by_rows(train_split, va_rows, f"val_f{fold}")
    del train_split
    fold_norm = recompute_fold_norm_stats(fold_train)

    model, collator, n_params = train_stage1_jina_q8b_model(
        train_split=fold_train,
        norm=fold_norm,
        banks=banks,
        seed=fold,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        max_steps=max_steps,
    )

    oof_lp, oof_gp = score_stage1_split_uncapped(model, collator, fold_val)
    dev_lp, dev_gp = score_stage1_split_uncapped(model, collator, dev_split)

    oof_metrics = compute_split_mrr_fast(fold_val.cand_indptr, fold_val.gold_idx, oof_lp)
    dev_recs = build_records_from_flat_scores(
        session_ids=dev_split.session_ids,
        user_keys=dev_split.user_keys,
        cls_list=dev_split.cls_list,
        trap=dev_split.trap,
        cand_indptr=dev_split.cand_indptr,
        gold_idx=dev_split.gold_idx,
        mp_rk=dev_split.mp_rk,
        pb_rk=dev_split.pb_rk,
        flat_scores=dev_lp,
        gate_probs=dev_gp,
    )
    dev_sm = summarize_dev5000_records(dev_recs, compute_ci=False, verify_anchors=(len(dev_split) == 5000))

    np.save(folds_dir / f"fold_{fold}_val_rows.npy", va_rows.astype(np.int64))
    np.save(folds_dir / f"fold_{fold}_oof_logits.npy", oof_lp)
    np.save(folds_dir / f"fold_{fold}_oof_gate_probs.npy", oof_gp)
    np.save(folds_dir / f"fold_{fold}_dev5000_logits.npy", dev_lp)
    np.save(folds_dir / f"fold_{fold}_dev5000_gate_probs.npy", dev_gp)

    meta = {
        "fold": fold,
        "n_folds": n_folds,
        "arm": "arm_e1_noid_jina_qwen3_8b",
        "trainable_params": n_params,
        "train_sessions": int(len(tr_rows)),
        "val_oof_sessions": int(len(va_rows)),
        "val_oof_cands": int(len(oof_lp)),
        "zero_user_overlap": True,
        "val_oof_metrics": oof_metrics,
        "dev5000_ALL": dev_sm["ALL"],
        "dev5000_TRAP": dev_sm.get("TRAP", {}),
        "elapsed_sec": round(time.time() - t0, 2),
        "finished_utc": now_utc_str(),
    }
    (folds_dir / f"fold_{fold}_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if artifact_stage1_dir:
        artifact_folds = artifact_stage1_dir.rstrip("/") + "/folds"
        for fn in (
            f"fold_{fold}_val_rows.npy",
            f"fold_{fold}_oof_logits.npy",
            f"fold_{fold}_oof_gate_probs.npy",
            f"fold_{fold}_dev5000_logits.npy",
            f"fold_{fold}_dev5000_gate_probs.npy",
            f"fold_{fold}_metrics.json",
        ):
            _publish_artifact(folds_dir / fn, f"{artifact_folds}/{fn}")
    print(
        f"[stage0 fold={fold}] DONE in {meta['elapsed_sec']}s | "
        f"OOF_MRR={oof_metrics['mrr']:.4f} ({oof_metrics['mrr_exact']:.6f}) | "
        f"dev5000_MRR={dev_sm['ALL']['mrr']:.4f} ({dev_sm['ALL']['mrr_exact']:.6f})",
        flush=True,
    )
    return meta


def _log_softmax_per_session(flat_logits: np.ndarray, cand_indptr: np.ndarray) -> np.ndarray:
    out = np.empty_like(flat_logits, dtype=np.float32)
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = flat_logits[cs:ce].astype(np.float64)
        mx = float(seg.max())
        lp = seg - (mx + float(np.log(np.exp(seg - mx).sum())))
        out[cs:ce] = lp.astype(np.float32)
    return out


def merge_stage0_oof_artifacts(
    cache_dir: str | Path,
    supplement_dir: str | Path,
    qwen8b_cache_dir: str | Path,
    jina_cache_dir: str | Path,
    out_dir: str | Path,
    n_folds: int = 5,
    artifact_stage1_dir: str | None = None,
    wait_timeout_sec: int = 1800,
    enforce_realistic_bounds: bool = True,
    require_strict_w2v: bool = True,
    expect_dev5000_len: int | None = 5000,
) -> dict[str, Any]:
    """Merges 5 user-disjoint OOF fold predictions of `arm_e1_noid_jina_qwen3_8b`, verifies bounds & `mem+pop==0.3424`,
    and uploads atomic `oof_manifest.json` to S3.
    """
    t0 = time.time()
    op = Path(out_dir)
    folds_dir = op / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    required_files = [
        *(f"fold_{k}_metrics.json" for k in range(n_folds)),
        *(f"fold_{k}_val_rows.npy" for k in range(n_folds)),
        *(f"fold_{k}_oof_logits.npy" for k in range(n_folds)),
        *(f"fold_{k}_oof_gate_probs.npy" for k in range(n_folds)),
        *(f"fold_{k}_dev5000_logits.npy" for k in range(n_folds)),
        *(f"fold_{k}_dev5000_gate_probs.npy" for k in range(n_folds)),
    ]

    if artifact_stage1_dir:
        artifact_folds = artifact_stage1_dir.rstrip("/") + "/folds"
        deadline = time.time() + wait_timeout_sec
        while True:
            missing = []
            for fn in required_files:
                lp = folds_dir / fn
                if not lp.exists() or lp.stat().st_size == 0:
                    ok = whh_config.try_publish_artifact(f"{artifact_folds}/{fn}", str(lp))
                    if not ok or not lp.exists() or lp.stat().st_size == 0:
                        missing.append(fn)
            if not missing:
                break
            if time.time() > deadline:
                raise TimeoutError(f"Timed out waiting for Stage-0 fold files on S3: missing={missing}")
            print(f"[stage0-merge] Waiting for {len(missing)} fold files ({missing[:3]}...)...", flush=True)
            time.sleep(6)

    train_split, dev_split, _, _, _ = load_stage1_jina_q8b_cache(
        cache_dir=cache_dir,
        supplement_dir=supplement_dir,
        qwen8b_cache_dir=qwen8b_cache_dir,
        jina_cache_dir=jina_cache_dir,
        use_w2v=False,
        use_jina_emb=False,
        require_strict_w2v=require_strict_w2v,
        expect_dev5000_len=expect_dev5000_len,
    )
    folds = assign_user_key_hash_folds(train_split.user_keys, n_folds=n_folds)
    fold_audit = assert_zero_user_overlap(train_split.user_keys, folds, n_folds=n_folds)

    n_train = len(train_split)
    c_train = int(train_split.cand_indptr[-1])
    c_dev = int(dev_split.cand_indptr[-1])

    train_oof_logits = np.full(c_train, np.nan, dtype=np.float32)
    train_oof_gate = np.full(n_train, np.nan, dtype=np.float32)
    row_covered = np.zeros(n_train, dtype=np.int32)

    dev_fold_lps = []
    dev_fold_gps = []
    fold_metas = []

    for k in range(n_folds):
        f_meta = json.loads((folds_dir / f"fold_{k}_metrics.json").read_text(encoding="utf-8"))
        fold_metas.append(f_meta)
        va_rows = np.load(folds_dir / f"fold_{k}_val_rows.npy")
        expected_rows = np.flatnonzero(folds == k)
        if not np.array_equal(va_rows, expected_rows):
            raise AssertionError(f"Fold {k} val_rows mismatch vs canonical md5(user_key) % {n_folds}!")

        oof_lp_k = np.load(folds_dir / f"fold_{k}_oof_logits.npy")
        oof_gp_k = np.load(folds_dir / f"fold_{k}_oof_gate_probs.npy")
        cur = 0
        for r in va_rows.tolist():
            cs, ce = int(train_split.cand_indptr[r]), int(train_split.cand_indptr[r + 1])
            cl = ce - cs
            train_oof_logits[cs:ce] = oof_lp_k[cur : cur + cl]
            cur += cl
            row_covered[r] += 1
        if cur != len(oof_lp_k):
            raise AssertionError(f"Fold {k} candidate length mismatch: {cur} != {len(oof_lp_k)}")
        train_oof_gate[va_rows] = oof_gp_k

        dev_fold_lps.append(np.load(folds_dir / f"fold_{k}_dev5000_logits.npy").astype(np.float64))
        dev_fold_gps.append(np.load(folds_dir / f"fold_{k}_dev5000_gate_probs.npy").astype(np.float64))

    if not np.all(row_covered == 1) or not np.all(np.isfinite(train_oof_logits)):
        raise AssertionError("FATAL: OOF coverage is not strictly 1-to-1 finite across all train_138k candidates!")

    dev_mean_raw = np.mean(np.stack(dev_fold_lps, axis=0), axis=0).astype(np.float32)
    dev5000_oof_logits = _log_softmax_per_session(dev_mean_raw, dev_split.cand_indptr)
    dev5000_oof_gate = np.mean(np.stack(dev_fold_gps, axis=0), axis=0).astype(np.float32)
    if dev5000_oof_logits.shape != (c_dev,) or not np.all(np.isfinite(dev5000_oof_logits)):
        raise AssertionError("Non-finite dev5000_oof_logits!")

    train_oof_metrics = compute_split_mrr_fast(train_split.cand_indptr, train_split.gold_idx, train_oof_logits)
    if enforce_realistic_bounds:
        oof_mrr = float(train_oof_metrics["mrr_exact"])
        if not (0.350 <= oof_mrr <= 0.440):
            raise AssertionError(
                f"OOF train MRR failed realism sanity check (expected ~0.37-0.38, NOT >0.45): got {oof_mrr:.6f}"
            )

    dev_recs = build_records_from_flat_scores(
        session_ids=dev_split.session_ids,
        user_keys=dev_split.user_keys,
        cls_list=dev_split.cls_list,
        trap=dev_split.trap,
        cand_indptr=dev_split.cand_indptr,
        gold_idx=dev_split.gold_idx,
        mp_rk=dev_split.mp_rk,
        pb_rk=dev_split.pb_rk,
        flat_scores=dev5000_oof_logits,
        gate_probs=dev5000_oof_gate,
    )
    dev_slices = summarize_dev5000_records(dev_recs, compute_ci=True, verify_anchors=(len(dev_split) == 5000))
    if enforce_realistic_bounds and len(dev_split) == 5000:
        dev_mrr = float(dev_slices["ALL"]["mrr_exact"])
        if not (0.368 <= dev_mrr <= 0.378):
            raise AssertionError(f"dev5000 5-fold arm_e1_noid_jina_qwen3_8b MRR out of expected ~0.371-0.372 range: {dev_mrr}")

    np.save(op / "train_oof_logits.npy", train_oof_logits)
    np.save(op / "train_indptr.npy", train_split.cand_indptr.astype(np.int64))
    np.save(op / "dev5000_oof_logits.npy", dev5000_oof_logits)
    np.save(op / "dev5000_indptr.npy", dev_split.cand_indptr.astype(np.int64))
    np.save(op / "train_oof_gate_probs.npy", train_oof_gate)
    np.save(op / "dev5000_oof_gate_probs.npy", dev5000_oof_gate)
    np.save(op / "train_folds.npy", folds)
    np.save(op / "train_session_ids.npy", train_split.session_ids.astype(np.int64))
    np.save(op / "dev5000_session_ids.npy", dev_split.session_ids.astype(np.int64))
    write_dev5000_ranks_parquet(
        dev_recs,
        str(op / "dev5000_oof_ranks.parquet"),
        expected_sids=dev_split.session_ids.tolist(),
    )

    manifest = {
        "stage": "stage0_5fold_user_disjoint_oof_stage1_jina_q8b",
        "arm": "arm_e1_noid_jina_qwen3_8b",
        "dense_tier": "qwen3_8b",
        "use_jina_v35": True,
        "trainable_params_per_fold": int(fold_metas[0]["trainable_params"]),
        "use_id_embeddings": False,
        "strict_train_cut_w2v_lt_1546477": True,
        "hard_locks": {
            "test_19790_touched": False,
            "dev_holdout_15738_touched": False,
            "product_key_used": False,
            "zero_user_overlap_across_5_folds": True,
            "dev5000_mem_pop_verified": dev_slices["ALL"]["mem_pop_mrr"],
        },
        "fold_audit": fold_audit,
        "arrays": {
            "train_oof_logits.npy": {"shape": list(train_oof_logits.shape), "dtype": "float32"},
            "train_indptr.npy": {"shape": list(train_split.cand_indptr.shape), "dtype": "int64"},
            "dev5000_oof_logits.npy": {"shape": list(dev5000_oof_logits.shape), "dtype": "float32"},
            "dev5000_indptr.npy": {"shape": list(dev_split.cand_indptr.shape), "dtype": "int64"},
        },
        "train_oof_metrics": train_oof_metrics,
        "dev5000_5fold_ensemble_slices": dev_slices,
        "dev5000_single_fold_mrrs": [float(m["dev5000_ALL"]["mrr_exact"]) for m in fold_metas],
        "fold_summaries": fold_metas,
        "elapsed_merge_sec": round(time.time() - t0, 2),
        "created_utc": now_utc_str(),
    }
    (op / "oof_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if artifact_stage1_dir:
        artifact_base = artifact_stage1_dir.rstrip("/")
        for fn in (
            "train_oof_logits.npy",
            "train_indptr.npy",
            "dev5000_oof_logits.npy",
            "dev5000_indptr.npy",
            "train_oof_gate_probs.npy",
            "dev5000_oof_gate_probs.npy",
            "train_folds.npy",
            "train_session_ids.npy",
            "dev5000_session_ids.npy",
            "dev5000_oof_ranks.parquet",
        ):
            _publish_artifact(op / fn, f"{artifact_base}/{fn}")
        _publish_artifact(op / "oof_manifest.json", f"{artifact_base}/oof_manifest.json")

    print(
        f"[stage0-merge] READY! train_oof_MRR={train_oof_metrics['mrr']:.4f} ({train_oof_metrics['mrr_exact']:.6f}) | "
        f"dev5000_5fold_MRR={dev_slices['ALL']['mrr']:.4f} ({dev_slices['ALL']['mrr_exact']:.6f}) | "
        f"mem+pop={dev_slices['ALL']['mem_pop_mrr']:.4f}",
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("fold", "merge", "all_sequential"), required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--supplement-dir", required=True)
    ap.add_argument("--qwen8b-cache-dir", required=True)
    ap.add_argument("--jina-cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-stage1-dir", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args(argv)

    if args.mode == "fold":
        run_stage0_fold_worker(
            fold=args.fold,
            n_folds=args.n_folds,
            cache_dir=args.cache_dir,
            supplement_dir=args.supplement_dir,
            qwen8b_cache_dir=args.qwen8b_cache_dir,
            jina_cache_dir=args.jina_cache_dir,
            out_dir=args.out_dir,
            artifact_stage1_dir=args.artifact_stage1_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_steps=args.max_steps,
        )
    elif args.mode == "merge":
        merge_stage0_oof_artifacts(
            cache_dir=args.cache_dir,
            supplement_dir=args.supplement_dir,
            qwen8b_cache_dir=args.qwen8b_cache_dir,
            jina_cache_dir=args.jina_cache_dir,
            out_dir=args.out_dir,
            n_folds=args.n_folds,
            artifact_stage1_dir=args.artifact_stage1_dir,
        )
    elif args.mode == "all_sequential":
        for k in range(args.n_folds):
            run_stage0_fold_worker(
                fold=k,
                n_folds=args.n_folds,
                cache_dir=args.cache_dir,
                supplement_dir=args.supplement_dir,
                qwen8b_cache_dir=args.qwen8b_cache_dir,
                jina_cache_dir=args.jina_cache_dir,
                out_dir=args.out_dir,
                artifact_stage1_dir=args.artifact_stage1_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                max_steps=args.max_steps,
            )
        merge_stage0_oof_artifacts(
            cache_dir=args.cache_dir,
            supplement_dir=args.supplement_dir,
            qwen8b_cache_dir=args.qwen8b_cache_dir,
            jina_cache_dir=args.jina_cache_dir,
            out_dir=args.out_dir,
            n_folds=args.n_folds,
            artifact_stage1_dir=args.artifact_stage1_dir,
        )


if __name__ == "__main__":
    main()
