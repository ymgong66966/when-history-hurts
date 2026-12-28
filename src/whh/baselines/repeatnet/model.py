"""Leakage-free RepeatNet (Ren et al., AAAI 2019) adapted for Personalized Search Reranking.

Uses ONLY stable `item_key` (zero `product_key` usage anywhere) and canonical `first_positive`
target supervision/evaluation:
  1. Entity & sequential historical event encoder (strictly `< TRAIN_CUT` train-fitted w2v text +
     train-only category_key + brand + seller + behavior type {click, purchase, query} +
     log1p(T - t_h) recency) -> GRU.
  2. Query- & candidate-pool-conditioned Repeat-Explore switch [P(repeat), P(explore)],
     cleanly enforcing P(repeat)=0, P(explore)=1 when exact-item copy support C_repeat is empty.
  3. Repeat Mode Decoder (AAAI 2019 Eq. 7): additive attention copy pointer over active historical
     positions t=1..L matching C strictly at exact `item_key` level (`P_repeat(c) = sum_{t: h_t == c} P_ptr(t)`),
     normalized so sum_{c in C_repeat} P_repeat(c) == 1.0.
  4. Explore Mode Decoder (AAAI 2019 Eq. 10): query-conditioned attentive explore context c_exp +
     bilinear & MLP candidate scorer (pure sequence for "RepeatNet (AAAI 2019)"; with strictly
     causal item/query/category/seller priors for "RepeatNet + Causal Priors"), applying disjoint
     support masking (c in C_repeat masked to -inf unless C_repeat == C) so
     sum_{c in C \\ C_repeat} P_explore(c) == 1.0.
  5. Piecewise probability mixture P(c | H, q) = P(repeat) P_repeat(c) + P(explore) P_explore(c)
     trained with canonical first-positive negative log-likelihood loss.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RepeatNetConfig:
    w2v_dim: int = 128
    num_categories: int = 4096
    num_brands: int = 16384
    num_sellers: int = 32768
    cat_emb_dim: int = 32
    brand_emb_dim: int = 32
    seller_emb_dim: int = 16
    type_emb_dim: int = 16
    prior_dim: int = 32
    pool_gate_dim: int = 14
    d_model: int = 256
    dropout: float = 0.1
    pure_sequence: bool = False


def _safe_masked_log_softmax(
    scores: torch.Tensor, mask: torch.Tensor, dim: int = -1
) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-safe masked log_softmax and probability tensor.

    Where `mask` has >= 1 True along `dim`, returns exact masked log_softmax on True
    positions (and 0.0 placeholder on False positions so downstream sums/logaddexp
    never encounter `-inf - (-inf) = NaN` in backward) alongside exact masked probs
    (0.0 on False positions, summing to 1.0 on active slices).
    """
    has_any = mask.any(dim=dim, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    masked_scores = torch.where(safe_mask, scores, torch.full_like(scores, float("-inf")))
    raw_log_probs = F.log_softmax(masked_scores, dim=dim)
    finite_log_probs = torch.where(mask, raw_log_probs, torch.zeros_like(raw_log_probs))
    probs = torch.where(mask, torch.exp(finite_log_probs), torch.zeros_like(finite_log_probs))
    return finite_log_probs, probs


def _safe_masked_attention(scores: torch.Tensor, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """scores: [B, L], values: [B, L, D], mask: [B, L] bool -> context [B, D]."""
    _, weights = _safe_masked_log_softmax(scores, mask, dim=-1)
    return torch.bmm(weights.unsqueeze(1), values).squeeze(1)


class RepeatNetReranker(nn.Module):
    """RepeatNet neural exact-item copy-vs-explore mixture reranker."""

    def __init__(self, cfg: RepeatNetConfig):
        super().__init__()
        self.cfg = cfg
        self.pure_sequence = bool(cfg.pure_sequence)
        d = cfg.d_model
        eff_prior_dim = 0 if self.pure_sequence else cfg.prior_dim
        eff_gate_dim = 5 if self.pure_sequence else cfg.pool_gate_dim

        # Shared categorical embeddings (0 reserved strictly for PAD, 1 for UNK)
        self.cat_emb = nn.Embedding(cfg.num_categories, cfg.cat_emb_dim, padding_idx=0)
        self.brand_emb = nn.Embedding(cfg.num_brands, cfg.brand_emb_dim, padding_idx=0)
        self.seller_emb = nn.Embedding(cfg.num_sellers, cfg.seller_emb_dim, padding_idx=0)
        # Historical event behavior type: 0=PAD, 1=click, 2=purchase, 3=query
        self.type_emb = nn.Embedding(4, cfg.type_emb_dim, padding_idx=0)

        self.recency_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 16),
        )

        hist_in_dim = (
            cfg.w2v_dim
            + cfg.cat_emb_dim
            + cfg.brand_emb_dim
            + cfg.seller_emb_dim
            + cfg.type_emb_dim
            + 16
        )
        self.hist_in_proj = nn.Sequential(
            nn.Linear(hist_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.gru = nn.GRU(input_size=d, hidden_size=d, num_layers=1, batch_first=True)
        self.empty_hist_state = nn.Parameter(torch.zeros(d))

        # Query encoder conditioned on query w2v + candidate-pool mean semantic context
        cand_base_dim = cfg.w2v_dim + cfg.cat_emb_dim + cfg.brand_emb_dim + cfg.seller_emb_dim
        self.pool_ctx_proj = nn.Sequential(
            nn.Linear(cand_base_dim, d // 2),
            nn.LayerNorm(d // 2),
            nn.GELU(),
        )
        self.query_proj = nn.Sequential(
            nn.Linear(cfg.w2v_dim + d // 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # 1) Repeat-Explore Mechanism (P(repeat), P(explore))
        self.re_W = nn.Linear(d, d, bias=False)
        self.re_U = nn.Linear(d, d, bias=False)
        self.re_Q = nn.Linear(d, d, bias=True)
        self.re_v = nn.Linear(d, 1, bias=False)
        self.re_switch_mlp = nn.Sequential(
            nn.Linear(3 * d + eff_gate_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

        # 2) Repeat Mode Decoder (Additive Attention Copy Pointer over exact-item active history)
        self.rep_W = nn.Linear(d, d, bias=False)
        self.rep_U = nn.Linear(d, d, bias=False)
        self.rep_Q = nn.Linear(d, d, bias=False)
        self.rep_E = nn.Linear(3, d, bias=True)
        self.rep_v = nn.Linear(d, 1, bias=False)

        # 3) Explore Mode Decoder (Attentive explore context + bilinear/MLP candidate matcher)
        self.exp_W = nn.Linear(d, d, bias=False)
        self.exp_U = nn.Linear(d, d, bias=False)
        self.exp_Q = nn.Linear(d, d, bias=True)
        self.exp_v = nn.Linear(d, 1, bias=False)

        self.cand_proj = nn.Sequential(
            nn.Linear(cand_base_dim + eff_prior_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.bi_exp = nn.Linear(d, d, bias=False)
        self.bi_query = nn.Linear(d, d, bias=False)
        self.exp_mlp = nn.Sequential(
            nn.Linear(3 * d + eff_prior_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        if self.pure_sequence:
            self.exp_prior_linear: nn.Linear | None = None
            self.register_buffer("alpha_base_prior", torch.tensor(0.0))
            self.beta_w2v_qc: nn.Parameter | None = nn.Parameter(torch.tensor(2.0))
        else:
            self.exp_prior_linear = nn.Linear(cfg.prior_dim, 1)
            self.alpha_base_prior = nn.Parameter(torch.tensor(1.0))
            self.beta_w2v_qc = None

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if "hist_prod_key" in batch or "cand_prod_key" in batch:
            raise ValueError("product_key is banned in RepeatNet; pass hist_item_key and cand_item_key only.")

        hist_w2v = batch["hist_w2v"].float()            # [B, L, 128]
        hist_cat_id = batch["hist_cat_id"]              # [B, L]
        hist_brand_id = batch["hist_brand_id"]          # [B, L]
        hist_seller_id = batch["hist_seller_id"]        # [B, L]
        hist_type_id = batch["hist_type_id"]            # [B, L] (0=PAD,1=click,2=purchase,3=query)
        hist_recency = batch["hist_recency"].float()    # [B, L]
        hist_valid = batch["hist_valid"].bool()         # [B, L]
        hist_lengths = batch["hist_lengths"]            # [B]
        hist_item_key = batch["hist_item_key"]          # [B, L]

        query_w2v = batch["query_w2v"].float()          # [B, 128]
        pool_gate_feats = batch["pool_gate_feats"].float()  # [B, G]

        cand_w2v = batch["cand_w2v"].float()            # [B, M, 128]
        cand_cat_id = batch["cand_cat_id"]              # [B, M]
        cand_brand_id = batch["cand_brand_id"]          # [B, M]
        cand_seller_id = batch["cand_seller_id"]        # [B, M]
        cand_priors = batch["cand_priors"].float()      # [B, M, P]
        cand_base_prior = batch["cand_base_prior"].float()  # [B, M]
        cand_valid = batch["cand_valid"].bool()         # [B, M]
        cand_item_key = batch["cand_item_key"]          # [B, M]

        bsz, seq_len, _ = hist_w2v.shape
        d = self.cfg.d_model
        device = hist_w2v.device

        # --- Step 1: Identify Exact-Item Repeat Support C_repeat vs Non-Repeat Support C \ C_repeat ---
        is_hist_item_ev = hist_valid & (hist_type_id != 3)
        valid_pair = is_hist_item_ev.unsqueeze(2) & cand_valid.unsqueeze(1)  # [B, L, M]
        match_tc = valid_pair & (hist_item_key.unsqueeze(2) == cand_item_key.unsqueeze(1))  # [B, L, M]

        active_hist = match_tc.any(dim=2)                     # [B, L]
        is_repeat_cand = match_tc.any(dim=1)                  # [B, M]
        is_non_repeat_cand = cand_valid & (~is_repeat_cand)   # [B, M]
        has_repeat_support = is_repeat_cand.any(dim=1)        # [B]
        has_non_repeat_support = is_non_repeat_cand.any(dim=1)  # [B]

        # --- Step 2: Encode History Sequence via GRU + Encode Current Query ---
        pos_idx = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
        denom_len = hist_lengths.clamp(min=1).to(torch.float32).unsqueeze(1)
        rel_age_in_seq = ((denom_len - 1.0 - pos_idx) / denom_len).clamp(min=0.0, max=1.0)
        is_purch_ev = (hist_type_id == 2).to(torch.float32)
        is_item_ev_f = is_hist_item_ev.to(torch.float32)
        rec_feat = self.recency_mlp(
            torch.stack([hist_recency, rel_age_in_seq, is_purch_ev, is_item_ev_f], dim=-1)
        )

        hist_in = torch.cat(
            [
                hist_w2v,
                self.cat_emb(hist_cat_id),
                self.brand_emb(hist_brand_id),
                self.seller_emb(hist_seller_id),
                self.type_emb(hist_type_id),
                rec_feat,
            ],
            dim=-1,
        )
        x_hist = self.hist_in_proj(hist_in) * hist_valid.unsqueeze(-1).to(torch.float32)
        h_enc, _ = self.gru(x_hist)  # [B, L, D], causal left-to-right
        h_enc = h_enc * hist_valid.unsqueeze(-1).to(torch.float32)

        last_idx = (hist_lengths - 1).clamp(min=0)
        batch_arange = torch.arange(bsz, device=device)
        gathered_last = h_enc[batch_arange, last_idx]
        has_any_hist = (hist_lengths > 0).unsqueeze(-1)
        h_last = torch.where(has_any_hist, gathered_last, self.empty_hist_state.unsqueeze(0).expand(bsz, -1))

        cand_base = torch.cat(
            [
                cand_w2v,
                self.cat_emb(cand_cat_id),
                self.brand_emb(cand_brand_id),
                self.seller_emb(cand_seller_id),
            ],
            dim=-1,
        )
        cand_valid_f = cand_valid.unsqueeze(-1).to(torch.float32)
        pool_mean_base = (cand_base * cand_valid_f).sum(dim=1) / cand_valid_f.sum(dim=1).clamp(min=1.0)
        pool_ctx = self.pool_ctx_proj(pool_mean_base)
        e_q = self.query_proj(torch.cat([query_w2v, pool_ctx], dim=-1))  # [B, D]

        if self.pure_sequence:
            e_c = self.cand_proj(cand_base)
        else:
            e_c = self.cand_proj(torch.cat([cand_base, cand_priors], dim=-1))

        # --- Step 3: Repeat-Explore Mechanism [P(repeat), P(explore)] ---
        re_attn_scores = self.re_v(
            torch.tanh(
                self.re_W(h_enc) + self.re_U(h_last).unsqueeze(1) + self.re_Q(e_q).unsqueeze(1)
            )
        ).squeeze(-1)
        c_re = _safe_masked_attention(re_attn_scores, h_enc, hist_valid)  # [B, D]

        if self.pure_sequence:
            n_c_f = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
            n_rep_f = is_repeat_cand.to(torch.float32).sum(dim=1)
            has_pur_match_f = (
                (match_tc & (hist_type_id == 2).unsqueeze(2)).any(dim=1).any(dim=1).to(torch.float32)
            )
            gate_feats_use = torch.stack(
                [
                    torch.log1p(n_c_f) / 5.0,
                    torch.log1p(n_rep_f) / 3.0,
                    n_rep_f / n_c_f,
                    has_pur_match_f,
                    torch.log1p(hist_lengths.to(torch.float32)) / 4.0,
                ],
                dim=-1,
            )
        else:
            gate_feats_use = pool_gate_feats

        re_switch_logits = self.re_switch_mlp(
            torch.cat([c_re, h_last, e_q, gate_feats_use], dim=-1)
        )  # [B, 2]
        log_re_raw = F.log_softmax(re_switch_logits, dim=-1)
        # Mask P(repeat)=0, P(explore)=1 whenever exact-item copy support C_repeat is empty
        zeros_b = torch.zeros((bsz,), device=device, dtype=log_re_raw.dtype)
        safe_log_p_repeat_gate = torch.where(has_repeat_support, log_re_raw[:, 0], zeros_b)
        safe_log_p_explore_gate = torch.where(has_repeat_support, log_re_raw[:, 1], zeros_b)
        p_repeat_gate = torch.where(has_repeat_support, torch.exp(log_re_raw[:, 0]), zeros_b)
        p_explore_gate = torch.where(has_repeat_support, torch.exp(log_re_raw[:, 1]), torch.ones_like(zeros_b))

        # --- Step 4: Repeat Mode Decoder (Exact-Item Copy Pointer AAAI 2019 Eq. 7 -> P_repeat(c)) ---
        hist_q_cos = F.cosine_similarity(hist_w2v, query_w2v.unsqueeze(1), dim=-1, eps=1e-6) * is_item_ev_f
        ptr_cues = torch.stack([is_purch_ev, hist_recency, hist_q_cos], dim=-1)

        s_ptr = self.rep_v(
            torch.tanh(
                self.rep_W(h_enc)
                + self.rep_U(h_last).unsqueeze(1)
                + self.rep_Q(e_q).unsqueeze(1)
                + self.rep_E(ptr_cues)
            )
        ).squeeze(-1)  # [B, L]
        log_p_ptr, p_ptr = _safe_masked_log_softmax(s_ptr, active_hist, dim=-1)  # [B, L]

        # Exact item_key match assignment (1.0 on unique matching candidate; uniform if C had duplicate item_keys)
        u_tc = torch.zeros_like(match_tc, dtype=s_ptr.dtype)
        log_w_c_given_t, w_c_given_t = _safe_masked_log_softmax(u_tc, match_tc, dim=-1)  # [B, L, M]

        p_repeat_cands = (p_ptr.unsqueeze(2) * w_c_given_t).sum(dim=1)  # [B, M]

        joint_log_tc = log_p_ptr.unsqueeze(2) + log_w_c_given_t  # [B, L, M]
        has_t_for_c = match_tc.any(dim=1, keepdim=True)          # [B, 1, M]
        safe_match_tc = torch.where(has_t_for_c, match_tc, torch.ones_like(match_tc))
        masked_joint_tc = torch.where(
            safe_match_tc, joint_log_tc, torch.full_like(joint_log_tc, float("-inf"))
        )
        raw_log_p_repeat = torch.logsumexp(masked_joint_tc, dim=1)
        safe_log_p_repeat_cands = torch.where(
            is_repeat_cand, raw_log_p_repeat, torch.zeros_like(raw_log_p_repeat)
        )

        # --- Step 5: Explore Mode Decoder (Disjoint Support Masking AAAI 2019 Eq. 10 -> P_explore(c)) ---
        exp_attn_scores = self.exp_v(
            torch.tanh(
                self.exp_W(h_enc) + self.exp_U(h_last).unsqueeze(1) + self.exp_Q(e_q).unsqueeze(1)
            )
        ).squeeze(-1)
        c_exp = _safe_masked_attention(exp_attn_scores, h_enc, hist_valid)  # [B, D]

        scale_d = 1.0 / math.sqrt(float(d))
        s_bi_exp = (self.bi_exp(c_exp).unsqueeze(1) * e_c).sum(dim=-1) * scale_d
        s_bi_q = (self.bi_query(e_q).unsqueeze(1) * e_c).sum(dim=-1) * scale_d
        if self.pure_sequence:
            assert self.beta_w2v_qc is not None
            s_mlp = self.exp_mlp(
                torch.cat([e_c, c_exp.unsqueeze(1) * e_c, e_q.unsqueeze(1) * e_c], dim=-1)
            ).squeeze(-1)
            s_w2v_qc = self.beta_w2v_qc * F.cosine_similarity(
                cand_w2v, query_w2v.unsqueeze(1), dim=-1, eps=1e-6
            )
            z_explore = s_bi_exp + s_bi_q + s_mlp + s_w2v_qc  # [B, M] (zero handcrafted priors)
        else:
            assert self.exp_prior_linear is not None
            s_mlp = self.exp_mlp(
                torch.cat([e_c, c_exp.unsqueeze(1) * e_c, e_q.unsqueeze(1) * e_c, cand_priors], dim=-1)
            ).squeeze(-1)
            s_prior = self.exp_prior_linear(cand_priors).squeeze(-1) + self.alpha_base_prior * cand_base_prior
            z_explore = s_bi_exp + s_bi_q + s_mlp + s_prior  # [B, M]

        # RepeatNet Eq. (10): mask c in C_repeat to -inf before softmax unless all candidates are in C_repeat
        explore_mask = torch.where(has_non_repeat_support.unsqueeze(1), is_non_repeat_cand, cand_valid)
        safe_log_p_explore_cands, p_explore_cands = _safe_masked_log_softmax(z_explore, explore_mask, dim=-1)

        # --- Step 6: Piecewise Probability Mixture P(c | H, q) ---
        probs = (
            p_repeat_gate.unsqueeze(1) * p_repeat_cands
            + p_explore_gate.unsqueeze(1) * p_explore_cands
        ) * cand_valid.to(torch.float32)

        safe_rep_term = safe_log_p_repeat_gate.unsqueeze(1) + safe_log_p_repeat_cands
        safe_exp_term = safe_log_p_explore_gate.unsqueeze(1) + safe_log_p_explore_cands
        both_terms_valid = is_repeat_cand & explore_mask
        log_probs_valid = torch.where(
            both_terms_valid,
            torch.logaddexp(safe_rep_term, safe_exp_term),
            torch.where(is_repeat_cand, safe_rep_term, safe_exp_term),
        )
        log_probs = torch.where(cand_valid, log_probs_valid, torch.full_like(log_probs_valid, float("-inf")))

        return {
            "probs": probs,
            "log_probs": log_probs,
            "log_probs_finite": log_probs_valid,
            "p_repeat_gate": p_repeat_gate,
            "p_explore_gate": p_explore_gate,
            "p_repeat_cands": p_repeat_cands,
            "p_explore_cands": p_explore_cands,
            "is_repeat_cand": is_repeat_cand,
            "has_repeat_support": has_repeat_support,
            "has_non_repeat_support": has_non_repeat_support,
        }


def first_positive_nll_loss(log_probs_finite: torch.Tensor, first_pos_idx: torch.Tensor) -> torch.Tensor:
    """Canonical single-target negative log-likelihood on `first_pos_idx`:
       L = mean_b [ - log P(c_{first_pos_b} | H_b, q_b) ]
    """
    gathered = log_probs_finite.gather(1, first_pos_idx.long().unsqueeze(1)).squeeze(1)
    return (-gathered).mean()
