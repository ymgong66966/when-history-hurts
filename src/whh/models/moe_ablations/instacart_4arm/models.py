"""Symmetric 4-arm Personalized Reranking Architecture on Instacart `english_bench/build/v2`.

Arms (sharing identical W2V query-item tower, pointwise trunk, and 2-layer Bidirectional Listwise
TransformerEncoder, differing strictly in personalization / partition mechanism):
  1. `no_hist`      : Strictly zeroes all user-history scalar features (`non_hist_mask`) AND disables
                      `<T` user-history cross-attention (`u_hist = 0`, `is_old = False`), ranking via
                      unified global `log_softmax`.
  2. `single_list`  : Full `{37d + <T cadence + 128d W2V + <T ESU/DIN cross-attention + offline rel}`
                      under one flat global `log_softmax` (no Old/New expert split, no partition gate).
  3. `separate_moe` : Separate-Simplex Probability-Space MoE (`is_old = (x_raw[..., 0] > 0.5)` ONLY):
                      normalizes Old & New experts on separate simplices then mixes by `sigmoid(gl)` —
                      negative-control ablation demonstrating `log(|New|/|Old|)` partition-size bias.
  4. `logit_moe`    : Unified Global-Softmax Logit-Space Gated MoE (`SymmetricLogitSpaceMoEHead`-style):
                      fuses `rep_l + bonus` (Old) and `exp_l - bonus` (New) in logit space BEFORE one
                      single global `log_softmax`, eliminating simplex cardinality bias.

Hard Guardrails:
  - `is_old = (x_raw[..., 0] > 0.5)` (`exact_buy` ONLY — NEVER `x_raw[..., 6]` `same_cat_buy`!).
  - Zero `sessions.parquet` `cls`/`trap` labels in `forward()` or `compute_fasttrack_loss()`:
    mixed-session gate calibration supervises `gl[is_mixed]` strictly against
    `q_old = is_old[row, first_gold_idx].float()`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ARM_NAMES


@dataclass
class FastTrackModelConfig:
    arm: str
    in_features: int
    n_rel_backbones: int = 1
    d_w2v_proj: int = 64
    d_hist: int = 96
    hist_heads: int = 4
    trunk_hidden: int = 512
    d_model: int = 256
    nhead: int = 8
    tf_layers: int = 2
    dropout: float = 0.15
    clamp_std: float = 8.0
    init_alpha_rel: float = 0.35
    hn_weight: float = 0.15
    hn_margin: float = 0.40
    gate_weight: float = 0.25
    delta_l2: float = 1e-4

    def __post_init__(self) -> None:
        if self.arm not in ARM_NAMES:
            raise ValueError(f"Unknown arm {self.arm!r}; expected one of {ARM_NAMES}")
        if self.d_hist % self.hist_heads != 0:
            raise ValueError(f"d_hist={self.d_hist} must be divisible by hist_heads={self.hist_heads}")


def _masked_max_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    filled = torch.where(safe_mask, x, torch.full_like(x, -1e9))
    res = filled.max(dim=1).values
    return torch.where(has_any.squeeze(1), res, torch.zeros_like(res))


def _masked_min_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    filled = torch.where(safe_mask, x, torch.full_like(x, 1e9))
    res = filled.min(dim=1).values
    return torch.where(has_any.squeeze(1), res, torch.zeros_like(res))


def _masked_argmax_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    filled = torch.where(safe_mask, x, torch.full_like(x, -1e9))
    return filled.argmax(dim=1)


def _safe_masked_log_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Computes masked `log_softmax` without NaN forward/backward values on all-False rows."""
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    masked_sc = torch.where(safe_mask, scores, torch.full_like(scores, float("-inf")))
    lp = F.log_softmax(masked_sc, dim=-1)
    return torch.where(mask, lp, torch.zeros_like(lp))


class TargetHistoryCrossAttention(nn.Module):
    """4-head SIM/ESU target-item cross-attention over `Top-48` `<T` purchased items (all + non-self)."""

    def __init__(self, d_w2v_proj: int = 64, d_hist: int = 96, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_hist = d_hist
        self.num_heads = num_heads
        self.head_dim = d_hist // num_heads
        self.scale = 1.0 / (self.head_dim ** 0.5)

        self.event_proj = nn.Sequential(
            nn.Linear(128 + 3, d_hist),
            nn.LayerNorm(d_hist),
            nn.GELU(),
        )
        self.q_proj = nn.Linear(2 * d_w2v_proj, d_hist)
        self.k_proj = nn.Linear(d_hist, d_hist)
        self.v_proj = nn.Linear(d_hist, d_hist)
        self.out_proj = nn.Sequential(
            nn.Linear(2 * d_hist, d_hist),
            nn.LayerNorm(d_hist),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid_3d: torch.Tensor,
    ) -> torch.Tensor:
        # q: [B, M, H, Dh], k/v: [B, L, H, Dh], valid_3d: [B, M, L]
        bsz, m_len, _, _ = q.shape
        q_t = q.permute(0, 2, 1, 3)  # [B, H, M, Dh]
        k_t = k.permute(0, 2, 3, 1)  # [B, H, Dh, L]
        v_t = v.permute(0, 2, 1, 3)  # [B, H, L, Dh]

        has_any = valid_3d.any(dim=-1, keepdim=True)  # [B, M, 1]
        safe_valid = torch.where(has_any, valid_3d, torch.ones_like(valid_3d))

        scores = torch.matmul(q_t, k_t) * self.scale  # [B, H, M, L]
        scores = scores.masked_fill(~safe_valid.unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_t).permute(0, 2, 1, 3).reshape(bsz, m_len, self.d_hist)
        return ctx * has_any.to(ctx.dtype)

    def forward(
        self,
        e_c: torch.Tensor,
        e_q_exp: torch.Tensor,
        cand_iks: torch.Tensor,
        hist_iks: torch.Tensor,
        hist_w2v: torch.Tensor,
        hist_meta: torch.Tensor,
    ) -> torch.Tensor:
        bsz, m_len, _ = e_c.shape
        l_len = hist_iks.shape[1]
        if l_len == 0:
            return e_c.new_zeros((bsz, m_len, self.d_hist))

        ev = self.event_proj(torch.cat([hist_w2v, hist_meta], dim=-1))  # [B, L, Dh_tot]
        q = self.q_proj(torch.cat([e_c, e_q_exp], dim=-1)).view(bsz, m_len, self.num_heads, self.head_dim)
        k = self.k_proj(ev).view(bsz, l_len, self.num_heads, self.head_dim)
        v = self.v_proj(ev).view(bsz, l_len, self.num_heads, self.head_dim)

        h_valid = (hist_iks > 0).unsqueeze(1).expand(bsz, m_len, l_len)
        ns_valid = h_valid & (cand_iks.unsqueeze(2) != hist_iks.unsqueeze(1))

        ctx_all = self._attend(q, k, v, h_valid)
        ctx_ns = self._attend(q, k, v, ns_valid)
        return self.out_proj(torch.cat([ctx_all, ctx_ns], dim=-1))


class InstacartV2FastTrackModel(nn.Module):
    """Symmetric 4-arm Listwise Transformer / MoE Reranker on Instacart `english_bench/build/v2`."""

    def __init__(
        self,
        cfg: FastTrackModelConfig,
        non_hist_mask_np: np.ndarray,
        item_w2v_norm_np: np.ndarray,
        query_w2v_norm_np: np.ndarray,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.arm = cfg.arm
        self.is_moe = cfg.arm in ("separate_moe", "logit_moe")
        fin = cfg.in_features
        dw = cfg.d_w2v_proj
        dh = cfg.d_hist
        d = cfg.d_model

        if non_hist_mask_np.shape != (fin,):
            raise ValueError(f"non_hist_mask shape {non_hist_mask_np.shape} != ({fin},)")

        self.register_buffer("non_hist_mask", torch.from_numpy(non_hist_mask_np.astype(np.float32, copy=True)))
        self.register_buffer("item_w2v_table", torch.from_numpy(item_w2v_norm_np.astype(np.float16, copy=True)))
        self.register_buffer("query_w2v_table", torch.from_numpy(query_w2v_norm_np.astype(np.float16, copy=True)))

        # Shared non-history query-candidate W2V interaction tower (active in all 4 arms)
        self.cand_w2v_proj = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, dw),
            nn.GELU(),
        )
        self.query_w2v_proj = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, dw),
            nn.GELU(),
        )
        self.qc_interact_proj = nn.Sequential(
            nn.Linear(4 * dw, dw),
            nn.LayerNorm(dw),
            nn.GELU(),
        )

        # Target-history ESU/DIN cross-attention (strictly zeroed when arm == 'no_hist')
        self.hist_attn = TargetHistoryCrossAttention(
            d_w2v_proj=dw,
            d_hist=dh,
            num_heads=cfg.hist_heads,
            dropout=cfg.dropout,
        )

        # Shared pointwise MLP trunk + 2-layer Bidirectional Listwise TransformerEncoder
        trunk_in = fin + dw + dh
        self.pt_trunk = nn.Sequential(
            nn.Linear(trunk_in, cfg.trunk_hidden),
            nn.LayerNorm(cfg.trunk_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.trunk_hidden, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.nhead,
            dim_feedforward=d * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.listwise_tf = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg.tf_layers,
            enable_nested_tensor=False,
        )
        self.ctx_scale = nn.Parameter(torch.tensor(0.25))

        # Shared non-history base anchor (base_prior + offline pretrained relevance z-scores)
        self.alpha_base = nn.Parameter(torch.tensor(1.0))
        init_rel_each = float(cfg.init_alpha_rel) / float(max(1, cfg.n_rel_backbones))
        self.alpha_rels = nn.Parameter(torch.full((cfg.n_rel_backbones,), init_rel_each, dtype=torch.float32))

        self.exp_head = nn.Linear(d, 1)
        self.exp_direct = nn.Linear(fin, 1)
        nn.init.zeros_(self.exp_head.weight)
        nn.init.zeros_(self.exp_head.bias)
        nn.init.zeros_(self.exp_direct.weight)
        nn.init.zeros_(self.exp_direct.bias)

        if self.is_moe:
            self.rep_head = nn.Linear(d, 1)
            self.rep_direct = nn.Linear(fin, 1)
            self.gate_scalar_dim = 26
            self.gate_emb = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, 64),
                nn.GELU(),
            )
            self.gate_net = nn.Sequential(
                nn.Linear(self.gate_scalar_dim + 64 * 3, 128),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(128, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            if self.arm == "logit_moe":
                self.gate_scale = nn.Parameter(torch.tensor(2.0))
            else:
                self.register_parameter("gate_scale", None)

            for lin in (self.rep_head, self.rep_direct, self.gate_net[-1]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def _compute_gate_logit(
        self,
        x_raw: torch.Tensor,
        rel_primary_z: torch.Tensor,
        h_ctx: torch.Tensor,
        exp_l: torch.Tensor,
        rep_l: torch.Tensor,
        is_old: torch.Tensor,
        is_new: torch.Tensor,
    ) -> torch.Tensor:
        """Query-conditioned `[gsc, h_new, h_old, h_new - h_old]` differential session gate."""
        bsz, k_len = is_old.shape
        n_old_f = is_old.to(torch.float32).sum(dim=1)
        n_new_f = is_new.to(torch.float32).sum(dim=1)
        n_tot_f = float(max(1, k_len))

        max_old_rep = _masked_max_2d(rep_l, is_old)
        max_old_exp = _masked_max_2d(exp_l, is_old)
        max_new_exp = _masked_max_2d(exp_l, is_new)

        # Scalar diagnostics strictly from <T features, partition cardinalities, and offline query-title relevance
        gsc = torch.stack(
            [
                _masked_max_2d(x_raw[..., 0], is_old),   # exact_buy
                _masked_max_2d(x_raw[..., 1], is_old),   # repeat_2plus_buy
                _masked_max_2d(x_raw[..., 2], is_old),   # recency_inv_event_rank
                _masked_max_2d(x_raw[..., 3], is_old),   # log_hist_item_cnt
                _masked_min_2d(x_raw[..., 4], is_old),   # min log_order_age_gap
                _masked_max_2d(x_raw[..., 5], is_old),   # user_item_order_rate
                _masked_max_2d(x_raw[..., 37], is_old),  # cad_bought_prev_order (idx 37)
                _masked_max_2d(x_raw[..., 42], is_old),  # cad_habit_due_bell (idx 42)
                torch.log1p(n_old_f) / 3.0,
                torch.log1p(n_new_f) / 4.0,
                n_old_f / n_tot_f,
                torch.log((n_new_f + 1.0) / (n_old_f + 1.0)) / 4.0,
                max_old_rep,
                max_old_exp,
                max_new_exp,
                max_new_exp - max_old_rep,
                max_new_exp - max_old_exp,
                _masked_max_2d(rel_primary_z, is_new) - _masked_max_2d(rel_primary_z, is_old),
                _masked_max_2d(x_raw[..., 15], is_new) - _masked_max_2d(x_raw[..., 15], is_old),  # bm25_z diff
                _masked_max_2d(x_raw[..., 46], is_new) - _masked_max_2d(x_raw[..., 46], is_old),  # w2v_q_z diff
                _masked_max_2d(x_raw[..., 11], is_new),  # cross_jaccard_recent_non_mem
                _masked_max_2d(x_raw[..., 33], is_new),  # max_copurchase_cosine_non_self on New
                x_raw[:, 0, 16],                         # user_repeat_rate
                x_raw[:, 0, 17],                         # log_user_prior_orders
                x_raw[:, 0, 18],                         # user_aisle_concentration
                x_raw[:, 0, 19],                         # log_user_prior_len
            ],
            dim=-1,
        )
        b_new = _masked_argmax_2d(exp_l, is_new)
        b_old = _masked_argmax_2d(rep_l, is_old)
        b_idx = torch.arange(bsz, device=is_old.device)
        hn = self.gate_emb(h_ctx[b_idx, b_new])
        ho = self.gate_emb(h_ctx[b_idx, b_old])
        return self.gate_net(torch.cat([gsc, hn, ho, hn - ho], dim=-1)).squeeze(-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cands = batch["cands"].long()                  # [B, 50]
        qids = batch["qids"].long()                    # [B]
        cand_bp = batch["cand_bp"].to(torch.float32)   # [B, 50]
        rel_z = batch["cand_rel_z"].to(torch.float32)  # [B, 50, B_rel]
        x_norm = torch.clamp(batch["cand_x_norm"].to(torch.float32), -self.cfg.clamp_std, self.cfg.clamp_std)
        x_raw = batch["cand_x_raw"].to(torch.float32)

        bsz, m_len = cands.shape

        if self.arm == "no_hist":
            mask = self.non_hist_mask.view(1, 1, -1)
            x_norm = x_norm * mask
            x_raw = x_raw * mask

        cand_w2v = self.item_w2v_table[cands].to(torch.float32)                # [B, 50, 128]
        query_w2v = self.query_w2v_table[qids].to(torch.float32).unsqueeze(1)  # [B, 1, 128]

        e_c = self.cand_w2v_proj(cand_w2v)                                     # [B, 50, dw]
        e_q = self.query_w2v_proj(query_w2v).expand_as(e_c)                    # [B, 50, dw]
        h_qc = self.qc_interact_proj(torch.cat([e_c, e_q, e_c * e_q, (e_c - e_q).abs()], dim=-1))

        if self.arm == "no_hist":
            u_hist = e_c.new_zeros((bsz, m_len, self.cfg.d_hist))
        else:
            hist_iks = batch["hist_iks"].long()                                # [B, 48]
            hist_meta = batch["hist_meta"].to(torch.float32)                   # [B, 48, 3]
            hist_w2v = self.item_w2v_table[hist_iks].to(torch.float32)         # [B, 48, 128]
            u_hist = self.hist_attn(e_c, e_q, cands, hist_iks, hist_w2v, hist_meta)

        h_pt = self.pt_trunk(torch.cat([x_norm, h_qc, u_hist], dim=-1))
        h_ctx = h_pt + self.ctx_scale * self.listwise_tf(h_pt)

        rel_anchor = torch.matmul(rel_z.float(), self.alpha_rels.float())      # [B, 50]
        anchor = self.alpha_base.float() * cand_bp.float() + rel_anchor
        exp_delta = (self.exp_head(h_ctx).squeeze(-1) + self.exp_direct(x_norm).squeeze(-1)).float()
        exp_l = (anchor + exp_delta).float()

        # Strict exact-repurchase partition: x_raw[..., 0] (exact_buy) ONLY!
        if self.arm == "no_hist":
            is_old = torch.zeros((bsz, m_len), dtype=torch.bool, device=cands.device)
        else:
            is_old = x_raw[..., 0] > 0.5
        is_new = ~is_old
        has_old = is_old.any(dim=1)
        has_new = is_new.any(dim=1)
        is_mixed = has_old & has_new

        if not self.is_moe:
            finite_log_probs = F.log_softmax(exp_l, dim=-1)
            probs = torch.exp(finite_log_probs)
            zeros_b = exp_l.new_zeros((bsz,))
            return {
                "scores": exp_l,
                "raw_logits": exp_l,
                "finite_log_probs": finite_log_probs,
                "probs": probs,
                "gate_logit": zeros_b,
                "p_repeat_gate": zeros_b,
                "is_mixed": is_mixed,
                "is_old": is_old,
                "is_new": is_new,
                "delta_sq": exp_delta.square(),
            }

        rep_delta = (self.rep_head(h_ctx).squeeze(-1) + self.rep_direct(x_norm).squeeze(-1)).float()
        rep_l = (exp_l + rep_delta).float()
        gl = self._compute_gate_logit(
            x_raw=x_raw,
            rel_primary_z=rel_z[..., 0],
            h_ctx=h_ctx,
            exp_l=exp_l,
            rep_l=rep_l,
            is_old=is_old,
            is_new=is_new,
        ).float()
        with torch.amp.autocast("cuda", enabled=False):
            p_repeat_gate = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl))

            if self.arm == "separate_moe":
                # Deliberate Separate-Simplex MoE negative-control ablation:
                # separate softmax normalizers over Old vs New partitions induce log(|New|/|Old|) size bias.
                lp_old = _safe_masked_log_softmax(rep_l, is_old)
                lp_new = _safe_masked_log_softmax(exp_l, is_new)
                log_g_old = F.logsigmoid(gl).unsqueeze(1)
                log_g_new = F.logsigmoid(-gl).unsqueeze(1)
                lp_mixed = torch.where(is_old, log_g_old + lp_old, log_g_new + lp_new)
                lp_unmixed = torch.where(has_old.unsqueeze(1), lp_old, lp_new)
                finite_log_probs = torch.where(is_mixed.unsqueeze(1), lp_mixed, lp_unmixed)
                raw_logits = finite_log_probs
            else:
                assert self.gate_scale is not None
                bonus = self.gate_scale.float() * (torch.sigmoid(gl) - 0.5)
                mixed_logits = torch.where(is_old, rep_l + bonus.unsqueeze(1), exp_l - bonus.unsqueeze(1))
                unmixed_logits = torch.where(has_old.unsqueeze(1), rep_l, exp_l)
                raw_logits = torch.where(is_mixed.unsqueeze(1), mixed_logits, unmixed_logits)
                finite_log_probs = F.log_softmax(raw_logits, dim=-1)

            probs = torch.exp(finite_log_probs)
            delta_sq = 0.5 * (exp_delta.square() + rep_delta.square())
        return {
            "scores": raw_logits if self.arm == "logit_moe" else finite_log_probs,
            "raw_logits": raw_logits,
            "finite_log_probs": finite_log_probs,
            "probs": probs,
            "gate_logit": gl,
            "p_repeat_gate": p_repeat_gate,
            "is_mixed": is_mixed,
            "is_old": is_old,
            "is_new": is_new,
            "delta_sq": delta_sq,
        }


def verify_prob_simplex(out: dict[str, torch.Tensor], atol: float = 1e-4) -> None:
    probs = out["probs"]
    if not bool(torch.all(torch.isfinite(probs))):
        raise AssertionError("Non-finite candidate probabilities detected")
    if bool(torch.any(probs < -1e-7)):
        raise AssertionError(f"Negative candidate probability detected: {float(probs.min().item())}")
    row_sums = probs.sum(dim=-1)
    max_err = float((row_sums - 1.0).abs().max().item())
    if max_err > atol:
        raise AssertionError(f"Candidate probabilities do not sum to 1.0 (max_err={max_err})")


def compute_fasttrack_loss(
    model: InstacartV2FastTrackModel,
    out: dict[str, torch.Tensor],
    first_gold_idx: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single-positive `first_positive_rank` Listwise CE + Hard-Negative Margin + Gate BCE + L2.

    Zero eval-column dependence: `q_old` is computed strictly from `(out['is_old'], first_gold_idx)`.
    """
    gold = first_gold_idx.long()
    finite_lp = out["finite_log_probs"]
    bsz, k_len = finite_lp.shape
    row_idx = torch.arange(bsz, device=finite_lp.device)

    ce_loss = -finite_lp[row_idx, gold].mean()

    if model.cfg.hn_weight > 0.0 and k_len > 1:
        # Use finite_log_probs uniformly across ALL 4 arms (including separate_moe) for 100% objective symmetry.
        # On global-softmax arms (no_hist, single_list, logit_moe), finite_lp[g] - finite_lp[n] == raw_l[g] - raw_l[n].
        gold_l = finite_lp[row_idx, gold].unsqueeze(1)
        neg_masked = finite_lp.clone()
        neg_masked[row_idx, gold] = -1e9
        topk_negs = torch.topk(neg_masked, k=min(3, k_len - 1), dim=-1).values
        hn_loss = F.softplus(model.cfg.hn_margin - (gold_l - topk_negs)).mean()
    else:
        hn_loss = ce_loss.new_zeros(())

    if model.is_moe and model.cfg.gate_weight > 0.0 and bool(out["is_mixed"].any()):
        is_mixed = out["is_mixed"]
        q_old = out["is_old"][row_idx, gold].to(torch.float32)
        gate_bce = F.binary_cross_entropy_with_logits(
            out["gate_logit"][is_mixed],
            q_old[is_mixed],
            reduction="sum",
        ) / float(max(1, bsz))
    else:
        gate_bce = ce_loss.new_zeros(())

    reg_loss = out["delta_sq"].mean()
    total = (
        ce_loss
        + model.cfg.hn_weight * hn_loss
        + model.cfg.gate_weight * gate_bce
        + model.cfg.delta_l2 * reg_loss
    )
    return total, {
        "loss": float(total.detach().item()),
        "ce": float(ce_loss.detach().item()),
        "hn": float(hn_loss.detach().item()),
        "gate_bce": float(gate_bce.detach().item()),
    }
