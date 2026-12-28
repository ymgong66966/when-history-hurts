"""Symmetric 4-arm Listwise Transformer & MoE models on 39-dim JDsearch exact_mem24 features.

Arms:
  1. `no_hist`              : Shared Listwise Transformer trunk with strict mask zeroing all 21 user-history features.
  2. `single_list`          : Unified global-softmax single-list bidirectional Listwise Transformer (all 39d, no MoE).
  3. `separate_simplex_moe` : Separate-Simplex Probability-Space MoE (Old & New normalized on separate simplices
                              then mixed by session gate g = sigmoid(gl); exhibits log(|New|/|Old|) cardinality bias).
  4. `logit_space_moe`      : Unified Global-Softmax Logit-Space Gated MoE (Old & New expert logits fused in logit
                              space before a single unified global softmax, eliminating simplex cardinality bias).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ARM_NAMES
from .data import NON_HIST_MASK_39_NP


@dataclass
class JD39ModelConfig:
    arm: str
    in_features: int = 39
    trunk_hidden: int = 384
    d_model: int = 256
    nhead: int = 8
    tf_layers: int = 2
    dropout: float = 0.15
    clamp_std: float = 8.0
    gate_weight: float = 0.05
    delta_l2: float = 1e-4

    def __post_init__(self) -> None:
        if self.arm not in ARM_NAMES:
            raise ValueError(f"Unknown arm {self.arm!r}; expected one of {ARM_NAMES}")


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
    """Computes masked log_softmax without NaN forward/backward values on all-False rows."""
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    masked_sc = torch.where(safe_mask, scores, torch.full_like(scores, float("-inf")))
    lp = F.log_softmax(masked_sc, dim=-1)
    return torch.where(mask, lp, torch.zeros_like(lp))


class JD39ListwiseModel(nn.Module):
    """Symmetric 4-arm Listwise Transformer / MoE ranker over 39-dim causal OOU features."""

    def __init__(self, cfg: JD39ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.arm = cfg.arm
        self.is_moe = cfg.arm in ("separate_simplex_moe", "logit_space_moe")
        d = cfg.d_model
        fin = cfg.in_features

        self.register_buffer("non_hist_mask", torch.from_numpy(NON_HIST_MASK_39_NP.copy()))

        self.pt_trunk = nn.Sequential(
            nn.Linear(fin, cfg.trunk_hidden),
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
        self.alpha_base = nn.Parameter(torch.tensor(1.0))

        self.exp_head = nn.Linear(d, 1)
        self.exp_direct = nn.Linear(fin, 1)
        nn.init.zeros_(self.exp_head.weight)
        nn.init.zeros_(self.exp_head.bias)
        nn.init.zeros_(self.exp_direct.weight)
        nn.init.zeros_(self.exp_direct.bias)

        if self.is_moe:
            self.rep_head = nn.Linear(d, 1)
            self.rep_direct = nn.Linear(fin, 1)
            self.gate_scalar_dim = 24
            self.gate_emb = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, 64),
                nn.GELU(),
            )
            gate_in_dim = self.gate_scalar_dim + 64 * 3
            self.gate_net = nn.Sequential(
                nn.Linear(gate_in_dim, 128),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(128, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            if self.arm == "logit_space_moe":
                self.gate_scale = nn.Parameter(torch.tensor(2.0))
            else:
                self.register_parameter("gate_scale", None)

            for lin in (self.rep_head, self.rep_direct, self.gate_net[-1]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def _compute_gate_logit(
        self,
        x_raw: torch.Tensor,
        h_ctx: torch.Tensor,
        exp_l: torch.Tensor,
        rep_l: torch.Tensor,
        cand_valid: torch.Tensor,
        is_old: torch.Tensor,
        is_new: torch.Tensor,
    ) -> torch.Tensor:
        bsz = cand_valid.shape[0]
        n_old_f = is_old.to(torch.float32).sum(dim=1)
        n_new_f = is_new.to(torch.float32).sum(dim=1)
        n_tot_f = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)

        max_old_rep = _masked_max_2d(rep_l, is_old)
        max_old_exp = _masked_max_2d(exp_l, is_old)
        max_new_exp = _masked_max_2d(exp_l, is_new)

        gsc = torch.stack(
            [
                _masked_max_2d(x_raw[..., 0], is_old),
                _masked_max_2d(x_raw[..., 1], is_old),
                _masked_max_2d(x_raw[..., 2], is_old),
                _masked_max_2d(x_raw[..., 3], is_old),
                _masked_max_2d(x_raw[..., 4], is_old),
                _masked_min_2d(x_raw[..., 5], is_old),
                torch.log1p(n_old_f) / 3.0,
                torch.log1p(n_new_f) / 4.0,
                n_old_f / n_tot_f,
                torch.log((n_new_f + 1.0) / (n_old_f + 1.0)) / 5.0,
                max_old_rep,
                max_old_exp,
                max_new_exp,
                max_new_exp - max_old_rep,
                max_new_exp - max_old_exp,
                _masked_max_2d(x_raw[..., 20], is_new) - _masked_max_2d(x_raw[..., 20], is_old),
                _masked_max_2d(x_raw[..., 32], is_new) - _masked_max_2d(x_raw[..., 32], is_old),
                _masked_max_2d(x_raw[..., 28], is_new) - _masked_max_2d(x_raw[..., 28], is_old),
                _masked_max_2d(x_raw[..., 13], is_new),
                _masked_max_2d(x_raw[..., 14], is_new),
                x_raw[:, 0, 21],
                x_raw[:, 0, 22],
                x_raw[:, 0, 23],
                x_raw[:, 0, 24],
            ],
            dim=-1,
        )
        b_new = _masked_argmax_2d(exp_l, is_new)
        b_old = _masked_argmax_2d(rep_l, is_old)
        b_idx = torch.arange(bsz, device=cand_valid.device)
        hn = self.gate_emb(h_ctx[b_idx, b_new])
        ho = self.gate_emb(h_ctx[b_idx, b_old])
        return self.gate_net(torch.cat([gsc, hn, ho, hn - ho], dim=-1)).squeeze(-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cand_valid = batch["cand_valid"].bool()
        cand_valid_f = cand_valid.unsqueeze(-1).to(torch.float32)
        cand_bp = batch["cand_bp"].to(torch.float32) * cand_valid.to(torch.float32)

        x_norm = torch.clamp(batch["cand_x_norm"].to(torch.float32), -self.cfg.clamp_std, self.cfg.clamp_std)
        x_raw = batch["cand_x_raw"].to(torch.float32)

        if self.arm == "no_hist":
            mask = self.non_hist_mask.view(1, 1, -1)
            x_norm = x_norm * mask
            x_raw = x_raw * mask

        x_norm = x_norm * cand_valid_f
        x_raw = x_raw * cand_valid_f

        h_pt = self.pt_trunk(x_norm) * cand_valid_f
        h_tf = self.listwise_tf(h_pt, src_key_padding_mask=~cand_valid)
        h_ctx = (h_pt + self.ctx_scale * h_tf) * cand_valid_f

        anchor = self.alpha_base * cand_bp
        exp_delta = self.exp_head(h_ctx).squeeze(-1) + self.exp_direct(x_norm).squeeze(-1)
        exp_l = anchor + exp_delta

        if not self.is_moe:
            is_old = torch.zeros_like(cand_valid) if self.arm == "no_hist" else (
                cand_valid & ((x_raw[..., 0] > 0.5) | (x_raw[..., 1] > 0.5) | (x_raw[..., 2] > 0.5))
            )
            is_new = cand_valid & (~is_old)
            is_mixed = is_old.any(dim=1) & is_new.any(dim=1)
            finite_log_probs = _safe_masked_log_softmax(exp_l, cand_valid)
            probs = torch.where(cand_valid, torch.exp(finite_log_probs), torch.zeros_like(finite_log_probs))
            zeros_b = exp_l.new_zeros((cand_valid.shape[0],))
            return {
                "scores": finite_log_probs,
                "finite_log_probs": finite_log_probs,
                "probs": probs,
                "gate_logit": zeros_b,
                "p_repeat_gate": zeros_b,
                "is_mixed": is_mixed,
                "is_old": is_old,
                "is_new": is_new,
                "delta_reg": torch.where(cand_valid, exp_delta, torch.zeros_like(exp_delta)),
            }

        is_old = cand_valid & ((x_raw[..., 0] > 0.5) | (x_raw[..., 1] > 0.5) | (x_raw[..., 2] > 0.5))
        is_new = cand_valid & (~is_old)
        has_old = is_old.any(dim=1)
        has_new = is_new.any(dim=1)
        is_mixed = has_old & has_new

        rep_delta = self.rep_head(h_ctx).squeeze(-1) + self.rep_direct(x_norm).squeeze(-1)
        rep_l = exp_l + rep_delta
        gl = self._compute_gate_logit(x_raw, h_ctx, exp_l, rep_l, cand_valid, is_old, is_new)
        p_repeat_gate = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl))

        if self.arm == "separate_simplex_moe":
            lp_old = _safe_masked_log_softmax(rep_l, is_old)
            lp_new = _safe_masked_log_softmax(exp_l, is_new)
            log_g_old = F.logsigmoid(gl).unsqueeze(1)
            log_g_new = F.logsigmoid(-gl).unsqueeze(1)
            lp_mixed = torch.where(
                is_old,
                log_g_old + lp_old,
                torch.where(is_new, log_g_new + lp_new, torch.zeros_like(exp_l)),
            )
            lp_unmixed = torch.where(has_old.unsqueeze(1), lp_old, lp_new)
            finite_log_probs = torch.where(is_mixed.unsqueeze(1), lp_mixed, lp_unmixed)
        else:
            assert self.gate_scale is not None
            bonus = self.gate_scale * (torch.sigmoid(gl) - 0.5)
            mixed_logits = torch.where(is_old, rep_l + bonus.unsqueeze(1), exp_l - bonus.unsqueeze(1))
            unmixed_logits = torch.where(has_old.unsqueeze(1), rep_l, exp_l)
            raw_logits = torch.where(is_mixed.unsqueeze(1), mixed_logits, unmixed_logits)
            finite_log_probs = _safe_masked_log_softmax(raw_logits, cand_valid)

        probs = torch.where(cand_valid, torch.exp(finite_log_probs), torch.zeros_like(finite_log_probs))
        delta_reg = torch.where(
            cand_valid,
            0.5 * (exp_delta.square() + rep_delta.square()),
            torch.zeros_like(exp_delta),
        )
        return {
            "scores": finite_log_probs,
            "finite_log_probs": finite_log_probs,
            "probs": probs,
            "gate_logit": gl,
            "p_repeat_gate": p_repeat_gate,
            "is_mixed": is_mixed,
            "is_old": is_old,
            "is_new": is_new,
            "delta_reg": delta_reg,
        }


def verify_prob_simplex(out: dict[str, torch.Tensor], cand_valid: torch.Tensor, atol: float = 1e-4) -> None:
    """Asserts valid candidate probabilities are finite, non-negative, 0 on padding, and sum to 1.0."""
    probs = out["probs"]
    if not bool(torch.all(torch.isfinite(probs))):
        raise AssertionError("Non-finite candidate probabilities detected")
    if bool(torch.any(probs < -1e-7)):
        raise AssertionError(f"Negative candidate probability detected: {float(probs.min().item())}")
    if bool((~cand_valid).any()):
        pad_max = float(probs[~cand_valid].abs().max().item())
        if pad_max > 1e-7:
            raise AssertionError(f"Non-zero probability on padded slots: {pad_max}")
    row_sums = probs.sum(dim=-1)
    max_err = float((row_sums - 1.0).abs().max().item())
    if max_err > atol:
        raise AssertionError(f"Candidate probabilities do not sum to 1.0 (max_err={max_err})")


def compute_jd39_loss(
    model: JD39ListwiseModel,
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Graded soft-target Listwise Cross-Entropy + symmetric MoE mixed-session gate calibration + L2."""
    cand_valid = batch["cand_valid"].bool()
    target_q = batch["target_q"].to(torch.float32)
    finite_lp = out["finite_log_probs"]
    bsz = max(1, int(finite_lp.shape[0]))

    per_row_ce = -(target_q * finite_lp).sum(dim=1)
    ce_loss = per_row_ce.mean()

    if model.is_moe and model.cfg.gate_weight > 0.0 and bool(out["is_mixed"].any()):
        is_mixed = out["is_mixed"]
        q_old = (target_q * out["is_old"].to(torch.float32)).sum(dim=1)
        gate_bce = F.binary_cross_entropy_with_logits(
            out["gate_logit"][is_mixed],
            q_old[is_mixed],
            reduction="sum",
        ) / float(bsz)
    else:
        gate_bce = ce_loss.new_zeros(())

    cands_per_row = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
    delta_term = out["delta_reg"]
    if not model.is_moe:
        delta_term = delta_term.square()
    reg_loss = (delta_term.sum(dim=1) / cands_per_row).mean()

    total = ce_loss + model.cfg.gate_weight * gate_bce + model.cfg.delta_l2 * reg_loss
    return total, {
        "loss": float(total.detach().item()),
        "ce": float(ce_loss.detach().item()),
        "gate_bce": float(gate_bce.detach().item()),
    }
