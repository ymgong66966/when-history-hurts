"""Single-Global-Softmax NLL + top-3 hard-neg margin + gate BCE + calibrated E2c harm penalty."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import masked_max_2d, masked_mean_2d


def compute_trap_moe_loss(
    out: dict[str, torch.Tensor],
    cand_valid: torch.Tensor,
    gold_idx: torch.Tensor,
    is_trap: torch.Tensor,
    cand_is_pos: torch.Tensor | None = None,
    is_cf_aug: torch.Tensor | None = None,
    hn_weight: float = 0.05,
    gate_weight: float = 0.08,
    disp_weight: float = 0.0,
    trap_margin: float = 0.35,
    prior_preserving_e2: bool = True,
    delta_l2: float = 1e-4,
    macro_denom: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Canonical Single-Global-Softmax NLL + top-3 hard-neg margin + gate BCE + calibrated E2c harm penalty."""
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

    if prior_preserving_e2 and is_cf_aug is not None:
        per_row_ce = torch.where(is_cf_aug, 0.35 * per_row_ce, per_row_ce)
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
        if prior_preserving_e2 and is_cf_aug is not None:
            cf_w = torch.where(is_cf_aug[is_mixed], torch.full_like(gl_vec, 0.20), torch.ones_like(gl_vec))
            gl_scaled = (gl_vec * cf_w).sum() / denom_f
        else:
            gl_scaled = gl_vec.sum() / denom_f
    else:
        gl_scaled = ce_scaled.new_zeros(())

    if disp_weight > 0.0:
        is_old, is_new = out["is_old"], out["is_new"]
        old_harm_mask = is_old & (~pos_mask)
        active_trap = is_trap & is_mixed & old_harm_mask.any(dim=1)
        if bool(active_trap.any()):
            raw_lg = out["raw_logits_valid"]
            gold_lg = raw_lg[b_idx, gold_idx]
            sem_z = out["sem_qc_z"]
            gold_sem = sem_z[b_idx, gold_idx]
            rel_gap = (gold_sem.unsqueeze(1) - sem_z - 0.08).clamp(min=0.0, max=1.8)
            hinge = (1.25 * rel_gap) * F.softplus(2.0 * (trap_margin - (gold_lg.unsqueeze(1) - raw_lg))) / 2.0
            hinge_masked = torch.where(old_harm_mask, hinge, torch.zeros_like(hinge))
            per_row_disp = 0.75 * masked_max_2d(hinge_masked, old_harm_mask) + 0.25 * masked_mean_2d(hinge_masked, old_harm_mask)
            sem_adv = (masked_max_2d(sem_z, is_new) - masked_max_2d(sem_z, old_harm_mask) - 0.10).clamp(min=0.0, max=1.5)
            gate_harm = (0.18 * sem_adv) * (F.softplus(2.0 * (out["gate_logit"] + 0.20)) / 2.0)
            disp_scaled = ((per_row_disp + gate_harm) * active_trap.to(torch.float32)).sum() / denom_f
        else:
            disp_scaled = ce_scaled.new_zeros(())
    else:
        disp_scaled = ce_scaled.new_zeros(())

    per_row_cands = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
    reg_scaled = (out["exp_delta"].square().sum(dim=1) / per_row_cands).sum() / denom_f
    total_scaled = ce_scaled + hn_weight * hn_scaled + gate_weight * gl_scaled + disp_weight * disp_scaled + delta_l2 * reg_scaled
    scale_back = denom_f / float(max(1, bsz))
    return total_scaled, {
        "loss": float((total_scaled * scale_back).detach().item()),
        "ce": float((ce_scaled * scale_back).detach().item()),
        "hn": float((hn_scaled * scale_back).detach().item()),
        "gate_bce": float((gl_scaled * scale_back).detach().item()),
        "disp": float((disp_scaled * scale_back).detach().item()),
    }
