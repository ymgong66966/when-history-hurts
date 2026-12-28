"""Fatigue-Aware Calibrated Real-TRAP E12c + V99-T Repeat Teacher KL + Single-Global-Softmax MoE Loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import masked_max_2d, masked_mean_2d


def compute_v12_moe_loss(
    out: dict[str, torch.Tensor], cand_valid: torch.Tensor, gold_idx: torch.Tensor, is_trap: torch.Tensor,
    cand_is_pos: torch.Tensor | None = None, cand_raw_x37: torch.Tensor | None = None,
    cand_raw_block_a: torch.Tensor | None = None, hn_weight: float = 0.05, gate_weight: float = 0.08,
    disp_weight: float = 0.0, trap_margin: float = 0.35, e12c_skip_only: bool = False,
    v99t_kl_weight: float = 0.0,
    teacher_log_probs: torch.Tensor | None = None, teacher_gate_probs: torch.Tensor | None = None,
    is_repeat_sess: torch.Tensor | None = None, delta_l2: float = 1e-4, macro_denom: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single-Global-Softmax NLL + HN + Gate BCE + Fatigue-Aware Real-TRAP E12c Harm + V99-T Repeat Teacher KL."""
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

    hn_scaled = ce_scaled.new_zeros(())
    if max_c > 1 and hn_weight > 0.0:
        neg_mask = cand_valid & (~pos_mask)
        has_neg = neg_mask.any(dim=1)
        if bool(has_neg.any()):
            raw_lg = out["raw_logits_valid"]
            gold_lg = raw_lg[b_idx, gold_idx]
            tk_v, tk_i = torch.topk(torch.where(neg_mask, raw_lg, torch.full_like(raw_lg, -1e9)), k=min(3, max_c - 1), dim=1)
            tk_ok = neg_mask.gather(1, tk_i).to(torch.float32)
            margins = F.softplus(0.35 - (gold_lg.unsqueeze(1) - tk_v)) * tk_ok
            hn_scaled = ((margins.sum(dim=1) / tk_ok.sum(dim=1).clamp(min=1.0)) * has_neg.to(torch.float32)).sum() / denom_f

    is_mixed = out["is_mixed"]
    gl_scaled = (
        F.binary_cross_entropy_with_logits(out["gate_logit"][is_mixed], (~is_trap[is_mixed]).to(torch.float32), reduction="none").sum() / denom_f
        if (bool(is_mixed.any()) and gate_weight > 0.0)
        else ce_scaled.new_zeros(())
    )

    disp_scaled = ce_scaled.new_zeros(())
    if disp_weight > 0.0:
        is_old, is_new = out["is_old"], out["is_new"]
        old_harm_mask = is_old & (~pos_mask)
        active_trap = is_trap & is_mixed & old_harm_mask.any(dim=1)
        if bool(active_trap.any()):
            raw_lg = out["raw_logits_valid"]
            gold_lg = raw_lg[b_idx, gold_idx]
            sem_z = out["sem_qc_z"]
            rel_gap = (sem_z[b_idx, gold_idx].unsqueeze(1) - sem_z - 0.08).clamp(min=0.0, max=1.8)
            if e12c_skip_only:
                harm_w = 1.40 * rel_gap + (
                    0.50 * cand_raw_block_a[..., 3].clamp(0.0, 1.0).to(raw_lg.dtype)
                    if cand_raw_block_a is not None else 0.0
                )
            else:
                harm_w = 1.25 * rel_gap
                if cand_raw_x37 is not None:
                    harm_w = harm_w + 0.35 * (cand_raw_x37[..., 0] < 0.5).to(raw_lg.dtype)
                if cand_raw_block_a is not None:
                    harm_w = harm_w + 0.25 * cand_raw_block_a[..., 4].clamp(0.0, 1.0).to(raw_lg.dtype)
            hinge = harm_w * F.softplus(2.0 * (trap_margin - (gold_lg.unsqueeze(1) - raw_lg))) / 2.0
            hinge_m = torch.where(old_harm_mask, hinge, torch.zeros_like(hinge))
            per_row_disp = 0.75 * masked_max_2d(hinge_m, old_harm_mask) + 0.25 * masked_mean_2d(hinge_m, old_harm_mask)
            sem_adv = (masked_max_2d(sem_z, is_new) - masked_max_2d(sem_z, old_harm_mask) - 0.10).clamp(min=0.0, max=1.5)
            fat_col = 3 if e12c_skip_only else 4
            gate_w = 0.20 * sem_adv + (
                0.12 * masked_max_2d(cand_raw_block_a[..., fat_col].clamp(0.0, 1.0), old_harm_mask)
                if cand_raw_block_a is not None else 0.0
            )
            gate_harm = gate_w * (F.softplus(2.0 * (out["gate_logit"] + 0.20)) / 2.0)
            disp_scaled = ((per_row_disp + gate_harm) * active_trap.to(torch.float32)).sum() / denom_f

    v99t_scaled = ce_scaled.new_zeros(())
    if v99t_kl_weight > 0.0 and teacher_log_probs is not None and is_repeat_sess is not None and bool(is_repeat_sess.any()):
        t_lp = torch.where(cand_valid, teacher_log_probs.float(), torch.zeros_like(finite_lp))
        t_p = torch.where(cand_valid, torch.exp(t_lp), torch.zeros_like(finite_lp))
        kl_per_row = (t_p * (t_lp - finite_lp)).sum(dim=1).clamp(min=0.0)
        if teacher_gate_probs is not None:
            rep_mix = is_repeat_sess & is_mixed
            if bool(rep_mix.any()):
                tg = teacher_gate_probs.float().clamp(1e-5, 1.0 - 1e-5)
                g_bce = F.binary_cross_entropy_with_logits(out["gate_logit"], tg, reduction="none")
                g_ent = -(tg * torch.log(tg) + (1.0 - tg) * torch.log(1.0 - tg))
                kl_per_row = kl_per_row + torch.where(rep_mix, 0.15 * (g_bce - g_ent).clamp(min=0.0), torch.zeros_like(kl_per_row))
        v99t_scaled = (kl_per_row * is_repeat_sess.to(torch.float32)).sum() / denom_f

    per_row_cands = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
    reg_scaled = (out["exp_delta"].square().sum(dim=1) / per_row_cands).sum() / denom_f
    tot = ce_scaled + hn_weight * hn_scaled + gate_weight * gl_scaled + disp_weight * disp_scaled + v99t_kl_weight * v99t_scaled + delta_l2 * reg_scaled
    scale_back = denom_f / float(max(1, bsz))
    return tot, {
        "loss": float((tot * scale_back).detach().item()), "ce": float((ce_scaled * scale_back).detach().item()),
        "hn": float((hn_scaled * scale_back).detach().item()), "gate_bce": float((gl_scaled * scale_back).detach().item()),
        "disp": float((disp_scaled * scale_back).detach().item()), "v99t_kl": float((v99t_scaled * scale_back).detach().item()),
    }
