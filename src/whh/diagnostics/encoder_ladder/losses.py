"""Forward execution & Single-Global-Softmax / calibrated E2c TRAP loss for `LadderLogitSpaceMoE`."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import (
    LadderLogitSpaceMoE,
    masked_argmax_2d,
    masked_max_2d,
    masked_mean_2d,
    masked_mean_3d,
    masked_min_2d,
    safe_masked_attention,
)


def forward_ladder_moe_impl(self: LadderLogitSpaceMoE, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cand_valid = batch["cand_valid"].bool()
    cand_valid_f = cand_valid.unsqueeze(-1).float()
    cand_bp = batch["cand_bp"].float()
    raw_x37 = batch["cand_raw_x37"].float()
    bsz, max_c = cand_valid.shape
    device = cand_valid.device

    is_old = cand_valid & ((raw_x37[..., 0] > 0.5) | (raw_x37[..., 1] > 0.5))
    is_new = cand_valid & (~is_old)
    is_mixed = is_old.any(dim=1) & is_new.any(dim=1)

    rel_scalars = inter_vec = ptr_exact_logit = gate_seq_ctx = s_qc_centered = None
    e1_z_cand = e1_mem_q = e1_cand_diff_feat = None

    if self.has_dense_seq:
        hist_valid = batch["hist_valid"].bool()
        hist_type = batch["hist_type_id"]
        hist_rec = batch["hist_recency"].float()
        hist_lens = batch["hist_lengths"]
        seq_len = hist_valid.shape[1]
        is_hist_item = hist_valid & (hist_type != 3)
        is_hist_buy = hist_valid & (hist_type == 2)

        cand_mods, query_mods, hist_mods, mod_cos_list = [], [], [], []
        if self.use_w2v:
            u_c_w = F.normalize(self.cand_w2v_proj(batch["cand_w2v"].float()), p=2, dim=-1, eps=1e-6) * cand_valid_f
            pool_w = F.normalize(masked_mean_3d(u_c_w, cand_valid), p=2, dim=-1, eps=1e-6)
            u_q_w = F.normalize(
                self.query_w2v_proj(torch.cat([batch["query_w2v"].float(), pool_w], dim=-1)), p=2, dim=-1, eps=1e-6
            )
            cand_mods.append(u_c_w)
            query_mods.append(u_q_w)
            hist_mods.append(batch["hist_w2v"].float())
            mod_cos_list.append((u_c_w * u_q_w.unsqueeze(1)).sum(dim=-1))

        if self.use_dense_proj:
            u_c_d = F.normalize(self.cand_dense_proj(batch["cand_dense"].float()), p=2, dim=-1, eps=1e-6) * cand_valid_f
            pool_d = F.normalize(masked_mean_3d(u_c_d, cand_valid), p=2, dim=-1, eps=1e-6)
            u_q_d = F.normalize(
                self.query_dense_proj(torch.cat([batch["query_dense"].float(), pool_d], dim=-1)), p=2, dim=-1, eps=1e-6
            )
            cand_mods.append(u_c_d)
            query_mods.append(u_q_d)
            hist_mods.append(batch["hist_dense"].float())
            mod_cos_list.append((u_c_d * u_q_d.unsqueeze(1)).sum(dim=-1))

        u_c = F.normalize(self.cand_fuse(torch.cat(cand_mods, dim=-1)), p=2, dim=-1, eps=1e-6) * cand_valid_f
        u_q = F.normalize(self.query_fuse(torch.cat(query_mods, dim=-1)), p=2, dim=-1, eps=1e-6)
        u_pool = F.normalize(masked_mean_3d(u_c, cand_valid), p=2, dim=-1, eps=1e-6)

        pos_idx = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
        denom_l = hist_lens.clamp(min=1).to(torch.float32).unsqueeze(1)
        rel_age = ((denom_l - 1.0 - pos_idx) / denom_l).clamp(min=0.0, max=1.0)
        is_buy_f = is_hist_buy.to(torch.float32)
        is_item_f = is_hist_item.to(torch.float32)
        rec_emb = self.recency_mlp(torch.stack([hist_rec, rel_age, is_buy_f, is_item_f], dim=-1))

        x_hist = self.hist_in_proj(torch.cat(hist_mods + [self.type_emb(hist_type), rec_emb], dim=-1))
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

        has_old_col = is_old.any(dim=1, keepdim=True)
        s_qc_c = s_qc - masked_mean_2d(s_qc, cand_valid).unsqueeze(1)
        s_qc_vs_max = s_qc - masked_max_2d(s_qc, cand_valid).detach().unsqueeze(1)
        s_qc_vs_old = torch.where(has_old_col, s_qc - masked_max_2d(s_qc, is_old).detach().unsqueeze(1), torch.zeros_like(s_qc))
        s_hc_c = s_hc - masked_mean_2d(s_hc, cand_valid).unsqueeze(1)
        s_hc_vs_old = torch.where(has_old_col, s_hc - masked_max_2d(s_hc, is_old).detach().unsqueeze(1), torch.zeros_like(s_hc))

        s_qc_centered = s_qc_c * cand_valid.float()
        rel_scalars = (
            torch.stack(
                [s_qc, s_qc_c, s_qc_vs_max, s_qc_vs_old, s_hc, s_hc_c, s_hc_vs_old, s_hbc, s_pool, *mod_cos_list],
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

        if self.use_e1:
            e1_z_cand = (
                self.e1_q_cand_proj(torch.cat([u_c * u_q.unsqueeze(1), u_c - u_pool.unsqueeze(1)], dim=-1))
                * cand_valid_f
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
        assert self.gate_ctx_proj is not None
        gate_seq_ctx = self.gate_ctx_proj(torch.cat([u_h, u_q], dim=-1))

    num_parts = [batch["cand_x37_norm"].float()]
    if self.use_id:
        num_parts.append(batch["cand_feat_id_norm"].float())
    if self.use_w2v:
        num_parts.append(batch["cand_feat_w2v8_norm"].float())
    if self.use_dense_cos:
        num_parts.append(batch["cand_feat_dense7_norm"].float())
    if self.use_jina:
        num_parts.append(batch["cand_feat_jina8_norm"].float())
        if self.use_jina_emb:
            num_parts.append(self.cand_jina_proj(batch["cand_jina_emb"].float()) * cand_valid_f)
    if self.use_e1:
        p16 = self.persona_proj(batch["sess_persona12_norm"].float()).unsqueeze(1).expand(-1, max_c, -1)
        num_parts.extend([p16 * cand_valid_f, (p16 * is_old.unsqueeze(-1).float()) * cand_valid_f])
        if e1_cand_diff_feat is not None:
            num_parts.append(e1_cand_diff_feat)
    f_num = torch.cat(num_parts, dim=-1) * cand_valid_f

    if self.has_dense_seq and rel_scalars is not None and inter_vec is not None:
        f_eff = torch.cat([f_num, rel_scalars], dim=-1) * cand_valid_f
        trunk_in = torch.cat([f_eff, inter_vec], dim=-1)
    else:
        f_eff = trunk_in = f_num

    h_pt = self.pt_trunk(trunk_in) * cand_valid_f
    h_tf = self.listwise_tf(h_pt, src_key_padding_mask=~cand_valid)
    h_ctx = (h_pt + self.ctx_scale * h_tf) * cand_valid_f

    anchor = self.alpha_base * cand_bp
    if self.use_w2v and self.alpha_w2v is not None:
        anchor = anchor + self.alpha_w2v * batch["cand_raw_w2v8"][..., 1]
    if self.use_dense_cos and self.alpha_dense is not None:
        anchor = anchor + self.alpha_dense * batch["cand_raw_dense7"][..., 1]
    if self.has_dense_seq and self.alpha_bi is not None and s_qc_centered is not None:
        anchor = anchor + self.alpha_bi * s_qc_centered
    if self.use_jina and self.alpha_jina is not None:
        anchor = anchor + self.alpha_jina * batch["cand_raw_jina8"][..., 1]

    exp_delta = self.exp_head(h_ctx).squeeze(-1) + self.exp_direct(f_eff).squeeze(-1)
    exp_l = anchor + exp_delta
    rep_delta = self.rep_head(h_ctx).squeeze(-1) + self.rep_direct(f_eff).squeeze(-1)
    if ptr_exact_logit is not None:
        rep_delta = rep_delta + ptr_exact_logit
    rep_l = exp_l + rep_delta

    n_old_f = is_old.to(torch.float32).sum(dim=1)
    n_new_f = is_new.to(torch.float32).sum(dim=1)
    n_tot_f = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
    max_old_rep = masked_max_2d(rep_l, is_old)
    max_old_exp = masked_max_2d(exp_l, is_old)
    max_new_exp = masked_max_2d(exp_l, is_new)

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
    ]
    if self.use_w2v:
        rw = batch["cand_raw_w2v8"]
        gsc_list.append(masked_max_2d(rw[..., 0], is_new) - masked_max_2d(rw[..., 0], is_old))
    if self.use_dense_cos:
        rd = batch["cand_raw_dense7"]
        gsc_list.append(masked_max_2d(rd[..., 0], is_new) - masked_max_2d(rd[..., 0], is_old))
    if self.has_dense_seq and s_qc_centered is not None:
        gsc_list.append(masked_max_2d(s_qc_centered, is_new) - masked_max_2d(s_qc_centered, is_old))
    if self.use_jina:
        rj = batch["cand_raw_jina8"]
        gsc_list.append(masked_max_2d(rj[..., 0], is_new) - masked_max_2d(rj[..., 0], is_old))

    e1_diff_triplet = None
    if self.use_e1 and self.has_dense_seq and e1_z_cand is not None and e1_mem_q is not None:
        c_q = safe_masked_attention(exp_l.detach(), e1_z_cand, is_new, self.e1_empty_c)
        c_u = F.normalize(c_q, p=2, dim=-1, eps=1e-6)
        m_u = F.normalize(e1_mem_q, p=2, dim=-1, eps=1e-6)
        gsc_list.extend([(c_u * m_u).sum(dim=-1), (c_q - e1_mem_q).norm(p=2, dim=-1) / 8.0])
        e1_diff_triplet = torch.cat([c_q, e1_mem_q, c_q - e1_mem_q], dim=-1)

    b_idx = torch.arange(bsz, device=device)
    hn = self.gate_emb(h_ctx[b_idx, masked_argmax_2d(exp_l, is_new)])
    ho = self.gate_emb(h_ctx[b_idx, masked_argmax_2d(rep_l, is_old)])
    gate_parts = [torch.stack(gsc_list, dim=-1), hn, ho, hn - ho]
    if gate_seq_ctx is not None:
        gate_parts.append(gate_seq_ctx)
    if self.use_e1:
        gate_parts.append(batch["sess_persona12_norm"].float())
        if e1_diff_triplet is not None:
            gate_parts.append(e1_diff_triplet)

    gl = self.gate_net(torch.cat(gate_parts, dim=-1)).squeeze(-1)
    p_repeat_gate = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl))
    bonus = self.gate_scale * (torch.sigmoid(gl) - 0.5)
    mixed_logits = torch.where(is_old, rep_l + bonus.unsqueeze(1), exp_l - bonus.unsqueeze(1))
    raw_logits = torch.where(is_mixed.unsqueeze(1), mixed_logits, exp_l)

    logits = torch.where(cand_valid, raw_logits, torch.full_like(raw_logits, float("-inf")))
    log_probs = F.log_softmax(logits, dim=-1)
    finite_log_probs = torch.where(cand_valid, log_probs, torch.zeros_like(log_probs))
    probs = torch.where(cand_valid, torch.exp(finite_log_probs), torch.zeros_like(finite_log_probs))

    if self.use_jina and self.use_dense_cos:
        sem_z = 0.5 * batch["cand_raw_jina8"][..., 1].float() + 0.5 * batch["cand_raw_dense7"][..., 1].float()
    elif self.use_dense_cos and self.use_w2v:
        sem_z = 0.5 * batch["cand_raw_dense7"][..., 1].float() + 0.5 * batch["cand_raw_w2v8"][..., 1].float()
    elif self.use_dense_cos:
        sem_z = batch["cand_raw_dense7"][..., 1].float()
    else:
        sem_z = raw_x37[..., 15]

    return {
        "logits": logits,
        "raw_logits_valid": torch.where(cand_valid, raw_logits, torch.zeros_like(raw_logits)),
        "log_probs": log_probs,
        "finite_log_probs": finite_log_probs,
        "probs": probs,
        "gate_logit": gl,
        "p_repeat_gate": p_repeat_gate,
        "is_mixed": is_mixed,
        "is_old": is_old,
        "is_new": is_new,
        "sem_qc_z": sem_z * cand_valid.float(),
        "exp_delta": torch.where(cand_valid, exp_delta, torch.zeros_like(exp_delta)),
    }


from .moe_loss import compute_trap_moe_loss

__all__ = ["forward_ladder_moe_impl", "compute_trap_moe_loss"]
