"""Forward pass (`Shared Trunk` + `V12/V13 Block A+ Bypass` + `Residual MLP` + `Gate`) & E12c/V99-T Loss."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .models import (
    V13NegSemMoE,
    masked_argmax_2d,
    masked_max_2d,
    masked_mean_2d,
    masked_mean_3d,
    masked_min_2d,
    safe_masked_attention,
)


def forward_shared_trunk_impl(self: V13NegSemMoE, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Runs 116-tensor Shared Trunk (`W2V + GRU <T history + E1 + pt_trunk + 2-layer listwise_tf`)."""
    cand_valid = batch["cand_valid"].bool()
    cand_valid_f = cand_valid.unsqueeze(-1).float()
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

        u_c_w = F.normalize(self.cand_w2v_proj(batch["cand_w2v"].float()), p=2, dim=-1, eps=1e-6) * cand_valid_f
        pool_w = F.normalize(masked_mean_3d(u_c_w, cand_valid), p=2, dim=-1, eps=1e-6)
        u_q_w = F.normalize(self.query_w2v_proj(torch.cat([batch["query_w2v"].float(), pool_w], dim=-1)), p=2, dim=-1, eps=1e-6)
        mod_cos = (u_c_w * u_q_w.unsqueeze(1)).sum(dim=-1)

        u_c = F.normalize(self.cand_fuse(u_c_w), p=2, dim=-1, eps=1e-6) * cand_valid_f
        u_q = F.normalize(self.query_fuse(u_q_w), p=2, dim=-1, eps=1e-6)
        u_pool = F.normalize(masked_mean_3d(u_c, cand_valid), p=2, dim=-1, eps=1e-6)

        pos_idx = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
        denom_l = hist_lens.clamp(min=1).to(torch.float32).unsqueeze(1)
        rel_age = ((denom_l - 1.0 - pos_idx) / denom_l).clamp(min=0.0, max=1.0)
        is_buy_f, is_item_f = is_hist_buy.to(torch.float32), is_hist_item.to(torch.float32)
        rec_emb = self.recency_mlp(torch.stack([hist_rec, rel_age, is_buy_f, is_item_f], dim=-1))

        x_hist = self.hist_in_proj(torch.cat([batch["hist_w2v"].float(), self.type_emb(hist_type), rec_emb], dim=-1))
        h_seq, _ = self.hist_gru(x_hist * hist_valid.unsqueeze(-1).float())
        h_seq = h_seq * hist_valid.unsqueeze(-1).float()

        b_arange = torch.arange(bsz, device=device)
        h_last = torch.where(
            (hist_lens > 0).unsqueeze(-1), h_seq[b_arange, (hist_lens - 1).clamp(min=0)],
            self.empty_hist_state.unsqueeze(0).expand(bsz, -1),
        )
        attn_h = torch.tanh(self.attn_W(h_seq) + self.attn_U(h_last).unsqueeze(1) + self.attn_Q(u_q).unsqueeze(1))
        c_hist = safe_masked_attention(self.attn_v_all(attn_h).squeeze(-1), h_seq, hist_valid, self.empty_hist_state)
        c_hist_buy = safe_masked_attention(self.attn_v_buy(attn_h).squeeze(-1), h_seq, is_hist_buy, self.empty_buy_state)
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
        rel_scalars = torch.stack([s_qc, s_qc_c, s_qc_vs_max, s_qc_vs_old, s_hc, s_hc_c, s_hc_vs_old, s_hbc, s_pool, mod_cos], dim=-1) * cand_valid_f
        inter_vec = self.inter_proj(torch.cat([u_c * u_q.unsqueeze(1), u_c * u_h.unsqueeze(1), u_c - u_pool.unsqueeze(1)], dim=-1)) * cand_valid_f

        if self.use_e1:
            e1_z_cand = self.e1_q_cand_proj(torch.cat([u_c * u_q.unsqueeze(1), u_c - u_pool.unsqueeze(1)], dim=-1)) * cand_valid_f
            mem_hist_pool = self.e1_q_hist_proj(torch.cat([u_h, u_hb, u_h * u_q], dim=-1))
            mem_inpool = safe_masked_attention(s_qc + 0.5 * s_hc, e1_z_cand, is_old, self.e1_empty_mem)
            e1_mem_q = self.e1_mem_norm(torch.where(is_old.any(dim=1, keepdim=True), 0.65 * mem_inpool + 0.35 * mem_hist_pool, mem_hist_pool))
            mem_exp = e1_mem_q.unsqueeze(1).expand(-1, max_c, -1)
            e1_cand_diff_feat = self.e1_cand_diff_proj(torch.cat([e1_z_cand, mem_exp, e1_z_cand - mem_exp], dim=-1)) * cand_valid_f

        valid_pair = is_hist_item.unsqueeze(2) & cand_valid.unsqueeze(1)
        exact_match = valid_pair & (batch["hist_item_key"].unsqueeze(2) == batch["cand_item_key"].unsqueeze(1))
        ptr_in = torch.cat([
            h_seq, h_last.unsqueeze(1).expand(-1, seq_len, -1), u_q.unsqueeze(1).expand(-1, seq_len, -1),
            torch.stack([is_buy_f, hist_rec, rel_age], dim=-1),
        ], dim=-1)
        ev_strength = F.softplus(self.ptr_scorer(ptr_in).squeeze(-1)) * is_item_f
        ptr_exact_logit = self.ptr_scale_exact * torch.log1p((ev_strength.unsqueeze(2) * exact_match.to(torch.float32)).sum(dim=1))
        assert self.gate_ctx_proj is not None
        gate_seq_ctx = self.gate_ctx_proj(torch.cat([u_h, u_q], dim=-1))

    num_parts = [batch["cand_x37_norm"].float()]
    if self.use_w2v:
        num_parts.append(batch["cand_feat_w2v8_norm"].float())
    num_parts.append(batch["cand_feat_dense7_norm"].float())
    if self.jina_mode == "inline":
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
        f_eff_shared = torch.cat([f_num, rel_scalars], dim=-1) * cand_valid_f
        trunk_in = torch.cat([f_eff_shared, inter_vec], dim=-1)
    else:
        f_eff_shared = trunk_in = f_num

    h_pt = self.pt_trunk(trunk_in) * cand_valid_f
    h_tf = self.listwise_tf(h_pt, src_key_padding_mask=~cand_valid)
    h_ctx_shared = (h_pt + self.ctx_scale * h_tf) * cand_valid_f

    return {
        "cand_valid": cand_valid, "cand_valid_f": cand_valid_f, "raw_x37": raw_x37,
        "is_old": is_old, "is_new": is_new, "is_mixed": is_mixed,
        "h_ctx_shared": h_ctx_shared, "f_eff_shared": f_eff_shared, "s_qc_centered": s_qc_centered,
        "ptr_exact_logit": ptr_exact_logit, "gate_seq_ctx": gate_seq_ctx, "e1_z_cand": e1_z_cand, "e1_mem_q": e1_mem_q,
    }


def forward_purchase_impl(self: V13NegSemMoE, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Purchase Head + V12 (A/B/C/E) & V13 Block A+ (A1/A2/A3) Bypass + Residual MLP + Gate."""
    st = forward_shared_trunk_impl(self, batch)
    cand_valid, cand_valid_f = st["cand_valid"], st["cand_valid_f"]
    raw_x37, is_old, is_new, is_mixed = st["raw_x37"], st["is_old"], st["is_new"], st["is_mixed"]
    h_ctx_shared, f_eff_shared = st["h_ctx_shared"], st["f_eff_shared"]
    bsz, max_c = cand_valid.shape
    device = cand_valid.device

    has_j_row = batch.get("has_jina", torch.ones(bsz, device=device)).float()
    has_j_2d, has_j_3d = has_j_row.unsqueeze(1), has_j_row.view(bsz, 1, 1)

    extra_parts: list[torch.Tensor] = []
    if self.use_block_a:
        extra_parts.append(batch["cand_block_a_norm"].float())
    if self.use_block_b:
        extra_parts.append(batch["cand_block_b_norm"].float())
    if self.use_block_c:
        extra_parts.append(batch["cand_block_c_norm"].float())
    if self.use_block_e:
        extra_parts.append(batch["cand_block_e_norm"].float())
    if self.use_a1:
        extra_parts.append(batch["cand_a1_norm"].float())
    if self.use_a2:
        extra_parts.append(batch["cand_a2_norm"].float())

    a3_pol3 = None
    if self.use_a3 and self.a3_pooler is not None:
        a3_vec, a3_pol3 = self.a3_pooler(
            sess_act=batch["sess_a3_act"], sess_rec=batch["sess_a3_rec"], sess_qcos=batch["sess_a3_qcos"],
            cand_cos=batch["cand_a3_cos"], cand_cat_match=batch["cand_a3_cat_match"], cand_valid_f=cand_valid_f,
        )
        extra_parts.append(a3_vec)
    extra_norm = (torch.cat(extra_parts, dim=-1) * cand_valid_f) if extra_parts else None

    bypass_parts: list[torch.Tensor] = []
    if self.jina_mode == "bypass":
        j_parts = [batch["cand_feat_jina8_norm"].float()]
        if self.use_jina_emb:
            j_parts.append(self.cand_jina_proj(batch["cand_jina_emb"].float()) * cand_valid_f)
        bypass_parts.append(torch.cat(j_parts, dim=-1) * has_j_3d * cand_valid_f)
    if extra_norm is not None:
        bypass_parts.append(extra_norm)

    if bypass_parts:
        b_feat = torch.cat(bypass_parts, dim=-1) * cand_valid_f
        j_in = self.jina_bypass_in(torch.cat([h_ctx_shared, b_feat], dim=-1)) * cand_valid_f
        j_tf = self.jina_bypass_tf(j_in, src_key_padding_mask=~cand_valid)
        j_delta = self.jina_bypass_out(j_in + 0.5 * j_tf) * cand_valid_f
        h_pur = (h_ctx_shared + self.jina_bypass_scale * j_delta) * cand_valid_f
        f_pur = torch.cat([f_eff_shared, b_feat], dim=-1) * cand_valid_f
    else:
        h_pur, f_pur = h_ctx_shared, f_eff_shared

    anchor = self.alpha_base * batch["cand_bp"].float() + self.alpha_dense * batch["cand_raw_dense7"][..., 1].float()
    if self.use_w2v and self.alpha_w2v is not None:
        anchor = anchor + self.alpha_w2v * batch["cand_raw_w2v8"][..., 1].float()
    if self.has_dense_seq and self.alpha_bi is not None and st["s_qc_centered"] is not None:
        anchor = anchor + self.alpha_bi * st["s_qc_centered"]
    if self.use_jina and self.alpha_jina is not None:
        anchor = anchor + has_j_2d * self.alpha_jina * batch["cand_raw_jina8"][..., 1].float()

    exp_delta = self.exp_head(h_pur).squeeze(-1) + self.exp_direct(f_pur).squeeze(-1)
    rep_delta = self.rep_head(h_pur).squeeze(-1) + self.rep_direct(f_pur).squeeze(-1)

    if self.v12_res_mlp is not None and self.v12_res_scale is not None and extra_norm is not None:
        rd_ctx = batch["cand_raw_dense7"][..., :3].float()
        res_parts = [extra_norm, is_old.unsqueeze(-1).float(), raw_x37[..., :5], rd_ctx]
        if self.use_block_e:
            res_parts.append(batch["sess_block_e"].float().unsqueeze(1).expand(-1, max_c, -1))
        res_out = self.v12_res_scale * self.v12_res_mlp(torch.cat(res_parts, dim=-1) * cand_valid_f)
        exp_delta = exp_delta + res_out[..., 0]
        rep_delta = rep_delta + res_out[..., 1]

    exp_l = anchor + exp_delta
    if st["ptr_exact_logit"] is not None:
        rep_delta = rep_delta + st["ptr_exact_logit"]
    rep_l = exp_l + rep_delta

    n_old_f, n_new_f = is_old.to(torch.float32).sum(dim=1), is_new.to(torch.float32).sum(dim=1)
    n_tot_f = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
    max_old_rep, max_old_exp, max_new_exp = masked_max_2d(rep_l, is_old), masked_max_2d(exp_l, is_old), masked_max_2d(exp_l, is_new)

    gsc_list = [
        masked_max_2d(raw_x37[..., 0], is_old), masked_max_2d(raw_x37[..., 1], is_old),
        masked_max_2d(raw_x37[..., 2], is_old), masked_max_2d(raw_x37[..., 3], is_old),
        masked_min_2d(raw_x37[..., 4], is_old), torch.log1p(n_old_f) / 3.0, torch.log1p(n_new_f) / 4.0,
        n_old_f / n_tot_f, torch.log((n_new_f + 1.0) / (n_old_f + 1.0)) / 5.0,
        max_old_rep, max_old_exp, max_new_exp, max_new_exp - max_old_rep, max_new_exp - max_old_exp,
        masked_max_2d(raw_x37[..., 15], is_new) - masked_max_2d(raw_x37[..., 15], is_old),
        masked_max_2d(raw_x37[..., 30], is_new) - masked_max_2d(raw_x37[..., 30], is_old),
        masked_max_2d(raw_x37[..., 11], is_new), masked_mean_3d(raw_x37[..., 16:17], cand_valid).squeeze(-1),
    ]
    if self.use_w2v:
        rw = batch["cand_raw_w2v8"]
        gsc_list.append(masked_max_2d(rw[..., 0], is_new) - masked_max_2d(rw[..., 0], is_old))
    rd = batch["cand_raw_dense7"]
    gsc_list.append(masked_max_2d(rd[..., 0], is_new) - masked_max_2d(rd[..., 0], is_old))
    if self.has_dense_seq and st["s_qc_centered"] is not None:
        gsc_list.append(masked_max_2d(st["s_qc_centered"], is_new) - masked_max_2d(st["s_qc_centered"], is_old))
    rj = batch["cand_raw_jina8"]
    gsc_list.append(has_j_row * (masked_max_2d(rj[..., 0], is_new) - masked_max_2d(rj[..., 0], is_old)))

    if self.use_block_a:
        rba = batch["cand_raw_block_a"].float()
        gsc_list.extend([
            masked_max_2d(rba[..., 2], is_old), masked_max_2d(rba[..., 1], is_old),
            masked_min_2d(rba[..., 3], is_old), masked_max_2d(rba[..., 7], is_old), masked_max_2d(rba[..., 15], is_old),
        ])
    if self.use_block_b:
        rbb = batch["cand_raw_block_b"].float()
        gsc_list.extend([
            masked_max_2d(rbb[..., 6], is_new) - masked_max_2d(rbb[..., 6], is_old),
            masked_max_2d(rbb[..., 0], is_new) - masked_max_2d(rbb[..., 0], is_old),
            masked_max_2d(rbb[..., 11], is_new) - masked_max_2d(rbb[..., 11], is_old),
        ])
    if self.use_block_c:
        rbc = batch["cand_raw_block_c"].float()
        gsc_list.extend([
            rbc[:, 0, 0], rbc[:, 0, 1], rbc[:, 0, 2], rbc[:, 0, 3], rbc[:, 0, 8],
            masked_max_2d(rbc[..., 5], is_new) - masked_max_2d(rbc[..., 5], is_old),
            masked_max_2d(rbc[..., 11], is_old),
        ])
    if self.use_block_e:
        rbe = batch["cand_raw_block_e"].float()
        gsc_list.extend([
            masked_max_2d(rbe[..., 0], is_new) - masked_max_2d(rbe[..., 0], is_old),
            masked_max_2d(rbe[..., 3], is_new) - masked_max_2d(rbe[..., 3], is_old),
            masked_max_2d(rbe[..., 7], is_new) - masked_max_2d(rbe[..., 7], is_old),
            masked_max_2d(rbe[..., 11], is_new) - masked_max_2d(rbe[..., 11], is_old),
            masked_max_2d(rbe[..., 17], is_new) - masked_max_2d(rbe[..., 17], is_old),
        ])
    if self.use_a1:
        ra1 = batch["cand_raw_a1"].float()
        gsc_list.extend([
            masked_max_2d(ra1[..., 4], is_old),
            masked_max_2d(ra1[..., 10], is_new) - masked_max_2d(ra1[..., 10], is_old),
            masked_max_2d(ra1[..., 11], is_new) - masked_max_2d(ra1[..., 11], is_old),
            masked_max_2d(ra1[..., 12], is_new) - masked_max_2d(ra1[..., 12], is_old),
        ])
    if self.use_a2:
        ra2 = batch["cand_raw_a2"].float()
        gsc_list.extend([
            masked_max_2d(ra2[..., 0], is_old) - masked_min_2d(ra2[..., 0], is_new),
            masked_max_2d(ra2[..., 1], is_old) - masked_min_2d(ra2[..., 1], is_new),
            masked_max_2d(ra2[..., 3], is_old) - masked_min_2d(ra2[..., 3], is_new),
        ])
    if self.use_a3 and a3_pol3 is not None:
        gsc_list.extend([
            masked_max_2d(a3_pol3[..., 0], is_new) - masked_max_2d(a3_pol3[..., 0], is_old),
            masked_max_2d(a3_pol3[..., 1], is_old),
            masked_max_2d(a3_pol3[..., 2], is_old),
        ])

    e1_diff_triplet = None
    if self.use_e1 and self.has_dense_seq and st["e1_z_cand"] is not None and st["e1_mem_q"] is not None:
        c_q = safe_masked_attention(exp_l.detach(), st["e1_z_cand"], is_new, self.e1_empty_c)
        c_u, m_u = F.normalize(c_q, p=2, dim=-1, eps=1e-6), F.normalize(st["e1_mem_q"], p=2, dim=-1, eps=1e-6)
        gsc_list.extend([(c_u * m_u).sum(dim=-1), (c_q - st["e1_mem_q"]).norm(p=2, dim=-1) / 8.0])
        e1_diff_triplet = torch.cat([c_q, st["e1_mem_q"], c_q - st["e1_mem_q"]], dim=-1)

    b_idx = torch.arange(bsz, device=device)
    hn = self.gate_emb(h_pur[b_idx, masked_argmax_2d(exp_l, is_new)])
    ho = self.gate_emb(h_pur[b_idx, masked_argmax_2d(rep_l, is_old)])
    gate_parts = [torch.stack(gsc_list, dim=-1), hn, ho, hn - ho]
    if st["gate_seq_ctx"] is not None:
        gate_parts.append(st["gate_seq_ctx"])
    if self.use_e1:
        gate_parts.append(batch["sess_persona12_norm"].float())
        if e1_diff_triplet is not None:
            gate_parts.append(e1_diff_triplet)
    if self.use_block_e:
        gate_parts.append(batch["sess_block_e"].float())

    gl = self.gate_net(torch.cat(gate_parts, dim=-1)).squeeze(-1)
    p_repeat_gate = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl))
    bonus = self.gate_scale * (torch.sigmoid(gl) - 0.5)
    mixed_logits = torch.where(is_old, rep_l + bonus.unsqueeze(1), exp_l - bonus.unsqueeze(1))
    raw_logits = torch.where(is_mixed.unsqueeze(1), mixed_logits, exp_l)

    logits = torch.where(cand_valid, raw_logits, torch.full_like(raw_logits, float("-inf")))
    log_probs = F.log_softmax(logits, dim=-1)
    finite_log_probs = torch.where(cand_valid, log_probs, torch.zeros_like(log_probs))
    probs = torch.where(cand_valid, torch.exp(finite_log_probs), torch.zeros_like(finite_log_probs))

    j_sem, d_sem = batch["cand_raw_jina8"][..., 1].float(), batch["cand_raw_dense7"][..., 1].float()
    sem_z = torch.where(has_j_2d > 0.5, 0.5 * j_sem + 0.5 * d_sem, d_sem)
    return {
        "logits": logits, "raw_logits_valid": torch.where(cand_valid, raw_logits, torch.zeros_like(raw_logits)),
        "log_probs": log_probs, "finite_log_probs": finite_log_probs, "probs": probs,
        "gate_logit": gl, "p_repeat_gate": p_repeat_gate, "is_mixed": is_mixed,
        "is_old": is_old, "is_new": is_new, "sem_qc_z": sem_z * cand_valid.float(),
        "exp_delta": torch.where(cand_valid, exp_delta, torch.zeros_like(exp_delta)),
    }
