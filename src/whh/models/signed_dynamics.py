"""`USRP-Signed`: the 4-polarity signed event-stream ranker and its Dev-Diag trainer/evaluator.

This is the production implementation behind the `USRP-Signed` rows of Tables 1-2 and behind the
polarity ablation of Section 4.2. The arms are the 5-arm Dev-Diag ladder of Figure 5a:
`S0` market prior only, `S1` positive-only target attention, `S2` mixed signed events in one stream
(polarity cancellation, -51 bps ALL), `S3` dual-polarity decoupling (+308 bps TRAP), `S4` the same
plus the Full-660d causal blocks. `S3_v2_subgraph` adds an optional strictly `< t_cut` pure-neural
Item-Query-Item behavioural-semantic subgraph.

See `whh.models.usrp` for the clean reference statement of the same architecture.
Fixes `reclick`/`repurchase` over-suppression via 4-polarity `ACTIVE_CNB` vs `STALE_MULTI_CNB` + post-click skip
factorization, click-only anti-starvation (`p_drop=0, sg=0` in purchase finetune), V99-T `rep+reclick` anchor,
and optional `< TRAIN_CUT` pure-neural Item-Query-Item (`I-Q-I`) behavioral-semantic subgraph (`S3_v2_subgraph`).
"""
from __future__ import annotations
import argparse, datetime, json, math, sys, time
from pathlib import Path
from typing import Any
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent

from whh.models.components.listwise_core.evaluation import make_unbiased_macro_batches, pack_sorted_indices_capped, set_global_seed, verify_global_softmax_outputs  # noqa: E402
from whh.models.components.listwise_core.loss import compute_v12_moe_loss  # noqa: E402
from whh.models.components.listwise_core.metrics import ALL_SLICES, paired_user_bootstrap_ci, write_dev5000_ranks_parquet  # noqa: E402
from whh.models.components.listwise_core.models import masked_argmax_2d, masked_max_2d, masked_mean_2d, masked_mean_3d, masked_min_2d, safe_masked_attention  # noqa: E402
from whh.models.components.event_stream import ACT_BUY, ACT_CLICK_NOBUY, ACT_SKIP, PURE_NEURAL_ARMS, ARTIFACT_V14_URI, cgroup_mem_gb, format_cst_eta, publish_artifact, verify_artifact_nonempty  # noqa: E402
from whh.models.components.event_stream.collator import DPSESTGPUCollator  # noqa: E402
from whh.models.components.event_stream.data_loader import load_dpsest_splits  # noqa: E402
from whh.models.components.event_stream.market_prior import DPSESTBanks, DPSESTSplit, IDX_JINA_SCORE_Z, IDX_MKT_BM25_Z, IDX_QWEN_COS_Z, IDX_W2V_COS_Z, MARKET_PRIOR_DIM  # noqa: E402

ARM_SPECS: dict[str, tuple[str, str]] = {
    "S0": ("dp_s0_market_only", "s0"), "dp_s0_market_only": ("dp_s0_market_only", "s0"),
    "S1": ("dp_s1_pos_attn", "s1"), "dp_s1_pos_attn": ("dp_s1_pos_attn", "s1"),
    "S2": ("dp_s2_mixed_signed", "s2"), "dp_s2_mixed_signed": ("dp_s2_mixed_signed", "s2"),
    "S3": ("dp_s3_dpsest", "s3_v2"), "dp_s3_dpsest": ("dp_s3_dpsest", "s3_v2"),
    "S4": ("dp_s4_plus_v12", "s4_v2"), "dp_s4_plus_v12": ("dp_s4_plus_v12", "s4_v2"),
    "S3_v2": ("dp_s3_dpsest", "s3_v2"), "s3_v2": ("dp_s3_dpsest", "s3_v2"),
    "S4_v2": ("dp_s4_plus_v12", "s4_v2"), "s4_v2": ("dp_s4_plus_v12", "s4_v2"),
    "S3_v2_subgraph": ("dp_s3_dpsest", "s3_v2_sub"), "s3_v2_subgraph": ("dp_s3_dpsest", "s3_v2_sub"),
}
EXT_SLICES: tuple[str, ...] = (*ALL_SLICES, "cold_unseen", "cold_zero_pur")

def _small_init(lin: nn.Linear, std: float = 0.01) -> None:
    nn.init.normal_(lin.weight, mean=0.0, std=std)
    if lin.bias is not None: nn.init.zeros_(lin.bias)


@torch.no_grad()
def build_train_cut_iqi_subgraph(tr_sp: DPSESTSplit, clk_sp: DPSESTSplit | None, banks: DPSESTBanks, dev: str) -> dict[str, torch.Tensor]:
    """Builds strictly `< TRAIN_CUT` unnormalized `I-Q-I` sums & counts for exact Leave-One-Out + Bayesian shrinkage."""
    imrl = torch.as_tensor(banks.item_qwen_mrl256, dtype=torch.float16, device=dev)
    n_i, n_q = int(imrl.shape[0]), int(banks.query_qwen_mrl256.shape[0])
    q_sum, q_cnt = torch.zeros((n_q, 256), dtype=torch.float32, device=dev), torch.zeros(n_q, dtype=torch.float32, device=dev)
    pairs: list[tuple[torch.Tensor, torch.Tensor, float]] = []
    for sp, w in ((tr_sp, 2.0), (clk_sp, 1.0)):
        if sp is None: continue
        g_flat = sp.cand_indptr[:-1] + sp.gold_idx.astype(np.int64)
        q_np, i_np = sp.query_bank_idx.astype(np.int64), sp.cand_ext_lid[g_flat].astype(np.int64)
        ok = (q_np > 0) & (q_np < n_q) & (i_np > 0) & (i_np < n_i)
        qt, it = torch.as_tensor(q_np[ok], dtype=torch.long, device=dev), torch.as_tensor(i_np[ok], dtype=torch.long, device=dev)
        pairs.append((qt, it, w))
        q_sum.index_add_(0, qt, imrl[it].float() * w)
        q_cnt.index_add_(0, qt, torch.full_like(qt, w, dtype=torch.float32))
    q_cent = F.normalize(q_sum, p=2, dim=-1, eps=1e-6) * (q_cnt > 0).unsqueeze(-1).float()
    i_sum, i_cnt = torch.zeros((n_i, 256), dtype=torch.float32, device=dev), torch.zeros(n_i, dtype=torch.float32, device=dev)
    for qt, it, w in pairs:
        has_q = q_cnt[qt] > 0
        i_sum.index_add_(0, it[has_q], q_cent[qt[has_q]] * w)
        i_cnt.index_add_(0, it[has_q], torch.full_like(it[has_q], w, dtype=torch.float32))
    out = {"q_sum": q_sum.half(), "q_cnt": q_cnt, "q_cent": q_cent.half(), "i_sum": i_sum.half(), "i_cnt": i_cnt}
    del q_sum, q_cent, i_sum, imrl
    return out


class DPSESTRankerV2(nn.Module):
    """4-Polarity (`BUY`, `ACTIVE_CNB`, `STALE_CNB`, `SKIP`) + Post-Click Skip Factorization + Optional `I-Q-I` Subgraph."""
    def __init__(self, loader_arm: str, variant: str, iqi_banks: dict[str, torch.Tensor] | None = None, d_model: int = 256, dropout: float = 0.15) -> None:
        super().__init__()
        self.arm, self.variant = loader_arm, variant
        self.is_s0, self.is_dpsest, self.use_v12 = (variant == "s0"), variant in ("s3_v2", "s4_v2", "s3_v2_sub"), (variant == "s4_v2")
        self.use_sub = (variant == "s3_v2_sub") and (iqi_banks is not None)
        self.iqi_banks = iqi_banks

        self.mkt_mlp, self.bi_q = nn.Sequential(nn.Linear(MARKET_PRIOR_DIM, 64), nn.LayerNorm(64), nn.GELU()), nn.Linear(128, 128, bias=False)
        self.cand_qwen_proj = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.20), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 128))
        self.query_qwen_proj = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.20), nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 128))
        self.qc_proj, self.jina_proj = nn.Sequential(nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout)), nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.20), nn.Linear(512, 64), nn.GELU(), nn.Linear(64, 64))
        stream_dim, stream_sc_dim = 0, 0
        if variant in ("s1", "s2"):
            self.ev_proj, self.act_emb, self.dt_mlp = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU()), nn.Embedding(4, 64, padding_idx=0), nn.Sequential(nn.Linear(3, 64), nn.GELU())
            self.cand_ev_q, self.ev_k, self.ev_v, self.rel_lin, self.dt_decay = nn.Linear(256, 64), nn.Linear(64, 64, bias=False), nn.Linear(64, 64), nn.Linear(5, 1), nn.Parameter(torch.tensor(0.25))
            stream_dim, stream_sc_dim = 65, 1
        elif self.is_dpsest:
            self.ev_proj, self.act_emb, self.dt_mlp = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.15), nn.Linear(256, 96), nn.GELU()), nn.Embedding(4, 96, padding_idx=0), nn.Sequential(nn.Linear(7, 96), nn.GELU())
            self.ev_gru, self.ev_ln = nn.GRU(96, 96, num_layers=1, batch_first=True), nn.LayerNorm(96)
            self.cnb_gate_mlp = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1))
            _small_init(self.cnb_gate_mlp[-1], 0.02); nn.init.zeros_(self.cnb_gate_mlp[-1].bias)
            # Fused 4-Polarity (0=BUY, 1=ACTIVE_CNB, 2=STALE_CNB, 3=SKIP) x 4 heads
            self.ex_str, self.ex_sq_w, self.ex_gamma = nn.Linear(96, 16), nn.Parameter(torch.tensor([[0.6], [0.5], [0.3], [0.8]]).expand(4, 4).clone()), nn.Parameter(torch.tensor([[-2.5, -1.2, -0.3, 0.8]] * 4))
            self.ne_q, self.ne_k, self.ne_v = nn.Linear(256, 256), nn.Linear(96, 256, bias=False), nn.Linear(96, 256)
            self.ne_qwen_tau = nn.Parameter(torch.tensor([[2.2, 1.8, 1.4, 1.0]] * 4))
            self.ne_rel_w = nn.Parameter(torch.tensor([[[0.5, 0.3, 0.2, 0.4], [0.7, 0.2, 0.1, 0.6], [0.3, 0.7, 0.2, 0.3], [0.2, 0.2, 0.7, 0.5]]] * 4))
            self.ne_decay, self.ne_bias = nn.Parameter(torch.tensor([[-2.2, -1.0, -0.2, 0.7]] * 4)), nn.Parameter(torch.full((4, 4), -1.4))
            self.ne_fuse = nn.Sequential(nn.Linear(384, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(dropout))
            self.ptr_pos_mlp, self.ptr_neg_mlp = nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 2)), nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1))
            self.ptr_dec_b, self.ptr_dec_c = nn.Parameter(torch.tensor(-2.2)), nn.Parameter(torch.tensor(-1.5))
            self.w_ptr_b, self.w_ptr_c, self.w_post_fat, self.w_pure_skp = nn.Parameter(torch.tensor(0.35)), nn.Parameter(torch.tensor(0.25)), nn.Parameter(torch.tensor(-1.2)), nn.Parameter(torch.tensor(-1.4))
            self.qt_proj, self.qt_in_mlp, self.qt_gru = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU()), nn.Sequential(nn.Linear(70, 64), nn.LayerNorm(64), nn.GELU()), nn.GRU(64, 64, num_layers=1, batch_first=True)
            self.qt_q_attn, self.qt_empty, self.cand_qt_proj, self.qt_decay = nn.Linear(128, 64, bias=False), nn.Parameter(torch.zeros(64)), nn.Linear(128, 64, bias=False), nn.Parameter(torch.tensor(-0.5))
            self.rep_exact_mlp = nn.Sequential(nn.LayerNorm(58), nn.Linear(58, 64), nn.GELU(), nn.Linear(64, 2)); _small_init(self.rep_exact_mlp[-1], 0.01)
            sub_d = 8 if self.use_sub else 0
            stream_dim, stream_sc_dim = 272 + sub_d, 112 + sub_d

        self.pt_trunk = nn.Sequential(nn.Linear(162 + stream_dim, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(dropout), nn.Linear(384, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.listwise_tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True), num_layers=2, enable_nested_tensor=False)
        self.ctx_scale = nn.Parameter(torch.tensor(0.25))
        if self.use_v12:
            self.v12_p_proj = nn.Sequential(nn.Linear(12, 16), nn.LayerNorm(16), nn.GELU())
            self.v12_w2v_c, self.v12_w2v_q = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU()), nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU())
            self.v12_res_mlp, self.v12_direct = nn.Sequential(nn.LayerNorm(125), nn.Linear(125, 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, 2)), nn.Linear(125, 2)
            _small_init(self.v12_res_mlp[-1], 0.01); _small_init(self.v12_direct, 0.005)
        self.bypass_in = nn.Sequential(nn.Linear(d_model + 68 + (125 if self.use_v12 else 0), d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.bypass_tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True), num_layers=1, enable_nested_tensor=False)
        self.bypass_out, self.bypass_scale = nn.Linear(d_model, d_model), nn.Parameter(torch.tensor(0.50)); nn.init.zeros_(self.bypass_out.weight); nn.init.zeros_(self.bypass_out.bias)
        self.alpha_base, self.alpha_qwen, self.alpha_w2v, self.alpha_bm25, self.alpha_bi, self.alpha_jina = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(0.22)), nn.Parameter(torch.tensor(0.16)), nn.Parameter(torch.tensor(0.10)), nn.Parameter(torch.tensor(0.22)), nn.Parameter(torch.tensor(0.25))
        self.exp_head, self.exp_direct = nn.Linear(d_model, 1), nn.Linear(MARKET_PRIOR_DIM + 5 + stream_sc_dim, 1); _small_init(self.exp_head, 0.01); _small_init(self.exp_direct, 0.005)
        if not self.is_s0:
            self.rep_head, self.rep_direct, self.gate_emb = nn.Linear(d_model, 1), nn.Linear(MARKET_PRIOR_DIM + 5 + stream_sc_dim, 1), nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU())
            g_in = 204 + (85 if self.is_dpsest else 0) + (15 if self.use_v12 else 0)
            self.gate_net, self.gate_scale = nn.Sequential(nn.Linear(g_in, 160), nn.GELU(), nn.Dropout(dropout), nn.Linear(160, 32), nn.GELU(), nn.Linear(32, 1)), nn.Parameter(torch.tensor(2.0))
            _small_init(self.rep_head, 0.01); _small_init(self.rep_direct, 0.005); _small_init(self.gate_net[-1], 0.01)

    def forward(self, batch: dict[str, torch.Tensor], market_drop_prob: float = 0.0, stopgrad_market: bool = False) -> dict[str, torch.Tensor]:
        c_val = batch["cand_valid"].bool()
        c_vf, (bsz, max_c), dev = c_val.unsqueeze(-1).float(), c_val.shape, c_val.device
        m29_raw, m29_norm, bp, has_j = batch["cand_market29_raw"].float(), batch["cand_market29_norm"].float(), batch["cand_bp"].float(), batch["has_jina"].float()
        has_j2, has_j3, ev_val = has_j.unsqueeze(1), has_j.view(bsz, 1, 1), batch["ev_valid"].bool()
        if self.training and market_drop_prob > 0.0 and not self.is_s0:
            keep = (~((torch.rand(bsz, device=dev) < market_drop_prob) & ev_val.any(dim=1))).unsqueeze(1).float()
            m29_eff, bp_eff = m29_norm * keep.unsqueeze(-1), bp * keep
        else: m29_eff, bp_eff = m29_norm, bp

        with torch.amp.autocast("cuda", enabled=(dev.type == "cuda"), dtype=torch.bfloat16):
            mkt_h = (self.mkt_mlp(m29_eff) * c_vf).detach() if (stopgrad_market and not self.is_s0) else (self.mkt_mlp(m29_eff) * c_vf)
            c_qn, q_qn = F.normalize(batch["cand_qwen_mrl"].float(), dim=-1, eps=1e-6), F.normalize(batch["query_qwen_mrl"].float(), dim=-1, eps=1e-6)
            u_c = F.normalize(self.cand_qwen_proj(batch["cand_qwen_mrl"].float()), p=2, dim=-1, eps=1e-6) * c_vf
            u_pool = F.normalize(masked_mean_3d(u_c, c_val), p=2, dim=-1, eps=1e-6)
            u_q = F.normalize(self.query_qwen_proj(torch.cat([batch["query_qwen_mrl"].float(), u_pool], dim=-1)), p=2, dim=-1, eps=1e-6)
            u_q_exp, s_qc = u_q.unsqueeze(1).expand(-1, max_c, -1), (self.bi_q(u_q).unsqueeze(1) * u_c).sum(dim=-1).float()
            s_qc_c = (s_qc - masked_mean_2d(s_qc, c_val).unsqueeze(1)) * c_val.float()
            rel_qc = torch.stack([s_qc * c_val.float(), s_qc_c, (s_qc - masked_max_2d(s_qc, c_val).detach().unsqueeze(1)) * c_val.float(), (u_pool.unsqueeze(1) * u_c).sum(-1).float() * c_val.float(), (c_qn * q_qn.unsqueeze(1)).sum(-1) * c_val.float()], dim=-1)
            qc_inter = self.qc_proj(torch.cat([u_c * u_q_exp, u_c - u_pool.unsqueeze(1)], dim=-1)) * c_vf

            ev_act, ev_ldt, ev_rel5 = batch["ev_action"], batch["ev_log_dt"].float(), batch["ev_rel5"].float()
            r_exact = ev_rel5[..., 0] > 0.5
            is_seen = c_val & (((ev_val & (ev_act >= ACT_CLICK_NOBUY)).unsqueeze(1)) & r_exact).any(dim=-1) if not self.is_s0 else torch.zeros_like(c_val)
            is_unseen = c_val & (~is_seen); is_mixed = is_seen.any(dim=1) & is_unseen.any(dim=1)

            stream_parts, stream_sc_parts = [], []
            ex_tri = qt_sess_ctx = ex_neg_fat = ex_adj = None
            ptr_rep_bonus = ptr_exp_pen = 0.0
            if self.variant in ("s1", "s2"):
                m_ev = (ev_val & (ev_act >= ACT_CLICK_NOBUY)) if self.variant == "s1" else ev_val
                e_tok = (self.ev_proj(batch["ev_qwen_mrl"].float()) + self.act_emb(ev_act.clamp(0, 3)) + self.dt_mlp(torch.stack([ev_ldt / 8.0, torch.exp(-0.2 * ev_ldt), torch.exp(-0.8 * ev_ldt)], dim=-1))) * m_ev.unsqueeze(-1).float()
                sc = (torch.einsum("bcd,bld->bcl", self.cand_ev_q(torch.cat([u_c, u_q_exp], dim=-1)), self.ev_k(e_tok)).float() / 8.0 + self.rel_lin(ev_rel5).squeeze(-1).float() - F.softplus(self.dt_decay) * ev_ldt.unsqueeze(1))
                has_m = m_ev.any(dim=1); safe_m = torch.where(has_m.unsqueeze(1), m_ev, torch.ones_like(m_ev)).unsqueeze(1)
                w = F.softmax(sc.masked_fill(~safe_m, -1e9), dim=-1) * m_ev.unsqueeze(1).float()
                ctx = torch.einsum("bcl,bld->bcd", w.to(e_tok.dtype), self.ev_v(e_tok)).float() * c_vf
                mx = (torch.where(has_m.unsqueeze(1), sc.masked_fill(~safe_m, -1e9).max(dim=-1).values, torch.zeros_like(sc[..., 0])) * c_val.float()).unsqueeze(-1)
                stream_parts.append(torch.cat([ctx, mx], dim=-1)); stream_sc_parts.append(mx)
            elif self.is_dpsest:
                L = ev_val.shape[1]
                l_ar = torch.arange(L, device=dev).unsqueeze(0)
                steps_end = ((ev_val.long().sum(1, keepdim=True) - 1 - l_ar).clamp(min=0).float() / 32.0) * ev_val.float()
                ev_qn = F.normalize(batch["ev_qwen_mrl"].float(), dim=-1, eps=1e-6)
                same_ev = (torch.bmm(ev_qn, ev_qn.transpose(1, 2)) > 0.998) & batch["ev_has_qwen"].unsqueeze(2) & batch["ev_has_qwen"].unsqueeze(1)
                is_b_t, is_c_t, is_s_t = ev_val & (ev_act == ACT_BUY), ev_val & (ev_act == ACT_CLICK_NOBUY), ev_val & (ev_act == ACT_SKIP)
                pr_cnb = (same_ev & (l_ar.unsqueeze(2) > l_ar.unsqueeze(1)) & is_c_t.unsqueeze(1)).float().sum(-1)
                lt_skp = (same_ev & (l_ar.unsqueeze(2) < l_ar.unsqueeze(1)) & is_s_t.unsqueeze(1)).float().sum(-1)
                ev_buy = (same_ev & is_b_t.unsqueeze(1)).any(-1).float()
                g_raw = 1.6 - 0.35 * (ev_ldt / 6.0) - 0.9 * torch.log1p(pr_cnb) - 1.4 * torch.log1p(lt_skp) + self.cnb_gate_mlp(torch.stack([ev_ldt / 6.0, steps_end, torch.log1p(pr_cnb), torch.log1p(lt_skp), ev_buy], dim=-1)).float().squeeze(-1)
                g_con = torch.sigmoid(g_raw) * is_c_t.float()
                dt_f = torch.stack([ev_ldt / 8.0, torch.exp(-0.15 * ev_ldt), torch.exp(-0.5 * ev_ldt), torch.exp(-1.5 * ev_ldt), steps_end, torch.log1p(pr_cnb) / 3.0, torch.log1p(lt_skp) / 3.0], dim=-1)
                e_in = (self.ev_proj(batch["ev_qwen_mrl"].float()) + self.act_emb(ev_act.clamp(0, 3)) + self.dt_mlp(dt_f)) * ev_val.unsqueeze(-1).float()
                e_ctx = self.ev_ln(e_in + self.ev_gru(e_in.float())[0].to(e_in.dtype)) * ev_val.unsqueeze(-1).float()

                pol_w = torch.stack([is_b_t.float(), g_con, is_c_t.float() - g_con, is_s_t.float()], dim=1)
                r_ne, rel4, qc_cat = ~r_exact, ev_rel5[..., 1:5], torch.cat([u_c, u_q_exp], dim=-1)
                raw_ce = (torch.einsum("bcd,bld->bcl", c_qn, ev_qn) * (batch["cand_has_qwen"].unsqueeze(2) & batch["ev_has_qwen"].unsqueeze(1)).float()).view(bsz, max_c, 1, 1, L)
                qp, kp, vp = self.ne_q(qc_cat).view(bsz, max_c, 4, 4, 16), self.ne_k(e_ctx).view(bsz, L, 4, 4, 16), self.ne_v(e_ctx).view(bsz, L, 4, 4, 16)
                s_ne = torch.einsum("bcphd,blphd->bcphl", qp, kp).float() * 0.25 + self.ne_qwen_tau.view(1, 1, 4, 4, 1) * raw_ce + torch.einsum("bclr,phr->bcphl", rel4, self.ne_rel_w).float()
                s_ne = s_ne - F.softplus(self.ne_decay).view(1, 1, 4, 4, 1) * ev_ldt.view(bsz, 1, 1, 1, L) + self.ne_bias.view(1, 1, 4, 4, 1)
                m_ne = r_ne.float().view(bsz, max_c, 1, 1, L) * pol_w.view(bsz, 1, 4, 1, L)
                lse_ne, sig_ne = torch.log1p((torch.exp(s_ne.clamp(-14.0, 8.0)) * m_ne).sum(-1)), (torch.sigmoid(s_ne) * m_ne).sum(-1)
                w_ne = (torch.sigmoid(s_ne) * m_ne) / (1.0 + sig_ne.unsqueeze(-1))
                ne_ctx = torch.einsum("bcphl,blphd->bcphd", w_ne.to(vp.dtype), vp).float().reshape(bsz, max_c, 4, 64) * c_vf.unsqueeze(2)
                ne_fused = self.ne_fuse(torch.cat([ne_ctx[:, :, 0], ne_ctx[:, :, 1], ne_ctx[:, :, 2], ne_ctx[:, :, 3], ne_ctx[:, :, 0] + ne_ctx[:, :, 1] - ne_ctx[:, :, 3], ne_ctx[:, :, 1] - ne_ctx[:, :, 2]], dim=-1)).float() * c_vf
                ne_cards = torch.cat([lse_ne.reshape(bsz, max_c, 16), sig_ne.clamp(max=12.0).reshape(bsz, max_c, 16) * 0.25, torch.log1p(sig_ne).reshape(bsz, max_c, 16)], dim=-1) * c_vf

                ex_b, ex_c, ex_s = r_exact & is_b_t.unsqueeze(1), r_exact & is_c_t.unsqueeze(1), r_exact & is_s_t.unsqueeze(1)
                l_3d = torch.arange(L, device=dev).view(1, 1, L)
                last_pl = torch.where(ex_b | ex_c, l_3d, torch.full_like(l_3d, -1)).max(-1, keepdim=True).values
                ex_pskp, ex_uskp = ex_s & (last_pl >= 0) & (l_3d > last_pl), ex_s & (last_pl < 0)
                s_ex = self.ex_str(e_ctx).float().view(bsz, 1, L, 4, 4) + self.ex_sq_w.view(1, 1, 1, 4, 4) * ev_rel5[..., 4].view(bsz, max_c, L, 1, 1) - F.softplus(self.ex_gamma).view(1, 1, 1, 4, 4) * ev_ldt.view(bsz, 1, L, 1, 1)
                m_ex = torch.stack([ex_b.float(), ex_c.float() * g_con.unsqueeze(1), ex_c.float() * (1.0 - g_con.unsqueeze(1)), (ex_pskp | ex_uskp).float()], dim=3).unsqueeze(-1)
                lse_ex, sig_ex = torch.log1p((torch.exp(s_ex.clamp(-14.0, 8.0)) * m_ex).sum(2)).reshape(bsz, max_c, 16), (torch.sigmoid(s_ex) * m_ex).sum(2).reshape(bsz, max_c, 16)
                ldt_b, big = ev_ldt.unsqueeze(1).expand(-1, max_c, -1), torch.full((bsz, max_c, L), 20.0, device=dev)
                mdb, mdc, mdps = torch.where(ex_b, ldt_b, big).min(-1).values, torch.where(ex_c, ldt_b, big).min(-1).values, torch.where(ex_pskp, ldt_b, big).min(-1).values
                cb, cc, cps, cus, z0 = ex_b.float().sum(-1), ex_c.float().sum(-1), ex_pskp.float().sum(-1), ex_uskp.float().sum(-1), torch.zeros_like(mdb)
                ex_dyn10 = torch.stack([torch.where(cb > 0, torch.exp(-0.20 * mdb), z0), torch.where(cb > 0, torch.exp(-0.55 * mdb), z0), torch.where(cc > 0, torch.exp(-0.25 * mdc), z0), torch.where(cc > 0, torch.exp(-0.65 * mdc), z0), torch.where(cps > 0, torch.exp(-0.30 * mdps), z0), torch.log1p(cb), torch.log1p(cc), torch.log1p(cps), torch.log1p(cus), ((cc >= 0.5) & (cc <= 1.5) & (cps < 0.5)).float()], dim=-1) * c_vf
                ex_tri = torch.cat([lse_ex, sig_ex.clamp(max=8.0) * 0.25, torch.log1p(sig_ex), ex_dyn10], dim=-1) * c_vf
                ex_adj = self.rep_exact_mlp(ex_tri).float() * c_vf
                p_str, n_str = F.softplus(self.ptr_pos_mlp(e_ctx).float()), F.softplus(self.ptr_neg_mlp(e_ctx).float()).squeeze(-1) * torch.exp(-0.20 * ev_ldt)
                ptr_b = torch.log1p((p_str[..., 0].unsqueeze(1) * torch.exp(-F.softplus(self.ptr_dec_b) * ldt_b) * ex_b.float()).sum(-1))
                ptr_c = torch.log1p((p_str[..., 1].unsqueeze(1) * g_con.unsqueeze(1) * torch.exp(-F.softplus(self.ptr_dec_c) * ldt_b) * ex_c.float()).sum(-1))
                ptr_pf, ptr_us = torch.log1p((n_str.unsqueeze(1) * ex_pskp.float()).sum(-1)), torch.log1p((n_str.unsqueeze(1) * ex_uskp.float()).sum(-1))
                ptr_rep_bonus = F.softplus(self.w_ptr_b) * ptr_b + F.softplus(self.w_ptr_c) * ptr_c - F.softplus(self.w_post_fat) * ptr_pf
                ptr_exp_pen = F.softplus(self.w_pure_skp) * ptr_us
                ex_neg_fat = ((cb < 0.5).float() * torch.log1p(cps)).clamp(0.0, 1.0) * c_val.float()

                qt_val, qt_ldt, qt_hc, qt_hb, qt_sq = batch["qtraj_valid"].bool(), batch["qtraj_log_dt"].float(), batch["qtraj_had_click"].float(), batch["qtraj_had_buy"].float(), batch["qtraj_same_q"].float()
                qt_in = self.qt_in_mlp(torch.cat([self.qt_proj(batch["qtraj_qwen_mrl"].float()), torch.stack([qt_ldt / 8.0, torch.exp(-0.3 * qt_ldt), qt_hc, qt_hb, qt_sq, batch["qtraj_has_qwen"].float()], dim=-1)], dim=-1)) * qt_val.unsqueeze(-1).float()
                qt_seq = self.qt_gru(qt_in.float())[0] * qt_val.unsqueeze(-1).float()
                qt_pool = safe_masked_attention((self.qt_q_attn(u_q).float().unsqueeze(1) * qt_seq).sum(-1) / 8.0 - 0.2 * qt_ldt, qt_seq, qt_val, self.qt_empty.float())
                qtn = F.normalize(batch["qtraj_qwen_mrl"].float(), dim=-1, eps=1e-6)
                qq_cos, qt_unb, qt_buy = (q_qn.unsqueeze(1) * qtn).sum(-1), qt_val & (qt_hb < 0.5), qt_val & (qt_hb >= 0.5)
                qt_sess_ctx = torch.cat([qt_pool, torch.stack([masked_max_2d(qq_cos, qt_val), masked_max_2d(qq_cos, qt_unb), torch.log1p(qt_sq.sum(1)), torch.log1p(qt_unb.float().sum(1)), torch.log1p(qt_hb.sum(1))], dim=-1)], dim=-1)
                s_cqt = torch.einsum("bcd,bld->bcl", self.cand_qt_proj(u_c).float(), qt_seq) / 8.0 - F.softplus(self.qt_decay) * qt_ldt.unsqueeze(1)
                mb_f, mu_f, cq_cos = qt_buy.unsqueeze(1).float(), qt_unb.unsqueeze(1).float(), torch.einsum("bcd,bld->bcl", c_qn, qtn)
                has_qt = qt_val.any(1); safe_qt = torch.where(has_qt.unsqueeze(1), qt_val, torch.ones_like(qt_val)).unsqueeze(1)
                mx_cq = torch.where(has_qt.unsqueeze(1), cq_cos.masked_fill(~safe_qt, -1e9).max(-1).values, torch.zeros_like(s_qc))
                cand_qt = torch.stack([torch.log1p((torch.exp(s_cqt.clamp(-14.0, 8.0)) * mb_f).sum(-1)), torch.log1p((torch.sigmoid(s_cqt) * mb_f).sum(-1)), torch.log1p((torch.exp(s_cqt.clamp(-14.0, 8.0)) * mu_f).sum(-1)), torch.log1p((torch.sigmoid(s_cqt) * mu_f).sum(-1)), mx_cq, (cq_cos * qt_val.unsqueeze(1).float()).sum(-1) / qt_val.float().sum(1, keepdim=True).clamp(min=1.0)], dim=-1) * c_vf
                sub_list = []
                if self.use_sub and "cand_iqi_sub8" in batch: sub_list.append(batch["cand_iqi_sub8"].float() * c_vf)
                stream_parts.append(torch.cat([ne_fused, ne_cards, ex_tri, cand_qt, qt_pool.unsqueeze(1).expand(-1, max_c, -1) * c_vf, *sub_list], dim=-1))
                stream_sc_parts.append(torch.cat([ne_cards, ex_tri, cand_qt, *sub_list], dim=-1))

            h_pt = self.pt_trunk(torch.cat([m29_eff, mkt_h, qc_inter, rel_qc, *stream_parts], dim=-1) * c_vf) * c_vf
            h_shared = (h_pt + self.ctx_scale * self.listwise_tf(h_pt, src_key_padding_mask=~c_val)) * c_vf
            j_byp = torch.cat([m29_norm[..., 25:29], self.jina_proj(batch["cand_jina_emb"].float())], dim=-1) * has_j3 * c_vf
            v12_feat = None
            if self.use_v12:
                if "cand_x37_norm" in batch:
                    ucw, uqw = F.normalize(self.v12_w2v_c(batch["cand_w2v"].float()), dim=-1, eps=1e-6), F.normalize(self.v12_w2v_q(batch["query_w2v"].float()), dim=-1, eps=1e-6)
                    w_cos = (ucw * uqw.unsqueeze(1)).sum(-1).float() * c_val.float()
                    w_c = (w_cos - masked_mean_2d(w_cos, c_val).unsqueeze(1)) * c_val.float()
                    h_ex = ((batch["hist_valid"].unsqueeze(2) & c_val.unsqueeze(1)) & (batch["hist_item_key"].unsqueeze(2) > 0) & (batch["hist_item_key"].unsqueeze(2) == batch["cand_item_key"].unsqueeze(1))).float()
                    h_ptr = torch.log1p((h_ex * batch["hist_recency"].float().unsqueeze(2)).sum(1)).unsqueeze(-1)
                    v12_feat = torch.cat([batch["cand_x37_norm"].float(), batch["cand_feat_w2v8_norm"].float(), batch["cand_feat_dense7_norm"].float(), batch["cand_feat_jina8_norm"].float(), batch["cand_block_a_norm"].float(), batch["cand_block_b_norm"].float(), batch["cand_block_c_norm"].float(), self.v12_p_proj(batch["sess_persona12_norm"].float()).unsqueeze(1).expand(-1, max_c, -1), w_cos.unsqueeze(-1), w_c.unsqueeze(-1), h_ptr], dim=-1) * c_vf
                else: v12_feat = torch.zeros((bsz, max_c, 125), dtype=torch.float32, device=dev)
                byp_cat = torch.cat([j_byp, v12_feat], dim=-1)
            else: byp_cat = j_byp
            b_in = self.bypass_in(torch.cat([h_shared, byp_cat], dim=-1)) * c_vf
            h_pur = (h_shared + self.bypass_scale * self.bypass_out(b_in + 0.5 * self.bypass_tf(b_in, src_key_padding_mask=~c_val))).float() * c_vf

        anc = self.alpha_base * bp_eff + self.alpha_qwen * m29_raw[..., IDX_QWEN_COS_Z] + self.alpha_w2v * m29_raw[..., IDX_W2V_COS_Z] + self.alpha_bm25 * m29_raw[..., IDX_MKT_BM25_Z] + self.alpha_bi * s_qc_c + has_j2 * self.alpha_jina * m29_raw[..., IDX_JINA_SCORE_Z]
        if stopgrad_market and not self.is_s0: anc = anc.detach()
        f_dir = torch.cat([m29_eff, rel_qc.float(), *[x.float() for x in stream_sc_parts]], dim=-1) * c_vf
        exp_delta = self.exp_head(h_pur).squeeze(-1) + self.exp_direct(f_dir).squeeze(-1) - ptr_exp_pen + (ex_adj[..., 0] if ex_adj is not None else 0.0)
        v12_res = (0.5 * self.v12_res_mlp(v12_feat.float()) + self.v12_direct(v12_feat.float())) if (self.use_v12 and v12_feat is not None and "cand_x37_norm" in batch) else None
        if v12_res is not None: exp_delta = exp_delta + v12_res[..., 0]
        exp_l = anc + exp_delta

        if self.is_s0:
            raw_logits, gl, p_rep = exp_l, torch.zeros(bsz, device=dev), torch.zeros(bsz, device=dev)
        else:
            rep_delta = self.rep_head(h_pur).squeeze(-1) + self.rep_direct(f_dir).squeeze(-1) + ptr_rep_bonus + (ex_adj[..., 1] if ex_adj is not None else 0.0) + (v12_res[..., 1] if v12_res is not None else 0.0)
            rep_l = exp_l + rep_delta
            ns_f, nu_f, nt_f = is_seen.float().sum(1), is_unseen.float().sum(1), c_val.float().sum(1).clamp(min=1.0)
            mx_sr, mx_se, mx_ue = masked_max_2d(rep_l, is_seen), masked_max_2d(exp_l, is_seen), masked_max_2d(exp_l, is_unseen)
            g_sc = [torch.log1p(ns_f) / 3.0, torch.log1p(nu_f) / 4.0, ns_f / nt_f, torch.log((nu_f + 1.0) / (ns_f + 1.0)) / 5.0, mx_sr, mx_se, mx_ue, mx_ue - mx_sr, mx_ue - mx_se, masked_max_2d(m29_raw[..., IDX_QWEN_COS_Z], is_unseen) - masked_max_2d(m29_raw[..., IDX_QWEN_COS_Z], is_seen), has_j * (masked_max_2d(m29_raw[..., IDX_JINA_SCORE_Z], is_unseen) - masked_max_2d(m29_raw[..., IDX_JINA_SCORE_Z], is_seen)), masked_max_2d(m29_raw[..., IDX_MKT_BM25_Z], is_unseen) - masked_max_2d(m29_raw[..., IDX_MKT_BM25_Z], is_seen)]
            b_idx = torch.arange(bsz, device=dev)
            hn, ho = self.gate_emb(h_pur[b_idx, masked_argmax_2d(exp_l, is_unseen)]), self.gate_emb(h_pur[b_idx, masked_argmax_2d(rep_l, is_seen)])
            g_parts = [torch.stack(g_sc, dim=-1), hn, ho, hn - ho]
            if self.is_dpsest and ex_tri is not None and qt_sess_ctx is not None:
                ex_f = ex_tri.float()
                g_parts.extend([torch.stack([masked_max_2d(ex_f[..., k], is_seen) for k in (32, 36, 40, 44, 48, 49, 50, 51, 52, 53, 54, 55, 57, 0, 4, 12)], dim=-1), qt_sess_ctx.float()])
            if self.use_v12:
                if "cand_raw_block_a" in batch:
                    rx, rba, rbb, rbc = batch["cand_raw_x37"].float(), batch["cand_raw_block_a"].float(), batch["cand_raw_block_b"].float(), batch["cand_raw_block_c"].float()
                    g_parts.append(torch.stack([masked_max_2d(rx[..., 0], is_seen), masked_max_2d(rx[..., 1], is_seen), masked_max_2d(rx[..., 2], is_seen), masked_max_2d(rx[..., 3], is_seen), masked_min_2d(rx[..., 4], is_seen), masked_max_2d(rx[..., 30], is_unseen) - masked_max_2d(rx[..., 30], is_seen), masked_max_2d(rx[..., 11], is_unseen), masked_max_2d(rba[..., 2], is_seen), masked_max_2d(rba[..., 3], is_seen), masked_max_2d(rba[..., 15], is_seen), masked_max_2d(rbb[..., 6], is_unseen) - masked_max_2d(rbb[..., 6], is_seen), rbc[:, 0, 0], rbc[:, 0, 1], rbc[:, 0, 2], rbc[:, 0, 8]], dim=-1))
                else: g_parts.append(torch.zeros((bsz, 15), dtype=torch.float32, device=dev))
            gl = self.gate_net(torch.cat(g_parts, dim=-1)).squeeze(-1)
            p_rep, bonus = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl)), self.gate_scale * (torch.sigmoid(gl) - 0.5)
            raw_logits = torch.where(is_mixed.unsqueeze(1), torch.where(is_seen, rep_l + bonus.unsqueeze(1), exp_l - bonus.unsqueeze(1)), exp_l)

        logits = torch.where(c_val, raw_logits, torch.full_like(raw_logits, float("-inf")))
        log_probs = F.log_softmax(logits, dim=-1)
        finite_lp = torch.where(c_val, log_probs, torch.zeros_like(log_probs))
        sem_z = torch.where(has_j2 > 0.5, 0.5 * m29_raw[..., IDX_JINA_SCORE_Z] + 0.5 * m29_raw[..., IDX_QWEN_COS_Z], m29_raw[..., IDX_QWEN_COS_Z])
        return {"logits": logits, "raw_logits_valid": torch.where(c_val, raw_logits, torch.zeros_like(raw_logits)), "log_probs": log_probs, "finite_log_probs": finite_lp, "probs": torch.where(c_val, torch.exp(finite_lp), torch.zeros_like(finite_lp)), "gate_logit": gl, "p_repeat_gate": p_rep, "is_mixed": is_mixed, "is_old": is_seen, "is_new": is_unseen, "sem_qc_z": sem_z * c_val.float(), "exp_delta": torch.where(c_val, exp_delta, torch.zeros_like(exp_delta)), "ex_neg_fat": ex_neg_fat}


@torch.no_grad()
def attach_iqi_batch_features(batch: dict[str, torch.Tensor], split: DPSESTSplit, row_idx: np.ndarray, iqi: dict[str, torch.Tensor]) -> None:
    """Computes 8d pure-neural `< TRAIN_CUT` `I-Q-I` neighborhood features with exact Leave-One-Out + Bayesian shrinkage."""
    dev = batch["cand_valid"].device
    idx = np.asarray(row_idx, dtype=np.int64)
    starts, ends = split.cand_indptr[idx], split.cand_indptr[idx + 1]
    bsz, max_c = batch["cand_valid"].shape
    c_lid = np.zeros((bsz, max_c), dtype=np.int32)
    for bi, (cs, ce) in enumerate(zip(starts.tolist(), ends.tolist())): c_lid[bi, : ce - cs] = split.cand_ext_lid[cs:ce]
    q_sum, q_cnt, q_cent, i_sum, i_cnt = iqi["q_sum"], iqi["q_cnt"], iqi["q_cent"], iqi["i_sum"], iqi["i_cnt"]
    n_i, n_q = int(i_sum.shape[0]), int(q_sum.shape[0])
    ct = torch.as_tensor(c_lid, dtype=torch.long, device=dev)
    qt = torch.as_tensor(split.query_bank_idx[idx], dtype=torch.long, device=dev)
    et = torch.as_tensor(split.ev_ext_lid[idx], dtype=torch.long, device=dev)
    c_ok, q_ok, e_ok = batch["cand_valid"] & (ct > 0) & (ct < n_i), (qt > 0) & (qt < n_q), batch["ev_valid"] & (et > 0) & (et < n_i)
    q_safe, c_safe, e_safe = torch.where(q_ok, qt, torch.zeros_like(qt)), torch.where(c_ok, ct, torch.zeros_like(ct)), torch.where(e_ok, et, torch.zeros_like(et))

    qs_f, qc_f = q_sum[q_safe].float(), q_cnt[q_safe].float()
    is_f, ic_f = i_sum[c_safe].float(), i_cnt[c_safe].float()
    if split.name != "dev5000":
        w_loo = 2.0 if split.name == "train" else 1.0
        b_ar = torch.arange(bsz, device=dev)
        g_idx = batch["gold_idx"]
        g_in = q_ok & batch["cand_has_qwen"][b_ar, g_idx]
        qs_f = qs_f - (w_loo * g_in.float()).unsqueeze(-1) * batch["cand_qwen_mrl"][b_ar, g_idx].float()
        qc_f = (qc_f - w_loo * g_in.float()).clamp(min=0.0)
        g_mask = torch.zeros_like(c_ok); g_mask[b_ar, g_idx] = g_in
        is_f = is_f - (w_loo * g_mask.float()).unsqueeze(-1) * q_cent[q_safe].float().unsqueeze(1)
        ic_f = (ic_f - w_loo * g_mask.float()).clamp(min=0.0)

    qi_v = F.normalize(qs_f, dim=-1, eps=1e-6) * ((qc_f / (qc_f + 10.0)) * (qc_f >= 2.0).float() * q_ok.float()).unsqueeze(-1)
    ci_v = F.normalize(is_f, dim=-1, eps=1e-6) * ((ic_f / (ic_f + 8.0)) * (ic_f >= 2.0).float() * c_ok.float()).unsqueeze(-1)
    es_f, ec_f = i_sum[e_safe].float(), i_cnt[e_safe].float()
    ei_v = F.normalize(es_f, dim=-1, eps=1e-6) * ((ec_f / (ec_f + 8.0)) * (ec_f >= 2.0).float() * e_ok.float()).unsqueeze(-1)

    c_qn, q_qn = F.normalize(batch["cand_qwen_mrl"].float(), dim=-1, eps=1e-6), F.normalize(batch["query_qwen_mrl"].float(), dim=-1, eps=1e-6)
    s1, s2, s3 = (c_qn * qi_v.unsqueeze(1)).sum(-1), (ci_v * qi_v.unsqueeze(1)).sum(-1), (ci_v * q_qn.unsqueeze(1)).sum(-1)
    s2_c = (s2 - masked_mean_2d(s2, batch["cand_valid"]).unsqueeze(1)) * batch["cand_valid"].float()
    ce_iqi = torch.einsum("bcd,bld->bcl", ci_v, ei_v) * torch.exp(-0.25 * batch["ev_log_dt"].float()).unsqueeze(1)
    r_ne, ea = (batch["ev_rel5"][..., 0] <= 0.5).float(), batch["ev_action"]
    m_b, m_c, m_s = r_ne * (e_ok & (ea == ACT_BUY)).unsqueeze(1).float(), r_ne * (e_ok & (ea == ACT_CLICK_NOBUY)).unsqueeze(1).float(), r_ne * (e_ok & (ea == ACT_SKIP)).unsqueeze(1).float()
    sub_b = torch.log1p((torch.exp((3.0 * ce_iqi).clamp(-12.0, 8.0)) * m_b).sum(-1))
    sub_c = torch.log1p((torch.exp((3.0 * ce_iqi).clamp(-12.0, 8.0)) * m_c).sum(-1))
    sub_s = torch.log1p((torch.exp((3.0 * ce_iqi).clamp(-12.0, 8.0)) * m_s).sum(-1))
    mx_c = (ce_iqi * m_c).max(-1).values
    batch["cand_iqi_sub8"] = torch.stack([s1, s2, s2_c, s3, sub_b, sub_c, mx_c, sub_c - 0.5 * sub_s], dim=-1) * batch["cand_valid"].unsqueeze(-1).float()


def eval_dev5000_analytic(split: DPSESTSplit, flat_lp: np.ndarray, gate_p: np.ndarray, mixed_arr: np.ndarray, compute_ci: bool = False) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    recs, n_ties = [], 0
    for i in range(len(split)):
        cs, ce = int(split.cand_indptr[i]), int(split.cand_indptr[i + 1])
        sc = flat_lp[cs:ce].astype(np.float64)
        assert abs(float(np.exp(sc).sum()) - 1.0) <= 1e-3, f"Softmax sum drift on sid={split.session_ids[i]}"
        g_sc = float(sc[int(split.gold_idx[i])])
        gt, m = int(np.sum(sc > g_sc + 1e-9)), int(np.sum(np.abs(sc - g_sc) <= 1e-9))
        lo, hi = 1 + gt, gt + max(1, m)
        if m <= 1:
            rr, n5, n10 = 1.0 / lo, (1.0 / math.log2(lo + 1.0) if lo <= 5 else 0.0), (1.0 / math.log2(lo + 1.0) if lo <= 10 else 0.0)
            r1, r3, r5, r10 = float(lo <= 1), float(lo <= 3), float(lo <= 5), float(lo <= 10)
        else:
            n_ties, im = n_ties + 1, 1.0 / m
            rr, n5, n10 = sum(im / r for r in range(lo, hi + 1)), sum(im / math.log2(r + 1.0) for r in range(lo, hi + 1) if r <= 5), sum(im / math.log2(r + 1.0) for r in range(lo, hi + 1) if r <= 10)
            r1, r3, r5, r10 = (sum(im for r in range(lo, hi + 1) if r <= k) for k in (1, 3, 5, 10))
        m_rk, p_rk = int(split.mp_rk[i]), int(split.pb_rk[i])
        recs.append({"session_id": int(split.session_ids[i]), "user_key": str(split.user_keys[i]), "cls": str(split.cls_list[i]), "trap": bool(split.trap[i]), "cold_unseen": bool(split.is_cold_unseen_gold[i]), "cold_zero_pur": bool(split.is_cold_zero_pur_gold[i]), "rk": int(round(1.0 / max(rr, 1e-9))), "rr": rr, "ndcg5": n5, "ndcg10": n10, "r1": r1, "r3": r3, "r5": r5, "r10": r10, "mp_rk": m_rk, "mp_rr": 1.0 / m_rk, "pb_rk": p_rk, "pb_rr": 1.0 / p_rk, "p_repeat_gate": float(gate_p[i]), "is_mixed": bool(mixed_arr[i])})
    out: dict[str, dict[str, Any]] = {}
    for sn in EXT_SLICES:
        ps = [r for r in recs if (True if sn == "ALL" else (r["trap"] if sn == "TRAP" else (r[sn] if sn in ("cold_unseen", "cold_zero_pur") else r["cls"] == sn)))]
        if not ps: continue
        rrs, mp_r, pb_r = np.array([p["rr"] for p in ps]), np.array([p["mp_rr"] for p in ps]), np.array([p["pb_rr"] for p in ps])
        d: dict[str, Any] = {"n": len(ps), "mrr": round(float(rrs.mean()), 4), "mrr_exact": round(float(rrs.mean()), 6), **{k: round(float(np.mean([p[k] for p in ps])), 4) for k in ("ndcg5", "ndcg10", "r1", "r3", "r5", "r10")}, "mem_pop_mrr": round(float(mp_r.mean()), 4), "pop_bm25_mrr": round(float(pb_r.mean()), 4), "n_ties": n_ties if sn == "ALL" else 0}
        d["vs_mem_pop"], d["vs_pop_bm25"] = round(d["mrr"] - d["mem_pop_mrr"], 4), round(d["mrr"] - d["pop_bm25_mrr"], 4)
        if compute_ci: d["mrr_ci"], d["vs_mem_pop_ci"] = paired_user_bootstrap_ci([(p["user_key"], float(rr)) for p, rr in zip(ps, rrs)]), paired_user_bootstrap_ci([(p["user_key"], float(rr - mr)) for p, rr, mr in zip(ps, rrs, mp_r)])
        out[sn] = d
    assert abs(out["ALL"]["mem_pop_mrr"] - 0.3424) <= 1e-4 and abs(out["ALL"]["pop_bm25_mrr"] - 0.3197) <= 1e-4
    return out, recs


@torch.inference_mode()
def score_dev5000(model: DPSESTRankerV2, collator: DPSESTGPUCollator, split: DPSESTSplit, compute_ci: bool = False):
    model.eval()
    flat_lp, gate_p, mixed_a = np.empty(int(split.cand_indptr[-1]), dtype=np.float32), np.empty(len(split), dtype=np.float32), np.empty(len(split), dtype=np.bool_)
    for idx in pack_sorted_indices_capped(np.argsort(split.cand_counts, kind="mergesort"), counts=split.cand_counts, max_batch_size=256):
        b = collator.collate(split, idx)
        if model.use_sub and model.iqi_banks is not None: attach_iqi_batch_features(b, split, idx, model.iqi_banks)
        out = model(b); verify_global_softmax_outputs(out, b["cand_valid"], atol=1e-3)
        lp, gp, mx = out["finite_log_probs"].cpu().numpy(), out["p_repeat_gate"].cpu().numpy(), out["is_mixed"].cpu().numpy()
        for bi, ri in enumerate(idx.tolist()):
            cs, ce = int(split.cand_indptr[ri]), int(split.cand_indptr[ri + 1])
            flat_lp[cs:ce], gate_p[ri], mixed_a[ri] = lp[bi, : ce - cs], gp[bi], mx[bi]
    return (*eval_dev5000_analytic(split, flat_lp, gate_p, mixed_a, compute_ci=compute_ci), flat_lp, gate_p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for f, kw in (("--arm", {"required": True}), ("--seed", {"type": int, "default": 0}), ("--cache-root", {"default": "/tmp/cache"}), ("--out-dir", {"required": True}), ("--artifact-out-dir", {"default": None}), ("--click-epochs", {"type": int, "default": 1}), ("--epochs", {"type": int, "default": 5}), ("--batch-size", {"type": int, "default": 512}), ("--lr", {"type": float, "default": 1e-3}), ("--v99t-kl-weight", {"type": float, "default": 0.38}), ("--disp-weight", {"type": float, "default": 0.03}), ("--max-click-steps", {"type": int, "default": None}), ("--max-pur-steps", {"type": int, "default": None})):
        ap.add_argument(f, **kw)
    args = ap.parse_args()
    loader_arm, variant = ARM_SPECS[args.arm]
    t0, cr, out_p = time.time(), Path(args.cache_root), Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    artifact_base, live_log, dev = (args.artifact_out_dir or f"{ARTIFACT_V14_URI}/v2/{variant}/seed_{args.seed}").rstrip("/"), out_p / "live.log", ("cuda" if torch.cuda.is_available() else "cpu")
    live_log.write_text("", encoding="utf-8")
    if dev == "cuda": torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    def log(msg: str, push: bool = False) -> None:
        line = f"[{datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S UTC')} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True); open(live_log, "a", encoding="utf-8").write(line + "\n")
        if push: publish_artifact(live_log, f"{artifact_base}/live.log", check=False)

    use_click, need_iqi = args.click_epochs > 0, (variant == "s3_v2_sub")
    use_v99t = (variant != "s0") and args.v99t_kl_weight > 0.0
    tr_sp, dv_sp, clk_sp, norm, banks, _ = load_dpsest_splits(arm=loader_arm, cache_dir=cr / "core", qwen3_cache_dir=cr / "qwen3_8b", jina_cache_dir=cr / "jina_v35", stream_cache_dir=cr / "stream_cache", click_cache_dir=(cr / "shared_click_cache" if (use_click or need_iqi) else None), supplement_dir=(cr / "v12_supp" if loader_arm == "dp_s4_plus_v12" else None), track1_dir=(cr / "v12_track1" if loader_arm == "dp_s4_plus_v12" else None), load_click_split=(use_click or need_iqi), load_v99t_teacher=use_v99t)
    iqi_banks = None
    if need_iqi:
        t_g = time.time(); iqi_banks = build_train_cut_iqi_subgraph(tr_sp, clk_sp, banks, dev)
        log(f"[I-Q-I Subgraph] Built strictly < TRAIN_CUT LOO behavioral-semantic centroids in {time.time()-t_g:.2f}s", push=True)
    set_global_seed(args.seed)
    model = DPSESTRankerV2(loader_arm=loader_arm, variant=variant, iqi_banks=iqi_banks).to(dev)
    pur_col = DPSESTGPUCollator(arm=loader_arm, banks=banks, norm=norm, device=dev)
    clk_col = DPSESTGPUCollator(arm=("dp_s3_dpsest" if loader_arm == "dp_s4_plus_v12" else loader_arm), banks=banks, norm=norm, device=dev) if use_click else None
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"=== DP-SEST v2 [{variant} ({loader_arm}) | seed={args.seed} | pure_neural={loader_arm in PURE_NEURAL_ARMS}] params={n_params:,} mem={cgroup_mem_gb()}GB ===", push=True)

    best_mrr, best_recs, best_lp, best_gp, history = -1.0, None, None, None, []
    byp_prefixes = ("bypass_", "jina_proj.", "v12_", "exp_", "rep_", "gate_", "ptr_", "w_ptr_", "w_post_", "w_pure_")

    def run_stage(stage: str, split: DPSESTSplit, col: DPSESTGPUCollator, n_ep: int, peak_lr: float, max_st: int | None, anti_starve: bool, v99_w: float, disp_w: float):
        nonlocal best_mrr, best_recs, best_lp, best_gp
        macros_all = [make_unbiased_macro_batches(split, args.batch_size, args.seed * 1000 + (0 if stage == "click" else 50) + ep) for ep in range(1, n_ep + 1)]
        tot_st = min(max_st, sum(len(x) for x in macros_all)) if max_st else sum(len(x) for x in macros_all)
        warm, st_i, t_s0 = min(75, max(4, tot_st // 15)), 0, time.time()
        tr_ps = [p for nm, p in model.named_parameters() if p.requires_grad and not nm.startswith(byp_prefixes)]
        hd_ps = [p for nm, p in model.named_parameters() if p.requires_grad and nm.startswith(byp_prefixes)]
        tr_mult = 0.55 if (stage == "pur" and use_click) else 1.0
        opt = torch.optim.AdamW([{"params": tr_ps, "peak": peak_lr * tr_mult, "tr": True}, {"params": hd_ps, "peak": peak_lr, "tr": False}], lr=peak_lr, weight_decay=1e-2)
        for ep, macros in enumerate(macros_all, 1):
            ev_pts = {len(macros)} if stage == "click" else {max(1, len(macros) // 2), len(macros)}
            for m_i, mcs in enumerate(macros, 1):
                prog = st_i / max(1, tot_st)
                lr_m = (st_i + 1) / warm if st_i < warm else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st_i - warm) / max(1, tot_st - warm)))))
                for pg in opt.param_groups: pg["lr"] = pg["peak"] * lr_m * (min(1.0, (st_i + 1) / 50.0) if (stage == "pur" and use_click and pg["tr"]) else 1.0)
                # STRICT RULE 3: anti-starvation ONLY in click pretrain; strictly p_drop=0.0, sg=0 in purchase finetune!
                p_drop = max(0.0, 0.35 * (1.0 - prog / 0.35)) if (anti_starve and stage == "click" and prog < 0.35) else 0.0
                sg_mkt = bool(anti_starve and stage == "click" and prog < 0.20)
                opt.zero_grad(set_to_none=True); m_den, s_loss = float(max(1, sum(len(c) for c in mcs))), 0.0
                model.train()
                for mc in mcs:
                    b = col.collate(split, mc)
                    if model.use_sub and iqi_banks is not None: attach_iqi_batch_features(b, split, mc, iqi_banks)
                    out = model(b, market_drop_prob=p_drop, stopgrad_market=sg_mkt)
                    if st_i == 0: verify_global_softmax_outputs(out, b["cand_valid"], atol=1e-4)
                    f_blk = b.get("cand_raw_block_a")
                    if f_blk is None and out["ex_neg_fat"] is not None and disp_w > 0.0: f_blk = out["ex_neg_fat"].unsqueeze(-1).expand(-1, -1, 5)
                    ls, info = compute_v12_moe_loss(out, b["cand_valid"], b["gold_idx"], b["trap"], cand_is_pos=b["cand_is_pos"], cand_raw_x37=b.get("cand_raw_x37"), cand_raw_block_a=f_blk, gate_weight=(0.0 if model.is_s0 else 0.08), disp_weight=disp_w, trap_margin=0.35, e12c_skip_only=True, v99t_kl_weight=v99_w, teacher_log_probs=b.get("teacher_log_probs"), teacher_gate_probs=b.get("teacher_gate_probs"), is_repeat_sess=b.get("is_repeat_sess"), macro_denom=m_den)
                    ls.backward(); s_loss += info["loss"] * (len(mc) / m_den)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5); opt.step(); st_i += 1
                hit_lim = max_st is not None and st_i >= max_st
                if st_i % 250 == 0: log(f"[{stage} {st_i}/{tot_st}] loss={s_loss:.4f} p_drop={p_drop:.2f} sg={int(sg_mkt)} ({st_i/max(1e-6,time.time()-t_s0):.2f} st/s | ETA={format_cst_eta((tot_st - st_i)*((time.time()-t_s0)/st_i))})", push=True)
                if m_i in ev_pts or hit_lim:
                    sm, recs, lp, gp = score_dev5000(model, pur_col, dv_sp, compute_ci=False)
                    tag, mex = f"{stage}_ep{ep}_st{st_i}", float(sm["ALL"]["mrr_exact"])
                    is_b = (stage == "pur" or best_mrr < 0.0) and (mex > best_mrr)
                    if is_b:
                        best_mrr, best_recs, best_lp, best_gp = mex, recs, lp, gp
                        torch.save({"state_dict": model.state_dict(), "variant": variant, "seed": args.seed, "tag": tag, "mrr_exact": mex}, out_p / "best.pt")
                        np.save(out_p / "dev5000_log_probs.npy", best_lp)
                        publish_artifact(out_p / "best.pt", f"{artifact_base}/best.pt", check=False); publish_artifact(out_p / "dev5000_log_probs.npy", f"{artifact_base}/dev5000_log_probs.npy", check=False)
                    history.append({"tag": tag, "ALL": sm["ALL"], "TRAP": sm["TRAP"], "repurchase": sm["repurchase"], "reclick": sm["reclick"], "new_category": sm["new_category"], "cold_unseen": sm["cold_unseen"]})
                    (out_p / "metrics_partial.json").write_text(json.dumps({"status": "running", "variant": variant, "seed": args.seed, "latest_tag": tag, "best_mrr_exact": best_mrr, "latest_slices": sm, "history": history}, indent=2), encoding="utf-8")
                    publish_artifact(out_p / "metrics_partial.json", f"{artifact_base}/metrics_partial.json", check=False)
                    log(f"[{tag}] ALL={sm['ALL']['mrr']:.4f} ({mex:.6f}) N@10={sm['ALL']['ndcg10']:.4f} R@1={sm['ALL']['r1']:.4f} TRAP={sm['TRAP']['mrr']:.4f} rep={sm['repurchase']['mrr']:.4f} reclk={sm['reclick']['mrr']:.4f} new_cat={sm['new_category']['mrr']:.4f} cold={sm['cold_unseen']['mrr']:.4f} {'*BEST*' if is_b else ''}", push=True)
                if hit_lim: return

    if use_click and clk_sp is not None and clk_col is not None:
        run_stage("click", clk_sp, clk_col, args.click_epochs, args.lr, args.max_click_steps, anti_starve=model.is_dpsest, v99_w=0.0, disp_w=0.0)
        del clk_sp, clk_col
    run_stage("pur", tr_sp, pur_col, args.epochs, args.lr * (0.85 if use_click else 1.0), args.max_pur_steps, anti_starve=False, v99_w=(args.v99t_kl_weight if use_v99t else 0.0), disp_w=(args.disp_weight if model.is_dpsest else 0.0))

    assert best_lp is not None and best_gp is not None and best_recs is not None
    final_sm, final_recs = eval_dev5000_analytic(dv_sp, best_lp, best_gp, np.array([r["is_mixed"] for r in best_recs], dtype=np.bool_), compute_ci=True)
    np.save(out_p / "dev5000_log_probs.npy", best_lp)
    write_dev5000_ranks_parquet(final_recs, str(out_p / "dev5000_ranks.parquet"), expected_sids=dv_sp.session_ids.tolist())
    payload = {"status": "completed", "variant": variant, "arm": loader_arm, "seed": args.seed, "pure_neural": loader_arm in PURE_NEURAL_ARMS, "trainable_params": n_params, "best_mrr_exact": best_mrr, "elapsed_sec": round(time.time() - t0, 2), "cgroup_mem_gb": cgroup_mem_gb(), "slices": final_sm, "eval_history": history}
    for fn in ("metrics_partial.json", "dev5000_metrics.json"): (out_p / fn).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for fn in ("best.pt", "dev5000_log_probs.npy", "dev5000_ranks.parquet", "metrics_partial.json", "dev5000_metrics.json", "live.log"):
        publish_artifact(out_p / fn, f"{artifact_base}/{fn}", check=True); verify_artifact_nonempty(f"{artifact_base}/{fn}")
    log(f"=== COMPLETED {variant} seed={args.seed} BEST ALL={final_sm['ALL']['mrr']:.4f} ({best_mrr:.6f}) ===", push=True)

if __name__ == "__main__":
    main()
