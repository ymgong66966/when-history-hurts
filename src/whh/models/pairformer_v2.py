#!/usr/bin/env python3
"""Pairformer v2: 4-layer zero-init pairwise attention with gated auxiliary bypasses (Dev-Diag only).
  - pf1_4l: 4-Layer Pairformer (2 pretrained + 2 Zero-Init Pairformer layers) + ESMM + SoftMRR
  - pf2_know35_zeroinit: Pairformer + ESMM + SoftMRR + Zero-Init Gated Know35 Bypass (Know36 MINUS col27 spec_cos_q_item)
  - pf3_dpsest_cvr_zeroinit: Pairformer + ESMM + SoftMRR + Zero-Init DP-SEST Negative/Skip/QTraj Bypass ONLY into p_cvr
"""
from __future__ import annotations
import argparse, datetime, json, math, subprocess, sys, time
from pathlib import Path
from typing import Any
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


from whh.models.components.listwise_core import TRAIN_CUT, assert_strict_train_cut_w2v_manifest, format_cst_eta, publish_artifact, verify_artifact_nonempty  # noqa: E402
from whh.models.components.listwise_core.collator import V12ChampionGPUCollator  # noqa: E402
from whh.models.components.listwise_core.data import CleanCatalogBanks, CleanCSRSplit, CleanNormStats, load_clean_shared_cache  # noqa: E402
from whh.models.components.listwise_core.evaluation import make_unbiased_macro_batches, pack_sorted_indices_capped, precompute_v99t_teacher_on_train, set_global_seed, verify_global_softmax_outputs  # noqa: E402
from whh.models.components.listwise_core.loss import compute_v12_moe_loss  # noqa: E402
from whh.models.components.listwise_core.metrics import cgroup_mem_gb, paired_user_bootstrap_ci, write_dev5000_ranks_parquet  # noqa: E402
from whh.models.components.listwise_core.models import masked_argmax_2d, masked_max_2d, masked_mean_2d, masked_mean_3d, masked_min_2d, safe_masked_attention  # noqa: E402
from whh.models.esmm import build_exact_causal_labels, compute_click650k_esmm_loss, compute_purchase_esmm_aux_loss, evaluate_dev5000_exact_analytical, load_click_650k_and_extend_banks, slice_batch_labels  # noqa: E402
from whh.models.pairformer import KNOW_FEATURE_NAMES, PairformerGPUCollator, V14PairformerModel, compute_top_rank_surrogate_loss, load_catalog_relations_and_specs  # noqa: E402
from whh import config as whh_config

assert KNOW_FEATURE_NAMES[27] == "spec_cos_q_item", f"Expected col27=spec_cos_q_item, got {KNOW_FEATURE_NAMES[27]}"
KEEP_KNOW35_IDX: tuple[int, ...] = tuple(i for i in range(36) if i != 27)
assert len(KEEP_KNOW35_IDX) == 35 and 27 not in KEEP_KNOW35_IDX
ACT_SKIP, ACT_CNB, ACT_BUY = 1, 2, 3


def load_know35_denoised(npz_path: Path, tr_sids: np.ndarray, dv_sids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads Know36 cache and strictly excises col27 (spec_cos_q_item) -> 35d clean tensor."""
    with np.load(npz_path, allow_pickle=False) as z:
        assert np.array_equal(z["tr_sids"], tr_sids) and np.array_equal(z["dv_sids"], dv_sids)
        idx = np.array(KEEP_KNOW35_IDX, dtype=np.int64)
        trk = np.ascontiguousarray(z["tr_know36"][:, idx])
        dvk = np.ascontiguousarray(z["dv_know36"][:, idx])
        mk = np.ascontiguousarray(z["mean_know36"][idx], dtype=np.float32)
        sk = np.maximum(np.ascontiguousarray(z["std_know36"][idx], dtype=np.float32), 1e-5)
    assert trk.shape[1] == 35 and dvk.shape[1] == 35
    return trk, dvk, mk, sk


class StreamNegCollatorExt:
    """Attaches <T causal DP-SEST negative/skip event stream & query-trajectory tensors on GPU."""

    def __init__(self, stream_dir: Path, item_mrl: np.ndarray, query_mrl: np.ndarray, cat_rel: dict[str, np.ndarray], dev: torch.device) -> None:
        self.dev = dev
        self.i_mrl = torch.as_tensor(item_mrl, dtype=torch.float16, device=dev)
        self.q_mrl = torch.as_tensor(query_mrl, dtype=torch.float16, device=dev)
        self.n_i, self.n_q = int(self.i_mrl.shape[0]), int(self.q_mrl.shape[0])
        self.cat3_t = torch.from_numpy(cat_rel["cat3"]).to(dev)
        self.br_t = torch.from_numpy(cat_rel["brand"]).to(dev)
        self.sl_t = torch.from_numpy(cat_rel["seller"]).to(dev)
        self.n_rel = int(self.cat3_t.shape[0])
        self.splits: dict[str, dict[str, np.ndarray]] = {}
        for k, fn in (("train", "train_138k_stream.npz"), ("dev5000", "dev5000_stream.npz"), ("click_650k", "click_650k_stream.npz")):
            with np.load(stream_dir / fn, allow_pickle=False) as z:
                self.splits[k] = {f: z[f] for f in ("session_ids", "ev_ext_lid", "ev_action", "ev_log_dt", "ev_same_query", "qtraj_q_idx", "qtraj_log_dt", "qtraj_flags")}

    @torch.no_grad()
    def build_neg_cvr_features(self, split_name: str, split: CleanCSRSplit, indices: np.ndarray, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Computes 32d strictly <T causal negative-polarity (CNB/post-click-SKIP/pure-SKIP) + Query-Trajectory features."""
        sd = self.splits[split_name]
        c_val = batch["cand_valid"].bool()
        bsz, max_c = c_val.shape
        c_vf = c_val.unsqueeze(-1).float()

        c_starts, c_ends = split.cand_indptr[indices], split.cand_indptr[indices + 1]
        c_lid_np = np.zeros((bsz, max_c), dtype=np.int32)
        for b in range(bsz):
            cs, ce = int(c_starts[b]), int(c_ends[b])
            c_lid_np[b, : ce - cs] = split.cand_local_item[cs:ce]
        c_lid = torch.as_tensor(c_lid_np, dtype=torch.long, device=self.dev)

        ev_lid = torch.as_tensor(sd["ev_ext_lid"][indices], dtype=torch.long, device=self.dev)
        ev_act = torch.as_tensor(sd["ev_action"][indices], dtype=torch.long, device=self.dev)
        ev_ldt = torch.as_tensor(sd["ev_log_dt"][indices], dtype=torch.float32, device=self.dev)
        ev_sq = torch.as_tensor(sd["ev_same_query"][indices] > 0, dtype=torch.bool, device=self.dev)
        ev_val = ev_act > 0
        L = ev_val.shape[1]

        e_ok = ev_val & (ev_lid > 0) & (ev_lid < self.n_i)
        ev_u = F.normalize(self.i_mrl[torch.where(e_ok, ev_lid, torch.zeros_like(ev_lid))].float(), dim=-1, eps=1e-6) * e_ok.unsqueeze(-1).float()
        c_u = batch["cand_qwen_u"].float()
        ce_cos = torch.einsum("bcd,bld->bcl", c_u, ev_u)

        e_rok = ev_val & (ev_lid > 0) & (ev_lid < self.n_rel)
        er_idx = torch.where(e_rok, ev_lid, torch.zeros_like(ev_lid))
        r_ex = c_val.unsqueeze(2) & ev_val.unsqueeze(1) & (c_lid.unsqueeze(2) > 0) & (c_lid.unsqueeze(2) == ev_lid.unsqueeze(1))
        r_br = c_val.unsqueeze(2) & e_rok.unsqueeze(1) & (batch["cand_brand_id"].unsqueeze(2) > 0) & (batch["cand_brand_id"].unsqueeze(2) == self.br_t[er_idx].unsqueeze(1))
        r_c3 = c_val.unsqueeze(2) & e_rok.unsqueeze(1) & (batch["cand_cat3_id"].unsqueeze(2) > 0) & (batch["cand_cat3_id"].unsqueeze(2) == self.cat3_t[er_idx].unsqueeze(1))
        r_sl = c_val.unsqueeze(2) & e_rok.unsqueeze(1) & (batch["cand_seller_id"].unsqueeze(2) > 0) & (batch["cand_seller_id"].unsqueeze(2) == self.sl_t[er_idx].unsqueeze(1))

        is_b, is_c, is_s = ev_val & (ev_act == ACT_BUY), ev_val & (ev_act == ACT_CNB), ev_val & (ev_act == ACT_SKIP)
        l_3d = torch.arange(L, device=self.dev).view(1, 1, L)
        ex_b, ex_c, ex_s = r_ex & is_b.unsqueeze(1), r_ex & is_c.unsqueeze(1), r_ex & is_s.unsqueeze(1)
        last_pos = torch.where(ex_b | ex_c, l_3d, torch.full_like(l_3d, -1)).max(-1, keepdim=True).values
        ex_pskp, ex_uskp = ex_s & (last_pos >= 0) & (l_3d > last_pos), ex_s & (last_pos < 0)
        ex_cnb_only = ex_c & (~ex_b.any(-1, keepdim=True))

        dec_fast, dec_slow = torch.exp(-0.45 * ev_ldt).unsqueeze(1), torch.exp(-0.15 * ev_ldt).unsqueeze(1)
        f_ps_f, f_ps_s = torch.log1p((ex_pskp.float() * dec_fast).sum(-1)), torch.log1p((ex_pskp.float() * dec_slow).sum(-1))
        f_us_f, f_us_s = torch.log1p((ex_uskp.float() * dec_fast).sum(-1)), torch.log1p((ex_uskp.float() * dec_slow).sum(-1))
        f_cn_f, f_cn_s = torch.log1p((ex_cnb_only.float() * dec_fast).sum(-1)), torch.log1p((ex_cnb_only.float() * dec_slow).sum(-1))
        f_sq_sk = torch.log1p(((ex_s & ev_sq.unsqueeze(1)).float() * dec_slow).sum(-1))
        f_stale_cnb = ((ex_cnb_only.float().sum(-1) >= 2.0) | ((ex_cnb_only.float().sum(-1) >= 1.0) & (ex_pskp.float().sum(-1) >= 1.0))).float()

        ne_m = (~r_ex).float()
        sim_pos = F.relu(ce_cos - 0.55) * ne_m
        ne_cnb_q = torch.log1p((sim_pos * is_c.unsqueeze(1).float() * dec_slow).sum(-1))
        ne_skp_q = torch.log1p((sim_pos * is_s.unsqueeze(1).float() * dec_slow).sum(-1))
        ne_br_cnb = torch.log1p((r_br.float() * ne_m * is_c.unsqueeze(1).float() * dec_slow).sum(-1))
        ne_br_skp = torch.log1p((r_br.float() * ne_m * is_s.unsqueeze(1).float() * dec_slow).sum(-1))
        ne_c3_cnb = torch.log1p((r_c3.float() * ne_m * is_c.unsqueeze(1).float() * dec_slow).sum(-1))
        ne_c3_skp = torch.log1p((r_c3.float() * ne_m * is_s.unsqueeze(1).float() * dec_slow).sum(-1))
        ne_sl_cnb = torch.log1p((r_sl.float() * ne_m * is_c.unsqueeze(1).float() * dec_slow).sum(-1))
        ne_sl_skp = torch.log1p((r_sl.float() * ne_m * is_s.unsqueeze(1).float() * dec_slow).sum(-1))

        # Query-trajectory reformulation features (strictly <T unbought vs bought queries)
        qt_q = torch.as_tensor(sd["qtraj_q_idx"][indices], dtype=torch.long, device=self.dev)
        qt_ldt = torch.as_tensor(sd["qtraj_log_dt"][indices], dtype=torch.float32, device=self.dev)
        qt_flg = torch.as_tensor(sd["qtraj_flags"][indices], dtype=torch.long, device=self.dev)
        qt_val = (qt_flg & 8) > 0
        qt_ok = qt_val & (qt_q > 0) & (qt_q < self.n_q)
        qt_u = F.normalize(self.q_mrl[torch.where(qt_ok, qt_q, torch.zeros_like(qt_q))].float(), dim=-1, eps=1e-6) * qt_ok.unsqueeze(-1).float()
        cq_cos = torch.einsum("bcd,bld->bcl", c_u, qt_u)
        qt_dec = torch.exp(-0.30 * qt_ldt).unsqueeze(1)
        qt_unb = (qt_ok & ((qt_flg & 2) == 0)).unsqueeze(1).float()
        qt_cnb = (qt_ok & ((qt_flg & 1) > 0) & ((qt_flg & 2) == 0)).unsqueeze(1).float()
        qt_buy = (qt_ok & ((qt_flg & 2) > 0)).unsqueeze(1).float()
        q_unb_sim = (F.relu(cq_cos) * qt_unb * qt_dec).sum(-1) / (qt_unb.sum(-1) + 1.0)
        q_cnb_sim = (F.relu(cq_cos) * qt_cnb * qt_dec).sum(-1) / (qt_cnb.sum(-1) + 1.0)
        q_buy_sim = (F.relu(cq_cos) * qt_buy * qt_dec).sum(-1) / (qt_buy.sum(-1) + 1.0)
        q_unb_cnt = torch.log1p(qt_unb.squeeze(1).sum(-1)).unsqueeze(1).expand(-1, max_c) / 3.0

        feats20 = torch.stack([
            f_ps_f, f_ps_s, f_us_f, f_us_s, f_cn_f, f_cn_s, f_sq_sk, f_stale_cnb,
            ne_cnb_q, ne_skp_q, ne_br_cnb, ne_br_skp, ne_c3_cnb, ne_c3_skp, ne_sl_cnb, ne_sl_skp,
            q_unb_sim, q_cnb_sim, q_buy_sim, q_unb_cnt,
        ], dim=-1) * c_vf
        slate_mu = masked_mean_3d(feats20[..., :16], c_val).unsqueeze(1)
        rel12 = (feats20[..., :12] - slate_mu[..., :12]) * c_vf
        return torch.cat([feats20, rel12], dim=-1) * c_vf  # [B, C, 32]


class PairformerV2Collator(PairformerGPUCollator):
    """Collates variable-dim Know35 (col27 excised) and optional 32d <T DP-SEST negative/skip/qtraj features."""

    def __init__(self, base_collator: V12ChampionGPUCollator, item_qwen_mrl256: np.ndarray, cat_rel: dict[str, np.ndarray], know35_mat: np.ndarray | None = None, mean_k35: np.ndarray | None = None, std_k35: np.ndarray | None = None, stream_ext: StreamNegCollatorExt | None = None, split_tag: str = "train") -> None:
        super().__init__(base_collator, item_qwen_mrl256, cat_rel, know_mat=None, mean_know=None, std_know=None)
        self.k35_mat = know35_mat
        self.mk35 = torch.from_numpy(mean_k35).to(self.dev) if mean_k35 is not None else None
        self.sk35 = torch.from_numpy(std_k35).to(self.dev) if std_k35 is not None else None
        self.stream_ext, self.split_tag = stream_ext, split_tag

    def collate(self, split: CleanCSRSplit, indices: np.ndarray) -> dict[str, torch.Tensor]:
        out = super().collate(split, indices)
        cv_f = out["cand_valid"].unsqueeze(-1).float()
        if self.k35_mat is not None and self.mk35 is not None and self.sk35 is not None:
            bsz, max_c = out["cand_valid"].shape
            c_starts, c_ends = split.cand_indptr[indices], split.cand_indptr[indices + 1]
            k_np = np.zeros((bsz, max_c, 35), dtype=np.float32)
            for b in range(bsz):
                cs, ce = int(c_starts[b]), int(c_ends[b])
                k_np[b, : ce - cs] = self.k35_mat[cs:ce]
            rk = torch.from_numpy(k_np).to(self.dev) * cv_f
            out["cand_raw_know35"] = rk
            out["cand_know35_norm"] = torch.clamp((rk - self.mk35) / self.sk35, -8.0, 8.0) * cv_f
        if self.stream_ext is not None:
            out["cand_dpsest_neg32"] = self.stream_ext.build_neg_cvr_features(self.split_tag, split, indices, out)
        return out


class V14PairformerV2Model(V14PairformerModel):
    """Extends P1_toprank (0.3837) with Zero-Init 4L Pairformer (pf1_4l), Zero-Init Know35 (pf2), or Zero-Init DP-SEST Neg-CVR (pf3)."""

    def __init__(self, v2_arm: str) -> None:
        super().__init__(arm_mode="P1_toprank")
        assert v2_arm in ("pf1_4l", "pf2_know35_zeroinit", "pf3_dpsest_cvr_zeroinit")
        self.v2_arm = v2_arm
        self.use_4l = v2_arm == "pf1_4l"
        self.use_know35 = v2_arm == "pf2_know35_zeroinit"
        self.use_dpsest_cvr = v2_arm == "pf3_dpsest_cvr_zeroinit"
        d = self.cfg.d_model

        if self.use_4l:
            self.extra_pf = nn.ModuleList([
                nn.TransformerEncoderLayer(d_model=d, nhead=8, dim_feedforward=d * 2, dropout=self.cfg.dropout, activation="gelu", batch_first=True, norm_first=True)
                for _ in range(2)
            ])
            self.extra_pair_bias = nn.Sequential(nn.Linear(self.PAIR_FEAT_DIM, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 16))
            nn.init.zeros_(self.extra_pair_bias[-1].weight); nn.init.zeros_(self.extra_pair_bias[-1].bias)
            for lyr in self.extra_pf:
                nn.init.zeros_(lyr.self_attn.out_proj.weight); nn.init.zeros_(lyr.self_attn.out_proj.bias)
                nn.init.zeros_(lyr.linear2.weight); nn.init.zeros_(lyr.linear2.bias)

        if self.use_know35:
            self.kn35_ctx = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 48), nn.GELU())
            self.kn35_gate = nn.Sequential(nn.LayerNorm(35 + 48), nn.Linear(35 + 48, 32), nn.GELU(), nn.Linear(32, 3))
            self.kn35_mlp = nn.Sequential(nn.LayerNorm(35 + 48 + 9), nn.Dropout(0.25), nn.Linear(35 + 48 + 9, 80), nn.GELU(), nn.Dropout(0.20), nn.Linear(80, 3))
            self.kn35_moegate = nn.Sequential(nn.LayerNorm(10 + 128), nn.Dropout(0.20), nn.Linear(10 + 128, 48), nn.GELU(), nn.Linear(48, 1))
            for zm in (self.kn35_mlp[-1], self.kn35_moegate[-1]):
                nn.init.zeros_(zm.weight); nn.init.zeros_(zm.bias)

        if self.use_dpsest_cvr:
            self.dp_neg_ctx = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 48), nn.GELU())
            self.dp_neg_gate = nn.Sequential(nn.LayerNorm(32 + 48), nn.Linear(32 + 48, 32), nn.GELU(), nn.Linear(32, 2))
            self.dp_neg_mlp = nn.Sequential(nn.LayerNorm(32 + 48 + 7), nn.Dropout(0.25), nn.Linear(32 + 48 + 7, 80), nn.GELU(), nn.Dropout(0.20), nn.Linear(80, 2))
            nn.init.zeros_(self.dp_neg_mlp[-1].weight); nn.init.zeros_(self.dp_neg_mlp[-1].bias)

    def _forward_shared_pairformer_trunk(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        if not self.use_4l:
            return super()._forward_shared_pairformer_trunk(batch)
        b = self.base
        st = super()._forward_shared_pairformer_trunk(batch)
        cand_valid, cand_valid_f = st["cand_valid"], st["cand_valid_f"]
        # Reconstruct pre-norm h_pt & h_tf to append Zero-Init Pairformer layers 3 & 4 cleanly
        p16 = b.persona_proj(batch["sess_persona12_norm"].float()).unsqueeze(1).expand(-1, cand_valid.shape[1], -1)
        f_eff = st["f_eff_shared"]
        # h_ctx_shared == h_pt + ctx_scale * norm(h_tf_l1); run extra 2 zero-init Pairformer layers on st["h_ctx_shared"]
        eb16 = torch.tanh(self.extra_pair_bias(st["p_feats"]) / 3.0) * 3.0 * st["pair_v"].unsqueeze(-1).float()
        eb16 = eb16.permute(0, 3, 1, 2).contiguous()
        h4 = self._run_pairformer_layer(self.extra_pf[0], st["h_ctx_shared"], eb16[:, 0:8], st["top_idx"], cand_valid)
        h4 = self._run_pairformer_layer(self.extra_pf[1], h4, eb16[:, 8:16], st["top_idx"], cand_valid)
        st["h_ctx_shared"] = h4 * cand_valid_f
        return st

    def _eval_dpsest_neg_cvr(self, batch: dict[str, torch.Tensor], h_ctx_det: torch.Tensor, is_old: torch.Tensor, raw_x37: torch.Tensor, ptr_l: torch.Tensor, cand_valid_f: torch.Tensor, y_clk_mask: torch.Tensor | None) -> torch.Tensor:
        neg32 = batch["cand_dpsest_neg32"].float()
        c48 = self.dp_neg_ctx(h_ctx_det) * cand_valid_f
        g = torch.sigmoid(self.dp_neg_gate(torch.cat([neg32, c48], dim=-1)))
        inp = torch.cat([neg32, c48, is_old.unsqueeze(-1).float(), raw_x37[..., :5], ptr_l.unsqueeze(-1)], dim=-1) * cand_valid_f
        delta = (0.45 * g * torch.tanh(self.dp_neg_mlp(inp))) * cand_valid_f
        if self.training and y_clk_mask is not None:
            delta = torch.where(y_clk_mask.unsqueeze(-1), delta, delta.detach())
        return delta

    def forward_click_only(self, batch: dict[str, torch.Tensor], y_clk_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        return super().forward_click_only(batch)

    def forward_purchase(self, batch: dict[str, torch.Tensor], y_clk_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if self.use_4l:
            return super().forward_purchase(batch)
        b = self.base
        st = self._forward_shared_pairformer_trunk(batch)
        cand_valid, cand_valid_f = st["cand_valid"], st["cand_valid_f"]
        raw_x37, is_old, is_new, is_mixed = st["raw_x37"], st["is_old"], st["is_new"], st["is_mixed"]
        h_ctx, f_eff, ptr_l = st["h_ctx_shared"], st["f_eff_shared"], st["ptr_exact_logit"]
        bsz, dev = cand_valid.shape[0], cand_valid.device
        has_j_row = batch.get("has_jina", torch.ones(bsz, device=dev)).float()
        has_j_2d, has_j_3d = has_j_row.unsqueeze(1), has_j_row.view(bsz, 1, 1)

        v12_norm = torch.cat([batch["cand_block_a_norm"].float(), batch["cand_block_b_norm"].float(), batch["cand_block_c_norm"].float()], -1) * cand_valid_f
        j_feat = torch.cat([batch["cand_feat_jina8_norm"].float(), b.cand_jina_proj(batch["cand_jina_emb"].float()) * cand_valid_f], -1) * has_j_3d * cand_valid_f
        b_feat = torch.cat([j_feat, v12_norm], -1) * cand_valid_f
        j_in = b.jina_bypass_in(torch.cat([h_ctx, b_feat], -1)) * cand_valid_f
        j_tf = self._run_pairformer_layer(b.jina_bypass_tf.layers[0], j_in, st["bias_bypass"], st["top_idx"], cand_valid)
        if b.jina_bypass_tf.norm is not None:
            j_tf = b.jina_bypass_tf.norm(j_tf) * cand_valid_f
        h_pur = (h_ctx + b.jina_bypass_scale * (b.jina_bypass_out(j_in + 0.5 * j_tf) * cand_valid_f)) * cand_valid_f
        f_pur = torch.cat([f_eff, b_feat], -1) * cand_valid_f

        clk_anc = self.alpha_clk_base * batch["cand_bp"].float() + self.alpha_clk_dense * batch["cand_raw_dense7"][..., 1].float() + self.alpha_clk_w2v * batch["cand_raw_w2v8"][..., 1].float() + self.alpha_clk_bi * st["s_qc_centered"] + has_j_2d * self.alpha_clk_jina * batch["cand_raw_jina8"][..., 1].float()
        t_clk, t_cvr = self._compute_tournament_delta(h_pur, clk_anc, st["p_feats"], st["top_idx"], st["pair_v"], cand_valid)

        kn_clk = kn_exp = kn_rep = 0.0
        if self.use_know35:
            kn35 = batch["cand_know35_norm"].float()
            kc = self.kn35_ctx(h_pur.detach()) * cand_valid_f
            kg = torch.sigmoid(self.kn35_gate(torch.cat([kn35, kc], -1)))
            ko = (kg * self.kn35_mlp(torch.cat([kn35, kc, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float()], -1) * cand_valid_f)) * cand_valid_f
            kn_clk, kn_exp, kn_rep = ko[..., 0], ko[..., 1], ko[..., 2]

        clk_raw = clk_anc + self.clk_shared_head(h_ctx).squeeze(-1) + self.clk_shared_direct(f_eff).squeeze(-1) + self.clk_old_mlp(torch.cat([is_old.unsqueeze(-1).float(), raw_x37[..., :5]], -1)).squeeze(-1) + self.clk_ptr_scale * ptr_l + self.clk_pur_head(h_pur).squeeze(-1) + self.clk_pur_direct(b_feat).squeeze(-1) + t_clk + kn_clk
        clk_lp = torch.where(cand_valid, F.log_softmax(torch.where(cand_valid, clk_raw, torch.full_like(clk_raw, float("-inf"))), dim=-1), torch.zeros_like(clk_raw))
        p_clk_det = torch.where(cand_valid, torch.exp(clk_lp).detach(), torch.zeros_like(clk_raw))

        z_cvr = self.cvr_shared_proj(torch.cat([h_ctx, f_eff, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float(), ptr_l.unsqueeze(-1)], -1) * cand_valid_f) * cand_valid_f
        c_comp = torch.bmm(p_clk_det.unsqueeze(1), z_cvr).squeeze(1)
        cvr_shared = self.cvr_comp_out(torch.cat([z_cvr, z_cvr - c_comp.unsqueeze(1)], -1)).squeeze(-1) + self.cvr_shared_direct(f_eff).squeeze(-1)
        res_out = b.v12_res_scale * b.v12_res_mlp(torch.cat([v12_norm, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float()], -1) * cand_valid_f)

        dp_exp = dp_rep = 0.0
        if self.use_dpsest_cvr:
            dp_neg = self._eval_dpsest_neg_cvr(batch, h_ctx.detach(), is_old, raw_x37, ptr_l, cand_valid_f, y_clk_mask)
            dp_exp, dp_rep = dp_neg[..., 0], dp_neg[..., 1]

        exp_delta = b.exp_head(h_pur).squeeze(-1) + b.exp_direct(f_pur).squeeze(-1) + cvr_shared + res_out[..., 0] + t_cvr + kn_exp + dp_exp
        rep_delta = b.rep_head(h_pur).squeeze(-1) + b.rep_direct(f_pur).squeeze(-1) + ptr_l + res_out[..., 1] + kn_rep + dp_rep

        lam = self.lambda_cvr()
        tot_exp_l = clk_raw.detach() + lam.detach() * exp_delta
        tot_rep_l = tot_exp_l + lam.detach() * rep_delta
        n_old_f, n_new_f, n_tot_f = is_old.float().sum(1), is_new.float().sum(1), cand_valid.float().sum(1).clamp(min=1.0)
        max_old_rep, max_old_exp, max_new_exp = masked_max_2d(tot_rep_l, is_old), masked_max_2d(tot_exp_l, is_old), masked_max_2d(tot_exp_l, is_new)
        rw, rd, rj = batch["cand_raw_w2v8"], batch["cand_raw_dense7"], batch["cand_raw_jina8"]
        rba, rbb, rbc = batch["cand_raw_block_a"].float(), batch["cand_raw_block_b"].float(), batch["cand_raw_block_c"].float()
        gsc_list = [
            masked_max_2d(raw_x37[..., 0], is_old), masked_max_2d(raw_x37[..., 1], is_old), masked_max_2d(raw_x37[..., 2], is_old), masked_max_2d(raw_x37[..., 3], is_old),
            masked_min_2d(raw_x37[..., 4], is_old), torch.log1p(n_old_f) / 3.0, torch.log1p(n_new_f) / 4.0, n_old_f / n_tot_f, torch.log((n_new_f + 1.0) / (n_old_f + 1.0)) / 5.0,
            max_old_rep, max_old_exp, max_new_exp, max_new_exp - max_old_rep, max_new_exp - max_old_exp,
            masked_max_2d(raw_x37[..., 15], is_new) - masked_max_2d(raw_x37[..., 15], is_old), masked_max_2d(raw_x37[..., 30], is_new) - masked_max_2d(raw_x37[..., 30], is_old),
            masked_max_2d(raw_x37[..., 11], is_new), masked_mean_3d(raw_x37[..., 16:17], cand_valid).squeeze(-1),
            masked_max_2d(rw[..., 0], is_new) - masked_max_2d(rw[..., 0], is_old), masked_max_2d(rd[..., 0], is_new) - masked_max_2d(rd[..., 0], is_old),
            masked_max_2d(st["s_qc_centered"], is_new) - masked_max_2d(st["s_qc_centered"], is_old), has_j_row * (masked_max_2d(rj[..., 0], is_new) - masked_max_2d(rj[..., 0], is_old)),
            masked_max_2d(rba[..., 2], is_old), masked_max_2d(rba[..., 1], is_old), masked_min_2d(rba[..., 3], is_old), masked_max_2d(rba[..., 7], is_old), masked_max_2d(rba[..., 15], is_old),
            masked_max_2d(rbb[..., 6], is_new) - masked_max_2d(rbb[..., 6], is_old), masked_max_2d(rbb[..., 0], is_new) - masked_max_2d(rbb[..., 0], is_old), masked_max_2d(rbb[..., 11], is_new) - masked_max_2d(rbb[..., 11], is_old),
            rbc[:, 0, 0], rbc[:, 0, 1], rbc[:, 0, 2], rbc[:, 0, 3], rbc[:, 0, 8], masked_max_2d(rbc[..., 5], is_new) - masked_max_2d(rbc[..., 5], is_old), masked_max_2d(rbc[..., 11], is_old),
        ]
        c_q = safe_masked_attention(tot_exp_l.detach(), st["e1_z_cand"], is_new, b.e1_empty_c)
        c_u, m_u = F.normalize(c_q, p=2, dim=-1, eps=1e-6), F.normalize(st["e1_mem_q"], p=2, dim=-1, eps=1e-6)
        gsc_list.extend([(c_u * m_u).sum(-1), (c_q - st["e1_mem_q"]).norm(p=2, dim=-1) / 8.0])
        b_idx = torch.arange(bsz, device=dev)
        hn, ho = b.gate_emb(h_pur[b_idx, masked_argmax_2d(tot_exp_l, is_new)]), b.gate_emb(h_pur[b_idx, masked_argmax_2d(tot_rep_l, is_old)])
        gl = b.gate_net(torch.cat([torch.stack(gsc_list, -1), hn, ho, hn - ho, st["gate_seq_ctx"], batch["sess_persona12_norm"].float(), torch.cat([c_q, st["e1_mem_q"], c_q - st["e1_mem_q"]], -1)], -1)).squeeze(-1)
        if self.use_know35:
            rk = batch["cand_raw_know35"].float()
            # Remapped Know35 indices (col27 removed: old col29 -> 28): col5/8 persona, col12/13/14/17 variety, col24/26 spec, col28 entity graph
            kg10 = torch.stack([
                masked_max_2d(rk[..., 8], is_new) - masked_max_2d(rk[..., 8], is_old),
                masked_max_2d(rk[..., 5], is_new) - masked_max_2d(rk[..., 5], is_old),
                masked_max_2d(rk[..., 12], is_new), masked_max_2d(rk[..., 13], is_new),
                masked_max_2d(rk[..., 14], is_old), masked_max_2d(rk[..., 17], is_new),
                rk[:, 0, 10], rk[:, 0, 9],
                masked_max_2d(rk[..., 28], is_new) - masked_max_2d(rk[..., 28], is_old),
                masked_max_2d(rk[..., 24], is_new) - masked_max_2d(rk[..., 24], is_old),
            ], dim=-1)
            gl = gl + self.kn35_moegate(torch.cat([kg10, hn.detach(), ho.detach()], dim=-1)).squeeze(-1)

        p_repeat_gate = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl))
        bonus = b.gate_scale * (torch.sigmoid(gl) - 0.5)
        cvr_raw = torch.where(is_mixed.unsqueeze(1), torch.where(is_old, exp_delta + rep_delta + bonus.unsqueeze(1), exp_delta - bonus.unsqueeze(1)), exp_delta)
        raw_buy = clk_raw + lam * cvr_raw
        logits = torch.where(cand_valid, raw_buy, torch.full_like(raw_buy, float("-inf")))
        log_probs = F.log_softmax(logits, dim=-1)
        finite_lp = torch.where(cand_valid, log_probs, torch.zeros_like(log_probs))
        esmm_sig = F.logsigmoid(clk_raw + self.clk_bce_bias) + F.logsigmoid(self.tau_cvr() * cvr_raw + self.cvr_bce_bias)
        esmm_lp = torch.where(cand_valid, F.log_softmax(torch.where(cand_valid, esmm_sig, torch.full_like(esmm_sig, float("-inf"))), dim=-1), torch.zeros_like(esmm_sig))
        sem_z = torch.where(has_j_2d > 0.5, 0.5 * rj[..., 1].float() + 0.5 * rd[..., 1].float(), rd[..., 1].float())
        return {
            "logits": logits, "raw_logits_valid": torch.where(cand_valid, raw_buy, torch.zeros_like(raw_buy)),
            "log_probs": log_probs, "finite_log_probs": finite_lp, "probs": torch.where(cand_valid, torch.exp(finite_lp), torch.zeros_like(finite_lp)),
            "gate_logit": gl, "p_repeat_gate": p_repeat_gate, "is_mixed": is_mixed, "is_old": is_old, "is_new": is_new,
            "sem_qc_z": sem_z * cand_valid.float(), "exp_delta": torch.where(cand_valid, exp_delta, torch.zeros_like(exp_delta)),
            "clk_raw": torch.where(cand_valid, clk_raw, torch.zeros_like(clk_raw)), "clk_lp": clk_lp,
            "cvr_raw": torch.where(cand_valid, cvr_raw, torch.zeros_like(cvr_raw)), "esmm_direct_lp": esmm_lp,
        }


def build_v2_optimizer(model: V14PairformerV2Model, lr: float = 1e-3) -> torch.optim.AdamW:
    trunk_set = {f"base.{k}" for k in model.base.shared_trunk_parameter_names()}
    byp_prefixes = ("extra_pf.", "extra_pair_bias.", "kn35_", "dp_neg_")
    groups: dict[tuple[str, bool], list[nn.Parameter]] = {}
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        grp = "tr" if nm in trunk_set else ("byp" if nm.startswith(byp_prefixes) else "hd")
        is_dec = not (p.ndim < 2 or nm.endswith(".bias") or "norm" in nm.lower() or "bce_bias" in nm or "raw_lambda" in nm or "raw_tau" in nm)
        groups.setdefault((grp, is_dec), []).append(p)
    pgs = []
    for (grp, is_dec), ps in groups.items():
        mult = 0.35 if grp == "tr" else (0.50 if grp == "byp" else 1.0)
        glr = lr * mult
        wd = (2e-2 if grp == "byp" else 1e-2) if is_dec else 0.0
        pgs.append({"params": ps, "lr": glr, "peak_lr": glr, "is_trunk": grp in ("tr", "byp"), "weight_decay": wd})
    return torch.optim.AdamW(pgs)


def run_v2_arm(
    arm: str, seed: int, tr_sp: CleanCSRSplit, clk_sp: CleanCSRSplit, dv_sp: CleanCSRSplit,
    norm: CleanNormStats, ext_banks: CleanCatalogBanks, item_mrl: np.ndarray, query_mrl: np.ndarray,
    cat_rel: dict[str, np.ndarray], know35_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    stream_dir: Path, tr_y_clk: np.ndarray, tr_y_buy: np.ndarray, clk_y_clk: np.ndarray, label_stats: dict[str, Any],
    out_dir: Path, artifact_root: str, pt_ckpt: str, epochs: int = 5, batch_size: int = 512, click_batch_size: int = 512, lr: float = 1e-3,
) -> dict[str, Any]:
    from whh.models.pairformer import evaluate_pairformer_on_dev5000, sync_pairformer_artifacts

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    live_log = out_dir / "live.log"
    live_log.write_text("", encoding="utf-8")
    dev_s = "cuda" if torch.cuda.is_available() else "cpu"
    if dev_s == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    arm_key = f"{arm}_seed{seed}"

    def log(msg: str, push: bool = False) -> None:
        line = f"[{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(live_log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push:
            publish_artifact(live_log, f"{artifact_root.rstrip('/')}/{arm_key}/live.log", check=False)

    set_global_seed(seed)
    model = V14PairformerV2Model(v2_arm=arm).to(dev_s)
    n_tr_loaded = model.load_pretrained_v12_trunk(pt_ckpt, device=dev_s)
    base_pur = V12ChampionGPUCollator(banks=ext_banks, norm=norm, use_w2v=True, use_e1=True, use_jina=True, use_jina_emb=True, use_block_a=True, use_block_b=True, use_block_c=True, device=dev_s)
    base_clk = V12ChampionGPUCollator(banks=ext_banks, norm=norm, use_w2v=True, use_e1=True, use_jina=False, use_jina_emb=False, use_block_a=False, use_block_b=False, use_block_c=False, device=dev_s)

    trk = dvk = mk = sk = None
    if model.use_know35:
        assert know35_pack is not None
        trk, dvk, mk, sk = know35_pack
    st_ext = StreamNegCollatorExt(stream_dir, item_mrl, query_mrl, cat_rel, torch.device(dev_s)) if model.use_dpsest_cvr else None
    tr_col = PairformerV2Collator(base_pur, item_mrl, cat_rel, trk, mk, sk, st_ext, "train")
    dv_col = PairformerV2Collator(base_pur, item_mrl, cat_rel, dvk, mk, sk, st_ext, "dev5000")
    ck_col = PairformerV2Collator(base_clk, item_mrl, cat_rel, None, None, None, None, "click_650k")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"=== Starting {arm_key} params={n_params:,} trunk_loaded={n_tr_loaded} 4L={model.use_4l} know35={model.use_know35} dpsest_cvr={model.use_dpsest_cvr} ===", push=True)

    pur_macros = [make_unbiased_macro_batches(tr_sp, macro_batch_size=batch_size, seed=seed * 100 + ep) for ep in range(1, epochs + 1)]
    planned_steps = sum(len(m) for m in pur_macros)
    warmup_steps = min(90, max(4, planned_steps // 14))
    optimizer = build_v2_optimizer(model, lr=lr)
    clk_macros_flat: list[list[np.ndarray]] = []
    c_ep = 0
    while len(clk_macros_flat) < planned_steps + 5:
        c_ep += 1
        clk_macros_flat.extend(make_unbiased_macro_batches(clk_sp, macro_batch_size=click_batch_size, seed=seed * 1000 + 37 * c_ep))

    dv_cold_flags = np.asarray(dv_sp.cand_x37[dv_sp.cand_indptr[:-1] + dv_sp.gold_idx.astype(np.int64), 21], dtype=np.float32) <= 1e-6
    best_mrr_exact, best_eval, eval_history, global_step, t_tr0 = -1.0, None, [], 0, time.time()

    for ep in range(1, epochs + 1):
        model.train()
        macros = pur_macros[ep - 1]
        mid_m = max(1, len(macros) // 2)
        for m_i, micro_chunks in enumerate(macros, start=1):
            mult = float(global_step + 1) / float(warmup_steps) if global_step < warmup_steps else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(global_step - warmup_steps) / float(max(1, planned_steps - warmup_steps))))))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["peak_lr"] * mult * (min(1.0, (global_step + 1) / 60.0) if pg.get("is_trunk") else 1.0)
            optimizer.zero_grad(set_to_none=True)
            macro_f = float(max(1, sum(len(mc) for mc in micro_chunks)))
            st_pur = st_cvr = st_top = st_c650 = 0.0

            for mc_i, mc_idx in enumerate(micro_chunks):
                batch = tr_col.collate(tr_sp, mc_idx)
                y_clk_t, y_buy_t = slice_batch_labels(tr_sp, mc_idx, tr_y_clk, tr_y_buy, batch["cand_valid"].shape[1], batch["cand_valid"].device)
                assert y_buy_t is not None
                ym = (y_clk_t | y_buy_t).clone()
                ym[torch.arange(batch["cand_valid"].shape[0], device=batch["cand_valid"].device), batch["gold_idx"]] = True
                out = model.forward_purchase(batch, y_clk_mask=(ym & batch["cand_valid"]))
                if global_step == 0 and mc_i == 0:
                    verify_global_softmax_outputs(out, batch["cand_valid"], atol=1e-4)
                loss_v12, lv_st = compute_v12_moe_loss(out, cand_valid=batch["cand_valid"], gold_idx=batch["gold_idx"], is_trap=batch["trap"], cand_is_pos=batch["cand_is_pos"], cand_raw_x37=batch.get("cand_raw_x37"), cand_raw_block_a=batch.get("cand_raw_block_a"), v99t_kl_weight=0.50, teacher_log_probs=batch.get("teacher_log_probs"), teacher_gate_probs=batch.get("teacher_gate_probs"), is_repeat_sess=batch.get("is_repeat_sess"), macro_denom=macro_f)
                loss_aux, ax_st = compute_purchase_esmm_aux_loss(model, out, batch["cand_valid"], batch["gold_idx"], y_clk_t, y_buy_t, macro_denom=macro_f, use_cnb_margin=False)
                loss_top, tp_st = compute_top_rank_surrogate_loss(out, batch["cand_valid"], batch["gold_idx"], batch["cand_is_pos"], y_clk_t, macro_denom=macro_f)
                (loss_v12 + loss_aux + loss_top).backward()
                w_mc = float(len(mc_idx)) / macro_f
                st_pur += lv_st["loss"] * w_mc; st_cvr += ax_st["cvr_cond"] * w_mc; st_top += tp_st["soft_mrr"] * w_mc

            clk_chunks = clk_macros_flat[global_step]
            clk_macro_f = float(max(1, sum(len(cc) for cc in clk_chunks)))
            for cc_idx in clk_chunks:
                cbatch = ck_col.collate(clk_sp, cc_idx)
                cy_clk_t, _ = slice_batch_labels(clk_sp, cc_idx, clk_y_clk, None, cbatch["cand_valid"].shape[1], cbatch["cand_valid"].device)
                cout = model.forward_click_only(cbatch, y_clk_mask=(cy_clk_t & cbatch["cand_valid"]))
                closs, cst = compute_click650k_esmm_loss(model, cout, cbatch["cand_valid"], cy_clk_t, macro_denom=clk_macro_f)
                closs.backward()
                st_c650 += cst["clk650_neg_cvr"] * (float(len(cc_idx)) / clk_macro_f)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            global_step += 1

            if global_step in (20, 150) or global_step % 300 == 0:
                el = max(1e-6, time.time() - t_tr0)
                log(f"[step {global_step}/{planned_steps}] pur={st_pur:.4f} cvr={st_cvr:.4f} smrr={st_top:.4f} c650={st_c650:.4f} ({global_step/el:.2f} step/s | ETA={format_cst_eta((planned_steps-global_step)*(el/global_step))} | mem={cgroup_mem_gb()}GB)", push=True)

            if m_i == mid_m or m_i == len(macros):
                ev = evaluate_pairformer_on_dev5000(model, dv_col, dv_sp, compute_ci=False)
                sm = ev["slices"]
                cold_rrs = [r["rr"] for r, cf in zip(ev["records"], dv_cold_flags.tolist()) if cf]
                sm["cold_unseen"] = {"n": len(cold_rrs), "mrr": round(float(np.mean(cold_rrs)), 4), "mrr_exact": round(float(np.mean(cold_rrs)), 6)}
                mrr_ex = float(sm["ALL"]["mrr_exact"])
                tag = f"ep{ep}_step{global_step}"
                eval_history.append({"tag": tag, "step": global_step, "ALL": sm["ALL"], "TRAP": sm["TRAP"], "new_category": sm["new_category"], "cold_unseen": sm["cold_unseen"], "pair_diag": ev["pair_diag"]})
                is_best = mrr_ex > best_mrr_exact
                if is_best:
                    best_mrr_exact, best_eval = mrr_ex, ev
                    torch.save({"state_dict": model.state_dict(), "arm": arm, "seed": seed, "step": global_step, "mrr_exact": mrr_ex}, out_dir / "best.pt")
                    publish_artifact(out_dir / "best.pt", f"{artifact_root.rstrip('/')}/{arm_key}/best.pt", check=False)
                    sync_pairformer_artifacts(artifact_root, arm_key, {"arm": arm, "seed": seed, "status": f"running_{tag}", "best_mrr_exact": best_mrr_exact, "steps_run": global_step, "elapsed_sec": round(time.time() - t0, 2), "tie_diag": ev["tie_diag"], "pair_diag": ev["pair_diag"], "slices": sm}, out_dir, ev["flat_lp"])
                el = max(1e-6, time.time() - t_tr0)
                log(f"[{tag}] dev5000 ALL={sm['ALL']['mrr']:.4f} ({mrr_ex:.6f}) N@10={sm['ALL']['ndcg10']:.4f} R@1={sm['ALL']['r1']:.4f} TRAP={sm['TRAP']['mrr']:.4f} rep={sm['repurchase']['mrr']:.4f} reclk={sm['reclick']['mrr']:.4f} new_cat={sm['new_category']['mrr']:.4f} cold={sm['cold_unseen']['mrr']:.4f} {'*BEST*' if is_best else ''} | ETA={format_cst_eta((planned_steps-global_step)*(el/max(1,global_step)))}", push=True)
                model.train()

    assert best_eval is not None
    final_slices, final_recs, tie_diag = evaluate_dev5000_exact_analytical(dv_sp, best_eval["flat_lp"], compute_ci=True)
    cold_pairs = [(r["user_key"], r["rr"]) for r, cf in zip(final_recs, dv_cold_flags.tolist()) if cf]
    final_slices["cold_unseen"] = {"n": len(cold_pairs), "mrr": round(float(np.mean([x for _, x in cold_pairs])), 4), "mrr_exact": round(float(np.mean([x for _, x in cold_pairs])), 6), "mrr_ci": paired_user_bootstrap_ci(cold_pairs)}
    payload = {
        "arm": arm, "seed": seed, "status": "completed", "best_mrr_exact": float(final_slices["ALL"]["mrr_exact"]),
        "know36_col27_excised": model.use_know35, "zero_init_bypass": True,
        "steps_run": global_step, "elapsed_sec": round(time.time() - t0, 2), "cgroup_mem_gb": cgroup_mem_gb(),
        "label_stats": label_stats, "tie_diag": tie_diag, "pair_diag": best_eval["pair_diag"],
        "slices": final_slices, "eval_history": eval_history, "product_key_used": False, "raw_ids_used": False,
    }
    sync_pairformer_artifacts(artifact_root, arm_key, payload, out_dir, best_eval["flat_lp"])
    publish_artifact(out_dir / "best.pt", f"{artifact_root.rstrip('/')}/{arm_key}/best.pt", check=True)
    publish_artifact(live_log, f"{artifact_root.rstrip('/')}/{arm_key}/live.log", check=False)
    log(f"=== Finished {arm_key}: best_mrr_exact={payload['best_mrr_exact']:.6f} TRAP={final_slices['TRAP']['mrr']:.4f} cold={final_slices['cold_unseen']['mrr']:.4f} ===", push=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["pf1_4l", "pf2_know35_zeroinit", "pf3_dpsest_cvr_zeroinit"])
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--cache-root", default="/tmp/cache")
    ap.add_argument("--out-root", default="/tmp/pairformer_v2_runs")
    ap.add_argument("--artifact-out-dir", default=str(whh_config.output_path("runs", "rl_v14_pairformer_v2")))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--click-batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    cr = Path(args.cache_root)
    tr_sp, dv_sp, norm, banks, manifest = load_clean_shared_cache(
        cache_dir=cr / "core", dense_tier="qwen3_8b", dense_cache_dir=cr / "qwen3_8b",
        supplement_dir=cr / "v12_supp", use_e1=True, jina_cache_dir=cr / "jina_v35",
        use_jina=True, use_jina_emb=True, use_w2v=True, track1_dir=cr / "v12_track1",
        use_block_a=True, use_block_b=True, use_block_c=True,
    )
    assert_strict_train_cut_w2v_manifest(manifest)
    clk_sp, ext_banks, _ = load_click_650k_and_extend_banks(cr / "shared_click_cache", banks)
    tr_y_clk, tr_y_buy, clk_y_clk, label_stats = build_exact_causal_labels(cr / "kuaisearch/sessions.parquet", tr_sp, clk_sp, dv_sp, ext_banks)
    cat_rel = load_catalog_relations_and_specs(cr / "kuaisearch/items.parquet", ext_banks.item_raw_key)
    item_mrl = np.load(cr / "qwen3_8b/item_qwen3_8b_mrl256.npy", mmap_mode="r")
    query_mrl = np.load(cr / "qwen3_8b/query_qwen3_8b_mrl256.npy", mmap_mode="r")
    know35_pack = load_know35_denoised(cr / "pair_know_cache_v1.npz", tr_sp.session_ids, dv_sp.session_ids) if args.arm == "pf2_know35_zeroinit" else None

    publish_artifact(Path(__file__).resolve(), f"{args.artifact_out_dir.rstrip('/')}/code/pairformer_v2.py", check=False)
    artifact_pub_root = str(whh_config.output_dir())
    dev_s = "cuda" if torch.cuda.is_available() else "cpu"

    for seed in [int(x.strip()) for x in args.seeds.split(",") if x.strip()]:
        v99_npz = cr / "stream_cache/v99t_train138k_teacher.npz"
        if seed == 0 and v99_npz.exists():
            with np.load(v99_npz, allow_pickle=False) as zt:
                assert np.array_equal(zt["train_session_ids"], tr_sp.session_ids)
                tr_sp.teacher_log_probs = zt["train_teacher_log_probs"].astype(np.float32)
                tr_sp.teacher_gate_probs = zt["train_teacher_gate_probs"].astype(np.float32)
        else:
            t_ckpt = cr / f"ckpts/teacher_s{seed}.pt"
            if not t_ckpt.exists():
                publish_artifact(f"{artifact_pub_root}/runs/jina_qwen3_ladder/moe_runs/arm_e1_noid_jina_qwen3_8b/seed_{seed}/best.pt", t_ckpt, check=True)
            precompute_v99t_teacher_on_train(t_ckpt, tr_sp, dv_sp, ext_banks, norm, device=dev_s, verify_anchors=True)
        pt_p = cr / f"ckpts/pretrained_trunk_ep2_s{seed}.pt"
        if not pt_p.exists():
            publish_artifact(f"{artifact_pub_root}/runs/rl_boost_multitask/runs/arm1b_ep2_v99t050_jina/seed_{seed}/pretrained_trunk_ep2.pt", pt_p, check=True)
        run_v2_arm(
            arm=args.arm, seed=seed, tr_sp=tr_sp, clk_sp=clk_sp, dv_sp=dv_sp, norm=norm, ext_banks=ext_banks,
            item_mrl=item_mrl, query_mrl=query_mrl, cat_rel=cat_rel, know35_pack=know35_pack, stream_dir=cr / "stream_cache",
            tr_y_clk=tr_y_clk, tr_y_buy=tr_y_buy, clk_y_clk=clk_y_clk, label_stats=label_stats,
            out_dir=Path(args.out_root) / f"{args.arm}_seed{seed}", artifact_root=args.artifact_out_dir,
            pt_ckpt=str(pt_p), epochs=args.epochs, batch_size=args.batch_size, click_batch_size=args.click_batch_size, lr=args.lr,
        )


if __name__ == "__main__":
    main()


