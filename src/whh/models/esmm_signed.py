#!/usr/bin/env python3
"""`USRP-Signed + ESMM`: the signed event-stream trunk under entire-space CTR x CVR factorization.

Dev-Diag trainer and evaluator for the unified arms (`U1` pure-neural, `U2` and `U2_lam12` with the
Full-660d causal blocks). Section 6.1, finding 3: the factorization leaves ALL and TRAP MRR
unchanged on both blind splits but lifts Cold-Item MRR by +84 bps [+59, +112] on Blind-Test,
because with zero training purchases the conversion factor is otherwise unidentified.
"""
from __future__ import annotations
import argparse, datetime, json, math, sys, time, numpy as np, pyarrow.parquet as pq, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path; from typing import Any
from whh.models.signed_dynamics import DPSESTRankerV2, _small_init, eval_dev5000_analytic; from whh.models.components.listwise_core.collator import V12ChampionGPUCollator  # noqa: E402
from whh.models.components.listwise_core.data import CleanCatalogBanks, CleanCSRSplit, load_clean_shared_cache; from whh.models.components.listwise_core.forward import forward_shared_trunk_impl  # noqa: E402
from whh.models.components.listwise_core.evaluation import make_unbiased_macro_batches, pack_sorted_indices_capped, set_global_seed, verify_global_softmax_outputs  # noqa: E402
from whh.models.components.listwise_core.loss import compute_v12_moe_loss; from whh.models.components.listwise_core.metrics import write_dev5000_ranks_parquet  # noqa: E402
from whh.models.components.listwise_core.models import V12ChampionMoE, build_v12_config, masked_argmax_2d, masked_max_2d, masked_mean_3d, masked_min_2d, safe_masked_attention  # noqa: E402
from whh.models.components.event_stream import ARTIFACT_V14_URI, TRAIN_CUT, assert_permitted_parquet_columns, cgroup_mem_gb, format_cst_eta, publish_artifact, verify_artifact_nonempty  # noqa: E402
from whh.models.components.event_stream.collator import DPSESTGPUCollator; from whh.models.components.event_stream.data_loader import load_dpsest_splits  # noqa: E402
from whh.models.components.event_stream.market_prior import CLS_ID_TO_NAME, IDX_JINA_SCORE_Z, IDX_MKT_BM25_Z, IDX_QWEN_COS_Z, IDX_W2V_COS_Z, _SafeCoreUnpickler, assert_pure_neural_split_clean  # noqa: E402

def load_v12_click_and_ext_banks(kp: Path, b: CleanCatalogBanks) -> tuple[CleanCSRSplit, CleanCatalogBanks]:
    cm = json.loads((kp / "click_cache_manifest.json").read_text(encoding="utf-8"))["hard_locks"]
    assert cm.get("test_19790_touched") is False and cm.get("dev_holdout_15738_touched") is False and int(cm.get("max_click_time_index", 10**9)) < TRAIN_CUT
    sids, cls_ids, mm = np.load(kp / "session_ids.npy"), np.load(kp / "cls_id.npy"), (lambda fn: np.load(kp / fn, mmap_mode="r")); n = len(sids)
    sp = CleanCSRSplit("click_650k", sids, [""] * n, [CLS_ID_TO_NAME[int(c)] for c in cls_ids.tolist()], np.load(kp / "trap.npy"), np.load(kp / "gold_idx.npy"), np.ones(n, np.int32), np.ones(n, np.int32), np.load(kp / "query_bank_idx.npy"), np.zeros(n, np.int32), np.load(kp / "hist_indptr.npy"), mm("hist_local_item.npy"), mm("hist_query_idx.npy"), mm("hist_type_id.npy"), mm("hist_recency.npy"), np.load(kp / "cand_indptr.npy"), mm("cand_local_item.npy"), mm("cand_is_pos.npy"), mm("cand_bp.npy"), mm("cand_x37.npy"), None, mm("cand_feat_w2v8.npy"), mm("cand_feat_dense7.npy"), sess_persona12=np.load(kp / "sess_persona12.npy").astype(np.float32), has_jina=False, is_repeat_sess=np.isin(cls_ids, [0, 1]))
    di, dw, dq = np.load(kp / "delta_item_raw_key.npy"), np.load(kp / "delta_item_w2v.npy"), np.load(kp / "delta_query_w2v.npy")
    return sp, CleanCatalogBanks(b.vocab_sizes, (np.concatenate([b.item_raw_key, di]) if len(di) else b.item_raw_key), b.dense_tier, (np.concatenate([b.item_w2v, dw], 0) if len(dw) else b.item_w2v), (np.concatenate([b.query_w2v, dq], 0) if len(dq) else b.query_w2v))

def build_causal_esmm_labels(pq_path: Path, tr_sp: Any, clk_sp: Any, dv_sp: Any, ext_irk: np.ndarray):
    cols = assert_permitted_parquet_columns(pq_path, ["session_id", "time_index", "part", "clicked", "purchased"])
    dv_s, tr_m, ck_m = set(map(int, dv_sp.session_ids.tolist())), {int(s): i for i, s in enumerate(tr_sp.session_ids.tolist())}, {int(s): i for i, s in enumerate(clk_sp.session_ids.tolist())}
    assert not (dv_s & set(tr_m)) and not (dv_s & set(ck_m))
    tr_l, ck_l = getattr(tr_sp, "cand_ext_lid", getattr(tr_sp, "cand_local_item", None)), getattr(clk_sp, "cand_ext_lid", getattr(clk_sp, "cand_local_item", None))
    tr_buy = np.asarray(tr_sp.cand_is_pos, dtype=np.bool_).copy(); tr_buy[tr_sp.cand_indptr[:-1] + tr_sp.gold_idx.astype(np.int64)] = True
    tr_clk, ck_clk, tm, cm, mti = tr_buy.copy(), np.asarray(clk_sp.cand_is_pos, dtype=np.bool_).copy(), 0, 0, 0
    for rb in pq.ParquetFile(str(pq_path)).iter_batches(batch_size=500_000, columns=cols):
        for s_r, t_r, p_r, ck_r, pr_r in zip(*(rb.column(c).to_pylist() for c in cols)):
            ti, si = int(t_r), int(s_r)
            if p_r != "train" or ti >= TRAIN_CUT: continue
            if si in tr_m:
                i, tm, mti = tr_m[si], tm + 1, max(mti, ti); cs, ce = int(tr_sp.cand_indptr[i]), int(tr_sp.cand_indptr[i + 1]); irks = ext_irk[tr_l[cs:ce]]
                if pr_r: tr_buy[cs:ce] |= np.isin(irks, [int(x) for x in pr_r])
                if ck_r: tr_clk[cs:ce] |= np.isin(irks, [int(x) for x in ck_r])
                tr_clk[cs:ce] |= tr_buy[cs:ce]
            elif si in ck_m:
                i, cm, mti = ck_m[si], cm + 1, max(mti, ti)
                if ck_r: cs, ce = int(clk_sp.cand_indptr[i]), int(clk_sp.cand_indptr[i + 1]); ck_clk[cs:ce] |= np.isin(ext_irk[ck_l[cs:ce]], [int(x) for x in ck_r])
    assert tm == len(tr_sp) and cm == len(clk_sp) and mti < TRAIN_CUT
    return tr_clk, tr_buy, ck_clk, {"tr_sess": len(tr_sp), "tr_clk": int(tr_clk.sum()), "tr_buy": int(tr_buy.sum()), "tr_cnb": int((tr_clk & (~tr_buy)).sum()), "clk650_neg_cvr": int(ck_clk.sum()), "max_time_index": mti, "product_key_used": False}

def slice_labels(indptr: np.ndarray, idx: np.ndarray, f_clk: np.ndarray, f_buy: np.ndarray | None, max_c: int, dev: torch.device):
    m_c, m_b = np.zeros((len(idx), max_c), dtype=np.bool_), (np.zeros((len(idx), max_c), dtype=np.bool_) if f_buy is not None else None)
    for b, ri in enumerate(idx.tolist()):
        cs, ce = int(indptr[ri]), int(indptr[ri + 1]); m_c[b, : ce - cs] = f_clk[cs:ce]
        if m_b is not None and f_buy is not None: m_b[b, : ce - cs] = f_buy[cs:ce]
    return torch.from_numpy(m_c).to(dev), (torch.from_numpy(m_b).to(dev) if m_b is not None else None)

class DPSESTESMMUnified(nn.Module):
    def __init__(self, pure_neural: bool, lam_cvr: float) -> None:
        super().__init__()
        self.pure_neural, self.lam_cvr, self._hk, self.dp = pure_neural, float(lam_cvr), {}, DPSESTRankerV2("dp_s3_dpsest", "s3_v2")
        for mod, k in ((self.dp.bypass_in, "hs"), (self.dp.exp_head, "h"), (self.dp.exp_direct, "f"), (self.dp.rep_exact_mlp, "ex")):
            mod.register_forward_hook(lambda _m, inp, _o, kk=k: self._hk.__setitem__(kk, inp[0].float()))
        self.raw_tau_cvr, self.clk_bce_bias, self.cvr_bce_bias = nn.Parameter(torch.tensor(math.log(math.expm1(1.0)))), nn.Parameter(torch.tensor(-2.65)), nn.Parameter(torch.tensor(-1.25))
        self.dp_clk_head, self.dp_clk_ex = nn.Linear(256, 1), nn.Sequential(nn.LayerNorm(58), nn.Linear(58, 24), nn.GELU(), nn.Linear(24, 1))
        self.dp_cvr_ex = nn.Sequential(nn.LayerNorm(58), nn.Linear(58, 24), nn.GELU(), nn.Linear(24, 1))
        if pure_neural:
            self.a_cb, self.a_cq, self.a_cw, self.a_cm, self.a_ci, self.a_cj = (nn.Parameter(torch.tensor(v)) for v in (1.0, 0.22, 0.16, 0.10, 0.22, 0.25))
            self.dp_clk_dir, self.dp_clk_pur = nn.Linear(146, 1), nn.Linear(256, 1)
            self.cvr_proj, self.cvr_comp = nn.Sequential(nn.LayerNorm(403), nn.Linear(403, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 64), nn.GELU()), nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))
            self.cvr_sh_d = nn.Linear(146, 1)
            for l in (self.dp_clk_head, self.dp_clk_dir, self.dp_clk_pur, self.dp_clk_ex[-1], self.dp_cvr_ex[-1], self.cvr_comp[-1], self.cvr_sh_d): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
        else:
            self.v12 = V12ChampionMoE(build_v12_config("v12_arm1b_abc")); d, s_d, b_d = self.v12.cfg.d_model, self.v12.shared_eff_dim, self.v12.jina_total_dim + self.v12.v12_cand_dim
            self.a_cb, self.a_cd, self.a_cw, self.a_ci, self.a_cj = (nn.Parameter(torch.tensor(v)) for v in (1.0, 0.22, 0.18, 0.25, 0.25))
            self.clk_sh_h, self.clk_sh_d, self.clk_old = nn.Linear(d, 1), nn.Linear(s_d, 1), nn.Sequential(nn.Linear(6, 24), nn.GELU(), nn.Linear(24, 1))
            self.clk_pur_h, self.clk_pur_d, self.clk_ptr_s, cvr_d = nn.Linear(d, 1), nn.Linear(b_d, 1), nn.Parameter(torch.tensor(0.35)), d + s_d + 256 + 58 + 10
            self.cvr_proj, self.cvr_comp = nn.Sequential(nn.LayerNorm(cvr_d), nn.Linear(cvr_d, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 64), nn.GELU()), nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))
            self.cvr_sh_d, self.cvr_ptr_s, self.dp_cvr_h = nn.Linear(s_d, 1), nn.Parameter(torch.tensor(0.50)), nn.Linear(256, 1)
            for l in (self.clk_sh_h, self.clk_sh_d, self.clk_old[-1], self.clk_pur_h, self.clk_pur_d, self.cvr_comp[-1], self.cvr_sh_d, self.dp_clk_head, self.dp_clk_ex[-1], self.dp_cvr_ex[-1], self.dp_cvr_h): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
    def tau_cvr(self) -> torch.Tensor: return F.softplus(self.raw_tau_cvr).clamp(0.25, 4.0)
    def _pack_out(self, base_d: dict[str, torch.Tensor], c_val: torch.Tensor, clk_raw: torch.Tensor, clk_lp: torch.Tensor, cvr_raw: torch.Tensor) -> dict[str, torch.Tensor]:
        raw_buy = clk_raw + self.lam_cvr * cvr_raw; logits = torch.where(c_val, raw_buy, torch.full_like(raw_buy, float("-inf")))
        lp = F.log_softmax(logits, dim=-1); flp = torch.where(c_val, lp, torch.zeros_like(lp)); z0 = torch.zeros_like(raw_buy)
        es_sig = F.logsigmoid(clk_raw + self.clk_bce_bias) + F.logsigmoid(self.tau_cvr() * cvr_raw + self.cvr_bce_bias)
        es_lp = torch.where(c_val, F.log_softmax(torch.where(c_val, es_sig, torch.full_like(es_sig, float("-inf"))), dim=-1), z0)
        return {**base_d, "logits": logits, "raw_logits_valid": torch.where(c_val, raw_buy, z0), "log_probs": lp, "finite_log_probs": flp, "probs": torch.where(c_val, torch.exp(flp), z0), "clk_raw": torch.where(c_val, clk_raw, z0), "clk_lp": clk_lp, "cvr_raw": torch.where(c_val, cvr_raw, z0), "esmm_direct_lp": es_lp}
    def forward(self, dp_b: dict[str, torch.Tensor], v12_b: dict[str, torch.Tensor] | None = None, click_only: bool = False, p_drop: float = 0.0, sg_mkt: bool = False) -> dict[str, torch.Tensor]:
        dp_out = self.dp(dp_b, market_drop_prob=p_drop, stopgrad_market=sg_mkt)
        h_sh, h_dp, f_dp, ex_tri, c_val = self._hk["hs"][..., :256], self._hk["h"], self._hk["f"], self._hk["ex"], dp_b["cand_valid"].bool(); c_vf = c_val.unsqueeze(-1).float()
        if self.pure_neural:
            m29, bp, hj2 = dp_b["cand_market29_raw"].float(), dp_b["cand_bp"].float(), dp_b["has_jina"].float().unsqueeze(1)
            anc = self.a_cb * bp + self.a_cq * m29[..., IDX_QWEN_COS_Z] + self.a_cw * m29[..., IDX_W2V_COS_Z] + self.a_cm * m29[..., IDX_MKT_BM25_Z] + self.a_ci * f_dp[..., 30] + hj2 * self.a_cj * m29[..., IDX_JINA_SCORE_Z]
            clk_raw = (anc.detach() if sg_mkt else anc) + self.dp_clk_head(h_sh).squeeze(-1) + self.dp_clk_dir(f_dp).squeeze(-1) + self.dp_clk_ex(ex_tri).squeeze(-1) + (0.0 if click_only else self.dp_clk_pur(h_dp).squeeze(-1))
            clk_lp = torch.where(c_val, F.log_softmax(torch.where(c_val, clk_raw, torch.full_like(clk_raw, float("-inf"))), dim=-1), torch.zeros_like(clk_raw))
            z = self.cvr_proj(torch.cat([h_sh, f_dp, dp_out["is_old"].unsqueeze(-1).float()], -1)) * c_vf
            cc = torch.bmm(torch.where(c_val, torch.exp(clk_lp).detach(), torch.zeros_like(clk_raw)).unsqueeze(1), z).squeeze(1)
            cvr_sh = self.cvr_comp(torch.cat([z, z - cc.unsqueeze(1)], -1)).squeeze(-1) + self.cvr_sh_d(f_dp).squeeze(-1) + self.dp_cvr_ex(ex_tri).squeeze(-1)
            if click_only: return {"clk_raw": torch.where(c_val, clk_raw, torch.zeros_like(clk_raw)), "clk_lp": clk_lp, "cvr_raw": torch.where(c_val, cvr_sh, torch.zeros_like(clk_raw))}
            dp_anc = self.dp.alpha_base * bp + self.dp.alpha_qwen * m29[..., IDX_QWEN_COS_Z] + self.dp.alpha_w2v * m29[..., IDX_W2V_COS_Z] + self.dp.alpha_bm25 * m29[..., IDX_MKT_BM25_Z] + self.dp.alpha_bi * f_dp[..., 30] + hj2 * self.dp.alpha_jina * m29[..., IDX_JINA_SCORE_Z]
            return self._pack_out(dp_out, c_val, clk_raw, clk_lp, (dp_out["raw_logits_valid"] - dp_anc) + cvr_sh)
        assert v12_b is not None; b = self.v12; st = forward_shared_trunk_impl(b, v12_b)
        rx, is_old, is_new, is_mixed, h_ctx, f_eff, bsz, dev = st["raw_x37"], st["is_old"], st["is_new"], st["is_mixed"], st["h_ctx_shared"], st["f_eff_shared"], c_val.shape[0], c_val.device
        ptr_l = st["ptr_exact_logit"] if st["ptr_exact_logit"] is not None else torch.zeros_like(v12_b["cand_bp"])
        hj = v12_b.get("has_jina", torch.zeros(bsz, device=dev)).float(); hj2, hj3 = hj.unsqueeze(1), hj.view(bsz, 1, 1)
        anc = self.a_cb * v12_b["cand_bp"].float() + self.a_cd * v12_b["cand_raw_dense7"][..., 1].float() + self.a_cw * v12_b["cand_raw_w2v8"][..., 1].float() + self.a_ci * (st["s_qc_centered"] if st["s_qc_centered"] is not None else 0.0)
        clk_raw = anc + self.clk_sh_h(h_ctx).squeeze(-1) + self.clk_sh_d(f_eff).squeeze(-1) + self.clk_old(torch.cat([is_old.unsqueeze(-1).float(), rx[..., :5]], -1)).squeeze(-1) + self.clk_ptr_s * ptr_l + self.dp_clk_head(h_sh).squeeze(-1) + self.dp_clk_ex(ex_tri).squeeze(-1)
        if not click_only:
            v12_n = torch.cat([v12_b["cand_block_a_norm"].float(), v12_b["cand_block_b_norm"].float(), v12_b["cand_block_c_norm"].float()], -1) * c_vf
            b_f = torch.cat([torch.cat([v12_b["cand_feat_jina8_norm"].float(), b.cand_jina_proj(v12_b["cand_jina_emb"].float()) * c_vf], -1) * hj3 * c_vf, v12_n], -1) * c_vf; j_in = b.jina_bypass_in(torch.cat([h_ctx, b_f], -1)) * c_vf
            h_pur, f_pur = (h_ctx + b.jina_bypass_scale * (b.jina_bypass_out(j_in + 0.5 * b.jina_bypass_tf(j_in, src_key_padding_mask=~c_val)) * c_vf)) * c_vf, torch.cat([f_eff, b_f], -1) * c_vf
            clk_raw = clk_raw + hj2 * self.a_cj * v12_b["cand_raw_jina8"][..., 1].float() + self.clk_pur_h(h_pur).squeeze(-1) + self.clk_pur_d(b_f).squeeze(-1)
        clk_lp = torch.where(c_val, F.log_softmax(torch.where(c_val, clk_raw, torch.full_like(clk_raw, float("-inf"))), dim=-1), torch.zeros_like(clk_raw))
        z = self.cvr_proj(torch.cat([h_ctx, f_eff, h_sh, ex_tri, is_old.unsqueeze(-1).float(), rx[..., :5], v12_b["cand_raw_dense7"][..., :3].float(), ptr_l.unsqueeze(-1)], -1) * c_vf) * c_vf
        cc = torch.bmm(torch.where(c_val, torch.exp(clk_lp).detach(), torch.zeros_like(clk_raw)).unsqueeze(1), z).squeeze(1)
        cvr_sh = self.cvr_comp(torch.cat([z, z - cc.unsqueeze(1)], -1)).squeeze(-1) + self.cvr_sh_d(f_eff).squeeze(-1) + self.dp_cvr_h(h_sh).squeeze(-1) + self.dp_cvr_ex(ex_tri).squeeze(-1)
        if click_only: return {"clk_raw": torch.where(c_val, clk_raw, torch.zeros_like(clk_raw)), "clk_lp": clk_lp, "cvr_raw": torch.where(c_val, cvr_sh + self.cvr_ptr_s * ptr_l, torch.zeros_like(clk_raw))}
        res_o = b.v12_res_scale * b.v12_res_mlp(torch.cat([v12_n, is_old.unsqueeze(-1).float(), rx[..., :5], v12_b["cand_raw_dense7"][..., :3].float()], -1) * c_vf)
        exp_d, rep_d = b.exp_head(h_pur).squeeze(-1) + b.exp_direct(f_pur).squeeze(-1) + cvr_sh + res_o[..., 0], b.rep_head(h_pur).squeeze(-1) + b.rep_direct(f_pur).squeeze(-1) + ptr_l + res_o[..., 1]
        tot_e = clk_raw.detach() + self.lam_cvr * exp_d; tot_r = tot_e + self.lam_cvr * rep_d; no_f, nn_f, nt_f = is_old.float().sum(1), is_new.float().sum(1), c_val.float().sum(1).clamp(min=1.0)
        mor, moe, mne = masked_max_2d(tot_r, is_old), masked_max_2d(tot_e, is_old), masked_max_2d(tot_e, is_new)
        rw, rd, rj, rba, rbb, rbc = v12_b["cand_raw_w2v8"], v12_b["cand_raw_dense7"], v12_b["cand_raw_jina8"], v12_b["cand_raw_block_a"].float(), v12_b["cand_raw_block_b"].float(), v12_b["cand_raw_block_c"].float()
        gsc = [masked_max_2d(rx[..., 0], is_old), masked_max_2d(rx[..., 1], is_old), masked_max_2d(rx[..., 2], is_old), masked_max_2d(rx[..., 3], is_old), masked_min_2d(rx[..., 4], is_old), torch.log1p(no_f) / 3.0, torch.log1p(nn_f) / 4.0, no_f / nt_f, torch.log((nn_f + 1.0) / (no_f + 1.0)) / 5.0, mor, moe, mne, mne - mor, mne - moe, masked_max_2d(rx[..., 15], is_new) - masked_max_2d(rx[..., 15], is_old), masked_max_2d(rx[..., 30], is_new) - masked_max_2d(rx[..., 30], is_old), masked_max_2d(rx[..., 11], is_new), masked_mean_3d(rx[..., 16:17], c_val).squeeze(-1), masked_max_2d(rw[..., 0], is_new) - masked_max_2d(rw[..., 0], is_old), masked_max_2d(rd[..., 0], is_new) - masked_max_2d(rd[..., 0], is_old), masked_max_2d(st["s_qc_centered"], is_new) - masked_max_2d(st["s_qc_centered"], is_old), hj * (masked_max_2d(rj[..., 0], is_new) - masked_max_2d(rj[..., 0], is_old)), masked_max_2d(rba[..., 2], is_old), masked_max_2d(rba[..., 1], is_old), masked_min_2d(rba[..., 3], is_old), masked_max_2d(rba[..., 7], is_old), masked_max_2d(rba[..., 15], is_old), masked_max_2d(rbb[..., 6], is_new) - masked_max_2d(rbb[..., 6], is_old), masked_max_2d(rbb[..., 0], is_new) - masked_max_2d(rbb[..., 0], is_old), masked_max_2d(rbb[..., 11], is_new) - masked_max_2d(rbb[..., 11], is_old), rbc[:, 0, 0], rbc[:, 0, 1], rbc[:, 0, 2], rbc[:, 0, 3], rbc[:, 0, 8], masked_max_2d(rbc[..., 5], is_new) - masked_max_2d(rbc[..., 5], is_old), masked_max_2d(rbc[..., 11], is_old)]
        c_q = safe_masked_attention(tot_e.detach(), st["e1_z_cand"], is_new, b.e1_empty_c)
        gsc.extend([(F.normalize(c_q, p=2, dim=-1, eps=1e-6) * F.normalize(st["e1_mem_q"], p=2, dim=-1, eps=1e-6)).sum(-1), (c_q - st["e1_mem_q"]).norm(p=2, dim=-1) / 8.0])
        bi = torch.arange(bsz, device=dev); hn, ho = b.gate_emb(h_pur[bi, masked_argmax_2d(tot_e, is_new)]), b.gate_emb(h_pur[bi, masked_argmax_2d(tot_r, is_old)])
        gl = b.gate_net(torch.cat([torch.stack(gsc, -1), hn, ho, hn - ho, st["gate_seq_ctx"], v12_b["sess_persona12_norm"].float(), torch.cat([c_q, st["e1_mem_q"], c_q - st["e1_mem_q"]], -1)], -1)).squeeze(-1)
        p_rep, bonus = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl)), b.gate_scale * (torch.sigmoid(gl) - 0.5)
        cvr_raw = torch.where(is_mixed.unsqueeze(1), torch.where(is_old, exp_d + rep_d + bonus.unsqueeze(1), exp_d - bonus.unsqueeze(1)), exp_d)
        sem_z = torch.where(hj2 > 0.5, 0.5 * rj[..., 1].float() + 0.5 * rd[..., 1].float(), rd[..., 1].float()) * c_val.float()
        return self._pack_out({"gate_logit": gl, "p_repeat_gate": p_rep, "is_mixed": is_mixed, "is_old": is_old, "is_new": is_new, "sem_qc_z": sem_z, "exp_delta": torch.where(c_val, exp_d, torch.zeros_like(exp_d))}, c_val, clk_raw, clk_lp, cvr_raw)

def esmm_losses(model: DPSESTESMMUnified, out: dict[str, torch.Tensor], c_val: torch.Tensor, y_clk: torch.Tensor, y_buy: torch.Tensor | None, gold: torch.Tensor | None, m_den: float, clk_warm_only: bool = False) -> torch.Tensor:
    bsz, vf, yc = c_val.shape[0], c_val.float(), (y_clk & c_val).clone()
    zc, zv = out["clk_raw"] + model.clk_bce_bias, model.tau_cvr() * out["cvr_raw"] + model.cvr_bce_bias
    if clk_warm_only or y_buy is None:
        ycf, hc = yc.float(), yc.any(1).float()
        c_ls, c_bc = ((-(out["clk_lp"] * ycf).sum(1) / ycf.sum(1).clamp(min=1.0)) * hc).sum() / m_den, ((F.binary_cross_entropy_with_logits(zc, ycf, reduction="none") * vf).sum(1) / vf.sum(1).clamp(min=1.0)).sum() / m_den
        if clk_warm_only: return c_ls + 0.35 * c_bc
        lp_ctcvr = F.logsigmoid(zc) + F.logsigmoid(zv); neg_ctcvr = -torch.log1p(-torch.exp(lp_ctcvr).clamp(max=1.0 - 1e-6))
        n_cv = (((F.binary_cross_entropy_with_logits(zv, torch.zeros_like(zv), reduction="none") * ycf).sum(1) / ycf.sum(1).clamp(min=1.0)) * hc).sum() / m_den
        return 0.22 * c_ls + 0.12 * c_bc + 0.18 * n_cv + 0.08 * ((neg_ctcvr * vf).sum() / vf.sum().clamp(min=1.0)) * (float(bsz) / m_den)
    lp_ctcvr = F.logsigmoid(zc) + F.logsigmoid(zv); neg_ctcvr = -torch.log1p(-torch.exp(lp_ctcvr).clamp(max=1.0 - 1e-6))
    assert gold is not None; yb = (y_buy & c_val).clone(); yb[torch.arange(bsz, device=c_val.device), gold] = True; yc |= yb; ycf, ybf, cnb = yc.float(), yb.float(), yc & (~yb)
    c_ls, c_bc = (-(out["clk_lp"] * ycf).sum(1) / ycf.sum(1).clamp(min=1.0)).sum() / m_den, ((F.binary_cross_entropy_with_logits(zc, ycf, reduction="none") * vf).sum(1) / vf.sum(1).clamp(min=1.0)).sum() / m_den
    hcnb, cv_cd = cnb.any(1) & (yc.sum(1) >= 2), c_ls.new_zeros(())
    if bool(hcnb.any()):
        sm = torch.where(hcnb.unsqueeze(1), yc, c_val); clp = F.log_softmax(torch.where(sm, out["cvr_raw"], torch.full_like(out["cvr_raw"], float("-inf"))), dim=-1)
        cv_cd = ((-(torch.where(sm, clp, torch.zeros_like(clp)) * ybf).sum(1) / ybf.sum(1).clamp(min=1.0)) * hcnb.float()).sum() / m_den
    cv_bc = ((F.binary_cross_entropy_with_logits(zv, ybf, reduction="none") * ycf).sum(1) / ycf.sum(1).clamp(min=1.0)).sum() / m_den
    return 0.20 * c_ls + 0.12 * c_bc + 0.35 * cv_cd + 0.22 * cv_bc + 0.12 * ((torch.where(ybf > 0.5, -lp_ctcvr, neg_ctcvr) * vf).sum() / vf.sum().clamp(min=1.0)) * (float(bsz) / m_den)

def build_opt(named_ps, lr: float, tr_set: set[str], tr_mult: float, wd: float = 1e-2) -> torch.optim.AdamW:
    gs: dict[tuple[bool, bool], list[nn.Parameter]] = {(True, True): [], (True, False): [], (False, True): [], (False, False): []}
    for nm, p in named_ps:
        if p.requires_grad: gs[(nm in tr_set, not (p.ndim < 2 or nm.endswith(".bias") or any(t in nm.lower() for t in ("norm", "_ln", "bce_bias", "raw_tau", "scale", "alpha"))))].append(p)
    return torch.optim.AdamW([{"params": ps, "lr": lr * (tr_mult if it else 1.0), "peak": lr * (tr_mult if it else 1.0), "tr": it, "weight_decay": (wd if idc else 0.0)} for (it, idc), ps in gs.items() if ps])

def _norm_lp(indptr: np.ndarray, raw: np.ndarray) -> np.ndarray:
    out = np.empty_like(raw, dtype=np.float32)
    for i in range(len(indptr) - 1): cs, ce = int(indptr[i]), int(indptr[i + 1]); x = raw[cs:ce].astype(np.float64); x -= x.max(); out[cs:ce] = (x - np.log(np.exp(x).sum())).astype(np.float32)
    return out

@torch.inference_mode()
def score_esmm_dev5000(model: DPSESTESMMUnified, dp_col: DPSESTGPUCollator, dp_dv: Any, v12_col: V12ChampionGPUCollator | None, v12_dv: Any, ci: bool = False):
    model.eval(); n, c_tot = len(dp_dv), int(dp_dv.cand_indptr[-1]); flp, fck, fcv, fes, gp, mx = np.empty(c_tot, np.float32), np.empty(c_tot, np.float32), np.empty(c_tot, np.float32), np.empty(c_tot, np.float32), np.empty(n, np.float32), np.empty(n, np.bool_)
    for idx in pack_sorted_indices_capped(np.argsort(dp_dv.cand_counts, kind="mergesort"), counts=dp_dv.cand_counts, max_batch_size=256):
        db = dp_col.collate(dp_dv, idx); vb = v12_col.collate(v12_dv, idx) if v12_col is not None else None; out = model(db, vb); verify_global_softmax_outputs(out, db["cand_valid"], atol=1e-3)
        for arr, t in ((flp, out["finite_log_probs"]), (fck, out["clk_raw"]), (fcv, out["cvr_raw"]), (fes, out["esmm_direct_lp"])):
            a_np = t.cpu().numpy()
            for bi, ri in enumerate(idx.tolist()): cs, ce = int(dp_dv.cand_indptr[ri]), int(dp_dv.cand_indptr[ri + 1]); arr[cs:ce] = a_np[bi, : ce - cs]
        for bi, ri in enumerate(idx.tolist()): gp[ri], mx[ri] = float(out["p_repeat_gate"][bi].item()), bool(out["is_mixed"][bi].item())
    sm, recs = eval_dev5000_analytic(dp_dv, flp, gp, mx, compute_ci=ci); assert sm["ALL"]["n_ties"] / 5000.0 < 0.01
    diag = {"lam_cvr": model.lam_cvr, "tau_cvr": round(float(model.tau_cvr().item()), 4), "clk_only_mrr": eval_dev5000_analytic(dp_dv, _norm_lp(dp_dv.cand_indptr, fck), gp, mx)[0]["ALL"]["mrr_exact"], "cvr_only_mrr": eval_dev5000_analytic(dp_dv, _norm_lp(dp_dv.cand_indptr, fcv), gp, mx)[0]["ALL"]["mrr_exact"], "logsig_esmm_mrr": eval_dev5000_analytic(dp_dv, fes, gp, mx)[0]["ALL"]["mrr_exact"], **{f"lam_{lg:.1f}_mrr": eval_dev5000_analytic(dp_dv, _norm_lp(dp_dv.cand_indptr, fck + np.float32(lg) * fcv), gp, mx)[0]["ALL"]["mrr_exact"] for lg in (0.6, 0.8, 1.0, 1.2)}}
    return sm, recs, flp, gp, diag

def main() -> None:
    ap = argparse.ArgumentParser()
    for f, kw in (("--arm", {"required": True}), ("--seed", {"type": int, "default": 0}), ("--lam-cvr", {"type": float, "default": 0.8}), ("--cache-root", {"default": "/tmp/cache"}), ("--out-dir", {"required": True}), ("--artifact-out-dir", {"default": None}), ("--epochs", {"type": int, "default": 5}), ("--batch-size", {"type": int, "default": 512}), ("--click-batch-size", {"type": int, "default": 384}), ("--lr", {"type": float, "default": 1e-3}), ("--warmup-click-steps", {"type": int, "default": -1})): ap.add_argument(f, **kw)
    args = ap.parse_args(); pure = args.arm.upper() == "U1"; t0, cr, out_p = time.time(), Path(args.cache_root), Path(args.out_dir); out_p.mkdir(parents=True, exist_ok=True)
    artifact_base, live_log, dev = (args.artifact_out_dir or f"{ARTIFACT_V14_URI}/u_esmm/{args.arm.lower()}/seed_{args.seed}").rstrip("/"), out_p / "live.log", ("cuda" if torch.cuda.is_available() else "cpu"); live_log.write_text("", encoding="utf-8")
    if dev == "cuda": torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    def log(msg: str, push: bool = False) -> None:
        line = f"[{datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S UTC')} | +{time.time()-t0:.1f}s] {msg}"; print(line, flush=True); open(live_log, "a", encoding="utf-8").write(line + "\n")
        if push: publish_artifact(live_log, f"{artifact_base}/live.log", check=False)
    dp_tr, dp_dv, dp_clk, dp_norm, dp_banks, _ = load_dpsest_splits("dp_s3_dpsest", cr / "core", cr / "qwen3_8b", cr / "jina_v35", cr / "stream_cache", click_cache_dir=cr / "shared_click_cache", load_click_split=True, load_v99t_teacher=True)
    assert dp_clk is not None; v12_tr = v12_dv = v12_clk = v12_pur_col = v12_clk_col = None
    if pure:
        for sp in (dp_tr, dp_dv, dp_clk): assert_pure_neural_split_clean(sp, "dp_s3_dpsest")
        b_irk, d_irk = np.asarray(_SafeCoreUnpickler(open(cr / "core/splits_core.pkl", "rb")).load()["item_raw_key"], np.int64), np.load(cr / "shared_click_cache/delta_item_raw_key.npy")
        tr_yc, tr_yb, ck_yc, l_stats = build_causal_esmm_labels(cr / "kuaisearch/sessions.parquet", dp_tr, dp_clk, dp_dv, np.concatenate([b_irk, d_irk]) if len(d_irk) else b_irk); del b_irk, d_irk
    else:
        v12_tr, v12_dv, v12_norm, v12_banks, _ = load_clean_shared_cache(cr / "core", dense_tier="qwen3_8b", dense_cache_dir=cr / "qwen3_8b", supplement_dir=cr / "v12_supp", use_e1=True, jina_cache_dir=cr / "jina_v35", use_jina=True, use_jina_emb=True, use_w2v=True, track1_dir=cr / "v12_track1", use_block_a=True, use_block_b=True, use_block_c=True)
        v12_tr.teacher_log_probs, v12_tr.teacher_gate_probs = dp_tr.teacher_log_probs, dp_tr.teacher_gate_probs; v12_clk, ext_banks = load_v12_click_and_ext_banks(cr / "shared_click_cache", v12_banks)
        assert np.array_equal(v12_tr.cand_indptr, dp_tr.cand_indptr) and np.array_equal(v12_dv.cand_indptr, dp_dv.cand_indptr) and np.array_equal(v12_clk.cand_indptr, dp_clk.cand_indptr)
        tr_yc, tr_yb, ck_yc, l_stats = build_causal_esmm_labels(cr / "kuaisearch/sessions.parquet", v12_tr, v12_clk, v12_dv, ext_banks.item_raw_key)
        v12_pur_col, v12_clk_col = V12ChampionGPUCollator(banks=ext_banks, norm=v12_norm, use_w2v=True, use_e1=True, use_jina=True, use_jina_emb=True, use_block_a=True, use_block_b=True, use_block_c=True, device=dev), V12ChampionGPUCollator(banks=ext_banks, norm=v12_norm, use_w2v=True, use_e1=True, use_jina=False, use_jina_emb=False, use_block_a=False, use_block_b=False, use_block_c=False, device=dev)
    set_global_seed(args.seed); model = DPSESTESMMUnified(pure_neural=pure, lam_cvr=args.lam_cvr).to(dev); dp_col = DPSESTGPUCollator("dp_s3_dpsest", dp_banks, dp_norm, device=dev)
    if not pure:
        ck = torch.load(cr / "ckpts/pretrained_trunk_ep2_s0.pt", map_location=dev, weights_only=False); sd = ck["state_dict"] if "state_dict" in ck else ck; t_set = model.v12.shared_trunk_parameter_names(); miss, _ = model.v12.load_state_dict({k: v for k, v in sd.items() if k in t_set}, strict=False); assert not (set(miss) & t_set)
    log(f"=== U_ESMM [{args.arm} | lam_cvr={args.lam_cvr} | pure_neural={pure} | seed={args.seed}] params={sum(p.numel() for p in model.parameters() if p.requires_grad):,} labels={l_stats} mem={cgroup_mem_gb()}GB ===", push=True)
    w_steps = (len(make_unbiased_macro_batches(dp_clk, args.batch_size, args.seed * 1000 + 1)) if pure else 200) if args.warmup_click_steps < 0 else args.warmup_click_steps
    if w_steps > 0:
        w_macros = make_unbiased_macro_batches(dp_clk, args.batch_size, args.seed * 1000 + 1)[:w_steps]; w_nps = [(nm, p) for nm, p in model.named_parameters() if p.requires_grad and (pure or nm.startswith(("dp.", "dp_clk_")))]; w_opt, tw0, w_ps = build_opt(w_nps, args.lr, set(), 1.0), time.time(), [p for _, p in w_nps]
        for wi, mcs in enumerate(w_macros, 1):
            prog = (wi - 1) / max(1, len(w_macros)); p_dr, sg = (max(0.0, 0.35 * (1.0 - prog / 0.35)) if prog < 0.35 else 0.0), (prog < 0.20)
            for pg in w_opt.param_groups: pg["lr"] = pg["peak"] * (wi / 30.0 if wi < 30 else 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            w_opt.zero_grad(set_to_none=True); m_den = float(max(1, sum(len(c) for c in mcs))); model.train()
            for mc in mcs:
                db = dp_col.collate(dp_clk, mc); vb = v12_clk_col.collate(v12_clk, mc) if v12_clk_col is not None else None; yc_t, _ = slice_labels(dp_clk.cand_indptr, mc, ck_yc, None, db["cand_valid"].shape[1], db["cand_valid"].device)
                esmm_losses(model, model(db, vb, click_only=True, p_drop=p_dr, sg_mkt=sg), db["cand_valid"], yc_t, None, None, m_den, clk_warm_only=True).backward()
            torch.nn.utils.clip_grad_norm_(w_ps, 1.5); w_opt.step()
            if wi in (50, len(w_macros)) or wi % 300 == 0: log(f"[clk_warm {wi}/{len(w_macros)}] ({wi/max(1e-6,time.time()-tw0):.2f} st/s | mem={cgroup_mem_gb()}GB)", push=True)
        if not pure:
            for l in (model.dp_clk_head, model.dp_clk_ex[-1]): l.weight.data.mul_(0.20); l.bias.data.mul_(0.20)
    pur_macros = [make_unbiased_macro_batches(dp_tr, args.batch_size, args.seed * 100 + ep) for ep in range(1, args.epochs + 1)]; tot_st, warm, clk_flat, cep = sum(len(m) for m in pur_macros), min(85, max(4, sum(len(m) for m in pur_macros) // 14)), [], 0
    while len(clk_flat) < tot_st + 5: cep += 1; clk_flat.extend(make_unbiased_macro_batches(dp_clk, args.click_batch_size, args.seed * 1000 + 37 * cep))
    tr_set = ({nm for nm, _ in model.named_parameters() if nm.startswith("dp.") and not nm.startswith(("dp.bypass_", "dp.jina_proj.", "dp.exp_", "dp.rep_", "dp.gate_"))} if pure else {f"v12.{k}" for k in model.v12.shared_trunk_parameter_names()})
    opt = build_opt(list(model.named_parameters()), args.lr * (0.85 if pure else 1.0), tr_set, (0.55 if pure else 0.35)); best_mrr, best_recs, best_lp, best_gp, best_diag, history, st_i, ts0 = -1.0, None, None, None, {}, [], 0, time.time()
    for ep, macros in enumerate(pur_macros, 1):
        ev_pts = {max(1, len(macros) // 2), len(macros)}
        for mi, mcs in enumerate(macros, 1):
            lr_m = (st_i + 1) / warm if st_i < warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st_i - warm) / max(1, tot_st - warm)))))
            for pg in opt.param_groups: pg["lr"] = pg["peak"] * lr_m * (min(1.0, (st_i + 1) / 55.0) if pg["tr"] else 1.0)
            opt.zero_grad(set_to_none=True); m_den, s_ls = float(max(1, sum(len(c) for c in mcs))), 0.0; model.train()
            for mc in mcs:
                db = dp_col.collate(dp_tr, mc); vb = v12_pur_col.collate(v12_tr, mc) if v12_pur_col is not None else None; out = model(db, vb, click_only=False, p_drop=0.0, sg_mkt=False)
                if st_i == 0: verify_global_softmax_outputs(out, db["cand_valid"], atol=1e-4)
                f_blk = (out["ex_neg_fat"].unsqueeze(-1).expand(-1, -1, 5) if (pure and out.get("ex_neg_fat") is not None) else (vb["cand_raw_block_a"] if vb is not None else None))
                lv, inf = compute_v12_moe_loss(out, db["cand_valid"], db["gold_idx"], db["trap"], cand_is_pos=db["cand_is_pos"], cand_raw_x37=(vb["cand_raw_x37"] if vb is not None else None), cand_raw_block_a=f_blk, disp_weight=(0.02 if pure else 0.0), e12c_skip_only=True, v99t_kl_weight=(0.38 if pure else 0.50), teacher_log_probs=db.get("teacher_log_probs"), teacher_gate_probs=db.get("teacher_gate_probs"), is_repeat_sess=db.get("is_repeat_sess"), macro_denom=m_den)
                yc_t, yb_t = slice_labels(dp_tr.cand_indptr, mc, tr_yc, tr_yb, db["cand_valid"].shape[1], db["cand_valid"].device); (lv + esmm_losses(model, out, db["cand_valid"], yc_t, yb_t, db["gold_idx"], m_den)).backward(); s_ls += inf["loss"] * (len(mc) / m_den)
            cmcs = clk_flat[st_i]; cm_den = float(max(1, sum(len(c) for c in cmcs)))
            for cc in cmcs:
                cdb = dp_col.collate(dp_clk, cc); cvb = v12_clk_col.collate(v12_clk, cc) if v12_clk_col is not None else None; cyc_t, _ = slice_labels(dp_clk.cand_indptr, cc, ck_yc, None, cdb["cand_valid"].shape[1], cdb["cand_valid"].device)
                ((0.55 if pure else 1.0) * esmm_losses(model, model(cdb, cvb, click_only=True, p_drop=0.0, sg_mkt=False), cdb["cand_valid"], cyc_t, None, None, cm_den)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5); opt.step(); st_i += 1
            if st_i in (20, 150) or st_i % 250 == 0: el = max(1e-6, time.time() - ts0); log(f"[esmm {st_i}/{tot_st}] pur={s_ls:.4f} ({st_i/el:.2f} st/s | ETA={format_cst_eta((tot_st-st_i)*(el/st_i))} | mem={cgroup_mem_gb()}GB)", push=True)
            if mi in ev_pts:
                sm, recs, lp, gp, diag = score_esmm_dev5000(model, dp_col, dp_dv, v12_pur_col, v12_dv, ci=False); tag, mex = f"ep{ep}_st{st_i}", float(sm["ALL"]["mrr_exact"]); is_b = mex > best_mrr
                if is_b:
                    best_mrr, best_recs, best_lp, best_gp, best_diag = mex, recs, lp, gp, diag; torch.save({"state_dict": model.state_dict(), "arm": args.arm, "lam_cvr": args.lam_cvr, "seed": args.seed, "tag": tag, "mrr_exact": mex}, out_p / "best.pt")
                    np.save(out_p / "dev5000_log_probs.npy", best_lp); publish_artifact(out_p / "best.pt", f"{artifact_base}/best.pt", check=False); publish_artifact(out_p / "dev5000_log_probs.npy", f"{artifact_base}/dev5000_log_probs.npy", check=False)
                history.append({"tag": tag, "ALL": sm["ALL"], "TRAP": sm["TRAP"], "repurchase": sm["repurchase"], "reclick": sm["reclick"], "new_category": sm["new_category"], "cold_unseen": sm["cold_unseen"], "esmm_diag": diag})
                (out_p / "metrics_partial.json").write_text(json.dumps({"status": "running", "arm": args.arm, "lam_cvr": args.lam_cvr, "pure_neural": pure, "seed": args.seed, "latest_tag": tag, "best_mrr_exact": best_mrr, "latest_slices": sm, "esmm_diag": diag, "history": history}, indent=2), encoding="utf-8"); publish_artifact(out_p / "metrics_partial.json", f"{artifact_base}/metrics_partial.json", check=False)
                log(f"[{tag}] ALL={sm['ALL']['mrr']:.4f} ({mex:.6f}) N@10={sm['ALL']['ndcg10']:.4f} R@1={sm['ALL']['r1']:.4f} TRAP={sm['TRAP']['mrr']:.4f} rep={sm['repurchase']['mrr']:.4f} reclk={sm['reclick']['mrr']:.4f} new_cat={sm['new_category']['mrr']:.4f} cold={sm['cold_unseen']['mrr']:.4f} diag={diag} {'*BEST*' if is_b else ''}", push=True)
    assert best_lp is not None and best_gp is not None and best_recs is not None; fin_sm, fin_recs = eval_dev5000_analytic(dp_dv, best_lp, best_gp, np.array([r["is_mixed"] for r in best_recs], dtype=np.bool_), compute_ci=True)
    np.save(out_p / "dev5000_log_probs.npy", best_lp); write_dev5000_ranks_parquet(fin_recs, str(out_p / "dev5000_ranks.parquet"), expected_sids=dp_dv.session_ids.tolist())
    payload = {"status": "completed", "arm": args.arm, "lam_cvr": args.lam_cvr, "seed": args.seed, "pure_neural": pure, "product_key_used": False, "label_stats": l_stats, "best_mrr_exact": best_mrr, "esmm_diag": best_diag, "elapsed_sec": round(time.time() - t0, 2), "cgroup_mem_gb": cgroup_mem_gb(), "slices": fin_sm, "eval_history": history}
    for fn in ("metrics_partial.json", "dev5000_metrics.json"): (out_p / fn).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for fn in ("best.pt", "dev5000_log_probs.npy", "dev5000_ranks.parquet", "metrics_partial.json", "dev5000_metrics.json", "live.log"): publish_artifact(out_p / fn, f"{artifact_base}/{fn}", check=True); verify_artifact_nonempty(f"{artifact_base}/{fn}")
    log(f"=== COMPLETED {args.arm} seed={args.seed} BEST ALL={fin_sm['ALL']['mrr']:.4f} ({best_mrr:.6f}) ===", push=True)

if __name__ == "__main__": main()
