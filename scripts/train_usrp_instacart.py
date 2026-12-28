#!/usr/bin/env python3
"""Cross-benchmark generalization check of Pairformer + SoftMRR on English Instacart-v2 (single-jina cache).

Reuses locked `_cache_v2` (37d Stage-0), `instacart_train_only_sppmi_w2v_128d_clean_v2.npz`,
`rel_table_jina_reranker_v35.npz`, and `instacart_v2_4arm` (`single_list` champion:
3-seed mean=0.7074 / ens3=0.7109, s0=0.7069) as-is, upgrading ONLY the listwise Transformer head
to Pairformer (pairwise candidate-relation attention bias + antisymmetric competitor tournament
readout) + SoftMRR (multi-temp SoftMRR + ApproxNDCG + detached-rank LambdaMRR head loss) ported
directly from KuaiSearch `train_pairformer.py`.

Strict zero-leakage guardrails:
  - Exact same 61-d single-jina feature set (`in_features=61`, zero new pointwise features).
  - NEVER reads `product_key`; NEVER loads `item_key_map.parquet` or `seller_key_map.parquet`.
  - NEVER touches `dev_holdout`; NEVER loads `test` until `dev5000` training & checkpoint selection
    are frozen and `dev5000_selection_lock.json` is written and uploaded to S3.
  - `is_old = (x_raw[..., 0] > 0.5)` (`exact_buy` ONLY — verifies 0 TRAP gold items in `is_old`).
  - `float32` logits before softmax, loss, and scoring math; exact analytical tie-breaking +
    SHA-256 tie-broken `first_positive_rank`, asserting tie-rate < 1%.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F


from whh.models.moe_ablations.instacart_4arm.data import (
    BANNED_MAP_FILES,
    load_enriched_split,
)
from whh.models.moe_ablations.instacart_4arm.metrics import (
    compute_cross_model_paired_ci,
    compute_session_ranks_and_analytic_matrices,
    compute_trap_dose_response,
    ensemble_seed_scores,
    evaluate_instacart_split,
    summarize_3seed_mean_std,
    write_and_verify_ranks_parquet,
)
from whh.models.moe_ablations.instacart_4arm.models import (
    FastTrackModelConfig,
    TargetHistoryCrossAttention,
    compute_fasttrack_loss,
    verify_prob_simplex,
)
from whh.models.moe_ablations.instacart_4arm.test_builder_37d import (
    build_locked_test_37d_npz,
    verify_selection_lock_exists,
)
from whh.models.moe_ablations.instacart_4arm.train_eval import (
    GPUSplitTensors,
    cgroup_mem_gib,
    load_stage0_and_dev_bundle,
    set_deterministic_seed,
)
from whh import config as whh_config

ARTIFACT_DEFAULT_OUT = str(
    whh_config.output_path("runs", "rl_v14_cross_bench_pairformer", "instacart_v2_single_jina")
)


def publish_artifact(local_path: Path, artifact_uri: str, check: bool = True) -> None:
    whh_config.publish_artifact(local_path, artifact_uri, check=check)


def _tokenize_en(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def load_strict_train_only_pair_tables(
    items_parquet: Path,
    stage0_global_stats_npz: Path,
) -> dict[str, np.ndarray]:
    """Loads strictly permitted `['item_key', 'title', 'category_l1']` (`ZERO product_key`) and
    frozen train-only `co_nbrs`, `co_vals`, `train_vocab_words` from `stage0_global_stats.npz`.
    """
    for banned in BANNED_MAP_FILES:
        if (items_parquet.parent / banned).exists():
            raise PermissionError(f"Banned map file {banned!r} found in {items_parquet.parent}!")

    with np.load(str(stage0_global_stats_npz), allow_pickle=False) as gz:
        max_ik = int(gz["max_ik"].item())
        co_nbrs = gz["co_nbrs"].astype(np.int32)
        co_vals = gz["co_vals"].astype(np.float16)
        vocab_words = [str(w) for w in gz["train_vocab_words"].astype(str).tolist()]

    word_to_id = {w: idx + 1 for idx, w in enumerate(vocab_words)}
    permitted_cols = ["item_key", "title", "category_l1"]
    for c in permitted_cols:
        assert "product_key" not in c.lower()
    tbl = pq.read_table(str(items_parquet), columns=permitted_cols)

    dept_vocab: dict[str, int] = {}
    item_dept = np.zeros(max_ik + 1, dtype=np.int16)
    # Initialize empty token slots with unique negative values so padded slots NEVER match each other
    max_toks = 12
    neg_grid = -(np.arange((max_ik + 1) * max_toks, dtype=np.int32).reshape(max_ik + 1, max_toks) + 1)
    item_tok12 = neg_grid.copy()
    item_tok_cnt = np.zeros(max_ik + 1, dtype=np.float32)

    for ik_r, ti_r, c1_r in zip(
        tbl["item_key"].to_pylist(),
        tbl["title"].to_pylist(),
        tbl["category_l1"].to_pylist(),
    ):
        ik = int(ik_r)
        if ik <= 0 or ik > max_ik:
            continue
        c1_s = str(c1_r or "").strip().lower()
        if c1_s:
            item_dept[ik] = dept_vocab.setdefault(c1_s, len(dept_vocab) + 1)
        toks = list(dict.fromkeys(word_to_id[t] for t in _tokenize_en(str(ti_r or "")) if t in word_to_id))[:max_toks]
        if toks:
            item_tok12[ik, : len(toks)] = toks
            item_tok_cnt[ik] = float(len(toks))

    return {
        "item_dept": item_dept,
        "co_nbrs": co_nbrs,
        "co_vals": co_vals,
        "item_tok12": item_tok12,
        "item_tok_cnt": item_tok_cnt,
    }


class InstacartPairformerModel(nn.Module):
    """Exact `InstacartV2FastTrackModel(single_list)` upgraded strictly with KuaiSearch Pairformer head."""

    PAIR_FEAT_DIM = 11

    def __init__(
        self,
        cfg: FastTrackModelConfig,
        non_hist_mask_np: np.ndarray,
        item_w2v_norm_np: np.ndarray,
        query_w2v_norm_np: np.ndarray,
        pair_tables: dict[str, np.ndarray],
    ) -> None:
        super().__init__()
        assert cfg.arm == "single_list"
        self.cfg = cfg
        self.arm = cfg.arm
        self.is_moe = False
        fin = cfg.in_features
        dw = cfg.d_w2v_proj
        dh = cfg.d_hist
        d = cfg.d_model

        self.register_buffer("non_hist_mask", torch.from_numpy(non_hist_mask_np.astype(np.float32, copy=True)))
        self.register_buffer("item_w2v_table", torch.from_numpy(item_w2v_norm_np.astype(np.float16, copy=True)))
        self.register_buffer("query_w2v_table", torch.from_numpy(query_w2v_norm_np.astype(np.float16, copy=True)))
        self.register_buffer("item_dept_table", torch.from_numpy(pair_tables["item_dept"].copy()))
        self.register_buffer("co_nbrs_table", torch.from_numpy(pair_tables["co_nbrs"].copy()))
        self.register_buffer("co_vals_table", torch.from_numpy(pair_tables["co_vals"].copy()))
        self.register_buffer("item_tok12_table", torch.from_numpy(pair_tables["item_tok12"].copy()))
        self.register_buffer("item_tok_cnt_table", torch.from_numpy(pair_tables["item_tok_cnt"].copy()))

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

        self.hist_attn = TargetHistoryCrossAttention(
            d_w2v_proj=dw,
            d_hist=dh,
            num_heads=cfg.hist_heads,
            dropout=cfg.dropout,
        )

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

        self.alpha_base = nn.Parameter(torch.tensor(1.0))
        init_rel_each = float(cfg.init_alpha_rel) / float(max(1, cfg.n_rel_backbones))
        self.alpha_rels = nn.Parameter(torch.full((cfg.n_rel_backbones,), init_rel_each, dtype=torch.float32))

        self.exp_head = nn.Linear(d, 1)
        self.exp_direct = nn.Linear(fin, 1)
        nn.init.zeros_(self.exp_head.weight)
        nn.init.zeros_(self.exp_head.bias)
        nn.init.zeros_(self.exp_direct.weight)
        nn.init.zeros_(self.exp_direct.bias)

        # Ported directly from KuaiSearch V14PairformerModel (2 layers x 8 heads = 16 heads, zero-init final linear)
        n_bias_heads = cfg.tf_layers * cfg.nhead
        self.pair_bias_mlp = nn.Sequential(
            nn.Linear(self.PAIR_FEAT_DIM, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, n_bias_heads),
        )
        nn.init.zeros_(self.pair_bias_mlp[-1].weight)
        nn.init.zeros_(self.pair_bias_mlp[-1].bias)

        self.pair_tok_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32), nn.GELU())
        self.pair_tourney_mlp = nn.Sequential(
            nn.Linear(32 + self.PAIR_FEAT_DIM, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.pair_tourney_mlp[-1].weight)
        nn.init.zeros_(self.pair_tourney_mlp[-1].bias)

    def _compute_pair_tensors(
        self,
        cands: torch.Tensor,
        cand_w2v: torch.Tensor,
        x_raw: torch.Tensor,
        rel_z: torch.Tensor,
        cand_bp: torch.Tensor,
        is_old: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Builds full `[B, 50, 50, 11]` pairwise relational features & `[B, 16, 50, 50]` attention biases."""
        bsz, m_len = cands.shape
        dev = cands.device

        cos_w2v = torch.bmm(cand_w2v.float(), cand_w2v.float().transpose(1, 2))

        cn = self.co_nbrs_table[cands]  # [B, 50, 64]
        cv = self.co_vals_table[cands].to(torch.float32)  # [B, 50, 64]
        c_tgt = cands.unsqueeze(1).unsqueeze(-1)  # [B, 1, 50, 1]
        co_hit = (cn.unsqueeze(2) == c_tgt) & (c_tgt > 0)
        co_ij = (co_hit.to(torch.float32) * cv.unsqueeze(2)).sum(dim=-1)
        copur_sim = 0.5 * (co_ij + co_ij.transpose(1, 2))

        tk = self.item_tok12_table[cands]  # [B, 50, 12]
        tk_cnt = self.item_tok_cnt_table[cands]  # [B, 50]
        inter = (tk.unsqueeze(2).unsqueeze(-1) == tk.unsqueeze(1).unsqueeze(3)).any(dim=-1).to(torch.float32).sum(dim=-1)
        union = (tk_cnt.unsqueeze(2) + tk_cnt.unsqueeze(1) - inter).clamp(min=1.0)
        has_both_tok = (tk_cnt.unsqueeze(2) > 0.0) & (tk_cnt.unsqueeze(1) > 0.0)
        title_jac = torch.where(has_both_tok, inter / union, torch.zeros_like(inter))

        dept = self.item_dept_table[cands]
        same_dept = ((dept.unsqueeze(2) == dept.unsqueeze(1)) & (dept.unsqueeze(2) > 0)).to(torch.float32)

        jz = rel_z[..., 0].to(torch.float32)
        d_jina = torch.clamp((jz.unsqueeze(2) - jz.unsqueeze(1)) / 2.0, -3.0, 3.0)
        wqz = x_raw[..., 46].to(torch.float32)
        d_w2v_q = torch.clamp((wqz.unsqueeze(2) - wqz.unsqueeze(1)) / 2.0, -3.0, 3.0)
        bmz = x_raw[..., 15].to(torch.float32)
        d_bm25 = torch.clamp((bmz.unsqueeze(2) - bmz.unsqueeze(1)) / 2.0, -3.0, 3.0)
        bp = cand_bp.to(torch.float32)
        d_bp = torch.clamp((bp.unsqueeze(2) - bp.unsqueeze(1)) / 2.5, -3.0, 3.0)

        old_f = is_old.to(torch.float32)
        same_old = (old_f.unsqueeze(2) == old_f.unsqueeze(1)).to(torch.float32)
        old_vs_new = old_f.unsqueeze(2) - old_f.unsqueeze(1)
        eye = torch.eye(m_len, device=dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)

        p_feats = torch.stack(
            [cos_w2v, copur_sim, title_jac, same_dept, d_jina, d_w2v_q, d_bm25, d_bp, same_old, old_vs_new, eye],
            dim=-1,
        )
        bias_16 = torch.tanh(self.pair_bias_mlp(p_feats).float() / 3.0) * 3.0
        bias_16 = bias_16.permute(0, 3, 1, 2).contiguous()  # [B, 16, 50, 50]
        return p_feats, bias_16

    def _run_pairformer_layer(
        self,
        layer: nn.TransformerEncoderLayer,
        x: torch.Tensor,
        bias_h: torch.Tensor,
    ) -> torch.Tensor:
        bsz, m_len, d = x.shape
        nh = self.cfg.nhead
        xn = layer.norm1(x)
        q, k, v = F.linear(xn, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, dim=-1)
        q = q.view(bsz, m_len, nh, d // nh).transpose(1, 2)
        k = k.view(bsz, m_len, nh, d // nh).transpose(1, 2)
        v = v.view(bsz, m_len, nh, d // nh).transpose(1, 2)
        ao = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias_h.to(q.dtype), dropout_p=(layer.self_attn.dropout if self.training else 0.0)
        )
        ao = F.linear(
            ao.transpose(1, 2).contiguous().view(bsz, m_len, d),
            layer.self_attn.out_proj.weight,
            layer.self_attn.out_proj.bias,
        )
        x = x + layer.dropout1(ao)
        yn = layer.norm2(x)
        y = layer.linear2(layer.dropout(layer.activation(layer.linear1(yn))))
        return x + layer.dropout2(y)

    def _compute_tournament_delta(
        self,
        h_ctx: torch.Tensor,
        prior_score: torch.Tensor,
        p_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Antisymmetric head-to-head competitor tournament readout `[B, 50]` ported from `train_pairformer.py`."""
        u_t = self.pair_tok_proj(h_ctx)
        u_diff = u_t.unsqueeze(2) - u_t.unsqueeze(1)
        raw_ij = self.pair_tourney_mlp(torch.cat([u_diff, p_feats.to(u_diff.dtype)], dim=-1)).squeeze(-1).float()
        dom_ij = 0.5 * (raw_ij - raw_ij.transpose(1, 2))
        w_comp = F.softmax(prior_score.detach().float() / 1.5, dim=-1)
        return torch.einsum("bmn,bn->bm", dom_ij, w_comp)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cands = batch["cands"].long()
        qids = batch["qids"].long()
        cand_bp = batch["cand_bp"].to(torch.float32)
        rel_z = batch["cand_rel_z"].to(torch.float32)
        x_norm = torch.clamp(batch["cand_x_norm"].to(torch.float32), -self.cfg.clamp_std, self.cfg.clamp_std)
        x_raw = batch["cand_x_raw"].to(torch.float32)

        bsz = cands.shape[0]
        # Strict exact-repurchase partition: x_raw[..., 0] (exact_buy) ONLY!
        is_old = x_raw[..., 0] > 0.5
        is_new = ~is_old
        is_mixed = is_old.any(dim=1) & is_new.any(dim=1)

        cand_w2v = self.item_w2v_table[cands].to(torch.float32)
        query_w2v = self.query_w2v_table[qids].to(torch.float32).unsqueeze(1)

        e_c = self.cand_w2v_proj(cand_w2v)
        e_q = self.query_w2v_proj(query_w2v).expand_as(e_c)
        h_qc = self.qc_interact_proj(torch.cat([e_c, e_q, e_c * e_q, (e_c - e_q).abs()], dim=-1))

        hist_iks = batch["hist_iks"].long()
        hist_meta = batch["hist_meta"].to(torch.float32)
        hist_w2v = self.item_w2v_table[hist_iks].to(torch.float32)
        u_hist = self.hist_attn(e_c, e_q, cands, hist_iks, hist_w2v, hist_meta)

        h_pt = self.pt_trunk(torch.cat([x_norm, h_qc, u_hist], dim=-1))
        p_feats, bias_16 = self._compute_pair_tensors(cands, cand_w2v, x_raw, rel_z, cand_bp, is_old)
        nh = self.cfg.nhead
        h_tf = self._run_pairformer_layer(self.listwise_tf.layers[0], h_pt, bias_16[:, 0:nh])
        h_tf = self._run_pairformer_layer(self.listwise_tf.layers[1], h_tf, bias_16[:, nh : 2 * nh])
        if self.listwise_tf.norm is not None:
            h_tf = self.listwise_tf.norm(h_tf)
        h_ctx = h_pt + self.ctx_scale * h_tf

        # Strict float32 logits before softmax & scoring math
        with torch.amp.autocast("cuda", enabled=False):
            rel_anchor = torch.matmul(rel_z.float(), self.alpha_rels.float())
            anchor = (self.alpha_base.float() * cand_bp.float() + rel_anchor).float()
            t_delta = self._compute_tournament_delta(h_ctx, anchor, p_feats).float()
            exp_delta = (
                self.exp_head(h_ctx).squeeze(-1).float()
                + self.exp_direct(x_norm.float()).squeeze(-1).float()
                + t_delta
            ).float()
            exp_l = (anchor + exp_delta).float()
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


def compute_instacart_pairformer_softmrr_loss(
    model: InstacartPairformerModel,
    out: dict[str, torch.Tensor],
    first_gold_idx: torch.Tensor,
    toprank_weight: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Original `compute_fasttrack_loss` + direct port of KuaiSearch `compute_top_rank_surrogate_loss` (SoftMRR)."""
    base_loss, lstats = compute_fasttrack_loss(model, out, first_gold_idx)

    s = out["raw_logits"].to(torch.float32)
    gold = first_gold_idx.long()
    bsz, max_c = s.shape
    dev = s.device
    b_idx = torch.arange(bsz, device=dev)

    pos_mask = torch.zeros((bsz, max_c), dtype=torch.bool, device=dev)
    pos_mask[b_idx, gold] = True
    neg_f = (~pos_mask).to(torch.float32)

    s_g = s[b_idx, gold].unsqueeze(1)
    diff = torch.clamp(s - s_g, -15.0, 15.0)
    r_s1 = 1.0 + (torch.sigmoid(diff / 0.35) * neg_f).sum(dim=1)
    r_s2 = 1.0 + (torch.sigmoid(diff / 0.85) * neg_f).sum(dim=1)
    soft_mrr = 0.55 * (1.0 - 1.0 / r_s1) + 0.45 * (1.0 - 1.0 / r_s2)
    approx_ndcg = 0.55 * (1.0 - 1.0 / torch.log2(1.0 + r_s1)) + 0.45 * (1.0 - 1.0 / torch.log2(1.0 + r_s2))

    s_det = s.detach()
    ord_idx = torch.argsort(s_det, dim=1, descending=True)
    ranks_det = torch.empty_like(s_det)
    ranks_det.scatter_(
        1,
        ord_idx,
        torch.arange(1, max_c + 1, device=dev, dtype=s.dtype).unsqueeze(0).expand(bsz, -1),
    )
    rg_det = ranks_det[b_idx, gold].unsqueeze(1)
    w_swap = ((1.0 / ranks_det - 1.0 / rg_det).abs() + 0.35 / (ranks_det * rg_det)).clamp(max=1.2) * neg_f
    lam_hinge = F.softplus((0.25 + diff) / 0.50) * 0.50
    lam_mrr = (w_swap * lam_hinge).sum(dim=1) / (w_swap.sum(dim=1) + 0.25)

    per_row_top = 0.45 * soft_mrr + 0.25 * approx_ndcg + 0.30 * lam_mrr
    top_loss = toprank_weight * per_row_top.mean()
    total = base_loss + top_loss
    return total, {
        **lstats,
        "loss": float(total.detach().item()),
        "soft_mrr": float(soft_mrr.mean().detach().item()),
        "lam_mrr": float(lam_mrr.mean().detach().item()),
    }


@torch.inference_mode()
def predict_pairformer_scores(
    model: InstacartPairformerModel,
    gpu_split: GPUSplitTensors,
    batch_size: int = 1024,
    check_simplex: bool = False,
) -> np.ndarray:
    model.eval()
    n = gpu_split.n_sessions
    out_scores = np.empty((n, gpu_split.split.n_cands), dtype=np.float32)
    use_bf16 = gpu_split.device.type == "cuda" and torch.cuda.is_bf16_supported()
    for st in range(0, n, batch_size):
        en = min(n, st + batch_size)
        idx_t = torch.arange(st, en, device=gpu_split.device, dtype=torch.long)
        batch, _ = gpu_split.get_batch(idx_t)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch)
        else:
            out = model(batch)
        if check_simplex and st == 0:
            verify_prob_simplex({k: v.float() if v.is_floating_point() else v for k, v in out.items()})
        out_scores[st:en] = out["scores"].to(torch.float32).cpu().numpy()
    return out_scores


def assert_tie_rate_lt_1pct(split_name: str, n_ties: int, n_sessions: int) -> dict[str, Any]:
    pct = 100.0 * float(n_ties) / float(max(1, n_sessions))
    if pct >= 1.0:
        raise AssertionError(f"[{split_name}] Tie-rate guardrail violated: {pct:.4f}% >= 1.0% ({n_ties}/{n_sessions})")
    return {"n_tied_sessions": int(n_ties), "n_sessions": int(n_sessions), "tie_rate_pct": round(pct, 4)}


def flush_metrics_partial(out_dir: Path, artifact_out_dir: str, payload: dict[str, Any]) -> None:
    payload["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    p = out_dir / "metrics_partial.json"
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if artifact_out_dir:
        publish_artifact(p, f"{artifact_out_dir.rstrip('/')}/metrics_partial.json", check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-37d-dir", default="/tmp/eb_ft_data")
    ap.add_argument("--bench-v2-dir", default="/tmp/eb_ft_data")
    ap.add_argument("--w2v-npz", default="/tmp/eb_ft_data/instacart_train_only_sppmi_w2v_128d_clean_v2.npz")
    ap.add_argument("--rel-dir", default="/tmp/eb_ft_rel_tables")
    ap.add_argument("--champ-dir", default="/tmp/eb_champ")
    ap.add_argument("--out-dir", default="/tmp/eb_pairformer_out")
    ap.add_argument("--artifact-out-dir", default=ARTIFACT_DEFAULT_OUT)
    ap.add_argument("--seeds", default="0", help="Comma-separated seeds, e.g. 0 or 0,1,2")
    ap.add_argument("--reuse-completed", action="store_true")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--toprank-weight", type=float, default=0.35)
    ap.add_argument("--git-sha", default="unknown")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cache_37d_dir = Path(args.cache_37d_dir)
    bench_v2_dir = Path(args.bench_v2_dir)
    rel_dir = Path(args.rel_dir)
    champ_dir = Path(args.champ_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_base = args.artifact_out_dir.rstrip("/")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()

    for banned in BANNED_MAP_FILES:
        if (bench_v2_dir / banned).exists() or (cache_37d_dir / banned).exists():
            raise PermissionError(f"Banned map file {banned!r} present!")

    if artifact_base:
        publish_artifact(Path(__file__).resolve(), f"{artifact_base}/code/run_instacart_pairformer.py", check=False)

    # Phase 1: Strictly load `train` (202,167) & `dev5000` (5,000) ONLY (ZERO `test`, ZERO `dev_holdout`!)
    backbones = ["jina_reranker_v35"]
    bundle = load_stage0_and_dev_bundle(
        cache_37d_dir=cache_37d_dir,
        bench_v2_dir=bench_v2_dir,
        w2v_npz_path=Path(args.w2v_npz),
        rel_dir=rel_dir,
        backbones=backbones,
        use_rexbert_hist_emb=False,
        device=device,
    )
    train_split = bundle["train_split"]
    dev_split = bundle["dev_split"]
    assert len(bundle["feature_names"]) == 61, f"Expected 61-d single-jina features, got {len(bundle['feature_names'])}"

    # Verify locked `single_list` champion dev5000 parity
    champ_dev_z = np.load(str(champ_dir / "dev5000_scores_3seed.npz"), allow_pickle=False)
    champ_dev_s0_comp = compute_session_ranks_and_analytic_matrices(
        dev_split.sids, dev_split.cands, dev_split.first_gold_idx, champ_dev_z["scores_s0"]
    )
    champ_dev_ens_comp = compute_session_ranks_and_analytic_matrices(
        dev_split.sids, dev_split.cands, dev_split.first_gold_idx, champ_dev_z["scores_ens3"]
    )
    ch_dv_s0_mrr = round(float(champ_dev_s0_comp["materialized_mat"][:, 0].mean()), 4)
    ch_dv_ens_mrr = round(float(champ_dev_ens_comp["materialized_mat"][:, 0].mean()), 4)
    assert ch_dv_s0_mrr == 0.7098 and ch_dv_ens_mrr == 0.7117, (
        f"Champion dev5000 parity mismatch: s0={ch_dv_s0_mrr}, ens3={ch_dv_ens_mrr}"
    )
    print(
        f"[baseline-parity] Verified locked Instacart-v2 single_list dev5000: s0={ch_dv_s0_mrr:.4f}, ens3={ch_dv_ens_mrr:.4f}",
        flush=True,
    )

    pair_tables = load_strict_train_only_pair_tables(
        items_parquet=bench_v2_dir / "items.parquet",
        stage0_global_stats_npz=cache_37d_dir / "stage0_global_stats.npz",
    )

    gpu_train = GPUSplitTensors(train_split, bundle["train_mean"], bundle["train_std"], device)
    gpu_dev = GPUSplitTensors(dev_split, bundle["train_mean"], bundle["train_std"], device)

    dev_ref_mats = {
        "pop": compute_session_ranks_and_analytic_matrices(
            dev_split.sids, dev_split.cands, dev_split.first_gold_idx, dev_split.pop_scores
        )["analytic_mat"],
        "bm25": compute_session_ranks_and_analytic_matrices(
            dev_split.sids, dev_split.cands, dev_split.first_gold_idx, dev_split.bm25_scores
        )["analytic_mat"],
        "mem_pop": compute_session_ranks_and_analytic_matrices(
            dev_split.sids, dev_split.cands, dev_split.first_gold_idx, dev_split.mem_pop_scores
        )["analytic_mat"],
        "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(
            dev_split.sids, dev_split.cands, dev_split.first_gold_idx, dev_split.mem_cnt_pop_scores
        )["analytic_mat"],
    }

    partial_state: dict[str, Any] = {
        "experiment": "rl_v14_cross_bench_pairformer",
        "benchmark": "english_bench/build/v2_single_jina",
        "arm": "single_list_pairformer_softmrr",
        "baseline_champion": {
            "arm": "single_list",
            "dev5000_s0_all_mrr": 0.7098,
            "dev5000_3seed_mean_all_mrr": 0.7086,
            "dev5000_ens3_all_mrr": 0.7117,
            "test_s0_all_mrr": 0.7069,
            "test_s0_trap_mrr": 0.2504,
            "test_3seed_mean_all_mrr": 0.7074,
            "test_ens3_all_mrr": 0.7109,
            "test_ens3_trap_mrr": 0.2548,
        },
        "guardrails": {
            "product_key_read": False,
            "banned_key_maps_loaded": False,
            "dev_holdout_touched": False,
            "test_loaded_during_dev5000_selection": False,
            "in_features": 61,
            "is_old_exact_buy_col0_only": True,
            "float32_logits_before_scoring": True,
        },
        "git_sha": args.git_sha,
        "seeds_requested": seeds,
        "per_seed": {},
    }

    dev_scores_by_seed: dict[int, np.ndarray] = {}
    dev_summaries_by_seed: dict[int, dict[str, Any]] = {}
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for seed in seeds:
        ckpt_path = out_dir / f"best_ckpt_s{seed}.pt"
        s_meta_p = out_dir / f"dev_seed_meta_s{seed}.json"
        if args.reuse_completed and not ckpt_path.is_file() and artifact_base:
            whh_config.publish_artifact(f"{artifact_base}/best_ckpt_s{seed}.pt", str(ckpt_path), check=False)
            whh_config.publish_artifact(f"{artifact_base}/dev_seed_meta_s{seed}.json", str(s_meta_p), check=False)

        if args.reuse_completed and ckpt_path.is_file() and s_meta_p.is_file():
            print(f"[reuse] Reusing completed dev5000 checkpoint for seed={seed} from {ckpt_path}", flush=True)
            ck_loaded = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            cfg = FastTrackModelConfig(arm="single_list", in_features=61, n_rel_backbones=1)
            model = InstacartPairformerModel(
                cfg=cfg,
                non_hist_mask_np=bundle["non_hist_mask"],
                item_w2v_norm_np=bundle["w2v_bundle"]["item_w2v_norm"],
                query_w2v_norm_np=bundle["w2v_bundle"]["query_w2v_norm"],
                pair_tables=pair_tables,
            ).to(device)
            model.load_state_dict(ck_loaded["state_dict"], strict=True)
            best_dev_scores = predict_pairformer_scores(model, gpu_dev, batch_size=1024, check_simplex=True)
            s_meta = json.loads(s_meta_p.read_text(encoding="utf-8"))
            del model
        else:
            seed_val = 202612 + seed * 151
            set_deterministic_seed(seed_val)
            cfg = FastTrackModelConfig(arm="single_list", in_features=61, n_rel_backbones=1)
            model = InstacartPairformerModel(
                cfg=cfg,
                non_hist_mask_np=bundle["non_hist_mask"],
                item_w2v_norm_np=bundle["w2v_bundle"]["item_w2v_norm"],
                query_w2v_norm_np=bundle["w2v_bundle"]["query_w2v_norm"],
                pair_tables=pair_tables,
            ).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

            n_train = gpu_train.n_sessions
            steps_per_epoch = (n_train + args.batch_size - 1) // args.batch_size
            total_steps = max(1, args.epochs * steps_per_epoch)
            warmup_steps = min(steps_per_epoch, max(10, total_steps // 12))

            def _lr_mult(step_idx: int) -> float:
                if step_idx < warmup_steps:
                    return float(step_idx + 1) / float(max(1, warmup_steps))
                prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            global_step = 0
            best_dev_mrr = -1.0
            best_epoch = 0
            best_state: dict[str, torch.Tensor] | None = None
            best_dev_scores_opt: np.ndarray | None = None
            epoch_history: list[dict[str, Any]] = []
            t_seed0 = time.time()

            for ep in range(1, args.epochs + 1):
                ep_t0 = time.time()
                model.train()
                gen = torch.Generator(device="cpu")
                gen.manual_seed(seed_val + ep * 1009)
                perm = torch.randperm(n_train, generator=gen).to(device)

                loss_sum = ce_sum = smrr_sum = 0.0
                n_batches = 0

                for b_i in range(steps_per_epoch):
                    st = b_i * args.batch_size
                    en = min(n_train, st + args.batch_size)
                    idx_t = perm[st:en]
                    for pg in opt.param_groups:
                        pg["lr"] = args.lr * _lr_mult(global_step)

                    batch, gold_t = gpu_train.get_batch(idx_t)
                    opt.zero_grad(set_to_none=True)
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = model(batch)
                        out_f32 = {k: v.float() if v.is_floating_point() else v for k, v in out.items()}
                    else:
                        out_f32 = model(batch)

                    if global_step == 0:
                        verify_prob_simplex(out_f32)

                    loss, lstats = compute_instacart_pairformer_softmrr_loss(
                        model, out_f32, gold_t, toprank_weight=args.toprank_weight
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                    loss_sum += lstats["loss"]
                    ce_sum += lstats["ce"]
                    smrr_sum += lstats["soft_mrr"]
                    n_batches += 1
                    global_step += 1

                dev_scores = predict_pairformer_scores(model, gpu_dev, batch_size=1024, check_simplex=(ep == 1))
                ev = evaluate_instacart_split(dev_split, dev_scores, compute_ci=False, reference_mats=dev_ref_mats)
                dev_all = float(ev["summary"]["ALL"]["mrr"])
                dev_trap = float(ev["summary"]["TRAP"]["mrr"])
                dev_rep = float(ev["summary"]["repurchase"]["mrr"])
                dev_exp = float(ev["summary"]["non_trap_explore"]["mrr"])

                improved = dev_all > best_dev_mrr
                if improved:
                    best_dev_mrr = dev_all
                    best_epoch = ep
                    best_dev_scores_opt = dev_scores.copy()
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    torch.save(
                        {
                            "arm": "single_list",
                            "variant": "pairformer_softmrr",
                            "seed": seed,
                            "best_epoch": best_epoch,
                            "best_dev5000_mrr": best_dev_mrr,
                            "feature_names": bundle["feature_names"],
                            "non_hist_mask": bundle["non_hist_mask"],
                            "train_mean": bundle["train_mean"],
                            "train_std": bundle["train_std"],
                            "state_dict": best_state,
                        },
                        str(ckpt_path),
                    )
                    if artifact_base:
                        publish_artifact(ckpt_path, f"{artifact_base}/best_ckpt_s{seed}.pt", check=False)

                ep_rec = {
                    "epoch": ep,
                    "train_loss": round(loss_sum / max(1, n_batches), 5),
                    "train_ce": round(ce_sum / max(1, n_batches), 5),
                    "train_soft_mrr": round(smrr_sum / max(1, n_batches), 5),
                    "dev5000_all_mrr": round(dev_all, 4),
                    "dev5000_trap_mrr": round(dev_trap, 4),
                    "dev5000_repurchase_mrr": round(dev_rep, 4),
                    "dev5000_non_trap_explore_mrr": round(dev_exp, 4),
                    "dev5000_ties": int(ev["n_ties"]),
                    "is_best": improved,
                    "epoch_sec": round(time.time() - ep_t0, 2),
                }
                epoch_history.append(ep_rec)
                partial_state["per_seed"][f"s{seed}"] = {
                    "status": f"running_dev_ep{ep}",
                    "best_epoch_on_dev5000_so_far": best_epoch,
                    "best_dev5000_all_mrr_so_far": round(best_dev_mrr, 4),
                    "epochs": epoch_history,
                }
                flush_metrics_partial(out_dir, artifact_base, partial_state)
                vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 2) if device.type == "cuda" else 0.0
                print(
                    f"[eb_pair s{seed} ep={ep:02d}/{args.epochs:02d}] "
                    f"ce={ep_rec['train_ce']:.4f} smrr={ep_rec['train_soft_mrr']:.4f} | "
                    f"dev5000 ALL={dev_all:.4f} TRAP={dev_trap:.4f} REP={dev_rep:.4f} EXP={dev_exp:.4f} "
                    f"{'*BEST*' if improved else ''} ({ep_rec['epoch_sec']:.1f}s, vram={vram_gb}GiB, cgroup={cgroup_mem_gib()}GiB)",
                    flush=True,
                )

            assert best_state is not None and best_dev_scores_opt is not None
            best_dev_scores = best_dev_scores_opt
            s_meta = {
                "seed": seed,
                "n_params": int(n_params),
                "best_epoch_on_dev5000": best_epoch,
                "best_dev5000_all_mrr": round(best_dev_mrr, 4),
                "wall_sec": round(time.time() - t_seed0, 2),
                "epoch_history": epoch_history,
            }
            s_meta_p.write_text(json.dumps(s_meta, indent=2) + "\n", encoding="utf-8")
            if artifact_base:
                publish_artifact(ckpt_path, f"{artifact_base}/best_ckpt_s{seed}.pt", check=True)
                publish_artifact(s_meta_p, f"{artifact_base}/dev_seed_meta_s{seed}.json", check=True)
            del model

        ev_dv = evaluate_instacart_split(dev_split, best_dev_scores, compute_ci=True, reference_mats=dev_ref_mats)
        dv_tie_diag = assert_tie_rate_lt_1pct(f"dev5000_s{seed}", ev_dv["n_ties"], dev_split.n_sessions)
        write_and_verify_ranks_parquet(
            ev_dv["records"], out_dir / f"dev5000_ranks_s{seed}.parquet", expected_sids=dev_split.sids
        )
        if artifact_base:
            publish_artifact(out_dir / f"dev5000_ranks_s{seed}.parquet", f"{artifact_base}/dev5000_ranks_s{seed}.parquet", check=True)

        ch_dv_s_mat = compute_session_ranks_and_analytic_matrices(
            dev_split.sids, dev_split.cands, dev_split.first_gold_idx, champ_dev_z[f"scores_s{seed}"]
        )["materialized_mat"]
        paired_dv_s = compute_cross_model_paired_ci(
            dev_split.users, dev_split.clss, dev_split.traps, ev_dv["materialized_mat"], ch_dv_s_mat
        )

        dev_scores_by_seed[seed] = best_dev_scores
        dev_summaries_by_seed[seed] = ev_dv["summary"]
        partial_state["per_seed"][f"s{seed}"] = {
            "status": "dev5000_selected",
            **s_meta,
            "dev5000_tie_diag": dv_tie_diag,
            "dev5000_summary": ev_dv["summary"],
            "dev5000_analytic_tie_ALL": ev_dv["analytic_tie_metrics"]["ALL"],
            "paired_dev5000_vs_single_list_same_seed": paired_dv_s,
        }
        flush_metrics_partial(out_dir, artifact_base, partial_state)

    # Phase 2: Freeze `dev5000_selection_lock.json` & upload to S3 FIRST before building/evaluating locked `test`
    lock_obj = {
        "benchmark": "english_bench/build/v2",
        "rank_convention": "first_positive_rank",
        "dev5000_selection_locked": True,
        "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit_sha": args.git_sha,
        "test_split_loaded_before_lock": False,
        "dev_holdout_touched": False,
        "backbones": backbones,
        "use_rexbert_hist_emb": False,
        "seeds": seeds,
        "arms": {
            "single_list_pairformer_softmrr": {
                "per_seed_best_epoch_on_dev5000": {
                    f"s{s}": int(partial_state["per_seed"][f"s{s}"]["best_epoch_on_dev5000"]) for s in seeds
                },
                "per_seed_dev5000_all_mrr": {
                    f"s{s}": float(partial_state["per_seed"][f"s{s}"]["best_dev5000_all_mrr"]) for s in seeds
                },
            }
        },
    }
    lock_path = out_dir / "dev5000_selection_lock.json"
    lock_path.write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    if artifact_base:
        publish_artifact(lock_path, f"{artifact_base}/dev5000_selection_lock.json", check=True)
    verify_selection_lock_exists(lock_path)
    print(f"[LOCK] Frozen dev5000_selection_lock.json persisted to S3; building locked test_37d.npz...", flush=True)

    del gpu_train
    if device.type == "cuda":
        torch.cuda.empty_cache()

    test_37d_npz = build_locked_test_37d_npz(
        data_dir=bench_v2_dir,
        stage0_global_stats_npz=cache_37d_dir / "stage0_global_stats.npz",
        selection_lock_json=lock_path,
        out_test_npz=out_dir / "_locked_test_37d.npz",
        verify_anchors=True,
    )
    test_split = load_enriched_split(
        split_name="test",
        split_37d_npz=test_37d_npz,
        sessions_parquet=bench_v2_dir / "sessions.parquet",
        user_events_parquet=bench_v2_dir / "user_events.parquet",
        queries_sorted=bundle["queries_sorted"],
        w2v_bundle=bundle["w2v_bundle"],
        backbones=backbones,
        rel_tables=bundle["rel_tables"],
        rel_masks=bundle["rel_masks"],
        rex_item_emb_fp16=None,
        device=device,
    )
    test_ref_mats = {
        "pop": compute_session_ranks_and_analytic_matrices(
            test_split.sids, test_split.cands, test_split.first_gold_idx, test_split.pop_scores
        )["analytic_mat"],
        "bm25": compute_session_ranks_and_analytic_matrices(
            test_split.sids, test_split.cands, test_split.first_gold_idx, test_split.bm25_scores
        )["analytic_mat"],
        "mem_pop": compute_session_ranks_and_analytic_matrices(
            test_split.sids, test_split.cands, test_split.first_gold_idx, test_split.mem_pop_scores
        )["analytic_mat"],
        "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(
            test_split.sids, test_split.cands, test_split.first_gold_idx, test_split.mem_cnt_pop_scores
        )["analytic_mat"],
    }

    # Verify locked `single_list` champion test parity
    champ_test_z = np.load(str(champ_dir / "test_scores_3seed.npz"), allow_pickle=False)
    champ_test_s0_comp = compute_session_ranks_and_analytic_matrices(
        test_split.sids, test_split.cands, test_split.first_gold_idx, champ_test_z["scores_s0"]
    )
    champ_test_ens_comp = compute_session_ranks_and_analytic_matrices(
        test_split.sids, test_split.cands, test_split.first_gold_idx, champ_test_z["scores_ens3"]
    )
    ch_te_s0_mrr = round(float(champ_test_s0_comp["materialized_mat"][:, 0].mean()), 4)
    ch_te_ens_mrr = round(float(champ_test_ens_comp["materialized_mat"][:, 0].mean()), 4)
    assert ch_te_s0_mrr == 0.7069 and ch_te_ens_mrr == 0.7109, (
        f"Champion test parity mismatch: s0={ch_te_s0_mrr}, ens3={ch_te_ens_mrr}"
    )

    gpu_test = GPUSplitTensors(test_split, bundle["train_mean"], bundle["train_std"], device)
    test_scores_by_seed: dict[int, np.ndarray] = {}
    test_summaries_by_seed: dict[int, dict[str, Any]] = {}

    for seed in seeds:
        ckpt = torch.load(str(out_dir / f"best_ckpt_s{seed}.pt"), map_location="cpu", weights_only=False)
        cfg = FastTrackModelConfig(arm="single_list", in_features=61, n_rel_backbones=1)
        model = InstacartPairformerModel(
            cfg=cfg,
            non_hist_mask_np=ckpt["non_hist_mask"].astype(np.float32),
            item_w2v_norm_np=bundle["w2v_bundle"]["item_w2v_norm"],
            query_w2v_norm_np=bundle["w2v_bundle"]["query_w2v_norm"],
            pair_tables=pair_tables,
        ).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()

        te_sc = predict_pairformer_scores(model, gpu_test, batch_size=1024, check_simplex=True)
        del model
        ev_te = evaluate_instacart_split(test_split, te_sc, compute_ci=True, reference_mats=test_ref_mats)
        te_tie_diag = assert_tie_rate_lt_1pct(f"test_s{seed}", ev_te["n_ties"], test_split.n_sessions)
        write_and_verify_ranks_parquet(
            ev_te["records"], out_dir / f"ranks_s{seed}.parquet", expected_sids=test_split.sids
        )
        if artifact_base:
            publish_artifact(out_dir / f"ranks_s{seed}.parquet", f"{artifact_base}/ranks_s{seed}.parquet", check=True)

        ch_te_s_mat = compute_session_ranks_and_analytic_matrices(
            test_split.sids, test_split.cands, test_split.first_gold_idx, champ_test_z[f"scores_s{seed}"]
        )["materialized_mat"]
        paired_te_s = compute_cross_model_paired_ci(
            test_split.users, test_split.clss, test_split.traps, ev_te["materialized_mat"], ch_te_s_mat
        )

        test_scores_by_seed[seed] = te_sc
        test_summaries_by_seed[seed] = ev_te["summary"]
        partial_state["per_seed"][f"s{seed}"].update(
            {
                "status": "completed",
                "test_tie_diag": te_tie_diag,
                "test_summary": ev_te["summary"],
                "test_analytic_tie_ALL": ev_te["analytic_tie_metrics"]["ALL"],
                "paired_test_vs_single_list_same_seed": paired_te_s,
            }
        )
        flush_metrics_partial(out_dir, artifact_base, partial_state)
        dv_p = partial_state["per_seed"][f"s{seed}"]["paired_dev5000_vs_single_list_same_seed"]
        print(
            f"[LOCKED TEST eb_pair s{seed}] best_ep={partial_state['per_seed'][f's{seed}']['best_epoch_on_dev5000']} "
            f"dev5000 ALL={dev_summaries_by_seed[seed]['ALL']['mrr']:.4f} "
            f"(vs champ_s{seed}: {dv_p['ALL']['diff_mrr']:+.4f} CI={dv_p['ALL']['ci95_mrr']}) | "
            f"test ALL={ev_te['summary']['ALL']['mrr']:.4f} (analytic={ev_te['analytic_tie_metrics']['ALL']['mrr']:.4f}, "
            f"ties={te_tie_diag['tie_rate_pct']:.4f}%, vs champ_s{seed}: {paired_te_s['ALL']['diff_mrr']:+.4f} "
            f"CI={paired_te_s['ALL']['ci95_mrr']}) | "
            f"TRAP={ev_te['summary']['TRAP']['mrr']:.4f} "
            f"(vs champ_s{seed}: {paired_te_s['TRAP']['diff_mrr']:+.4f} CI={paired_te_s['TRAP']['ci95_mrr']})",
            flush=True,
        )

    if len(seeds) >= 2:
        ens_tag = f"ens{len(seeds)}"
        dv_ens_sc = ensemble_seed_scores([dev_scores_by_seed[s] for s in seeds])
        te_ens_sc = ensemble_seed_scores([test_scores_by_seed[s] for s in seeds])

        ev_dv_ens = evaluate_instacart_split(dev_split, dv_ens_sc, compute_ci=True, reference_mats=dev_ref_mats)
        ev_te_ens = evaluate_instacart_split(test_split, te_ens_sc, compute_ci=True, reference_mats=test_ref_mats)
        dv_ens_tie = assert_tie_rate_lt_1pct(f"dev5000_{ens_tag}", ev_dv_ens["n_ties"], dev_split.n_sessions)
        te_ens_tie = assert_tie_rate_lt_1pct(f"test_{ens_tag}", ev_te_ens["n_ties"], test_split.n_sessions)

        write_and_verify_ranks_parquet(
            ev_dv_ens["records"], out_dir / f"dev5000_ranks_{ens_tag}.parquet", expected_sids=dev_split.sids
        )
        write_and_verify_ranks_parquet(
            ev_te_ens["records"], out_dir / f"ranks_{ens_tag}.parquet", expected_sids=test_split.sids
        )
        write_and_verify_ranks_parquet(
            ev_te_ens["records"], out_dir / "ranks.parquet", expected_sids=test_split.sids
        )

        dv_mean_std = summarize_3seed_mean_std([dev_summaries_by_seed[s] for s in seeds])
        te_mean_std = summarize_3seed_mean_std([test_summaries_by_seed[s] for s in seeds])

        paired_dv_ens = compute_cross_model_paired_ci(
            dev_split.users, dev_split.clss, dev_split.traps, ev_dv_ens["materialized_mat"], champ_dev_ens_comp["materialized_mat"]
        )
        paired_te_ens = compute_cross_model_paired_ci(
            test_split.users, test_split.clss, test_split.traps, ev_te_ens["materialized_mat"], champ_test_ens_comp["materialized_mat"]
        )

        # Seed-mean per-session metric matrix paired CI vs champion seed-mean
        pair_mean_te_mat = np.mean(
            [
                compute_session_ranks_and_analytic_matrices(
                    test_split.sids, test_split.cands, test_split.first_gold_idx, test_scores_by_seed[s]
                )["materialized_mat"]
                for s in seeds
            ],
            axis=0,
        )
        champ_mean_te_mat = np.mean(
            [
                compute_session_ranks_and_analytic_matrices(
                    test_split.sids, test_split.cands, test_split.first_gold_idx, champ_test_z[f"scores_s{s}"]
                )["materialized_mat"]
                for s in seeds
            ],
            axis=0,
        )
        paired_te_seed_mean = compute_cross_model_paired_ci(
            test_split.users, test_split.clss, test_split.traps, pair_mean_te_mat, champ_mean_te_mat
        )

        trap_dr_te = compute_trap_dose_response(
            users=test_split.users,
            traps=test_split.traps,
            x37=test_split.x37_view,
            rr_vec=ev_te_ens["materialized_mat"][:, 0],
        )

        np.savez_compressed(
            str(out_dir / f"dev5000_scores_{len(seeds)}seed.npz"),
            sids=dev_split.sids,
            **{f"scores_s{s}": dev_scores_by_seed[s] for s in seeds},
            **{f"scores_{ens_tag}": dv_ens_sc},
        )
        np.savez_compressed(
            str(out_dir / f"test_scores_{len(seeds)}seed.npz"),
            sids=test_split.sids,
            **{f"scores_s{s}": test_scores_by_seed[s] for s in seeds},
            **{f"scores_{ens_tag}": te_ens_sc},
        )

        partial_state["multi_seed_summary"] = {
            "n_seeds": len(seeds),
            "seeds": seeds,
            "dev5000_mean_std": dv_mean_std,
            f"dev5000_{ens_tag}": ev_dv_ens["summary"],
            f"dev5000_{ens_tag}_analytic_tie": ev_dv_ens["analytic_tie_metrics"],
            "dev5000_ens_tie_diag": dv_ens_tie,
            "test_mean_std": te_mean_std,
            f"test_{ens_tag}": ev_te_ens["summary"],
            f"test_{ens_tag}_analytic_tie": ev_te_ens["analytic_tie_metrics"],
            "test_ens_tie_diag": te_ens_tie,
            "test_trap_dose_response": trap_dr_te,
            "paired_dev5000_ens_vs_single_list_ens3": paired_dv_ens,
            "paired_test_ens_vs_single_list_ens3": paired_te_ens,
            "paired_test_seed_mean_vs_single_list_seed_mean": paired_te_seed_mean,
        }
        flush_metrics_partial(out_dir, artifact_base, partial_state)
        summary_p = out_dir / "summary.json"
        summary_p.write_text(json.dumps(partial_state, indent=2) + "\n", encoding="utf-8")
        if artifact_base:
            for fn in (
                f"dev5000_ranks_{ens_tag}.parquet",
                f"ranks_{ens_tag}.parquet",
                "ranks.parquet",
                f"dev5000_scores_{len(seeds)}seed.npz",
                f"test_scores_{len(seeds)}seed.npz",
                "summary.json",
            ):
                publish_artifact(out_dir / fn, f"{artifact_base}/{fn}", check=True)

        print(
            f"[DONE eb_pair {len(seeds)}-SEED in {time.time()-t0:.1f}s] "
            f"test mean={te_mean_std['ALL']['mrr_mean_pm_std']} "
            f"(vs 0.7074: {paired_te_seed_mean['ALL']['diff_mrr']:+.4f} CI={paired_te_seed_mean['ALL']['ci95_mrr']}, "
            f"TRAP {te_mean_std['TRAP']['mrr_mean_pm_std']}) | "
            f"{ens_tag}={ev_te_ens['summary']['ALL']['mrr']:.4f} "
            f"(vs 0.7109: {paired_te_ens['ALL']['diff_mrr']:+.4f} CI={paired_te_ens['ALL']['ci95_mrr']}, "
            f"TRAP {ev_te_ens['summary']['TRAP']['mrr']:.4f} vs 0.2548: "
            f"{paired_te_ens['TRAP']['diff_mrr']:+.4f} CI={paired_te_ens['TRAP']['ci95_mrr']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
