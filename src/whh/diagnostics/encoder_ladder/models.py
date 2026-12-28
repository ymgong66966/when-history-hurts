"""Single-List Global-Softmax Logit-Space Gated MoE (`arm_d1_noid`, `arm_e1_noid`, `arm_e12c_noid`, `+jina`, `+qwen3`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_cache import JINA_FEAT_DIM, PERSONA_DIM

ARM_SPECS: dict[str, dict[str, Any]] = {
    "arm_d1_noid": {
        "use_id": False, "use_w2v": True, "dense_mode": "cos", "use_e1": False, "use_e2": False,
        "use_jina": False, "use_jina_emb": False,
        "description": "Arm D1-noID: Zero-ID-Emb Clean W2V + Dense 7d Cosine MoE (~1.91M params, zero product_key)",
    },
    "arm_e1_noid": {
        "use_id": False, "use_w2v": True, "dense_mode": "cos", "use_e1": True, "use_e2": False,
        "use_jina": False, "use_jina_emb": False,
        "description": "Arm E1-noID: Zero-ID-Emb Clean W2V + Dense 7d Cosine MoE + <T Buyer Persona + [c, mem, c-mem] Gate",
    },
    "arm_e12c_noid": {
        "use_id": False, "use_w2v": True, "dense_mode": "cos", "use_e1": True, "use_e2": True,
        "use_jina": False, "use_jina_emb": False,
        "cf_aug_prob": 0.025, "disp_weight": 0.20, "trap_margin": 0.35, "prior_preserving_e2": True,
        "description": "Arm E12c-noID: Zero-ID-Emb E1-noID + Calibrated Prior-Preserving E2c TRAP Objective",
    },
    "arm_e1_noid_proj": {
        "use_id": False, "use_w2v": True, "dense_mode": "proj", "use_e1": True, "use_e2": False,
        "use_jina": False, "use_jina_emb": False,
        "description": "Arm E1-noID-Proj: E1-noID + Relational Dual-Projection on Dense / MRL Embeddings",
    },
    "arm_e1_noid_jina": {
        "use_id": False, "use_w2v": True, "dense_mode": "cos", "use_e1": True, "use_e2": False,
        "use_jina": True, "use_jina_emb": True,
        "description": "Arm E1-noID + jina-reranker-v3.5 Listwise Scores & 512d Contextual Embeddings",
    },
    "arm_e1_noid_jina_sc": {
        "use_id": False, "use_w2v": True, "dense_mode": "cos", "use_e1": True, "use_e2": False,
        "use_jina": True, "use_jina_emb": False,
        "description": "Arm E1-noID + jina-reranker-v3.5 8d Listwise Relevance & Causal History Cosine Features",
    },
    "arm_e12c_noid_jina": {
        "use_id": False, "use_w2v": True, "dense_mode": "cos", "use_e1": True, "use_e2": True,
        "use_jina": True, "use_jina_emb": True,
        "cf_aug_prob": 0.025, "disp_weight": 0.20, "trap_margin": 0.35, "prior_preserving_e2": True,
        "description": "Arm E12c-noID + jina-reranker-v3.5 Listwise Scores & 512d Contextual Embeddings",
    },
}


@dataclass
class LadderMoEConfig:
    arm: str
    use_id: bool
    use_w2v: bool
    dense_mode: str
    use_e1: bool
    use_e2: bool
    use_jina: bool
    use_jina_emb: bool
    vocab_sizes: dict[str, int]
    dense_emb_dim: int = 384
    id_feat_dim: int = 13
    d_model: int = 256
    d_ctx: int = 128
    d_mod: int = 64
    nhead: int = 8
    tf_layers: int = 2
    dropout: float = 0.15
    proj_dropout: float = 0.25
    cf_aug_prob: float = 0.0
    disp_weight: float = 0.0
    trap_margin: float = 0.35
    prior_preserving_e2: bool = True


def build_model_config(
    arm: str,
    vocab_sizes: dict[str, int],
    dense_emb_dim: int = 384,
    id_feat_dim: int = 13,
    **overrides: Any,
) -> LadderMoEConfig:
    if arm not in ARM_SPECS:
        raise ValueError(f"Unknown arm {arm!r}; valid arms: {sorted(ARM_SPECS)}")
    spec = ARM_SPECS[arm]
    kw: dict[str, Any] = {
        "arm": arm,
        "use_id": bool(spec["use_id"]),
        "use_w2v": bool(spec["use_w2v"]),
        "dense_mode": str(spec["dense_mode"]),
        "use_e1": bool(spec["use_e1"]),
        "use_e2": bool(spec["use_e2"]),
        "use_jina": bool(spec["use_jina"]),
        "use_jina_emb": bool(spec["use_jina_emb"]),
        "vocab_sizes": dict(vocab_sizes),
        "dense_emb_dim": int(dense_emb_dim),
        "id_feat_dim": int(id_feat_dim),
    }
    for k in ("cf_aug_prob", "disp_weight", "trap_margin", "prior_preserving_e2"):
        if k in spec:
            kw[k] = spec[k]
    if not kw["use_e2"]:
        kw["cf_aug_prob"] = 0.0
        kw["disp_weight"] = 0.0
    kw.update(overrides)
    return LadderMoEConfig(**kw)


def masked_mean_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.to(x.dtype)
    return (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)


def masked_mean_3d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.unsqueeze(-1).to(x.dtype)
    return (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)


def masked_max_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    res = torch.where(safe_mask, x, torch.full_like(x, -1e9)).max(dim=1).values
    return torch.where(has_any.squeeze(1), res, torch.zeros_like(res))


def masked_min_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    res = torch.where(safe_mask, x, torch.full_like(x, 1e9)).min(dim=1).values
    return torch.where(has_any.squeeze(1), res, torch.zeros_like(res))


def masked_argmax_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    return torch.where(safe_mask, x, torch.full_like(x, -1e9)).argmax(dim=1)


def safe_masked_attention(
    scores: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, fallback: torch.Tensor
) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    weights = F.softmax(torch.where(safe_mask, scores, torch.full_like(scores, float("-inf"))), dim=-1)
    weights = torch.where(mask, weights, torch.zeros_like(weights))
    ctx = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
    fb = fallback.unsqueeze(0).expand(scores.shape[0], -1) if fallback.ndim == 1 else fallback
    return torch.where(has_any, ctx, fb)


class LadderLogitSpaceMoE(nn.Module):
    """Unified Single-List Global-Softmax Logit-Space Gated MoE with Qwen3-Embedding & Jina-v3.5 injection."""

    def __init__(self, cfg: LadderMoEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_id = bool(cfg.use_id)
        self.use_w2v = bool(cfg.use_w2v)
        self.use_dense_cos = cfg.dense_mode in ("cos", "proj")
        self.use_dense_proj = cfg.dense_mode == "proj"
        self.use_e1 = bool(cfg.use_e1)
        self.use_e2 = bool(cfg.use_e2)
        self.use_jina = bool(cfg.use_jina)
        self.use_jina_emb = bool(cfg.use_jina and cfg.use_jina_emb)
        self.has_dense_seq = self.use_id or self.use_w2v or self.use_dense_proj

        d, dc, dm = cfg.d_model, cfg.d_ctx, cfg.d_mod
        self.e1_cand_dim = 32 if self.use_e1 else 0
        self.e1_diff_cand_dim = 16 if (self.use_e1 and self.has_dense_seq) else 0
        self.jina_emb_proj_dim = 64 if self.use_jina_emb else 0

        self.num_dim = (
            37
            + (int(cfg.id_feat_dim) if self.use_id else 0)
            + (8 if self.use_w2v else 0)
            + (7 if self.use_dense_cos else 0)
            + (JINA_FEAT_DIM if self.use_jina else 0)
            + self.jina_emb_proj_dim
            + self.e1_cand_dim
            + self.e1_diff_cand_dim
        )

        if self.use_e1:
            self.persona_proj = nn.Sequential(nn.Linear(PERSONA_DIM, 16), nn.LayerNorm(16), nn.GELU())
        if self.use_jina_emb:
            self.cand_jina_proj = nn.Sequential(
                nn.LayerNorm(512),
                nn.Dropout(cfg.proj_dropout),
                nn.Linear(512, 64),
                nn.GELU(),
                nn.Linear(64, 64),
            )

        cand_mod_count, query_mod_dim, hist_raw_dim = 0, 0, 0
        if self.use_w2v:
            self.cand_w2v_proj = nn.Sequential(
                nn.LayerNorm(128), nn.Dropout(cfg.proj_dropout), nn.Linear(128, dm), nn.GELU(), nn.Linear(dm, dm)
            )
            self.query_w2v_proj = nn.Sequential(
                nn.LayerNorm(128 + dm),
                nn.Dropout(cfg.proj_dropout),
                nn.Linear(128 + dm, dm),
                nn.GELU(),
                nn.Linear(dm, dm),
            )
            cand_mod_count += 1
            query_mod_dim += dm
            hist_raw_dim += 128

        if self.use_dense_proj:
            ed = int(cfg.dense_emb_dim)
            self.cand_dense_proj = nn.Sequential(
                nn.LayerNorm(ed), nn.Dropout(cfg.proj_dropout), nn.Linear(ed, dm), nn.GELU(), nn.Linear(dm, dm)
            )
            self.query_dense_proj = nn.Sequential(
                nn.LayerNorm(ed + dm),
                nn.Dropout(cfg.proj_dropout),
                nn.Linear(ed + dm, dm),
                nn.GELU(),
                nn.Linear(dm, dm),
            )
            cand_mod_count += 1
            query_mod_dim += dm
            hist_raw_dim += ed

        if self.has_dense_seq:
            self.type_emb = nn.Embedding(4, 16, padding_idx=0)
            self.recency_mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 16))
            self.cand_fuse = nn.Sequential(
                nn.Linear(cand_mod_count * dm, dc), nn.LayerNorm(dc), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(dc, dc)
            )
            self.query_fuse = nn.Sequential(
                nn.Linear(query_mod_dim, dc), nn.LayerNorm(dc), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(dc, dc)
            )
            self.hist_in_proj = nn.Sequential(
                nn.Linear(hist_raw_dim + 32, dc), nn.LayerNorm(dc), nn.GELU(), nn.Dropout(cfg.proj_dropout)
            )
            self.hist_gru = nn.GRU(input_size=dc, hidden_size=dc, num_layers=1, batch_first=True)
            self.empty_hist_state = nn.Parameter(torch.zeros(dc))
            self.empty_buy_state = nn.Parameter(torch.zeros(dc))
            self.attn_W = nn.Linear(dc, dc, bias=False)
            self.attn_U = nn.Linear(dc, dc, bias=False)
            self.attn_Q = nn.Linear(dc, dc, bias=True)
            self.attn_v_all = nn.Linear(dc, 1, bias=False)
            self.attn_v_buy = nn.Linear(dc, 1, bias=False)
            self.hist_ctx_proj = nn.Sequential(nn.Linear(2 * dc, dc), nn.LayerNorm(dc), nn.GELU(), nn.Linear(dc, dc))
            self.hist_buy_proj = nn.Sequential(nn.Linear(dc, dc), nn.LayerNorm(dc), nn.GELU(), nn.Linear(dc, dc))
            self.bi_q = nn.Linear(dc, dc, bias=False)
            self.bi_h = nn.Linear(dc, dc, bias=False)
            self.bi_hb = nn.Linear(dc, dc, bias=False)
            self.inter_proj = nn.Sequential(nn.Linear(3 * dc, dc), nn.LayerNorm(dc), nn.GELU(), nn.Dropout(cfg.dropout))
            self.ptr_scorer = nn.Sequential(nn.Linear(3 * dc + 3, 64), nn.GELU(), nn.Linear(64, 1))
            self.ptr_scale_exact = nn.Parameter(torch.tensor(0.0))
            if self.use_e1:
                self.e1_q_cand_proj = nn.Sequential(nn.Linear(2 * dc, 64), nn.LayerNorm(64), nn.GELU())
                self.e1_q_hist_proj = nn.Sequential(nn.Linear(3 * dc, 64), nn.LayerNorm(64), nn.GELU())
                self.e1_mem_norm = nn.LayerNorm(64)
                self.e1_empty_mem = nn.Parameter(torch.zeros(64))
                self.e1_empty_c = nn.Parameter(torch.zeros(64))
                self.e1_cand_diff_proj = nn.Sequential(nn.Linear(192, 16), nn.LayerNorm(16), nn.GELU())

        self.rel_scalar_dim = (9 + cand_mod_count) if self.has_dense_seq else 0
        self.eff_feat_dim = self.num_dim + self.rel_scalar_dim
        trunk_in_dim = self.eff_feat_dim + (dc if self.has_dense_seq else 0)
        self.pt_trunk = nn.Sequential(
            nn.Linear(trunk_in_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(384, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=d * 2, dropout=cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.listwise_tf = nn.TransformerEncoder(enc_layer, num_layers=cfg.tf_layers, enable_nested_tensor=False)
        self.ctx_scale = nn.Parameter(torch.tensor(0.25))

        self.exp_head = nn.Linear(d, 1)
        self.exp_direct = nn.Linear(self.eff_feat_dim, 1)
        self.rep_head = nn.Linear(d, 1)
        self.rep_direct = nn.Linear(self.eff_feat_dim, 1)

        self.alpha_base = nn.Parameter(torch.tensor(1.0))
        self.alpha_w2v = nn.Parameter(torch.tensor(0.18)) if self.use_w2v else None
        self.alpha_dense = nn.Parameter(torch.tensor(0.22)) if self.use_dense_cos else None
        self.alpha_bi = nn.Parameter(torch.tensor(0.25)) if self.has_dense_seq else None
        self.alpha_jina = nn.Parameter(torch.tensor(0.25)) if self.use_jina else None

        self.gate_scalar_dim = (
            18
            + (1 if self.use_w2v else 0)
            + (1 if self.use_dense_cos else 0)
            + (1 if self.has_dense_seq else 0)
            + (1 if self.use_jina else 0)
            + (2 if (self.use_e1 and self.has_dense_seq) else 0)
        )
        self.gate_emb = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU())
        self.gate_ctx_proj = (
            nn.Sequential(nn.LayerNorm(2 * dc), nn.Linear(2 * dc, 64), nn.GELU()) if self.has_dense_seq else None
        )
        gate_in_dim = self.gate_scalar_dim + 192 + (64 if self.has_dense_seq else 0)
        if self.use_e1:
            gate_in_dim += PERSONA_DIM + (192 if self.has_dense_seq else 0)

        gh = 160 if self.use_e1 else 128
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in_dim, gh), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(gh, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.gate_scale = nn.Parameter(torch.tensor(2.0))
        for lin in (self.exp_head, self.exp_direct, self.rep_head, self.rep_direct, self.gate_net[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        from .losses import forward_ladder_moe_impl

        return forward_ladder_moe_impl(self, batch)
