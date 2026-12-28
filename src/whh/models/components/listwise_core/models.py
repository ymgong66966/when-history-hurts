"""V12 Champion Modular Logit-Space Gated MoE (Blocks A/B/C/E + Arm 1b Click-Pretrained Shared Trunk + E12c/V99-T)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import BLOCK_A_DIM, BLOCK_B_DIM, BLOCK_C_DIM, BLOCK_D_DIM, BLOCK_E_DIM, SESS_DEMO_DIM
from .data import JINA_FEAT_DIM, PERSONA_DIM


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


def safe_masked_attention(scores: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
    weights = F.softmax(torch.where(safe_mask, scores, torch.full_like(scores, float("-inf"))), dim=-1)
    weights = torch.where(mask, weights, torch.zeros_like(weights))
    ctx = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
    fb = fallback.unsqueeze(0).expand(scores.shape[0], -1) if fallback.ndim == 1 else fallback
    return torch.where(has_any, ctx, fb)


@dataclass
class V12ChampionConfig:
    arm: str
    jina_mode: str = "bypass"  # "inline" | "bypass"
    use_w2v: bool = True
    use_e1: bool = True
    use_jina_emb: bool = True
    use_block_a: bool = False
    use_block_b: bool = False
    use_block_c: bool = False
    use_block_d: bool = False
    use_block_e: bool = False
    disp_weight: float = 0.0
    trap_margin: float = 0.35
    e12c_skip_only: bool = False
    d_model: int = 256
    d_ctx: int = 128
    d_mod: int = 64
    nhead: int = 8
    tf_layers: int = 2
    dropout: float = 0.15
    proj_dropout: float = 0.25

    @property
    def use_jina(self) -> bool:
        return self.jina_mode in ("inline", "bypass")

    @property
    def v12_cand_dim(self) -> int:
        return (
            (BLOCK_A_DIM if self.use_block_a else 0)
            + (BLOCK_B_DIM if self.use_block_b else 0)
            + (BLOCK_C_DIM if self.use_block_c else 0)
            + (BLOCK_D_DIM if self.use_block_d else 0)
            + (BLOCK_E_DIM if self.use_block_e else 0)
        )

    @property
    def v12_gate_dim(self) -> int:
        return (
            (5 if self.use_block_a else 0)
            + (3 if self.use_block_b else 0)
            + (7 if self.use_block_c else 0)
            + (3 if self.use_block_d else 0)
            + (5 if self.use_block_e else 0)
        )


ARM_PRESETS: dict[str, dict[str, Any]] = {
    "teacher_inline_jina_qwen3_8b": {
        "jina_mode": "inline", "use_jina_emb": True,
        "use_block_a": False, "use_block_b": False, "use_block_c": False, "use_block_e": False,
        "disp_weight": 0.0,
        "description": "Exact frozen V99-T teacher (`arm_e1_noid_jina_qwen3_8b` == 0.3713)",
    },
    "v12_pur_abc": {
        "jina_mode": "bypass", "use_jina_emb": True,
        "use_block_a": True, "use_block_b": True, "use_block_c": True, "use_block_e": False,
        "disp_weight": 0.0,
        "description": "0-Click Pure Purchase: E1-noID + Qwen3-8B + Jina-v3.5 + V12 Blocks A+B+C (46d)",
    },
    "v12_pur_abce": {
        "jina_mode": "bypass", "use_jina_emb": True,
        "use_block_a": True, "use_block_b": True, "use_block_c": True, "use_block_e": True,
        "disp_weight": 0.0,
        "description": "0-Click Pure Purchase: E1-noID + Qwen3-8B + Jina-v3.5 + V12 Blocks A+B+C+E (64d + 12d demo)",
    },
    "v12_arm1b_abc": {
        "jina_mode": "bypass", "use_jina_emb": True,
        "use_block_a": True, "use_block_b": True, "use_block_c": True, "use_block_e": False,
        "disp_weight": 0.0,
        "description": "Arm 1b 650k-Click 2ep Pretrain + 138k Purchase Finetune + V99-T Anchor + Blocks A+B+C",
    },
    "v12_arm1b_abce": {
        "jina_mode": "bypass", "use_jina_emb": True,
        "use_block_a": True, "use_block_b": True, "use_block_c": True, "use_block_e": True,
        "disp_weight": 0.0,
        "description": "Arm 1b 650k-Click 2ep Pretrain + 138k Purchase Finetune + V99-T Anchor + Blocks A+B+C+E",
    },
    "v12_e12c_arm1b_abce": {
        "jina_mode": "bypass", "use_jina_emb": True,
        "use_block_a": True, "use_block_b": True, "use_block_c": True, "use_block_e": True,
        "disp_weight": 0.18, "trap_margin": 0.38,
        "description": "Arm 1b Click-Pretrained Trunk + Blocks A+B+C+E + Fatigue-Aware Calibrated E12c TRAP Harm + V99-T",
    },
    "v12_e12c_pur_abce": {
        "jina_mode": "bypass", "use_jina_emb": True,
        "use_block_a": True, "use_block_b": True, "use_block_c": True, "use_block_e": True,
        "disp_weight": 0.20, "trap_margin": 0.40,
        "description": "0-Click Pure Purchase + Blocks A+B+C+E + Fatigue-Aware Calibrated E12c TRAP Harm + V99-T",
    },
    "v12_arm1b_abcde": {
        "jina_mode": "bypass", "use_jina_emb": True,
        "use_block_a": True, "use_block_b": True, "use_block_c": True, "use_block_d": True, "use_block_e": True,
        "disp_weight": 0.0,
        "description": "Arm 1b 650k-Click Pretrain + V99-T + V12 Blocks A+B+C + Block D (<TRAIN_CUT Behav Graph) + Block E",
    },
    "v12_e12c_bal_abce": {
        "jina_mode": "bypass", "use_jina_emb": True,
        "use_block_a": True, "use_block_b": True, "use_block_c": True, "use_block_e": True,
        "disp_weight": 0.24, "trap_margin": 0.42, "e12c_skip_only": True,
        "description": "Arm 1b Click-Pretrained Trunk + Blocks A+B+C+E + Reclick-Preserving Skip-Aware E12c + V99-T",
    },
}


def build_v12_config(arm: str, **overrides: Any) -> V12ChampionConfig:
    if arm not in ARM_PRESETS:
        raise ValueError(f"Unknown arm={arm!r}; valid presets: {sorted(ARM_PRESETS)}")
    spec = {k: v for k, v in ARM_PRESETS[arm].items() if k != "description"}
    spec["arm"] = arm
    spec.update(overrides)
    return V12ChampionConfig(**spec)


class V12ChampionMoE(nn.Module):
    """Single-List Global-Softmax Logit-Space MoE with Zero-Shift Shared Trunk & V12 A/B/C/E Signal Bypass."""

    def __init__(self, cfg: V12ChampionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.jina_mode = str(cfg.jina_mode)
        if self.jina_mode not in ("inline", "bypass"):
            raise ValueError(f"Unsupported jina_mode={self.jina_mode!r}")
        self.use_w2v = bool(cfg.use_w2v)
        self.use_e1 = bool(cfg.use_e1)
        self.use_jina = True
        self.use_jina_emb = bool(cfg.use_jina_emb)
        self.use_block_a = bool(cfg.use_block_a)
        self.use_block_b = bool(cfg.use_block_b)
        self.use_block_c = bool(cfg.use_block_c)
        self.use_block_d = bool(cfg.use_block_d)
        self.use_block_e = bool(cfg.use_block_e)
        self.has_dense_seq = self.use_w2v

        d, dc, dm = cfg.d_model, cfg.d_ctx, cfg.d_mod
        self.e1_cand_dim = 32 if self.use_e1 else 0
        self.e1_diff_cand_dim = 16 if (self.use_e1 and self.has_dense_seq) else 0
        self.jina_emb_proj_dim = 64 if self.use_jina_emb else 0
        self.jina_total_dim = JINA_FEAT_DIM + self.jina_emb_proj_dim
        self.v12_cand_dim = cfg.v12_cand_dim

        inline_j_dim = self.jina_total_dim if self.jina_mode == "inline" else 0
        self.shared_num_dim = 37 + (8 if self.use_w2v else 0) + 7 + inline_j_dim + self.e1_cand_dim + self.e1_diff_cand_dim

        if self.use_e1:
            self.persona_proj = nn.Sequential(nn.Linear(PERSONA_DIM, 16), nn.LayerNorm(16), nn.GELU())
        if self.use_jina_emb:
            self.cand_jina_proj = nn.Sequential(
                nn.LayerNorm(512), nn.Dropout(cfg.proj_dropout), nn.Linear(512, 64), nn.GELU(), nn.Linear(64, 64)
            )

        cand_mod_count = 1 if self.use_w2v else 0
        if self.use_w2v:
            self.cand_w2v_proj = nn.Sequential(
                nn.LayerNorm(128), nn.Dropout(cfg.proj_dropout), nn.Linear(128, dm), nn.GELU(), nn.Linear(dm, dm)
            )
            self.query_w2v_proj = nn.Sequential(
                nn.LayerNorm(128 + dm), nn.Dropout(cfg.proj_dropout), nn.Linear(128 + dm, dm), nn.GELU(), nn.Linear(dm, dm)
            )
            self.type_emb = nn.Embedding(4, 16, padding_idx=0)
            self.recency_mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 16))
            self.cand_fuse = nn.Sequential(nn.Linear(dm, dc), nn.LayerNorm(dc), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(dc, dc))
            self.query_fuse = nn.Sequential(nn.Linear(dm, dc), nn.LayerNorm(dc), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(dc, dc))
            self.hist_in_proj = nn.Sequential(nn.Linear(128 + 32, dc), nn.LayerNorm(dc), nn.GELU(), nn.Dropout(cfg.proj_dropout))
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
        self.shared_eff_dim = self.shared_num_dim + self.rel_scalar_dim
        trunk_in_dim = self.shared_eff_dim + (dc if self.has_dense_seq else 0)
        self.pt_trunk = nn.Sequential(
            nn.Linear(trunk_in_dim, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(384, d), nn.LayerNorm(d), nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=d * 2, dropout=cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.listwise_tf = nn.TransformerEncoder(enc_layer, num_layers=cfg.tf_layers, enable_nested_tensor=False)
        self.ctx_scale = nn.Parameter(torch.tensor(0.25))

        bypass_extra_dim = (self.jina_total_dim if self.jina_mode == "bypass" else 0) + self.v12_cand_dim
        self.pur_eff_dim = self.shared_eff_dim + bypass_extra_dim
        if self.jina_mode == "bypass" or self.v12_cand_dim > 0:
            self.jina_bypass_in = nn.Sequential(
                nn.Linear(d + bypass_extra_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout),
            )
            j_layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=cfg.nhead, dim_feedforward=d * 2, dropout=cfg.dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.jina_bypass_tf = nn.TransformerEncoder(j_layer, num_layers=1, enable_nested_tensor=False)
            self.jina_bypass_out = nn.Linear(d, d)
            nn.init.zeros_(self.jina_bypass_out.weight)
            nn.init.zeros_(self.jina_bypass_out.bias)
            self.jina_bypass_scale = nn.Parameter(torch.tensor(0.50))

        if self.v12_cand_dim > 0:
            res_in_dim = self.v12_cand_dim + 9 + (SESS_DEMO_DIM if self.use_block_e else 0)
            self.v12_res_mlp = nn.Sequential(
                nn.LayerNorm(res_in_dim), nn.Linear(res_in_dim, 96), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 2),
            )
            nn.init.zeros_(self.v12_res_mlp[-1].weight)
            nn.init.zeros_(self.v12_res_mlp[-1].bias)
            self.v12_res_scale = nn.Parameter(torch.tensor(0.60))
        else:
            self.v12_res_mlp = None
            self.v12_res_scale = None

        self.exp_head = nn.Linear(d, 1)
        self.exp_direct = nn.Linear(self.pur_eff_dim, 1)
        self.rep_head = nn.Linear(d, 1)
        self.rep_direct = nn.Linear(self.pur_eff_dim, 1)

        self.alpha_base = nn.Parameter(torch.tensor(1.0))
        self.alpha_w2v = nn.Parameter(torch.tensor(0.18)) if self.use_w2v else None
        self.alpha_dense = nn.Parameter(torch.tensor(0.22))
        self.alpha_bi = nn.Parameter(torch.tensor(0.25)) if self.has_dense_seq else None
        self.alpha_jina = nn.Parameter(torch.tensor(0.25))

        self.gate_scalar_dim = (
            18 + (1 if self.use_w2v else 0) + 1 + (1 if self.has_dense_seq else 0) + 1
            + (2 if (self.use_e1 and self.has_dense_seq) else 0) + cfg.v12_gate_dim
        )
        self.gate_emb = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU())
        self.gate_ctx_proj = nn.Sequential(nn.LayerNorm(2 * dc), nn.Linear(2 * dc, 64), nn.GELU()) if self.has_dense_seq else None
        gate_in_dim = self.gate_scalar_dim + 192 + (64 if self.has_dense_seq else 0)
        if self.use_e1:
            gate_in_dim += PERSONA_DIM + (192 if self.has_dense_seq else 0)
        if self.use_block_e:
            gate_in_dim += SESS_DEMO_DIM

        gh = 160 if self.use_e1 else 128
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in_dim, gh), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(gh, 32), nn.GELU(), nn.Linear(32, 1),
        )
        self.gate_scale = nn.Parameter(torch.tensor(2.0))
        for lin in (self.exp_head, self.exp_direct, self.rep_head, self.rep_direct, self.gate_net[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def shared_trunk_parameter_names(self) -> set[str]:
        """Exact 116-tensor Shared Trunk matching `arm1b_ep2_v99t050_jina/seed_*/pretrained_trunk_ep2.pt`."""
        prefixes = (
            "persona_proj.", "cand_w2v_proj.", "query_w2v_proj.", "type_emb.", "recency_mlp.",
            "cand_fuse.", "query_fuse.", "hist_in_proj.", "hist_gru.", "empty_hist_state", "empty_buy_state",
            "attn_", "hist_ctx_proj.", "hist_buy_proj.", "bi_", "inter_proj.",
            "e1_q_cand_proj.", "e1_q_hist_proj.", "e1_mem_norm.", "e1_cand_diff_proj.", "e1_empty_mem",
            "pt_trunk.", "listwise_tf.", "ctx_scale",
        )
        return {nm for nm, _ in self.named_parameters() if nm.startswith(prefixes)}

    def forward_purchase(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        from .forward import forward_purchase_impl

        return forward_purchase_impl(self, batch)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.forward_purchase(batch)
