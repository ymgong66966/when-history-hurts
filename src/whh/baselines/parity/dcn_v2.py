"""Canonical DCN-v2 (Wang et al., WWW 2021) on the exact 660d V12 feature matrix.

Implements three canonical DCN-v2 configurations over the exact 660d input (`148d` structured
causal/similarity features + `512d` contextual Jina-v3.5 candidate embeddings), standardized
strictly using `train_138k`-only float64 two-pass mean & std:
  1. `raw660_crossv2_parallel`: Full-rank `CrossNetV2(660, L=4)` (WWW'21 Eq. 2) + `DeepMLP(660, [384,256,128])`
  2. `raw660_crossmix_parallel`: Mixture of Low-Rank Cross Experts `CrossNetMix(660, L=4, K=4, r=64)` (WWW'21 Eq. 4)
     + `DeepMLP(660, [384,256,128])`
  3. `proj192_dual_cross`: Piecewise `NumericalFeatureProjector(148 -> 128)` + `DenseEmbeddingProjector(512 -> 64)`
     -> `CrossNetMix(192, L=4, K=4, r=32)` + `CrossNetV2(148, L=4)` + `DeepMLP(660+192, [384,256,128])`
All trained with Listwise Cross-Entropy over uncapped candidate lists and evaluated strictly on `dev5000`.
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from whh.baselines.tabular.dcn_v2 import (
    CrossNetMix,
    CrossNetV2,
    DeepMLP,
    NumericalFeatureProjector,
    masked_listwise_ce_loss,
)
from whh.baselines.parity import JINA_EMB_DIM, STRUCTURED_DIM, TOTAL_FEATURE_DIM
from whh.baselines.parity.feature_matrix import V12ParitySplit
from whh.baselines.parity.metrics_eval import evaluate_flat_scores_on_split


class DenseEmbeddingProjector(nn.Module):
    """LayerNorm + Dropout + 2-layer GELU projection for precomputed 512d dense embeddings."""

    def __init__(self, emb_dim: int = JINA_EMB_DIM, proj_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )

    def forward(self, x_emb: torch.Tensor) -> torch.Tensor:
        return self.net(x_emb)


class DCNv2ParityRanker(nn.Module):
    """Parallel DCN-v2 candidate scorer on the exact 660d V12 feature matrix."""

    VALID_VARIANTS = ("raw660_crossv2_parallel", "raw660_crossmix_parallel", "proj192_dual_cross")

    def __init__(
        self,
        in_features: int = TOTAL_FEATURE_DIM,
        structured_dim: int = STRUCTURED_DIM,
        variant: str = "raw660_crossmix_parallel",
        num_cross_layers: int = 4,
        num_experts: int = 4,
        low_rank: int = 64,
        mlp_dims: tuple[int, ...] = (384, 256, 128),
        dropout: float = 0.15,
        clamp_std: float | None = 8.0,
    ) -> None:
        super().__init__()
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"Unknown DCNv2ParityRanker variant: {variant!r}; expected {self.VALID_VARIANTS}")
        if structured_dim <= 0 or structured_dim > in_features:
            raise ValueError(f"Invalid structured_dim={structured_dim} for in_features={in_features}")

        self.in_features = int(in_features)
        self.structured_dim = int(structured_dim)
        self.emb_dim = int(in_features - structured_dim)
        self.variant = variant
        self.clamp_std = clamp_std

        self.alpha_base = nn.Parameter(torch.tensor(1.0))
        self.direct = nn.Linear(in_features, 1)

        if variant == "raw660_crossv2_parallel":
            self.cross_main: nn.Module = CrossNetV2(in_features, num_layers=num_cross_layers)
            self.cross_main_norm = nn.LayerNorm(in_features)
            self.num_projector = None
            self.emb_projector = None
            self.cross_proj = None
            self.cross_proj_norm = None
            self.deep = DeepMLP(in_features, hidden_dims=mlp_dims, dropout=dropout)
            head_in = in_features + self.deep.out_features
        elif variant == "raw660_crossmix_parallel":
            self.cross_main = CrossNetMix(
                in_features=in_features,
                num_layers=num_cross_layers,
                num_experts=num_experts,
                low_rank=low_rank,
            )
            self.cross_main_norm = nn.LayerNorm(in_features)
            self.num_projector = None
            self.emb_projector = None
            self.cross_proj = None
            self.cross_proj_norm = None
            self.deep = DeepMLP(in_features, hidden_dims=mlp_dims, dropout=dropout)
            head_in = in_features + self.deep.out_features
        else:
            # proj192_dual_cross: explicit full-rank cross on 148 structured features +
            # CrossNetMix on [128d piecewise scalar projection || 64d Jina-v3.5 projection] + DeepMLP
            self.cross_main = CrossNetV2(self.structured_dim, num_layers=num_cross_layers)
            self.cross_main_norm = nn.LayerNorm(self.structured_dim)
            self.num_projector = NumericalFeatureProjector(
                in_features=self.structured_dim, num_channels=8, proj_dim=128
            )
            proj_total = 128
            if self.emb_dim > 0:
                self.emb_projector = DenseEmbeddingProjector(emb_dim=self.emb_dim, proj_dim=64, dropout=0.25)
                proj_total += 64
            else:
                self.emb_projector = None
            self.cross_proj = CrossNetMix(
                in_features=proj_total,
                num_layers=num_cross_layers,
                num_experts=num_experts,
                low_rank=32,
            )
            self.cross_proj_norm = nn.LayerNorm(proj_total)
            self.deep = DeepMLP(in_features + proj_total, hidden_dims=mlp_dims, dropout=dropout)
            head_in = self.structured_dim + proj_total + self.deep.out_features

        self.head = nn.Linear(head_in, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.direct.weight)
        nn.init.zeros_(self.direct.bias)

    def forward(
        self,
        x_std: torch.Tensor,
        base_prior: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_safe = torch.clamp(x_std, -self.clamp_std, self.clamp_std) if self.clamp_std is not None else x_std

        if self.variant in ("raw660_crossv2_parallel", "raw660_crossmix_parallel"):
            c_main = self.cross_main_norm(self.cross_main(x_safe))
            h_deep = self.deep(x_safe)
            feat_cat = torch.cat([c_main, h_deep], dim=-1)
        else:
            assert self.num_projector is not None and self.cross_proj is not None and self.cross_proj_norm is not None
            x_struct = x_safe[:, : self.structured_dim]
            c_struct = self.cross_main_norm(self.cross_main(x_struct))
            u_num = self.num_projector(x_struct)
            if self.emb_projector is not None and self.emb_dim > 0:
                u_emb = self.emb_projector(x_safe[:, self.structured_dim :])
                u0 = torch.cat([u_num, u_emb], dim=-1)
            else:
                u0 = u_num
            c_mix = self.cross_proj_norm(self.cross_proj(u0))
            h_deep = self.deep(torch.cat([x_safe, u0], dim=-1))
            feat_cat = torch.cat([c_struct, c_mix, h_deep], dim=-1)

        delta = self.head(feat_cat).squeeze(-1) + self.direct(x_safe).squeeze(-1)
        logits = (self.alpha_base * base_prior + delta) if base_prior is not None else delta
        return logits, delta


class PackedCSRListwiseSplit:
    """Zero-copy/direct CSR tensor pack on GPU/CPU from a pre-standardized `V12ParitySplit`."""

    def __init__(
        self,
        x_std_np: np.ndarray,
        cand_bp_np: np.ndarray,
        cand_indptr_np: np.ndarray,
        gold_idx_np: np.ndarray,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.n_sessions = int(gold_idx_np.shape[0])
        self.in_features = int(x_std_np.shape[1])
        lengths_np = (cand_indptr_np[1:] - cand_indptr_np[:-1]).astype(np.int64)
        offsets_np = cand_indptr_np[:-1].astype(np.int64)

        self.x_std = torch.from_numpy(np.ascontiguousarray(x_std_np, dtype=np.float32)).to(self.device)
        self.bp = torch.from_numpy(np.ascontiguousarray(cand_bp_np, dtype=np.float32)).to(self.device)
        self.offsets = torch.from_numpy(offsets_np).to(self.device)
        self.lengths = torch.from_numpy(lengths_np).to(self.device)
        self.gold_idx = torch.from_numpy(np.ascontiguousarray(gold_idx_np, dtype=np.int64)).to(self.device)
        self.cand_indptr_cpu = np.asarray(cand_indptr_np, dtype=np.int64)

    def gather_padded_batch(
        self,
        batch_sids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        offs = self.offsets[batch_sids]
        lens = self.lengths[batch_sids]
        golds = self.gold_idx[batch_sids]
        max_len = int(lens.max().item())
        pos = torch.arange(max_len, device=self.device).unsqueeze(0)
        valid_mask = pos < lens.unsqueeze(1)
        cand_idx_mat = offs.unsqueeze(1) + pos
        flat_idx = cand_idx_mat[valid_mask]
        return self.x_std[flat_idx], self.bp[flat_idx], valid_mask, lens, golds


@torch.inference_mode()
def predict_dcn_v2_flat_scores(
    model: DCNv2ParityRanker,
    packed_split: PackedCSRListwiseSplit,
    chunk_cands: int = 131_072,
) -> np.ndarray:
    """Predict flat `[C_tot]` float32 candidate scores across an entire CSR split."""
    was_training = model.training
    model.eval()
    total_cands = int(packed_split.x_std.shape[0])
    preds_flat = np.empty((total_cands,), dtype=np.float32)
    for start in range(0, total_cands, chunk_cands):
        end = min(total_cands, start + chunk_cands)
        lg, _ = model(packed_split.x_std[start:end], packed_split.bp[start:end])
        preds_flat[start:end] = lg.detach().float().cpu().numpy()
    if was_training:
        model.train()
    return preds_flat


def train_and_select_dcn_v2_parity(
    packed_train: PackedCSRListwiseSplit,
    packed_dev: PackedCSRListwiseSplit,
    dev_split: V12ParitySplit,
    seed: int,
    variant: str = "raw660_crossmix_parallel",
    structured_dim: int = STRUCTURED_DIM,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    hn_weight: float = 0.0,
    l2_delta_weight: float = 1e-4,
    max_steps_per_epoch: int | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train DCN-v2 with AdamW + cosine LR, selecting best checkpoint strictly by `dev5000` ALL MRR."""
    base_seed = 8700 + int(seed)
    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    random.seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = packed_train.device
    eff_struct = min(int(structured_dim), packed_train.in_features)
    model = DCNv2ParityRanker(
        in_features=packed_train.in_features,
        structured_dim=eff_struct,
        variant=variant,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_train = packed_train.n_sessions
    full_steps_per_epoch = math.ceil(n_train / batch_size)
    steps_per_epoch = (
        min(full_steps_per_epoch, int(max_steps_per_epoch))
        if max_steps_per_epoch is not None
        else full_steps_per_epoch
    )
    total_steps = max(1, steps_per_epoch * epochs)

    best_dev_mrr_exact = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    best_dev_summary: dict[str, Any] | None = None
    best_tie_info: dict[str, Any] | None = None
    epoch_history: list[dict[str, Any]] = []

    t0 = time.time()
    step = 0
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        order = list(range(n_train))
        random.Random(base_seed * 31 + ep).shuffle(order)
        order_t = torch.tensor(order, dtype=torch.long, device=device)

        running_loss = 0.0
        n_batches = 0
        for b_start in range(0, n_train, batch_size):
            if max_steps_per_epoch is not None and n_batches >= max_steps_per_epoch:
                break
            b_sids = order_t[b_start : min(n_train, b_start + batch_size)]
            x_flat, bp_flat, valid_mask, lens, golds = packed_train.gather_padded_batch(b_sids)
            optimizer.zero_grad(set_to_none=True)
            logits_flat, delta_flat = model(x_flat, bp_flat)
            loss = masked_listwise_ce_loss(
                logits_flat=logits_flat,
                delta_flat=delta_flat,
                valid_mask=valid_mask,
                lengths=lens,
                gold_idx=golds,
                hn_weight=hn_weight,
                l2_delta_weight=l2_delta_weight,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prog = step / float(total_steps)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.step()
            step += 1
            running_loss += float(loss.item())
            n_batches += 1

        dev_flat = predict_dcn_v2_flat_scores(model, packed_dev)
        dev_summary, _, tie_info = evaluate_flat_scores_on_split(
            session_ids=dev_split.session_ids,
            user_keys=dev_split.user_keys,
            cls_list=dev_split.cls_list,
            trap=dev_split.trap,
            cand_indptr=dev_split.cand_indptr,
            gold_idx=dev_split.gold_idx,
            mp_rk=dev_split.mp_rk,
            pb_rk=dev_split.pb_rk,
            flat_scores=dev_flat,
            compute_ci=False,
        )
        mrr_ex = float(dev_summary["ALL"]["mrr_exact"])
        ep_rec = dict(
            epoch=ep,
            train_loss=round(running_loss / max(1, n_batches), 5),
            dev5000_all_mrr=float(dev_summary["ALL"]["mrr"]),
            dev5000_all_mrr_exact=mrr_ex,
            dev5000_all_ndcg10=float(dev_summary["ALL"]["ndcg10"]),
            dev5000_trap_mrr=float(dev_summary["TRAP"]["mrr"]),
            dev5000_non_trap_mrr=float(dev_summary["NON_TRAP"]["mrr"]),
            dev5000_ties=int(tie_info["n_ties"]),
            sec=round(time.time() - t_ep, 2),
        )
        epoch_history.append(ep_rec)
        is_best = mrr_ex > best_dev_mrr_exact
        if is_best:
            best_dev_mrr_exact = mrr_ex
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_dev_summary = dev_summary
            best_tie_info = tie_info

        if ep in (1, 2, 3, 5, 8, 12, 15, epochs) or is_best:
            log_fn(
                f"  [DCN-v2 {variant} s{seed}] ep={ep:02d}/{epochs} "
                f"loss={ep_rec['train_loss']:.4f} dev5000_ALL={ep_rec['dev5000_all_mrr']:.4f} ({mrr_ex:.6f}) "
                f"NDCG10={ep_rec['dev5000_all_ndcg10']:.4f} TRAP={ep_rec['dev5000_trap_mrr']:.4f} "
                f"{'*BEST*' if is_best else ''} ({ep_rec['sec']:.1f}s)"
            )

    assert best_state is not None and best_dev_summary is not None and best_tie_info is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    final_dev_flat = predict_dcn_v2_flat_scores(model, packed_dev)
    return dict(
        model=model,
        best_state=best_state,
        best_epoch=best_epoch,
        best_dev5000_mrr=float(best_dev_summary["ALL"]["mrr"]),
        best_dev5000_mrr_exact=best_dev_mrr_exact,
        best_dev5000_summary=best_dev_summary,
        best_dev5000_tie_audit=best_tie_info,
        dev_flat_scores=final_dev_flat,
        epoch_history=epoch_history,
        n_params=n_params,
        train_wall_sec=round(time.time() - t0, 2),
        random_seed_used=base_seed,
    )
