"""Canonical DCN-v2 (Wang et al., WWW 2021) for listwise candidate reranking on 37-dim causal features.

Implements:
- Full-rank CrossNetV2 (WWW'21 Eq. 2): x_{l+1} = x_0 * (W_l x_l + b_l) + x_l
- Mixture of Low-Rank Cross Experts CrossNetMix (WWW'21 Eq. 4):
    E_{l,k}(x_l) = x_0 * (U_{l,k} tanh(C_{l,k} tanh(V_{l,k}^T x_l)) + b_{l,k}),
    x_{l+1} = sum_{k=1}^K G_{l,k}(x_l) E_{l,k}(x_l) + x_l
- Parallel Deep MLP ([256, 256, 128], LayerNorm, GELU, dropout=0.1)
- Both raw-37d parallel DCN-v2 (`raw37_parallel`) and projected-128d + raw-37d dual-cross DCN-v2
  (`proj128_dual_cross`) compared strictly on dev5000.
- Vectorized ragged-to-padded GPU Listwise Cross-Entropy training over uncapped session candidate lists.
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from whh.baselines.tabular.features import get_row_x37, standardize_37
from whh.baselines.tabular.metrics import evaluate_scores_on_rows


class CrossNetV2(nn.Module):
    """Full-rank DCN-v2 Cross Network (Wang et al., WWW 2021, Eq. 2)."""

    def __init__(self, in_features: int, num_layers: int = 4) -> None:
        super().__init__()
        if in_features <= 0 or num_layers <= 0:
            raise ValueError("in_features and num_layers must be positive")
        self.in_features = in_features
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            [nn.Linear(in_features, in_features, bias=True) for _ in range(num_layers)]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.layers:
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        xl = x0
        for layer in self.layers:
            xl = x0 * layer(xl) + xl
        return xl


class CrossNetMix(nn.Module):
    """Mixture of Low-Rank Cross Experts (Wang et al., WWW 2021, Eq. 4)."""

    def __init__(
        self,
        in_features: int,
        num_layers: int = 4,
        num_experts: int = 4,
        low_rank: int = 32,
    ) -> None:
        super().__init__()
        if in_features <= 0 or num_layers <= 0 or num_experts <= 0 or low_rank <= 0:
            raise ValueError("All CrossNetMix dimensions must be positive")
        self.in_features = in_features
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.low_rank = low_rank

        self.V = nn.ParameterList(
            [nn.Parameter(torch.empty(num_experts, in_features, low_rank)) for _ in range(num_layers)]
        )
        self.C = nn.ParameterList(
            [nn.Parameter(torch.empty(num_experts, low_rank, low_rank)) for _ in range(num_layers)]
        )
        self.U = nn.ParameterList(
            [nn.Parameter(torch.empty(num_experts, in_features, low_rank)) for _ in range(num_layers)]
        )
        self.bias = nn.ParameterList(
            [nn.Parameter(torch.zeros(num_experts, in_features)) for _ in range(num_layers)]
        )
        self.gates = nn.ModuleList(
            [nn.Linear(in_features, num_experts, bias=True) for _ in range(num_layers)]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for l in range(self.num_layers):
            for k in range(self.num_experts):
                nn.init.xavier_uniform_(self.V[l][k])
                nn.init.xavier_uniform_(self.C[l][k])
                nn.init.normal_(self.U[l][k], mean=0.0, std=0.02)
            nn.init.zeros_(self.bias[l])
            nn.init.xavier_uniform_(self.gates[l].weight)
            nn.init.zeros_(self.gates[l].bias)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        xl = x0
        for l in range(self.num_layers):
            v_proj = torch.tanh(torch.einsum("nd,kdr->nkr", xl, self.V[l]))
            c_proj = torch.tanh(torch.einsum("nkr,krs->nks", v_proj, self.C[l]))
            u_proj = torch.einsum("nks,kds->nkd", c_proj, self.U[l]) + self.bias[l].unsqueeze(0)
            expert_cross = x0.unsqueeze(1) * u_proj
            gate_w = torch.softmax(self.gates[l](xl), dim=-1).unsqueeze(-1)
            xl = (gate_w * expert_cross).sum(dim=1) + xl
        return xl


class DeepMLP(nn.Module):
    """Parallel Deep Network ([256, 256, 128], LayerNorm, GELU, Dropout)."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] = (256, 256, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        prev_d = in_features
        for d in hidden_dims:
            blocks.extend(
                [
                    nn.Linear(prev_d, d),
                    nn.LayerNorm(d),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_d = d
        self.net = nn.Sequential(*blocks)
        self.out_features = prev_d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NumericalFeatureProjector(nn.Module):
    """Per-feature piecewise/nonlinear numerical embedding + LayerNorm projection (d_in -> d_proj)."""

    def __init__(self, in_features: int = 37, num_channels: int = 8, proj_dim: int = 128) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_channels = num_channels
        self.proj_dim = proj_dim
        self.num_w = nn.Parameter(torch.randn(in_features, num_channels) * 0.5)
        self.num_b = nn.Parameter(torch.zeros(in_features, num_channels))
        self.proj = nn.Linear(in_features * num_channels, proj_dim)
        self.skip = nn.Linear(in_features, proj_dim)
        self.norm = nn.LayerNorm(proj_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, d_in) -> (N, d_in, C) -> (N, d_in * C)
        emb = F.gelu(x.unsqueeze(-1) * self.num_w.unsqueeze(0) + self.num_b.unsqueeze(0))
        flat = emb.reshape(x.shape[0], self.in_features * self.num_channels)
        return self.norm(self.proj(flat) + self.skip(x))


class DCNv2Ranker(nn.Module):
    """Parallel DCN-v2 candidate scorer supporting raw-37d and projected-128d dual-cross variants."""

    def __init__(
        self,
        in_features: int = 37,
        variant: str = "proj128_dual_cross",
        num_cross_layers: int = 4,
        proj_dim: int = 128,
        num_experts: int = 4,
        low_rank: int = 32,
        mlp_dims: tuple[int, ...] = (256, 256, 128),
        dropout: float = 0.1,
        clamp_std: float | None = 8.0,
    ) -> None:
        super().__init__()
        if variant not in ("raw37_parallel", "proj128_dual_cross"):
            raise ValueError(f"Unknown DCNv2Ranker variant: {variant!r}")
        self.in_features = in_features
        self.variant = variant
        self.clamp_std = clamp_std

        self.alpha_base = nn.Parameter(torch.tensor(1.0))
        self.cross_raw = CrossNetV2(in_features, num_layers=num_cross_layers)
        self.cross_raw_norm = nn.LayerNorm(in_features)
        self.direct = nn.Linear(in_features, 1)

        if variant == "raw37_parallel":
            self.projector = None
            self.cross_mix = None
            self.cross_mix_norm = None
            self.deep = DeepMLP(in_features, hidden_dims=mlp_dims, dropout=dropout)
            head_in = in_features + self.deep.out_features
        else:
            self.projector = NumericalFeatureProjector(
                in_features=in_features, num_channels=8, proj_dim=proj_dim
            )
            self.cross_mix = CrossNetMix(
                in_features=proj_dim,
                num_layers=num_cross_layers,
                num_experts=num_experts,
                low_rank=low_rank,
            )
            self.cross_mix_norm = nn.LayerNorm(proj_dim)
            self.deep = DeepMLP(in_features + proj_dim, hidden_dims=mlp_dims, dropout=dropout)
            head_in = in_features + proj_dim + self.deep.out_features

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
        c_raw = self.cross_raw_norm(self.cross_raw(x_safe))

        if self.variant == "raw37_parallel":
            h_deep = self.deep(x_safe)
            feat_cat = torch.cat([c_raw, h_deep], dim=-1)
        else:
            assert self.projector is not None and self.cross_mix is not None and self.cross_mix_norm is not None
            u0 = self.projector(x_safe)
            c_mix = self.cross_mix_norm(self.cross_mix(u0))
            h_deep = self.deep(torch.cat([x_safe, u0], dim=-1))
            feat_cat = torch.cat([c_raw, c_mix, h_deep], dim=-1)

        delta = self.head(feat_cat).squeeze(-1) + self.direct(x_safe).squeeze(-1)
        if base_prior is not None:
            logits = self.alpha_base * base_prior + delta
        else:
            logits = delta
        return logits, delta


class PackedListwiseSplit:
    """Contiguous tensor pack of standardized 37-dim session candidate lists for fast GPU training/eval."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        mean_37: np.ndarray,
        std_37: np.ndarray,
        device: str | torch.device = "cpu",
    ) -> None:
        self.n_sessions = len(rows)
        self.device = torch.device(device)
        lengths_np = np.array([get_row_x37(r).shape[0] for r in rows], dtype=np.int64)
        offsets_np = np.zeros(len(rows), dtype=np.int64)
        if len(rows) > 1:
            offsets_np[1:] = np.cumsum(lengths_np[:-1])
        golds_np = np.array([int(r["gold_idx"]) for r in rows], dtype=np.int64)

        total_cands = int(lengths_np.sum())
        x_flat = np.empty((total_cands, 37), dtype=np.float32)
        bp_flat = np.empty((total_cands,), dtype=np.float32)
        cursor = 0
        for r in rows:
            x_raw = get_row_x37(r)
            n_c = x_raw.shape[0]
            x_flat[cursor : cursor + n_c] = standardize_37(x_raw, mean_37, std_37)
            bp_flat[cursor : cursor + n_c] = np.asarray(r["base_prior"], dtype=np.float32)
            cursor += n_c

        self.x_std = torch.from_numpy(x_flat).to(self.device)
        self.bp = torch.from_numpy(bp_flat).to(self.device)
        self.offsets = torch.from_numpy(offsets_np).to(self.device)
        self.lengths = torch.from_numpy(lengths_np).to(self.device)
        self.gold_idx = torch.from_numpy(golds_np).to(self.device)
        self.lengths_cpu = lengths_np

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


def masked_listwise_ce_loss(
    logits_flat: torch.Tensor,
    delta_flat: torch.Tensor,
    valid_mask: torch.Tensor,
    lengths: torch.Tensor,
    gold_idx: torch.Tensor,
    hn_weight: float = 0.0,
    hn_margin: float = 0.4,
    l2_delta_weight: float = 1e-4,
    pad_fill: float = -1e9,
) -> torch.Tensor:
    """Exact masked Listwise Cross-Entropy (+ optional hard-negative margin & delta L2)."""
    bsz, max_len = valid_mask.shape
    logits_padded = torch.full((bsz, max_len), pad_fill, dtype=logits_flat.dtype, device=logits_flat.device)
    logits_padded[valid_mask] = logits_flat
    ce_loss = F.cross_entropy(logits_padded, gold_idx, reduction="mean")

    total_loss = ce_loss
    if hn_weight > 0.0 and max_len > 1:
        gold_logit = logits_padded.gather(1, gold_idx.unsqueeze(1))
        neg_logits = logits_padded.clone()
        neg_logits.scatter_(1, gold_idx.unsqueeze(1), pad_fill)
        k_max = min(3, max_len - 1)
        topk_vals = torch.topk(neg_logits, k=k_max, dim=1).values
        n_negs = (lengths - 1).clamp(min=0)
        k_used = n_negs.clamp(max=k_max)
        k_mask = torch.arange(k_max, device=logits_flat.device).unsqueeze(0) < k_used.unsqueeze(1)
        margins = F.softplus(hn_margin - (gold_logit - topk_vals)) * k_mask.to(logits_padded.dtype)
        per_sess_hn = torch.where(
            k_used > 0,
            margins.sum(dim=1) / k_used.clamp(min=1).to(logits_flat.dtype),
            torch.zeros(bsz, dtype=logits_flat.dtype, device=logits_flat.device),
        )
        total_loss = total_loss + hn_weight * per_sess_hn.mean()

    if l2_delta_weight > 0.0:
        # Mean delta^2 per session (matching per-session dl.square().mean() averaged across batch)
        delta_padded_sq = torch.zeros((bsz, max_len), dtype=delta_flat.dtype, device=delta_flat.device)
        delta_padded_sq[valid_mask] = delta_flat.square()
        per_sess_l2 = delta_padded_sq.sum(dim=1) / lengths.clamp(min=1).to(delta_flat.dtype)
        total_loss = total_loss + l2_delta_weight * per_sess_l2.mean()

    return total_loss


@torch.inference_mode()
def predict_dcn_v2_scores(
    model: DCNv2Ranker,
    packed_split: PackedListwiseSplit,
    chunk_cands: int = 262144,
) -> list[np.ndarray]:
    """Predict per-session float32 candidate score arrays across an entire split."""
    was_training = model.training
    model.eval()
    total_cands = packed_split.x_std.shape[0]
    preds_flat = np.empty((total_cands,), dtype=np.float32)
    for start in range(0, total_cands, chunk_cands):
        end = min(total_cands, start + chunk_cands)
        lg, _ = model(packed_split.x_std[start:end], packed_split.bp[start:end])
        preds_flat[start:end] = lg.detach().float().cpu().numpy()
    if was_training:
        model.train()
    split_pts = np.cumsum(packed_split.lengths_cpu[:-1])
    return [np.asarray(arr, dtype=np.float32) for arr in np.split(preds_flat, split_pts)]


def train_and_select_dcn_v2(
    packed_train: PackedListwiseSplit,
    packed_dev: PackedListwiseSplit,
    dev_rows: list[dict[str, Any]],
    seed: int,
    variant: str = "proj128_dual_cross",
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    hn_weight: float = 0.0,
    l2_delta_weight: float = 1e-4,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train DCN-v2 with AdamW + cosine LR for `epochs`, selecting best checkpoint strictly by dev5000 ALL MRR."""
    base_seed = 8700 + int(seed)
    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    random.seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)

    device = packed_train.device
    model = DCNv2Ranker(in_features=37, variant=variant).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_train = packed_train.n_sessions
    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = max(1, steps_per_epoch * epochs)

    best_dev_mrr = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    best_dev_summary: dict[str, Any] | None = None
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

        dev_scores = predict_dcn_v2_scores(model, packed_dev)
        dev_summary, _, n_ties = evaluate_scores_on_rows(dev_rows, dev_scores, compute_ci=False)
        dev_mrr = float(dev_summary["ALL"]["mrr"])
        ep_rec = dict(
            epoch=ep,
            train_loss=round(running_loss / max(1, n_batches), 5),
            dev5000_all_mrr=dev_mrr,
            dev5000_all_ndcg10=float(dev_summary["ALL"]["ndcg10"]),
            dev5000_trap_mrr=float(dev_summary["TRAP"]["mrr"]),
            dev5000_ties=n_ties,
            sec=round(time.time() - t_ep, 2),
        )
        epoch_history.append(ep_rec)
        if dev_mrr > best_dev_mrr:
            best_dev_mrr = dev_mrr
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_dev_summary = dev_summary

        if ep in (1, 2, 3, 5, 8, 12, 15, epochs) or ep == best_epoch:
            log_fn(
                f"  [DCN-v2 {variant} hn={hn_weight} s{seed}] ep={ep:02d}/{epochs} "
                f"loss={ep_rec['train_loss']:.4f} dev5000_ALL={dev_mrr:.4f} "
                f"NDCG10={ep_rec['dev5000_all_ndcg10']:.4f} TRAP={ep_rec['dev5000_trap_mrr']:.4f} "
                f"({ep_rec['sec']:.1f}s)"
            )

    assert best_state is not None and best_dev_summary is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    final_dev_scores = predict_dcn_v2_scores(model, packed_dev)
    return dict(
        model=model,
        best_state=best_state,
        best_epoch=best_epoch,
        best_dev5000_mrr=best_dev_mrr,
        best_dev5000_summary=best_dev_summary,
        dev_scores=final_dev_scores,
        epoch_history=epoch_history,
        n_params=n_params,
        train_wall_sec=round(time.time() - t0, 2),
        random_seed_used=base_seed,
    )
