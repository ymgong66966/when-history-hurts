"""Purchase-protocol DIN (Zhou et al., KDD 2018) and SIM (Pi et al., CIKM 2020) — zero `product_key`.

Implements:
  - `Dice`: KDD 2018 Data Adaptive Activation Function with BatchNorm1d running
    statistics (strictly batch-invariant during `model.eval()`).
  - `DINActivationUnit` & `DINReranker`: KDD 2018 Eq. 3 local activation unit over
    `[e_h, e_c, e_h - e_c, e_h * e_c]` with Dice MLP, zero-masked padding, NO
    softmax normalization (intensity-preserving sum pooling `u(c) = sum_t w_t e_{h_t}`),
    and 3-layer Dice `[256, 128, 1]` scoring tower.
  - `gsu_retrieve_batch`, `ExactSearchUnit`, & `SIMReranker`: CIKM 2020 two-stage
    Search-based Interest Model over uncapped `< T` `user_events` (strictly `item_key` +
    `category_key`, zero `product_key` anywhere):
      * Stage 1 (GSU): GSU-Hard (`K_gsu=50` most recent `category_key` or exact `item_key`
        matches) + GSU-Soft (`K_soft=32` cosine semantic fallback/hybrid across all `< T`
        events), merged and sorted strictly chronologically with zero 50/200 pre-truncation.
      * Stage 2 (ESU): time-interval (`bucketed log1p(T - t_h)`) + behavior-type
        (`click` vs `purchase`) + GSU-source enrichment + 4-head target-candidate
        cross-attention (`query = [e_c, e_q]`, `keys/values = B_c`) -> `u_long(c)`.
      * Short-term branch: DIN attentive pooling over `K_short=20` most recent `< T`
        events regardless of category -> `u_short(c)`.
      * Scoring tower: 3-layer Dice `[256, 128, 1]` MLP -> candidate logit `z_c`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import BASE_PRIOR_COL, CAUSAL_FEAT_DIM

N_TIME_BUCKETS = 64


def bucket_time_delta(delta_t: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Maps non-negative `T - t_h` into `1..N_TIME_BUCKETS` (`0` reserved for padding)."""
    clamped = delta_t.clamp(min=0).float()
    b = torch.floor(torch.log1p(clamped) * 4.0).long() + 1
    b = b.clamp(min=1, max=N_TIME_BUCKETS)
    return torch.where(valid_mask, b, torch.zeros_like(b))


class Dice(nn.Module):
    """Data Adaptive Activation Function (Zhou et al., KDD 2018, Section 3.3)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.bn = nn.BatchNorm1d(dim, affine=False, eps=eps)
        self.alpha = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, self.dim)
        flat_f = flat.float()
        if self.training and flat_f.shape[0] <= 1:
            normed = torch.zeros_like(flat_f)
        else:
            normed = self.bn(flat_f)
        p = torch.sigmoid(normed).to(flat.dtype)
        alpha = self.alpha.to(flat.dtype)
        out = p * flat + (1.0 - p) * alpha * flat
        return out.reshape(orig_shape)


def build_dice_mlp(in_dim: int, hidden_dims: tuple[int, ...], dropout: float = 0.1) -> nn.Sequential:
    """Builds a Dice MLP ending in a scalar linear logit head."""
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(Dice(h))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


class ItemQueryBackbone(nn.Module):
    """Shared candidate/history item and search query encoder (`D = 128`).

    Combines strictly train-fitted (`< 1,546,477`) 128d `w2v` title/query embeddings with
    learned `category_key`, `brand_name`, and `behavior_type` (`click=1`, `purchase=2`,
    `target_candidate=3`, `pad=0`) embeddings.
    """

    def __init__(self, n_cats: int, n_brands: int, w2v_dim: int = 128, d_model: int = 128) -> None:
        super().__init__()
        if d_model != 128:
            raise ValueError("ItemQueryBackbone uses d_model=128 (64 title + 32 cat + 16 brand + 16 type)")
        self.d_model = d_model
        self.title_proj = nn.Sequential(nn.Linear(w2v_dim, 64), nn.LayerNorm(64))
        self.cat_emb = nn.Embedding(max(2, n_cats), 32, padding_idx=0)
        self.brand_emb = nn.Embedding(max(2, n_brands), 16, padding_idx=0)
        self.beh_emb = nn.Embedding(4, 16, padding_idx=0)
        self.item_norm = nn.LayerNorm(128)
        self.query_proj = nn.Sequential(nn.Linear(w2v_dim, 128), nn.LayerNorm(128))

    def encode_items(
        self,
        w2v_vecs: torch.Tensor,
        cat_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        beh_ids: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_repr = self.title_proj(w2v_vecs)
        c_repr = self.cat_emb(cat_ids)
        b_repr = self.brand_emb(brand_ids)
        ty_repr = self.beh_emb(beh_ids)
        out = self.item_norm(torch.cat([t_repr, c_repr, b_repr, ty_repr], dim=-1))
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(out.dtype)
        return out

    def encode_query(self, query_w2v: torch.Tensor) -> torch.Tensor:
        return self.query_proj(query_w2v)


class DINActivationUnit(nn.Module):
    """DIN Local Activation Unit (Zhou et al., KDD 2018, Eq. 3).

    Computes `[e_h, e_c, e_h - e_c, e_h * e_c] -> Dice MLP -> w_t`, masks padding
    positions strictly to `0.0`, and applies unnormalized sum pooling
    `u(c) = sum_{t=1}^K w_t e_{h_t}` (NO softmax over `t`).
    """

    def __init__(self, dim: int = 128, hidden: tuple[int, int] = (80, 40)) -> None:
        super().__init__()
        h1, h2 = hidden
        self.dim = dim
        self.fc1 = nn.Linear(4 * dim, h1)
        self.dice1 = Dice(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.dice2 = Dice(h2)
        self.fc3 = nn.Linear(h2, 1)

    def forward(
        self,
        e_h: torch.Tensor,
        e_c: torch.Tensor,
        hist_mask: torch.Tensor,
        use_fast_decomp: bool = True,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """`e_h`: `[B, K, D]`, `e_c`: `[B, M, D]`, `hist_mask`: `[B, K]` bool."""
        bsz, k_len, _ = e_h.shape
        m_len = e_c.shape[1]
        if k_len == 0:
            zeros = torch.zeros_like(e_c)
            if return_weights:
                return zeros, e_c.new_zeros((bsz, m_len, 0))
            return zeros

        if use_fast_decomp:
            w_h, w_c, w_diff, w_hadamard = self.fc1.weight.chunk(4, dim=1)
            part_h = F.linear(e_h, w_h + w_diff, self.fc1.bias).unsqueeze(1)
            part_c = F.linear(e_c, w_c - w_diff, None).unsqueeze(2)
            part_p = F.linear(e_h.unsqueeze(1) * e_c.unsqueeze(2), w_hadamard, None)
            z1 = part_h + part_c + part_p
        else:
            eh_exp = e_h.unsqueeze(1).expand(bsz, m_len, k_len, self.dim)
            ec_exp = e_c.unsqueeze(2).expand(bsz, m_len, k_len, self.dim)
            cat_in = torch.cat([eh_exp, ec_exp, eh_exp - ec_exp, eh_exp * ec_exp], dim=-1)
            z1 = self.fc1(cat_in)

        a1 = self.dice1(z1)
        a2 = self.dice2(self.fc2(a1))
        w = self.fc3(a2).squeeze(-1)  # [B, M, K]
        w = w.masked_fill(~hist_mask.unsqueeze(1), 0.0)
        u_c = torch.einsum("bmk,bkd->bmd", w, e_h)
        if return_weights:
            return u_c, w
        return u_c


class DINReranker(nn.Module):
    """Purchase-Protocol DIN (Zhou et al., KDD 2018) with `K=50` history and
    `[256, 128, 1]` Dice scoring tower.
    """

    def __init__(
        self,
        n_cats: int,
        n_brands: int,
        feat_dim: int = CAUSAL_FEAT_DIM,
        d_model: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = ItemQueryBackbone(n_cats=n_cats, n_brands=n_brands, d_model=d_model)
        self.activation = DINActivationUnit(dim=d_model, hidden=(80, 40))
        tower_in = d_model * 4 + 2 + feat_dim
        self.tower = build_dice_mlp(tower_in, hidden_dims=(256, 128), dropout=dropout)
        self.alpha_base = nn.Parameter(torch.tensor(0.5))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        cand_mask = batch["cand_mask"]  # [B, M] bool
        hist_mask = batch["hist_mask"]  # [B, K] bool

        target_beh = torch.where(
            cand_mask,
            torch.full_like(batch["cand_cat"], 3),
            torch.zeros_like(batch["cand_cat"]),
        )
        e_c = self.backbone.encode_items(
            batch["cand_w2v"],
            batch["cand_cat"],
            batch["cand_brand"],
            target_beh,
            valid_mask=cand_mask,
        )
        e_h = self.backbone.encode_items(
            batch["hist_w2v"],
            batch["hist_cat"],
            batch["hist_brand"],
            batch["hist_type"],
            valid_mask=hist_mask,
        )
        e_q = self.backbone.encode_query(batch["query_w2v"])

        u_c = self.activation(e_h, e_c, hist_mask)
        e_q_exp = e_q.unsqueeze(1).expand_as(e_c)
        cos_eq_ec = F.cosine_similarity(e_q_exp, e_c, dim=-1, eps=1e-6).unsqueeze(-1)
        raw_cos = (batch["query_w2v_norm"].unsqueeze(1) * batch["cand_w2v_norm"]).sum(dim=-1, keepdim=True)

        feats = batch["cand_feats"]
        tower_x = torch.cat([u_c, e_c, e_q_exp, e_q_exp * e_c, cos_eq_ec, raw_cos, feats], dim=-1)
        logits = self.tower(tower_x).squeeze(-1) + self.alpha_base * feats[:, :, BASE_PRIOR_COL]
        return logits


@torch.no_grad()
def gsu_hard_for_category(
    hist_cats: torch.Tensor,
    hist_items: torch.Tensor,
    target_cat: int,
    target_item: int = 0,
    k_gsu: int = 50,
) -> torch.Tensor:
    """Helper exposing SIM GSU-Hard single `(user, <T, category_key / item_key)` retrieval
    (strictly `category_key` and raw stable `item_key`, zero `product_key`):
    returns chronological 1-D indices of up to `k_gsu` most recent matching events.
    """
    cat_hit = (hist_cats == target_cat) if target_cat >= 2 else torch.zeros_like(hist_cats, dtype=torch.bool)
    item_hit = (hist_items == target_item) if target_item >= 1 else torch.zeros_like(hist_items, dtype=torch.bool)
    idx = torch.nonzero(cat_hit | item_hit, as_tuple=False).squeeze(-1)
    if idx.numel() > k_gsu:
        idx = idx[-k_gsu:]
    return idx


@torch.no_grad()
def gsu_retrieve_batch(
    cand_cat: torch.Tensor,        # [B, M] long
    cand_item: torch.Tensor,       # [B, M] long (compact `item_key` ID 1..M, zero `product_key`!)
    cand_w2v_norm: torch.Tensor,   # [B, M, 128] float
    cand_mask: torch.Tensor,       # [B, M] bool
    sess_time: torch.Tensor,       # [B] long
    full_hist_item: torch.Tensor,  # [B, L] long (UNCAPPED < T history `item_key` IDs!)
    full_hist_cat: torch.Tensor,   # [B, L] long
    full_hist_type: torch.Tensor,  # [B, L] long (1=click, 2=purchase)
    full_hist_time: torch.Tensor,  # [B, L] long
    full_hist_w2v_norm: torch.Tensor,  # [B, L, 128] float
    full_hist_mask: torch.Tensor,  # [B, L] bool
    k_gsu: int = 50,
    k_soft: int = 32,
) -> dict[str, torch.Tensor]:
    """Vectorized Stage-1 GSU (Hard Category/Item + Soft Cosine Hybrid) over
    uncapped `< T` user history (`L` uncapped; zero 50- or 200-event pre-truncation,
    and zero `product_key` usage).

    For each candidate `c`:
      1. GSU-Hard: retrieves up to `k_gsu = 50` most recent `< T` events matching
         `category_key` (`>= 2`, excluding UNK=1/pad=0) or exact `item_key` (`>= 1`).
      2. GSU-Soft fallback/hybrid: fills remaining slots `< k_gsu` (up to `k_soft = 32`
         slots) with top cosine-similarity `< T` events across all categories.
      3. Sorts retrieved events strictly chronologically (`pos_1 < pos_2 < ... < L`),
         preserving causal temporal order for Stage-2 ESU, and computes 8 uncapped
         `gsu_hit_stats` features across the full `< T` history.
    """
    bsz, m_len = cand_cat.shape
    l_len = full_hist_item.shape[1]
    dev = cand_cat.device

    if l_len == 0:
        z_i = torch.zeros((bsz, m_len, 0), dtype=torch.long, device=dev)
        z_b = torch.zeros((bsz, m_len, 0), dtype=torch.bool, device=dev)
        stats = torch.zeros((bsz, m_len, 8), dtype=torch.float32, device=dev)
        stats[:, :, 3] = 1.0
        return {
            "gsu_item": z_i,
            "gsu_type": z_i,
            "gsu_src": z_i,
            "gsu_time_bucket": z_i,
            "gsu_valid": z_b,
            "gsu_stats": stats,
        }

    k_eff = min(k_gsu, l_len)
    k_soft_eff = min(k_soft, l_len)

    out_item = torch.zeros((bsz, m_len, k_eff), dtype=torch.long, device=dev)
    out_type = torch.zeros((bsz, m_len, k_eff), dtype=torch.long, device=dev)
    out_src = torch.zeros((bsz, m_len, k_eff), dtype=torch.long, device=dev)
    out_tbk = torch.zeros((bsz, m_len, k_eff), dtype=torch.long, device=dev)
    out_val = torch.zeros((bsz, m_len, k_eff), dtype=torch.bool, device=dev)
    out_stats = torch.zeros((bsz, m_len, 8), dtype=torch.float32, device=dev)

    sub_b = max(1, min(bsz, max(1, (64 * 512) // max(1, l_len))))
    pos_idx = torch.arange(l_len, device=dev, dtype=torch.float32)

    for b0 in range(0, bsz, sub_b):
        b1 = min(bsz, b0 + sub_b)
        sb = b1 - b0

        c_cat = cand_cat[b0:b1]            # [sb, M]
        c_item = cand_item[b0:b1]          # [sb, M]
        c_wn = cand_w2v_norm[b0:b1].float()  # [sb, M, 128]
        c_mk = cand_mask[b0:b1]            # [sb, M]
        s_t = sess_time[b0:b1]             # [sb]

        h_item = full_hist_item[b0:b1]     # [sb, L]
        h_cat = full_hist_cat[b0:b1]       # [sb, L]
        h_type = full_hist_type[b0:b1]     # [sb, L]
        h_time = full_hist_time[b0:b1]     # [sb, L]
        h_wn = full_hist_w2v_norm[b0:b1].float()  # [sb, L, 128]
        h_mk = full_hist_mask[b0:b1]       # [sb, L]

        valid_3d = c_mk.unsqueeze(2) & h_mk.unsqueeze(1)  # [sb, M, L]

        cat_match = (c_cat.unsqueeze(2) == h_cat.unsqueeze(1)) & (c_cat.unsqueeze(2) >= 2) & valid_3d
        item_match = (c_item.unsqueeze(2) == h_item.unsqueeze(1)) & (c_item.unsqueeze(2) >= 1) & valid_3d
        is_hard = cat_match | item_match  # [sb, M, L]

        sim = torch.bmm(c_wn, h_wn.transpose(1, 2))  # [sb, M, L]

        # --- Uncapped GSU hit statistics across ALL L events (strictly category_key & item_key) ---
        is_buy_h = (h_type == 2).unsqueeze(1)
        n_cat_hits = cat_match.sum(dim=-1).float()
        n_item_hits = item_match.sum(dim=-1).float()
        n_hard_buy = (is_hard & is_buy_h).sum(dim=-1).float()

        any_hard = is_hard.any(dim=-1)
        last_hard_time = torch.where(is_hard, h_time.unsqueeze(1), torch.zeros_like(h_time).unsqueeze(1)).amax(dim=-1)
        hard_dt = (s_t.unsqueeze(1) - last_hard_time).clamp(min=0).float()
        min_hard_gap = torch.where(any_hard, torch.log1p(hard_dt) / 14.0, torch.ones_like(hard_dt))

        sim_valid = torch.where(valid_3d, sim, torch.full_like(sim, -2.0))
        any_hist = valid_3d.any(dim=-1)
        max_cos_all = torch.where(any_hist, sim_valid.amax(dim=-1).clamp(min=-1.0), torch.zeros_like(n_cat_hits))

        k5 = min(5, l_len)
        top5_vals = torch.topk(sim_valid, k=k5, dim=-1).values
        top5_valid = top5_vals > -1.5
        top5_sum = torch.where(top5_valid, top5_vals, torch.zeros_like(top5_vals)).sum(dim=-1)
        top5_cnt = top5_valid.sum(dim=-1).clamp(min=1).float()
        mean_top5_cos = torch.where(any_hist, top5_sum / top5_cnt, torch.zeros_like(n_cat_hits))

        valid_buy_3d = valid_3d & is_buy_h
        sim_buy = torch.where(valid_buy_3d, sim, torch.full_like(sim, -2.0))
        max_cos_buy = torch.where(
            valid_buy_3d.any(dim=-1), sim_buy.amax(dim=-1).clamp(min=-1.0), torch.zeros_like(n_cat_hits)
        )
        n_cos_gt05 = (valid_3d & (sim > 0.5)).sum(dim=-1).float()

        out_stats[b0:b1] = torch.stack(
            [
                torch.log1p(n_cat_hits) / 4.0,
                torch.log1p(n_item_hits) / 3.0,
                torch.log1p(n_hard_buy) / 3.0,
                min_hard_gap,
                max_cos_all,
                mean_top5_cos,
                max_cos_buy,
                torch.log1p(n_cos_gt05) / 4.0,
            ],
            dim=-1,
        )

        # --- Hybrid GSU-Hard (up to k_eff most recent) + GSU-Soft (up to k_soft_eff top cosine) ---
        recency_tie = (pos_idx / float(max(1, l_len))) * 1e-4
        soft_only_mask = valid_3d & (~is_hard)
        soft_rank_score = torch.where(
            soft_only_mask,
            sim + recency_tie.view(1, 1, l_len),
            torch.full_like(sim, -1e9),
        )
        top_soft_idx = torch.topk(soft_rank_score, k=k_soft_eff, dim=-1).indices
        in_top_soft = torch.zeros_like(valid_3d)
        in_top_soft.scatter_(2, top_soft_idx, True)
        in_top_soft = in_top_soft & soft_only_mask

        comp_score = torch.full_like(sim, -1e9)
        hard_score = 2000.0 + (pos_idx / float(max(1, l_len))).view(1, 1, l_len)
        comp_score = torch.where(in_top_soft, 100.0 + sim + recency_tie.view(1, 1, l_len), comp_score)
        comp_score = torch.where(is_hard, hard_score, comp_score)

        top_vals, top_idx = torch.topk(comp_score, k=k_eff, dim=-1)
        sel_valid = top_vals > -1e8

        sentinel_idx = torch.where(sel_valid, top_idx, torch.full_like(top_idx, l_len))
        chron_idx, _ = torch.sort(sentinel_idx, dim=-1)
        chron_valid = chron_idx < l_len
        safe_idx = chron_idx.clamp(max=l_len - 1)

        h_item_exp = h_item.unsqueeze(1).expand(sb, m_len, l_len)
        h_type_exp = h_type.unsqueeze(1).expand(sb, m_len, l_len)
        h_time_exp = h_time.unsqueeze(1).expand(sb, m_len, l_len)

        g_item = torch.gather(h_item_exp, 2, safe_idx)
        g_type = torch.gather(h_type_exp, 2, safe_idx)
        g_time = torch.gather(h_time_exp, 2, safe_idx)
        g_ishard = torch.gather(is_hard, 2, safe_idx)

        g_src = torch.where(chron_valid, torch.where(g_ishard, 1, 2), 0)
        g_item = torch.where(chron_valid, g_item, torch.zeros_like(g_item))
        g_type = torch.where(chron_valid, g_type, torch.zeros_like(g_type))
        g_tbk = bucket_time_delta(s_t.view(sb, 1, 1) - g_time, chron_valid)

        out_item[b0:b1] = g_item
        out_type[b0:b1] = g_type
        out_src[b0:b1] = g_src
        out_tbk[b0:b1] = g_tbk
        out_val[b0:b1] = chron_valid

    return {
        "gsu_item": out_item,
        "gsu_type": out_type,
        "gsu_src": out_src,
        "gsu_time_bucket": out_tbk,
        "gsu_valid": out_val,
        "gsu_stats": out_stats,
    }


class ExactSearchUnit(nn.Module):
    """SIM Stage 2 — Exact Search Unit (Pi et al., CIKM 2020)."""

    def __init__(self, d_model: int = 128, num_heads: int = 4) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.time_emb = nn.Embedding(N_TIME_BUCKETS + 1, 16, padding_idx=0)
        self.beh_emb = nn.Embedding(3, 16, padding_idx=0)
        self.src_emb = nn.Embedding(3, 8, padding_idx=0)
        self.event_proj = nn.Sequential(nn.Linear(d_model + 16 + 16 + 8, d_model), nn.LayerNorm(d_model))

        self.q_proj = nn.Linear(2 * d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))

    def forward(
        self,
        e_c: torch.Tensor,
        e_q_exp: torch.Tensor,
        gsu_e_h: torch.Tensor,
        gsu_time_bk: torch.Tensor,
        gsu_type: torch.Tensor,
        gsu_src: torch.Tensor,
        gsu_valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, m_len, k_len, _ = gsu_e_h.shape
        if k_len == 0:
            return torch.zeros_like(e_c)

        t_e = self.time_emb(gsu_time_bk)
        b_e = self.beh_emb(gsu_type.clamp(max=2))
        s_e = self.src_emb(gsu_src.clamp(max=2))
        enriched = self.event_proj(torch.cat([gsu_e_h, t_e, b_e, s_e], dim=-1))

        n_bm = bsz * m_len
        q = self.q_proj(torch.cat([e_c, e_q_exp], dim=-1)).reshape(n_bm, 1, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)

        kv_in = enriched.reshape(n_bm, k_len, self.d_model)
        k = self.k_proj(kv_in).reshape(n_bm, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(n_bm, k_len, self.num_heads, self.head_dim).transpose(1, 2)

        valid_flat = gsu_valid.reshape(n_bm, k_len)
        has_any = valid_flat.any(dim=-1)
        safe_valid = valid_flat.clone()
        safe_valid[~has_any, 0] = True

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_scores = attn_scores.float().masked_fill(~safe_valid[:, None, None, :], -1e9)
        attn_weights = torch.softmax(attn_scores, dim=-1).to(v.dtype)

        ctx = torch.matmul(attn_weights, v).squeeze(2).reshape(n_bm, self.d_model)
        ctx = ctx * has_any.unsqueeze(-1).to(ctx.dtype)
        u_long = self.out_proj(ctx).reshape(bsz, m_len, self.d_model)
        u_long = u_long * has_any.reshape(bsz, m_len, 1).to(u_long.dtype)
        return u_long


class SIMReranker(nn.Module):
    """Purchase-Protocol SIM (Pi et al., CIKM 2020) combining:
      - Stage 1 GSU (Hard Category/Item + Soft Cosine over uncapped `< T` history; zero `product_key`)
      - Stage 2 ESU (4-head Cross-Attention with time-interval & behavior embeddings) -> `u_long(c)`
      - Short-Term Branch (`K_short = 20` most recent `< T` DIN attention) -> `u_short(c)`
      - 3-layer Dice `[256, 128, 1]` scoring tower -> candidate logit `z_c`.
    """

    def __init__(
        self,
        n_cats: int,
        n_brands: int,
        feat_dim: int = CAUSAL_FEAT_DIM,
        d_model: int = 128,
        num_heads: int = 4,
        k_gsu: int = 50,
        k_soft: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.k_gsu = k_gsu
        self.k_soft = k_soft
        self.backbone = ItemQueryBackbone(n_cats=n_cats, n_brands=n_brands, d_model=d_model)
        self.esu = ExactSearchUnit(d_model=d_model, num_heads=num_heads)

        self.short_time_emb = nn.Embedding(N_TIME_BUCKETS + 1, 16, padding_idx=0)
        self.short_proj = nn.Sequential(nn.Linear(d_model + 16, d_model), nn.LayerNorm(d_model))
        self.short_din = DINActivationUnit(dim=d_model, hidden=(80, 40))

        tower_in = d_model * 5 + 2 + 8 + feat_dim
        self.tower = build_dice_mlp(tower_in, hidden_dims=(256, 128), dropout=dropout)
        self.alpha_base = nn.Parameter(torch.tensor(0.5))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        cand_mask = batch["cand_mask"]
        target_beh = torch.where(
            cand_mask,
            torch.full_like(batch["cand_cat"], 3),
            torch.zeros_like(batch["cand_cat"]),
        )
        e_c = self.backbone.encode_items(
            batch["cand_w2v"],
            batch["cand_cat"],
            batch["cand_brand"],
            target_beh,
            valid_mask=cand_mask,
        )
        e_q = self.backbone.encode_query(batch["query_w2v"])
        e_q_exp = e_q.unsqueeze(1).expand_as(e_c)

        if "gsu_valid" in batch:
            gsu_valid = batch["gsu_valid"]
            gsu_w2v = batch["gsu_w2v"]
            gsu_cat = batch["gsu_cat"]
            gsu_brand = batch["gsu_brand"]
            gsu_type = batch["gsu_type"]
            gsu_src = batch["gsu_src"]
            gsu_tbk = batch["gsu_time_bucket"]
            gsu_stats = batch["gsu_stats"]
        else:
            gsu_out = gsu_retrieve_batch(
                cand_cat=batch["cand_cat"],
                cand_item=batch["cand_item"],
                cand_w2v_norm=batch["cand_w2v_norm"],
                cand_mask=cand_mask,
                sess_time=batch["sess_time"],
                full_hist_item=batch["full_hist_item"],
                full_hist_cat=batch["full_hist_cat"],
                full_hist_type=batch["full_hist_type"],
                full_hist_time=batch["full_hist_time"],
                full_hist_w2v_norm=batch["full_hist_w2v_norm"],
                full_hist_mask=batch["full_hist_mask"],
                k_gsu=self.k_gsu,
                k_soft=self.k_soft,
            )
            gsu_item = gsu_out["gsu_item"]
            gsu_valid = gsu_out["gsu_valid"]
            gsu_type = gsu_out["gsu_type"]
            gsu_src = gsu_out["gsu_src"]
            gsu_tbk = gsu_out["gsu_time_bucket"]
            gsu_stats = gsu_out["gsu_stats"]
            item_w2v_table = batch["item_w2v_table"]
            item_cat_table = batch["item_cat_table"]
            item_brand_table = batch["item_brand_table"]
            gsu_w2v = item_w2v_table[gsu_item].to(e_c.dtype)
            gsu_cat = item_cat_table[gsu_item]
            gsu_brand = item_brand_table[gsu_item]

        if gsu_valid.shape[-1] > 0:
            gsu_e_h = self.backbone.encode_items(
                gsu_w2v, gsu_cat, gsu_brand, gsu_type, valid_mask=gsu_valid
            )
            u_long = self.esu(e_c, e_q_exp, gsu_e_h, gsu_tbk, gsu_type, gsu_src, gsu_valid)
        else:
            u_long = torch.zeros_like(e_c)

        short_mask = batch["short_mask"]
        if short_mask.shape[1] > 0:
            short_e_h = self.backbone.encode_items(
                batch["short_w2v"],
                batch["short_cat"],
                batch["short_brand"],
                batch["short_type"],
                valid_mask=short_mask,
            )
            short_te = self.short_time_emb(batch["short_time_bucket"])
            short_in = self.short_proj(torch.cat([short_e_h, short_te], dim=-1)) * short_mask.unsqueeze(-1).to(e_c.dtype)
            u_short = self.short_din(short_in, e_c, short_mask)
        else:
            u_short = torch.zeros_like(e_c)

        cos_eq_ec = F.cosine_similarity(e_q_exp, e_c, dim=-1, eps=1e-6).unsqueeze(-1)
        raw_cos = (batch["query_w2v_norm"].unsqueeze(1) * batch["cand_w2v_norm"]).sum(dim=-1, keepdim=True)
        feats = batch["cand_feats"]

        tower_x = torch.cat(
            [u_long, u_short, e_c, e_q_exp, e_q_exp * e_c, cos_eq_ec, raw_cos, gsu_stats.to(e_c.dtype), feats],
            dim=-1,
        )
        logits = self.tower(tower_x).squeeze(-1) + self.alpha_base * feats[:, :, BASE_PRIOR_COL]
        return logits


def compute_rerank_loss(
    logits: torch.Tensor,
    cand_mask: torch.Tensor,
    pos_mask: torch.Tensor,
    loss_type: str = "listwise_ce",
) -> torch.Tensor:
    """Computes either candidate-wise `BCEWithLogitsLoss` (`"bce"`) or session-wise
    multi-positive `Listwise Cross-Entropy` (`"listwise_ce"`) over exposed candidates.
    """
    logits_f = logits.float()
    if loss_type == "bce":
        valid_logits = logits_f[cand_mask]
        valid_targets = pos_mask[cand_mask].float()
        return F.binary_cross_entropy_with_logits(valid_logits, valid_targets)
    if loss_type == "listwise_ce":
        masked_logits = logits_f.masked_fill(~cand_mask, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        pos_f = (pos_mask & cand_mask).float()
        denom = pos_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        target_dist = pos_f / denom
        return -(log_probs * target_dist).sum(dim=-1).mean()
    raise ValueError(f"Unsupported loss_type={loss_type!r}; expected 'bce' or 'listwise_ce'")
