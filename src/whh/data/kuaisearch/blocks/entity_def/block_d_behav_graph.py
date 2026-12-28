"""Block D (`behav_graph.npz`, 16 dims): Strictly `< TRAIN_CUT` / `< bucket` 2.06M-Session Behavioral Co-Click & Co-Purchase Graph."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import BLOCK_D_DIM
from .data_cache import CleanCSRSplit, compute_train_matrix_zscore
from .paths import assert_feature_names_clean

BLOCK_D_FEATURE_NAMES: tuple[str, ...] = (
    "behav_cos_q_cand",
    "behav_cos_q_cand_z",
    "behav_cos_vs_old_max",
    "behav_cos_q_exact_cand",
    "behav_max_cos_bought",
    "behav_mean_cos_bought",
    "behav_max_cos_clicked",
    "behav_mean_cos_clicked",
    "behav_hist_cos_z",
    "behav_pool_cos",
    "behav_item_deg",
    "behav_item_deg_z",
    "behav_2hop_buy_pmi",
    "behav_2hop_all_pmi",
    "behav_2hop_pmi_z",
    "behav_direct_q_item_pmi",
)
assert len(BLOCK_D_FEATURE_NAMES) == BLOCK_D_DIM
assert_feature_names_clean(BLOCK_D_FEATURE_NAMES)


def pack_u64_pairs(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Packs 32-bit non-negative integer pairs `(src, dst)` into sorted-searchable 64-bit keys."""
    return (src.to(torch.int64) << 32) | (dst.to(torch.int64) & 0xFFFFFFFF)


def unpack_u64_pairs(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    src = (keys >> 32).to(torch.int64)
    dst = (keys & 0xFFFFFFFF).to(torch.int64)
    return src, dst


def merge_weighted_edges_gpu(
    prev_keys: torch.Tensor,
    prev_wts: torch.Tensor,
    new_src: np.ndarray,
    new_dst: np.ndarray,
    new_wt: np.ndarray,
    device: torch.device,
    chunk_size: int = 12_000_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merges incremental `(new_src, new_dst, new_wt)` edges into sorted `(prev_keys, prev_wts)` via GPU unique+scatter_add."""
    if len(new_src) == 0:
        return prev_keys, prev_wts
    cur_k, cur_w = prev_keys, prev_wts
    for st in range(0, len(new_src), chunk_size):
        en = min(len(new_src), st + chunk_size)
        s_t = torch.from_numpy(np.ascontiguousarray(new_src[st:en], dtype=np.int32)).to(device)
        d_t = torch.from_numpy(np.ascontiguousarray(new_dst[st:en], dtype=np.int32)).to(device)
        w_t = torch.from_numpy(np.ascontiguousarray(new_wt[st:en], dtype=np.float32)).to(device)
        nk = pack_u64_pairs(s_t, d_t)
        if cur_k.numel() > 0:
            all_k = torch.cat([cur_k, nk], dim=0)
            all_w = torch.cat([cur_w, w_t], dim=0)
        else:
            all_k, all_w = nk, w_t
        uniq_k, inv = torch.unique(all_k, sorted=True, return_inverse=True)
        agg_w = torch.zeros(uniq_k.shape[0], dtype=torch.float32, device=device)
        agg_w.scatter_add_(0, inv, all_w)
        cur_k, cur_w = uniq_k, agg_w
    return cur_k, cur_w


def lookup_sorted_edge_values(
    sorted_keys: torch.Tensor,
    sorted_vals: torch.Tensor,
    query_keys: torch.Tensor,
) -> torch.Tensor:
    """Exact binary-search edge lookup on sorted 64-bit keys (`O(log E)` in GPU HBM)."""
    out = torch.zeros(query_keys.shape, dtype=torch.float32, device=query_keys.device)
    if sorted_keys.numel() == 0 or query_keys.numel() == 0:
        return out
    flat_q = query_keys.reshape(-1)
    pos = torch.searchsorted(sorted_keys, flat_q)
    clamped = pos.clamp(max=sorted_keys.numel() - 1)
    hit = (pos < sorted_keys.numel()) & (sorted_keys[clamped] == flat_q)
    res = torch.where(hit, sorted_vals[clamped], torch.zeros_like(flat_q, dtype=torch.float32))
    return res.reshape(query_keys.shape)


def compute_sppmi_from_edges(
    edge_keys: torch.Tensor,
    edge_wts: torch.Tensor,
    n_rows: int,
    n_cols: int,
    shift_k: float = 5.0,
    alpha_smooth: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes shifted positive PMI (`shift_k`, marginal smoothing `alpha_smooth`) + unshifted smoothed `PMI_+`."""
    device = edge_keys.device
    row_deg = torch.zeros(n_rows, dtype=torch.float32, device=device)
    col_deg = torch.zeros(n_cols, dtype=torch.float32, device=device)
    if edge_keys.numel() == 0:
        empty_i = torch.zeros(0, dtype=torch.int64, device=device)
        empty_f = torch.zeros(0, dtype=torch.float32, device=device)
        return empty_i, empty_i, empty_f, empty_f, col_deg

    r_idx, c_idx = unpack_u64_pairs(edge_keys)
    row_deg.scatter_add_(0, r_idx, edge_wts)
    col_deg.scatter_add_(0, c_idx, edge_wts)
    w_tot = float(edge_wts.sum().item())
    if w_tot <= 0.0:
        empty_f = torch.zeros_like(edge_wts)
        return r_idx, c_idx, empty_f, empty_f, col_deg

    denom = (row_deg[r_idx] + alpha_smooth) * (col_deg[c_idx] + alpha_smooth)
    pmi_raw = torch.log((edge_wts * w_tot) / denom.clamp(min=1e-12))
    pmi_pos = F.relu(pmi_raw)
    sppmi = F.relu(pmi_raw - math.log(max(1.0, float(shift_k))))
    return r_idx, c_idx, sppmi, pmi_pos, col_deg


def fit_coupled_behav_sppmi_svd_gpu(
    ii_keys: torch.Tensor,
    ii_wts: torch.Tensor,
    qi_keys: torch.Tensor,
    qi_wts: torch.Tensor,
    ti_keys: torch.Tensor,
    ti_wts: torch.Tensor,
    n_items: int,
    n_queries: int,
    n_tokens: int,
    emb_dim: int = 128,
    shift_k: float = 5.0,
    alpha_smooth: float = 5.0,
    token_weight: float = 0.70,
    niter: int = 4,
    seed: int = 20261223,
) -> dict[str, torch.Tensor]:
    """Fits coupled `128d` randomized GPU SVD on stacked `[SPPMI_II; SPPMI_QI; 0.7*SPPMI_TI]`."""
    device = ii_keys.device
    ii_r, ii_c, ii_sppmi, ii_pmi1, item_deg_ii = compute_sppmi_from_edges(
        ii_keys, ii_wts, n_items, n_items, shift_k=shift_k, alpha_smooth=alpha_smooth
    )
    qi_r, qi_c, qi_sppmi, qi_pmi1, item_deg_qi = compute_sppmi_from_edges(
        qi_keys, qi_wts, n_queries, n_items, shift_k=shift_k, alpha_smooth=alpha_smooth
    )
    ti_r, ti_c, ti_sppmi, _, _ = compute_sppmi_from_edges(
        ti_keys, ti_wts, n_tokens, n_items, shift_k=shift_k, alpha_smooth=alpha_smooth
    )

    q_deg = torch.zeros(n_queries, dtype=torch.float32, device=device)
    if qi_r.numel() > 0:
        q_deg.scatter_add_(0, qi_r, qi_wts)
    item_total_deg = item_deg_ii + item_deg_qi

    row_parts, col_parts, val_parts = [], [], []
    if ii_sppmi.numel() > 0:
        m = ii_sppmi > 1e-6
        if bool(m.any()):
            row_parts.append(ii_r[m])
            col_parts.append(ii_c[m])
            val_parts.append(ii_sppmi[m])
    if qi_sppmi.numel() > 0:
        m = qi_sppmi > 1e-6
        if bool(m.any()):
            row_parts.append(qi_r[m] + n_items)
            col_parts.append(qi_c[m])
            val_parts.append(qi_sppmi[m])
    if ti_sppmi.numel() > 0:
        m = ti_sppmi > 1e-6
        if bool(m.any()):
            row_parts.append(ti_r[m] + n_items + n_queries)
            col_parts.append(ti_c[m])
            val_parts.append(token_weight * ti_sppmi[m])

    tot_rows = n_items + n_queries + n_tokens
    if not val_parts or min(tot_rows, n_items) < 2:
        z_i = torch.zeros((n_items, emb_dim), dtype=torch.float32, device=device)
        z_q = torch.zeros((n_queries, emb_dim), dtype=torch.float32, device=device)
        z_t = torch.zeros((n_tokens, emb_dim), dtype=torch.float32, device=device)
        return {
            "item_col_unit": z_i,
            "item_sym_unit": z_i,
            "query_unit": z_q,
            "tok_scaled": z_t,
            "q_deg": q_deg,
            "item_log_deg": torch.log1p(item_total_deg),
            "ii_pmi_keys": ii_keys[:0],
            "ii_pmi_vals": ii_pmi1[:0],
            "qi_pmi_keys": qi_keys[:0],
            "qi_pmi_vals": qi_pmi1[:0],
        }

    rows_cat = torch.cat(row_parts, dim=0)
    cols_cat = torch.cat(col_parts, dim=0)
    vals_cat = torch.cat(val_parts, dim=0)
    sp_mat = torch.sparse_coo_tensor(
        torch.stack([rows_cat, cols_cat], dim=0),
        vals_cat,
        size=(tot_rows, n_items),
        device=device,
    ).coalesce()

    eff_k = min(emb_dim, tot_rows - 1, n_items - 1)
    q_rank = min(eff_k + 16, tot_rows, n_items)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    u_mat, s_vec, v_mat = torch.svd_lowrank(sp_mat, q=q_rank, niter=niter)
    u_k = u_mat[:, :eff_k]
    s_sqrt = torch.sqrt(s_vec[:eff_k].clamp(min=1e-6)).unsqueeze(0)
    v_k = v_mat[:, :eff_k]

    if eff_k < emb_dim:
        pad_c = emb_dim - eff_k
        u_k = F.pad(u_k, (0, pad_c))
        v_k = F.pad(v_k, (0, pad_c))
        s_sqrt = F.pad(s_sqrt, (0, pad_c))

    v_scaled = v_k * s_sqrt
    u_item_scaled = u_k[:n_items] * s_sqrt
    u_query_scaled = u_k[n_items : n_items + n_queries] * s_sqrt
    u_tok_scaled = u_k[n_items + n_queries :] * s_sqrt

    active_item_m = (item_total_deg > 0).unsqueeze(1).float()
    active_q_m = (q_deg > 0).unsqueeze(1).float()

    item_col_unit = F.normalize(v_scaled, p=2, dim=-1, eps=1e-6) * active_item_m
    item_sym_unit = F.normalize(0.5 * (v_scaled + u_item_scaled), p=2, dim=-1, eps=1e-6) * active_item_m
    query_unit = F.normalize(u_query_scaled, p=2, dim=-1, eps=1e-6) * active_q_m

    ii_m = ii_pmi1 > 1e-5
    qi_m = qi_pmi1 > 1e-5
    return {
        "item_col_unit": item_col_unit,
        "item_sym_unit": item_sym_unit,
        "query_unit": query_unit,
        "tok_scaled": u_tok_scaled,
        "q_deg": q_deg,
        "item_log_deg": torch.log1p(item_total_deg),
        "ii_pmi_keys": ii_keys[ii_m],
        "ii_pmi_vals": ii_pmi1[ii_m],
        "qi_pmi_keys": qi_keys[qi_m],
        "qi_pmi_vals": qi_pmi1[qi_m],
    }


def _zscore_within_sessions(vals: np.ndarray, indptr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Computes within-session z-scores for flat candidate vector segments."""
    out = np.zeros_like(vals, dtype=np.float32)
    for loc_i, r in enumerate(rows.tolist()):
        cs, ce = int(indptr[r]), int(indptr[r + 1])
        seg = vals[loc_i] if vals.ndim == 2 else vals[cs:ce]
        if len(seg) > 1:
            sd = float(seg.std())
            if sd > 1e-6:
                out[cs:ce] = (seg - float(seg.mean())) / sd
    return out


@torch.inference_mode()
def score_split_rows_behav_16d(
    split: CleanCSRSplit,
    row_indices: np.ndarray,
    svd_state: dict[str, torch.Tensor],
    split_q_gid: np.ndarray,
    split_q_tok_ids: list[list[int]],
    split_q_tok_idfs: list[list[float]],
    orig_local_to_gid: np.ndarray,
    out_mat: np.ndarray,
    device: torch.device,
    batch_rows: int = 1024,
) -> None:
    """Vectorized GPU scorer populating `out_mat[cs:ce, :16]` for `row_indices` in `split`."""
    if len(row_indices) == 0:
        return

    item_col_u = svd_state["item_col_unit"]
    item_sym_u = svd_state["item_sym_unit"]
    query_u = svd_state["query_unit"]
    tok_sc = svd_state["tok_scaled"]
    q_deg = svd_state["q_deg"]
    item_log_deg = svd_state["item_log_deg"]
    ii_pk, ii_pv = svd_state["ii_pmi_keys"], svd_state["ii_pmi_vals"]
    qi_pk, qi_pv = svd_state["qi_pmi_keys"], svd_state["qi_pmi_vals"]
    emb_dim = item_col_u.shape[1]

    for b_st in range(0, len(row_indices), batch_rows):
        rows = row_indices[b_st : b_st + batch_rows]
        bsz = len(rows)
        c_starts = split.cand_indptr[rows]
        c_ends = split.cand_indptr[rows + 1]
        c_lens = c_ends - c_starts
        max_c = int(c_lens.max())

        h_starts = split.hist_indptr[rows]
        h_ends = split.hist_indptr[rows + 1]
        h_lens = np.minimum(h_ends - h_starts, 50)
        max_h = max(1, int(h_lens.max()))

        c_gid_np = np.zeros((bsz, max_c), dtype=np.int64)
        c_valid_np = np.zeros((bsz, max_c), dtype=np.bool_)
        c_old_np = np.zeros((bsz, max_c), dtype=np.bool_)

        h_gid_np = np.zeros((bsz, max_h), dtype=np.int64)
        h_type_np = np.zeros((bsz, max_h), dtype=np.uint8)
        h_rec_np = np.zeros((bsz, max_h), dtype=np.float32)

        q_gid_np = split_q_gid[rows]
        q_tok_mat = np.zeros((bsz, 12), dtype=np.int64)
        q_idf_mat = np.zeros((bsz, 12), dtype=np.float32)

        for b_i, r in enumerate(rows.tolist()):
            cs, ce = int(c_starts[b_i]), int(c_ends[b_i])
            cl = ce - cs
            lids = split.cand_local_item[cs:ce]
            c_gid_np[b_i, :cl] = orig_local_to_gid[lids]
            c_valid_np[b_i, :cl] = True
            x37_seg = split.cand_x37[cs:ce]
            c_old_np[b_i, :cl] = (x37_seg[:, 0] > 0.5) | (x37_seg[:, 1] > 0.5)

            hl = int(h_lens[b_i])
            if hl > 0:
                he = int(h_ends[b_i])
                hs = he - hl
                hlids = split.hist_local_item[hs:he]
                htypes = split.hist_type_id[hs:he]
                h_gid_np[b_i, :hl] = np.where(htypes != 3, orig_local_to_gid[hlids], 0)
                h_type_np[b_i, :hl] = htypes
                h_rec_np[b_i, :hl] = split.hist_recency[hs:he].astype(np.float32)

            t_ids = split_q_tok_ids[r][:12]
            t_idfs = split_q_tok_idfs[r][:12]
            if t_ids:
                q_tok_mat[b_i, : len(t_ids)] = t_ids
                q_idf_mat[b_i, : len(t_idfs)] = t_idfs

        c_gid_t = torch.from_numpy(c_gid_np).to(device)
        c_val_t = torch.from_numpy(c_valid_np).to(device)
        c_old_t = torch.from_numpy(c_old_np).to(device) & c_val_t
        q_gid_t = torch.from_numpy(q_gid_np).to(device, dtype=torch.long)

        # Build blended + exact query behavioral vectors [B, 128]
        has_exact_q = (q_gid_t > 0) & (q_deg[q_gid_t.clamp(min=0)] > 0)
        q_exact_v = torch.where(
            has_exact_q.unsqueeze(1),
            query_u[q_gid_t.clamp(min=0)],
            torch.zeros((bsz, emb_dim), dtype=torch.float32, device=device),
        )
        qt_t = torch.from_numpy(q_tok_mat).to(device)
        qw_t = torch.from_numpy(q_idf_mat).to(device).unsqueeze(-1)
        q_tok_raw = (tok_sc[qt_t] * qw_t).sum(dim=1)
        has_tok_q = q_tok_raw.norm(p=2, dim=-1) > 1e-6
        q_tok_v = F.normalize(q_tok_raw, p=2, dim=-1, eps=1e-6) * has_tok_q.unsqueeze(1).float()

        qd_val = torch.where(q_gid_t > 0, q_deg[q_gid_t.clamp(min=0)], torch.zeros_like(q_gid_t, dtype=torch.float32))
        eta = (qd_val / (qd_val + 5.0)).unsqueeze(1)
        q_blend_raw = torch.where(
            has_exact_q.unsqueeze(1) & has_tok_q.unsqueeze(1),
            eta * q_exact_v + (1.0 - eta) * q_tok_v,
            torch.where(has_exact_q.unsqueeze(1), q_exact_v, q_tok_v),
        )
        has_any_q = (q_blend_raw.norm(p=2, dim=-1) > 1e-6).unsqueeze(1).float()
        q_blend_v = F.normalize(q_blend_raw, p=2, dim=-1, eps=1e-6) * has_any_q

        cand_col_v = item_col_u[c_gid_t] * c_val_t.unsqueeze(-1).float()
        cand_sym_v = item_sym_u[c_gid_t] * c_val_t.unsqueeze(-1).float()

        # [0] behav_cos_q_cand & [3] behav_cos_q_exact_cand
        cos_q_cand = (cand_col_v * q_blend_v.unsqueeze(1)).sum(dim=-1) * c_val_t.float()
        cos_q_exact = (cand_col_v * q_exact_v.unsqueeze(1)).sum(dim=-1) * c_val_t.float()

        # [9] behav_pool_cos
        c_cnt = c_val_t.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        pool_raw = cand_sym_v.sum(dim=1) / c_cnt
        pool_u = F.normalize(pool_raw, p=2, dim=-1, eps=1e-6)
        pool_cos = (cand_sym_v * pool_u.unsqueeze(1)).sum(dim=-1) * c_val_t.float()

        # [10] behav_item_deg
        c_deg = item_log_deg[c_gid_t] * c_val_t.float()

        # History behavioral cosines & 2-hop direct PMI [B, C]
        h_gid_t = torch.from_numpy(h_gid_np).to(device)
        h_type_t = torch.from_numpy(h_type_np).to(device)
        h_rec_t = torch.from_numpy(h_rec_np).to(device)
        is_h_buy = (h_type_t == 2) & (h_gid_t > 0)
        is_h_clk = (h_type_t == 1) & (h_gid_t > 0)

        h_sym_v = item_sym_u[h_gid_t]  # [B, H, 128]
        # Pairwise cosine [B, C, H], strictly cross-item (h != c) so exact repeat isn't conflated with collaborative affinity
        sim_ch = torch.bmm(cand_sym_v, h_sym_v.transpose(1, 2))
        diff_item = (c_gid_t.unsqueeze(2) != h_gid_t.unsqueeze(1)) & c_val_t.unsqueeze(2) & (c_gid_t.unsqueeze(2) > 0)
        rec_w = (0.35 + 0.65 * h_rec_t.clamp(min=0.0, max=1.0)).unsqueeze(1)  # [B, 1, H]

        buy_m = diff_item & is_h_buy.unsqueeze(1)
        clk_m = diff_item & is_h_clk.unsqueeze(1)

        has_b = buy_m.any(dim=2)
        max_cos_buy = torch.where(
            has_b,
            torch.where(buy_m, sim_ch, torch.full_like(sim_ch, -1e9)).max(dim=2).values,
            torch.zeros_like(cos_q_cand),
        )
        buy_w = rec_w * buy_m.float()
        mean_cos_buy = (sim_ch * buy_w).sum(dim=2) / buy_w.sum(dim=2).clamp(min=1e-6)

        has_c = clk_m.any(dim=2)
        max_cos_clk = torch.where(
            has_c,
            torch.where(clk_m, sim_ch, torch.full_like(sim_ch, -1e9)).max(dim=2).values,
            torch.zeros_like(cos_q_cand),
        )
        clk_w = rec_w * clk_m.float()
        mean_cos_clk = (sim_ch * clk_w).sum(dim=2) / clk_w.sum(dim=2).clamp(min=1e-6)

        # Direct 2-hop PMI lookup on [B, C, H]
        pair_hc_keys = pack_u64_pairs(
            h_gid_t.unsqueeze(1).expand(-1, max_c, -1),
            c_gid_t.unsqueeze(2).expand(-1, -1, max_h),
        )
        pmi_hc = lookup_sorted_edge_values(ii_pk, ii_pv, pair_hc_keys)
        twohop_buy = torch.log1p((pmi_hc * buy_w).sum(dim=2).clamp(min=0.0)) * c_val_t.float()
        all_ev_w = rec_w * (3.0 * buy_m.float() + 1.0 * clk_m.float())
        twohop_all = torch.log1p((pmi_hc * all_ev_w).sum(dim=2).clamp(min=0.0)) * c_val_t.float()

        # Direct Query-Item PMI lookup on [B, C]
        pair_qc_keys = pack_u64_pairs(q_gid_t.clamp(min=0).unsqueeze(1).expand(-1, max_c), c_gid_t)
        pmi_qc = lookup_sorted_edge_values(qi_pk, qi_pv, pair_qc_keys) * (q_gid_t > 0).unsqueeze(1).float() * c_val_t.float()

        # Move batch scalars to CPU to pack CSR slices + within-session z-scores cleanly
        cq_np = cos_q_cand.cpu().numpy()
        cqe_np = cos_q_exact.cpu().numpy()
        mcb_np = max_cos_buy.cpu().numpy()
        ancb_np = mean_cos_buy.cpu().numpy()
        mcc_np = max_cos_clk.cpu().numpy()
        ancc_np = mean_cos_clk.cpu().numpy()
        pcos_np = pool_cos.cpu().numpy()
        deg_np = c_deg.cpu().numpy()
        thb_np = twohop_buy.cpu().numpy()
        tha_np = twohop_all.cpu().numpy()
        pqc_np = pmi_qc.cpu().numpy()
        old_cpu = c_old_t.cpu().numpy()

        for b_i, r in enumerate(rows.tolist()):
            cs, ce = int(c_starts[b_i]), int(c_ends[b_i])
            cl = ce - cs
            seg = np.zeros((cl, BLOCK_D_DIM), dtype=np.float32)

            cq_s = cq_np[b_i, :cl]
            seg[:, 0] = cq_s
            if cl > 1 and float(cq_s.std()) > 1e-6:
                seg[:, 1] = (cq_s - float(cq_s.mean())) / float(cq_s.std())
            iso_s = old_cpu[b_i, :cl]
            if bool(iso_s.any()):
                seg[:, 2] = cq_s - float(cq_s[iso_s].max())
            seg[:, 3] = cqe_np[b_i, :cl]
            seg[:, 4] = mcb_np[b_i, :cl]
            seg[:, 5] = ancb_np[b_i, :cl]
            seg[:, 6] = mcc_np[b_i, :cl]
            seg[:, 7] = ancc_np[b_i, :cl]

            h_comb = 0.65 * seg[:, 5] + 0.35 * seg[:, 7]
            if cl > 1 and float(h_comb.std()) > 1e-6:
                seg[:, 8] = (h_comb - float(h_comb.mean())) / float(h_comb.std())

            seg[:, 9] = pcos_np[b_i, :cl]
            deg_s = deg_np[b_i, :cl]
            seg[:, 10] = deg_s
            if cl > 1 and float(deg_s.std()) > 1e-6:
                seg[:, 11] = (deg_s - float(deg_s.mean())) / float(deg_s.std())

            seg[:, 12] = thb_np[b_i, :cl]
            tha_s = tha_np[b_i, :cl]
            seg[:, 13] = tha_s
            if cl > 1 and float(tha_s.std()) > 1e-6:
                seg[:, 14] = (tha_s - float(tha_s.mean())) / float(tha_s.std())
            seg[:, 15] = pqc_np[b_i, :cl]

            out_mat[cs:ce] = seg.astype(np.float16)


def build_chronological_behav_graph_block(
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    train_row_buckets: np.ndarray,
    bucket_ii_edges: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    bucket_qi_edges: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    bucket_ti_edges: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_graph_items: int,
    n_graph_queries: int,
    n_graph_tokens: int,
    orig_local_to_gid: np.ndarray,
    train_q_gid: np.ndarray,
    train_q_tok_ids: list[list[int]],
    train_q_tok_idfs: list[list[float]],
    dev_q_gid: np.ndarray,
    dev_q_tok_ids: list[list[int]],
    dev_q_tok_idfs: list[list[float]],
    n_buckets: int = 10,
    warmup_buckets: int = 2,
    emb_dim: int = 128,
    shift_k: float = 5.0,
    device_str: str = "cuda",
    log_fn=print,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Chronologically builds `< bucket` (train buckets 2..9) and `< TRAIN_CUT` (dev5000) SPPMI-SVD + 2-hop PMI Block D."""
    t0 = time.time()
    dev = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    c_tr = int(train_split.cand_indptr[-1])
    c_dv = int(dev_split.cand_indptr[-1])
    train_behav = np.zeros((c_tr, BLOCK_D_DIM), dtype=np.float16)
    dev_behav = np.zeros((c_dv, BLOCK_D_DIM), dtype=np.float16)

    ii_keys = torch.zeros(0, dtype=torch.int64, device=dev)
    ii_wts = torch.zeros(0, dtype=torch.float32, device=dev)
    qi_keys = torch.zeros(0, dtype=torch.int64, device=dev)
    qi_wts = torch.zeros(0, dtype=torch.float32, device=dev)
    ti_keys = torch.zeros(0, dtype=torch.int64, device=dev)
    ti_wts = torch.zeros(0, dtype=torch.float32, device=dev)

    # Accumulate warmup buckets (0 .. warmup_buckets - 1) strictly before any train_138k session
    for wb in range(warmup_buckets):
        if wb in bucket_ii_edges:
            ii_keys, ii_wts = merge_weighted_edges_gpu(ii_keys, ii_wts, *bucket_ii_edges[wb], device=dev)
        if wb in bucket_qi_edges:
            qi_keys, qi_wts = merge_weighted_edges_gpu(qi_keys, qi_wts, *bucket_qi_edges[wb], device=dev)
        if wb in bucket_ti_edges:
            ti_keys, ti_wts = merge_weighted_edges_gpu(ti_keys, ti_wts, *bucket_ti_edges[wb], device=dev)

    for b in range(warmup_buckets, n_buckets):
        rows_b = np.nonzero(train_row_buckets == b)[0]
        if len(rows_b) > 0:
            tb0 = time.time()
            svd_st = fit_coupled_behav_sppmi_svd_gpu(
                ii_keys, ii_wts, qi_keys, qi_wts, ti_keys, ti_wts,
                n_items=n_graph_items, n_queries=n_graph_queries, n_tokens=n_graph_tokens,
                emb_dim=emb_dim, shift_k=shift_k, seed=20261223 + b,
            )
            score_split_rows_behav_16d(
                train_split, rows_b, svd_st, train_q_gid, train_q_tok_ids, train_q_tok_idfs,
                orig_local_to_gid, train_behav, device=dev,
            )
            del svd_st
            log_fn(
                f"[Block-D] Scored train bucket {b} ({len(rows_b):,} sess) strictly on <bucket_{b} graph "
                f"(II_edges={ii_keys.numel():,}, QI_edges={qi_keys.numel():,}) in {time.time()-tb0:.1f}s"
            )
        if b in bucket_ii_edges:
            ii_keys, ii_wts = merge_weighted_edges_gpu(ii_keys, ii_wts, *bucket_ii_edges[b], device=dev)
        if b in bucket_qi_edges:
            qi_keys, qi_wts = merge_weighted_edges_gpu(qi_keys, qi_wts, *bucket_qi_edges[b], device=dev)
        if b in bucket_ti_edges:
            ti_keys, ti_wts = merge_weighted_edges_gpu(ti_keys, ti_wts, *bucket_ti_edges[b], device=dev)

    # Full `< TRAIN_CUT` behavioral graph for `dev5000`
    td0 = time.time()
    svd_full = fit_coupled_behav_sppmi_svd_gpu(
        ii_keys, ii_wts, qi_keys, qi_wts, ti_keys, ti_wts,
        n_items=n_graph_items, n_queries=n_graph_queries, n_tokens=n_graph_tokens,
        emb_dim=emb_dim, shift_k=shift_k, seed=20261299,
    )
    dev_rows = np.arange(len(dev_split), dtype=np.int64)
    score_split_rows_behav_16d(
        dev_split, dev_rows, svd_full, dev_q_gid, dev_q_tok_ids, dev_q_tok_idfs,
        orig_local_to_gid, dev_behav, device=dev,
    )

    # Coverage diagnostics on dev5000
    dev_cand_gids = orig_local_to_gid[dev_split.cand_local_item]
    item_has_vec = (svd_full["item_log_deg"].detach().cpu().numpy() > 0)
    cand_cov = float(np.mean(item_has_vec[dev_cand_gids]))
    gold_flat_idx = dev_split.cand_indptr[:-1] + dev_split.gold_idx
    gold_cov = float(np.mean(item_has_vec[dev_cand_gids[gold_flat_idx]]))
    dev_q_exact_cov = float(np.mean((dev_q_gid > 0) & (svd_full["q_deg"].detach().cpu().numpy()[np.maximum(dev_q_gid, 0)] > 0)))
    dev_q_blend_cov = float(np.mean(np.abs(dev_behav[:, 0]) > 1e-6))
    dev_2hop_nonzero_sess = float(
        np.mean([bool(np.any(dev_behav[int(dev_split.cand_indptr[i]) : int(dev_split.cand_indptr[i + 1]), 13] > 0)) for i in range(len(dev_split))])
    )

    stats = {
        "feature_dim": BLOCK_D_DIM,
        "feature_names": list(BLOCK_D_FEATURE_NAMES),
        "svd_dim": emb_dim,
        "sppmi_shift_k": shift_k,
        "n_graph_items": int(n_graph_items),
        "n_active_graph_items_lt_train_cut": int(item_has_vec.sum()),
        "n_graph_queries": int(n_graph_queries),
        "n_graph_tokens": int(n_graph_tokens),
        "full_lt_train_cut_ii_unique_edges": int(ii_keys.numel()),
        "full_lt_train_cut_qi_unique_edges": int(qi_keys.numel()),
        "full_lt_train_cut_ti_unique_edges": int(ti_keys.numel()),
        "dev5000_all_candidates_graph_vec_coverage": round(cand_cov, 5),
        "dev5000_gold_purchased_graph_vec_coverage": round(gold_cov, 5),
        "dev5000_exact_query_graph_coverage": round(dev_q_exact_cov, 5),
        "dev5000_blended_query_cand_nonzero_rate": round(dev_q_blend_cov, 5),
        "dev5000_sessions_with_nonzero_2hop_pmi_share": round(dev_2hop_nonzero_sess, 5),
        "strict_lt_bucket_causal_train": True,
        "zero_dev_test_sessions_in_graph": True,
        "elapsed_sec": round(time.time() - t0, 2),
        "dev_full_svd_sec": round(time.time() - td0, 2),
    }
    del svd_full, ii_keys, ii_wts, qi_keys, qi_wts, ti_keys, ti_wts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log_fn(
        f"[Block-D] Complete in {stats['elapsed_sec']}s: dev5000 gold_cov={gold_cov:.2%}, "
        f"cand_cov={cand_cov:.2%}, q_exact={dev_q_exact_cov:.2%}, 2hop_sess={dev_2hop_nonzero_sess:.2%}"
    )
    return train_behav, dev_behav, stats


def save_block_d_npz(
    path: str,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    train_behav: np.ndarray,
    dev_behav: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = compute_train_matrix_zscore(train_behav)
    np.savez_compressed(
        path,
        train_session_ids=train_split.session_ids,
        dev_session_ids=dev_split.session_ids,
        train_behav=train_behav.astype(np.float16),
        dev_behav=dev_behav.astype(np.float16),
        mean=mu,
        std=sd,
        feature_names=np.array(BLOCK_D_FEATURE_NAMES),
    )
    return mu, sd
