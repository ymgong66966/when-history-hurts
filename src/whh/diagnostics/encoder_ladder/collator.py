"""Fast GPU batch collator supporting swappable dense tiers (e5 / Qwen3-4B / Qwen3-8B), E1 persona, E2c CF aug, and Jina injection."""
from __future__ import annotations

import math

import numpy as np
import torch

from .data_cache import JINA_FEAT_DIM, CleanCatalogBanks, CleanCSRSplit, CleanNormStats


class LadderMoEGPUCollator:
    """Fast GPU lookup collator for `arm_d1_noid`, `arm_e1_noid`, `arm_e12c_noid`, and `+jina` / `+qwen3` arms."""

    def __init__(
        self,
        banks: CleanCatalogBanks,
        norm: CleanNormStats,
        use_id: bool = False,
        use_w2v: bool = True,
        dense_mode: str = "cos",
        use_e1: bool = False,
        use_jina: bool = False,
        use_jina_emb: bool = False,
        history_limit: int = 50,
        device: str = "cpu",
    ) -> None:
        self.use_id = bool(use_id)
        self.use_w2v = bool(use_w2v)
        self.dense_mode = str(dense_mode)
        self.use_dense_cos = self.dense_mode in ("cos", "proj")
        self.use_dense_proj = self.dense_mode == "proj"
        self.use_e1 = bool(use_e1)
        self.use_jina = bool(use_jina)
        self.use_jina_emb = bool(use_jina and use_jina_emb)
        self.need_hist_seq = self.use_id or self.use_w2v or self.use_dense_proj
        self.history_limit = int(history_limit)
        self.device = torch.device(device)

        self.mean_37 = torch.from_numpy(norm.mean_37).to(self.device)
        self.std_37 = torch.from_numpy(norm.std_37).to(self.device)
        self.mean_id = torch.from_numpy(norm.mean_id).to(self.device)
        self.std_id = torch.from_numpy(norm.std_id).to(self.device)
        self.mean_w2v8 = torch.from_numpy(norm.mean_w2v8).to(self.device)
        self.std_w2v8 = torch.from_numpy(norm.std_w2v8).to(self.device)
        self.mean_dense7 = torch.from_numpy(norm.mean_dense7).to(self.device)
        self.std_dense7 = torch.from_numpy(norm.std_dense7).to(self.device)

        self.mean_persona12 = (
            torch.from_numpy(norm.mean_persona12).to(self.device)
            if (self.use_e1 and norm.mean_persona12 is not None)
            else None
        )
        self.std_persona12 = (
            torch.from_numpy(norm.std_persona12).to(self.device)
            if (self.use_e1 and norm.std_persona12 is not None)
            else None
        )
        self.mean_jina8 = (
            torch.from_numpy(norm.mean_jina8).to(self.device)
            if (self.use_jina and norm.mean_jina8 is not None)
            else None
        )
        self.std_jina8 = (
            torch.from_numpy(norm.std_jina8).to(self.device)
            if (self.use_jina and norm.std_jina8 is not None)
            else None
        )

        self.item_raw_key = torch.from_numpy(banks.item_raw_key).to(self.device)
        self.item_ids6 = (
            torch.from_numpy(banks.item_ids6).to(self.device, dtype=torch.long)
            if (self.use_id and banks.item_ids6 is not None)
            else None
        )
        self.item_w2v = (
            torch.from_numpy(banks.item_w2v).to(self.device)
            if (self.use_w2v and banks.item_w2v is not None)
            else None
        )
        self.query_w2v = (
            torch.from_numpy(banks.query_w2v).to(self.device)
            if (self.use_w2v and banks.query_w2v is not None)
            else None
        )
        self.item_dense = (
            torch.from_numpy(banks.item_dense).to(self.device)
            if (self.use_dense_proj and banks.item_dense is not None)
            else None
        )
        self.query_dense = (
            torch.from_numpy(banks.query_dense).to(self.device)
            if (self.use_dense_proj and banks.query_dense is not None)
            else None
        )

    def collate(
        self,
        split: CleanCSRSplit,
        indices: np.ndarray,
        cf_aug_prob: float = 0.0,
        cf_rng: np.random.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = int(len(indices))
        dev = self.device
        L = self.history_limit
        id_dim = split.id_feat_dim

        c_starts = split.cand_indptr[indices]
        c_ends = split.cand_indptr[indices + 1]
        c_lens = c_ends - c_starts
        max_c = int(c_lens.max()) if bsz > 0 else 1

        c_item_mat = np.zeros((bsz, max_c), dtype=np.int32)
        c_pos_mat = np.zeros((bsz, max_c), dtype=np.bool_)
        c_bp_mat = np.zeros((bsz, max_c), dtype=np.float32)
        c_x37_mat = np.zeros((bsz, max_c, 37), dtype=np.float32)
        c_valid_mat = np.zeros((bsz, max_c), dtype=np.bool_)

        c_id_mat = np.zeros((bsz, max_c, id_dim), dtype=np.float32) if self.use_id else None
        c_w2v8_mat = np.zeros((bsz, max_c, 8), dtype=np.float32) if self.use_w2v else None
        c_dense7_mat = np.zeros((bsz, max_c, 7), dtype=np.float32) if self.use_dense_cos else None
        c_jina8_mat = np.zeros((bsz, max_c, JINA_FEAT_DIM), dtype=np.float32) if self.use_jina else None
        c_jina_emb_mat = np.zeros((bsz, max_c, 512), dtype=np.float32) if self.use_jina_emb else None

        if self.need_hist_seq:
            h_starts = split.hist_indptr[indices]
            h_ends = split.hist_indptr[indices + 1]
            h_lens = np.minimum(h_ends - h_starts, L)
            h_item_mat = np.zeros((bsz, L), dtype=np.int32)
            h_qidx_mat = np.zeros((bsz, L), dtype=np.int32)
            h_type_mat = np.zeros((bsz, L), dtype=np.int64)
            h_rec_mat = np.zeros((bsz, L), dtype=np.float32)
            h_valid_mat = np.zeros((bsz, L), dtype=np.bool_)
        else:
            h_lens = None
            h_item_mat = h_qidx_mat = h_type_mat = h_rec_mat = h_valid_mat = None

        for b in range(bsz):
            cs, ce = int(c_starts[b]), int(c_ends[b])
            cl = ce - cs
            c_item_mat[b, :cl] = split.cand_local_item[cs:ce]
            c_pos_mat[b, :cl] = split.cand_is_pos[cs:ce]
            c_bp_mat[b, :cl] = split.cand_bp[cs:ce]
            c_x37_mat[b, :cl] = split.cand_x37[cs:ce]
            c_valid_mat[b, :cl] = True
            if c_id_mat is not None:
                c_id_mat[b, :cl] = split.cand_feat_id[cs:ce]
            if c_w2v8_mat is not None:
                c_w2v8_mat[b, :cl] = split.cand_feat_w2v8[cs:ce]
            if c_dense7_mat is not None:
                c_dense7_mat[b, :cl] = split.cand_feat_dense7[cs:ce]
            if c_jina8_mat is not None:
                if split.cand_feat_jina8 is None:
                    raise RuntimeError("use_jina=True requires split.cand_feat_jina8")
                c_jina8_mat[b, :cl] = split.cand_feat_jina8[cs:ce]
            if c_jina_emb_mat is not None:
                if split.cand_jina_emb is None:
                    raise RuntimeError("use_jina_emb=True requires split.cand_jina_emb")
                c_jina_emb_mat[b, :cl] = split.cand_jina_emb[cs:ce]

            if self.need_hist_seq and h_lens is not None:
                hl = int(h_lens[b])
                if hl > 0:
                    he = int(h_ends[b])
                    hs = he - hl
                    h_item_mat[b, :hl] = split.hist_local_item[hs:he]
                    h_qidx_mat[b, :hl] = split.hist_query_idx[hs:he]
                    h_type_mat[b, :hl] = split.hist_type_id[hs:he]
                    h_rec_mat[b, :hl] = split.hist_recency[hs:he]
                    h_valid_mat[b, :hl] = True

        trap_np = split.trap[indices].copy()
        gold_np = split.gold_idx[indices]
        is_cf_aug_np = np.zeros(bsz, dtype=np.bool_)

        # Calibrated E2(b) Donor-History Counterfactual Augmentation (training ONLY)
        if cf_aug_prob > 0.0:
            rng = cf_rng if cf_rng is not None else np.random.default_rng()
            for b in range(bsz):
                cl = int(c_lens[b])
                if cl < 4 or bool(trap_np[b]):
                    continue
                has_old_now = bool(np.any((c_x37_mat[b, :cl, 0] > 0.5) | (c_x37_mat[b, :cl, 1] > 0.5)))
                if has_old_now or rng.random() >= cf_aug_prob:
                    continue
                g_i = int(gold_np[b])
                non_pos = [j for j in range(cl) if (j != g_i and not bool(c_pos_mat[b, j]))]
                if not non_pos:
                    continue
                rel_vec = (
                    c_dense7_mat[b, :cl, 1]
                    if c_dense7_mat is not None
                    else (c_w2v8_mat[b, :cl, 1] if c_w2v8_mat is not None else c_x37_mat[b, :cl, 15])
                )
                weaker = [j for j in non_pos if float(rel_vec[j]) < float(rel_vec[g_i]) - 0.15]
                donor_j = int(
                    weaker[int(rng.integers(0, len(weaker)))]
                    if (weaker and rng.random() < 0.90)
                    else non_pos[int(rng.integers(0, len(non_pos)))]
                )
                is_buy_sim = bool(rng.random() < 0.30)
                sim_rank_rec = float(rng.uniform(0.10, 0.55))
                sim_age = float(rng.uniform(0.30, 0.85))
                c_x37_mat[b, donor_j, 0] = 1.0 if is_buy_sim else 0.0
                c_x37_mat[b, donor_j, 1] = 0.0 if is_buy_sim else 1.0
                c_x37_mat[b, donor_j, 2] = sim_rank_rec
                c_x37_mat[b, donor_j, 3] = float(math.log1p(1.0) / 3.0)
                c_x37_mat[b, donor_j, 4] = sim_age
                c_x37_mat[b, :cl, 20] = 1.0
                c_x37_mat[b, :cl, 36] = c_bp_mat[b, :cl] - c_bp_mat[b, donor_j]
                if c_w2v8_mat is not None:
                    c_w2v8_mat[b, :cl, 2] = c_w2v8_mat[b, :cl, 0] - c_w2v8_mat[b, donor_j, 0]
                if c_dense7_mat is not None:
                    c_dense7_mat[b, :cl, 2] = c_dense7_mat[b, :cl, 0] - c_dense7_mat[b, donor_j, 0]
                if c_jina8_mat is not None:
                    c_jina8_mat[b, :cl, 3] = c_jina8_mat[b, :cl, 0] - c_jina8_mat[b, donor_j, 0]
                if self.need_hist_seq and h_lens is not None:
                    hl = int(h_lens[b])
                    slot = hl if hl < L else max(0, L - 2)
                    if hl < L:
                        h_lens[b] = hl + 1
                    h_item_mat[b, slot] = c_item_mat[b, donor_j]
                    h_qidx_mat[b, slot] = 0
                    h_type_mat[b, slot] = 2 if is_buy_sim else 1
                    h_rec_mat[b, slot] = sim_age
                    h_valid_mat[b, slot] = True
                trap_np[b] = True
                is_cf_aug_np[b] = True

        c_valid_t = torch.from_numpy(c_valid_mat).to(dev)
        c_valid_f = c_valid_t.unsqueeze(-1).to(torch.float32)
        c_item_t = torch.from_numpy(c_item_mat).to(dev, dtype=torch.long)
        raw_x37_t = torch.from_numpy(c_x37_mat).to(dev)

        out: dict[str, torch.Tensor] = {
            "cand_valid": c_valid_t,
            "cand_is_pos": torch.from_numpy(c_pos_mat).to(dev),
            "cand_bp": torch.from_numpy(c_bp_mat).to(dev) * c_valid_t.to(torch.float32),
            "cand_raw_x37": raw_x37_t * c_valid_f,
            "cand_x37_norm": ((raw_x37_t - self.mean_37) / self.std_37) * c_valid_f,
            "cand_item_key": torch.where(c_valid_t, self.item_raw_key[c_item_t], torch.full_like(c_item_t, -3)),
            "gold_idx": torch.from_numpy(gold_np).to(dev, dtype=torch.long),
            "trap": torch.from_numpy(trap_np).to(dev, dtype=torch.bool),
            "is_cf_aug": torch.from_numpy(is_cf_aug_np).to(dev, dtype=torch.bool),
        }

        if c_id_mat is not None:
            raw_id = torch.from_numpy(c_id_mat).to(dev)
            out["cand_feat_id_norm"] = ((raw_id - self.mean_id) / self.std_id) * c_valid_f
        if c_w2v8_mat is not None:
            raw_w2v8 = torch.from_numpy(c_w2v8_mat).to(dev)
            out["cand_raw_w2v8"] = raw_w2v8 * c_valid_f
            out["cand_feat_w2v8_norm"] = ((raw_w2v8 - self.mean_w2v8) / self.std_w2v8) * c_valid_f
        if c_dense7_mat is not None:
            raw_d7 = torch.from_numpy(c_dense7_mat).to(dev)
            out["cand_raw_dense7"] = raw_d7 * c_valid_f
            out["cand_feat_dense7_norm"] = ((raw_d7 - self.mean_dense7) / self.std_dense7) * c_valid_f
        if c_jina8_mat is not None:
            if self.mean_jina8 is None or self.std_jina8 is None:
                raise RuntimeError("use_jina=True requires jina8 norm stats")
            raw_j8 = torch.from_numpy(c_jina8_mat).to(dev)
            out["cand_raw_jina8"] = raw_j8 * c_valid_f
            out["cand_feat_jina8_norm"] = ((raw_j8 - self.mean_jina8) / self.std_jina8) * c_valid_f
        if c_jina_emb_mat is not None:
            out["cand_jina_emb"] = torch.from_numpy(c_jina_emb_mat).to(dev) * c_valid_f

        if self.use_e1:
            if split.sess_persona12 is None or self.mean_persona12 is None or self.std_persona12 is None:
                raise RuntimeError("use_e1=True requires sess_persona12 and norm stats")
            raw_p12 = torch.from_numpy(split.sess_persona12[indices]).to(dev, dtype=torch.float32)
            out["sess_persona12_norm"] = (raw_p12 - self.mean_persona12) / self.std_persona12

        if self.need_hist_seq:
            assert h_item_mat is not None and h_qidx_mat is not None
            assert h_type_mat is not None and h_rec_mat is not None
            assert h_valid_mat is not None and h_lens is not None
            h_item_t = torch.from_numpy(h_item_mat).to(dev, dtype=torch.long)
            h_qidx_t = torch.from_numpy(h_qidx_mat).to(dev, dtype=torch.long)
            h_type_t = torch.from_numpy(h_type_mat).to(dev, dtype=torch.long)
            h_valid_t = torch.from_numpy(h_valid_mat).to(dev)
            is_item_ev = h_valid_t & (h_type_t != 3)

            out["hist_type_id"] = h_type_t
            out["hist_recency"] = torch.from_numpy(h_rec_mat).to(dev)
            out["hist_valid"] = h_valid_t
            out["hist_lengths"] = torch.from_numpy(h_lens).to(dev, dtype=torch.long)
            out["hist_item_key"] = torch.where(is_item_ev, self.item_raw_key[h_item_t], torch.full_like(h_item_t, -1))
            q_bank_t = torch.from_numpy(split.query_bank_idx[indices]).to(dev, dtype=torch.long)

            if self.use_id and self.item_ids6 is not None:
                out["query_cat_id"] = torch.from_numpy(split.query_cat_id[indices]).to(dev, dtype=torch.long)
                out["cand_ids6"] = torch.where(
                    c_valid_t.unsqueeze(-1), self.item_ids6[c_item_t], torch.zeros_like(self.item_ids6[c_item_t])
                )
                out["hist_ids6"] = torch.where(
                    is_item_ev.unsqueeze(-1), self.item_ids6[h_item_t], torch.zeros_like(self.item_ids6[h_item_t])
                )
            if self.use_w2v and self.item_w2v is not None and self.query_w2v is not None:
                out["query_w2v"] = self.query_w2v[q_bank_t].float()
                out["cand_w2v"] = self.item_w2v[c_item_t].float() * c_valid_f
                out["hist_w2v"] = (
                    torch.where((h_type_t == 3).unsqueeze(-1), self.query_w2v[h_qidx_t], self.item_w2v[h_item_t]).float()
                    * h_valid_t.unsqueeze(-1).to(torch.float32)
                )
            if self.use_dense_proj and self.item_dense is not None and self.query_dense is not None:
                out["query_dense"] = self.query_dense[q_bank_t].float()
                out["cand_dense"] = self.item_dense[c_item_t].float() * c_valid_f
                out["hist_dense"] = (
                    torch.where(
                        (h_type_t == 3).unsqueeze(-1), self.query_dense[h_qidx_t], self.item_dense[h_item_t]
                    ).float()
                    * h_valid_t.unsqueeze(-1).to(torch.float32)
                )

        return out
