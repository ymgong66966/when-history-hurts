"""Fast GPU batch collator supporting V12 Blocks (A/B/C/E) and V13 Block A+ (A1/A2/A3)."""
from __future__ import annotations

import numpy as np
import torch

from . import (
    A3_TIMELINE_LEN,
    BLOCK_A1_DIM,
    BLOCK_A2_DIM,
    BLOCK_A_DIM,
    BLOCK_B_DIM,
    BLOCK_C_DIM,
    BLOCK_E_DIM,
    SESS_DEMO_DIM,
)
from .data import JINA_FEAT_DIM, CleanCatalogBanks, CleanCSRSplit, CleanNormStats


class V13GPUCollator:
    """Fast GPU lookup collator for 138k purchase & locked dev5000 splits with V12 + V13 Block A+."""

    def __init__(
        self,
        banks: CleanCatalogBanks,
        norm: CleanNormStats,
        use_w2v: bool = True,
        use_e1: bool = True,
        use_jina: bool = True,
        use_jina_emb: bool = True,
        use_block_a: bool = False,
        use_block_b: bool = False,
        use_block_c: bool = False,
        use_block_e: bool = False,
        use_a1: bool = False,
        use_a2: bool = False,
        use_a3: bool = False,
        history_limit: int = 50,
        device: str = "cpu",
    ) -> None:
        self.use_w2v = bool(use_w2v)
        self.use_e1 = bool(use_e1)
        self.use_jina = bool(use_jina)
        self.use_jina_emb = bool(use_jina and use_jina_emb)
        self.use_block_a = bool(use_block_a)
        self.use_block_b = bool(use_block_b)
        self.use_block_c = bool(use_block_c)
        self.use_block_e = bool(use_block_e)
        self.use_a1 = bool(use_a1)
        self.use_a2 = bool(use_a2)
        self.use_a3 = bool(use_a3)
        self.need_hist_seq = self.use_w2v
        self.history_limit = int(history_limit)
        self.device = torch.device(device)

        self.mean_37 = torch.from_numpy(norm.mean_37).to(self.device)
        self.std_37 = torch.from_numpy(norm.std_37).to(self.device)
        self.mean_w2v8 = torch.from_numpy(norm.mean_w2v8).to(self.device)
        self.std_w2v8 = torch.from_numpy(norm.std_w2v8).to(self.device)
        self.mean_dense7 = torch.from_numpy(norm.mean_dense7).to(self.device)
        self.std_dense7 = torch.from_numpy(norm.std_dense7).to(self.device)

        self.mean_persona12 = torch.from_numpy(norm.mean_persona12).to(self.device) if (self.use_e1 and norm.mean_persona12 is not None) else None
        self.std_persona12 = torch.from_numpy(norm.std_persona12).to(self.device) if (self.use_e1 and norm.std_persona12 is not None) else None
        self.mean_jina8 = torch.from_numpy(norm.mean_jina8).to(self.device) if (self.use_jina and norm.mean_jina8 is not None) else None
        self.std_jina8 = torch.from_numpy(norm.std_jina8).to(self.device) if (self.use_jina and norm.std_jina8 is not None) else None

        self.mean_block_a = torch.from_numpy(norm.mean_block_a).to(self.device) if (self.use_block_a and norm.mean_block_a is not None) else None
        self.std_block_a = torch.from_numpy(norm.std_block_a).to(self.device) if (self.use_block_a and norm.std_block_a is not None) else None
        self.mean_block_b = torch.from_numpy(norm.mean_block_b).to(self.device) if (self.use_block_b and norm.mean_block_b is not None) else None
        self.std_block_b = torch.from_numpy(norm.std_block_b).to(self.device) if (self.use_block_b and norm.std_block_b is not None) else None
        self.mean_block_c = torch.from_numpy(norm.mean_block_c).to(self.device) if (self.use_block_c and norm.mean_block_c is not None) else None
        self.std_block_c = torch.from_numpy(norm.std_block_c).to(self.device) if (self.use_block_c and norm.std_block_c is not None) else None
        self.mean_block_e = torch.from_numpy(norm.mean_block_e).to(self.device) if (self.use_block_e and norm.mean_block_e is not None) else None
        self.std_block_e = torch.from_numpy(norm.std_block_e).to(self.device) if (self.use_block_e and norm.std_block_e is not None) else None
        self.mean_a1 = torch.from_numpy(norm.mean_a1).to(self.device) if (self.use_a1 and norm.mean_a1 is not None) else None
        self.std_a1 = torch.from_numpy(norm.std_a1).to(self.device) if (self.use_a1 and norm.std_a1 is not None) else None
        self.mean_a2 = torch.from_numpy(norm.mean_a2).to(self.device) if (self.use_a2 and norm.mean_a2 is not None) else None
        self.std_a2 = torch.from_numpy(norm.std_a2).to(self.device) if (self.use_a2 and norm.std_a2 is not None) else None

        self.item_raw_key = torch.from_numpy(banks.item_raw_key).to(self.device)
        self.item_w2v = torch.from_numpy(banks.item_w2v).to(self.device) if (self.use_w2v and banks.item_w2v is not None) else None
        self.query_w2v = torch.from_numpy(banks.query_w2v).to(self.device) if (self.use_w2v and banks.query_w2v is not None) else None
        self._bit_shifts = torch.arange(A3_TIMELINE_LEN, device=self.device, dtype=torch.int32)

    def collate(self, split: CleanCSRSplit, indices: np.ndarray) -> dict[str, torch.Tensor]:
        bsz = int(len(indices))
        dev = self.device
        L = self.history_limit
        split_has_jina = bool(self.use_jina and split.has_jina and split.cand_feat_jina8 is not None)

        c_starts, c_ends = split.cand_indptr[indices], split.cand_indptr[indices + 1]
        c_lens = c_ends - c_starts
        max_c = int(c_lens.max()) if bsz > 0 else 1

        c_item_mat = np.zeros((bsz, max_c), dtype=np.int32)
        c_pos_mat = np.zeros((bsz, max_c), dtype=np.bool_)
        c_bp_mat = np.zeros((bsz, max_c), dtype=np.float32)
        c_x37_mat = np.zeros((bsz, max_c, 37), dtype=np.float32)
        c_valid_mat = np.zeros((bsz, max_c), dtype=np.bool_)
        c_w2v8_mat = np.zeros((bsz, max_c, 8), dtype=np.float32) if self.use_w2v else None
        c_dense7_mat = np.zeros((bsz, max_c, 7), dtype=np.float32)
        c_jina8_mat = np.zeros((bsz, max_c, JINA_FEAT_DIM), dtype=np.float32) if self.use_jina else None
        c_jina_emb_mat = np.zeros((bsz, max_c, 512), dtype=np.float32) if self.use_jina_emb else None
        t_lp_mat = np.zeros((bsz, max_c), dtype=np.float32) if split.teacher_log_probs is not None else None

        c_ba_mat = np.zeros((bsz, max_c, BLOCK_A_DIM), dtype=np.float32) if self.use_block_a else None
        c_bb_mat = np.zeros((bsz, max_c, BLOCK_B_DIM), dtype=np.float32) if self.use_block_b else None
        c_bc_mat = np.zeros((bsz, max_c, BLOCK_C_DIM), dtype=np.float32) if self.use_block_c else None
        c_be_mat = np.zeros((bsz, max_c, BLOCK_E_DIM), dtype=np.float32) if self.use_block_e else None
        c_a1_mat = np.zeros((bsz, max_c, BLOCK_A1_DIM), dtype=np.float32) if self.use_a1 else None
        c_a2_mat = np.zeros((bsz, max_c, BLOCK_A2_DIM), dtype=np.float32) if self.use_a2 else None
        c_a3_cos_mat = np.zeros((bsz, max_c, A3_TIMELINE_LEN), dtype=np.float32) if self.use_a3 else None
        c_a3_bits_mat = np.zeros((bsz, max_c), dtype=np.int32) if self.use_a3 else None

        if self.need_hist_seq:
            h_starts, h_ends = split.hist_indptr[indices], split.hist_indptr[indices + 1]
            h_lens = np.minimum(h_ends - h_starts, L)
            h_item_mat = np.zeros((bsz, L), dtype=np.int32)
            h_qidx_mat = np.zeros((bsz, L), dtype=np.int32)
            h_type_mat = np.zeros((bsz, L), dtype=np.int64)
            h_rec_mat = np.zeros((bsz, L), dtype=np.float32)
            h_valid_mat = np.zeros((bsz, L), dtype=np.bool_)
        else:
            h_lens = h_item_mat = h_qidx_mat = h_type_mat = h_rec_mat = h_valid_mat = None

        for b in range(bsz):
            cs, ce = int(c_starts[b]), int(c_ends[b])
            cl = ce - cs
            c_item_mat[b, :cl] = split.cand_local_item[cs:ce]
            c_pos_mat[b, :cl] = split.cand_is_pos[cs:ce]
            c_bp_mat[b, :cl] = split.cand_bp[cs:ce]
            c_x37_mat[b, :cl] = split.cand_x37[cs:ce]
            c_valid_mat[b, :cl] = True
            if c_w2v8_mat is not None:
                c_w2v8_mat[b, :cl] = split.cand_feat_w2v8[cs:ce]
            c_dense7_mat[b, :cl] = split.cand_feat_dense7[cs:ce]
            if split_has_jina and c_jina8_mat is not None and split.cand_feat_jina8 is not None:
                c_jina8_mat[b, :cl] = split.cand_feat_jina8[cs:ce]
            if split_has_jina and c_jina_emb_mat is not None and split.cand_jina_emb is not None:
                c_jina_emb_mat[b, :cl] = split.cand_jina_emb[cs:ce]
            if t_lp_mat is not None and split.teacher_log_probs is not None:
                t_lp_mat[b, :cl] = split.teacher_log_probs[cs:ce]
            if c_ba_mat is not None and split.cand_block_a is not None:
                c_ba_mat[b, :cl] = split.cand_block_a[cs:ce]
            if c_bb_mat is not None and split.cand_block_b is not None:
                c_bb_mat[b, :cl] = split.cand_block_b[cs:ce]
            if c_bc_mat is not None and split.cand_block_c is not None:
                c_bc_mat[b, :cl] = split.cand_block_c[cs:ce]
            if c_be_mat is not None and split.cand_block_e is not None:
                c_be_mat[b, :cl] = split.cand_block_e[cs:ce]
            if c_a1_mat is not None and split.cand_a1 is not None:
                c_a1_mat[b, :cl] = split.cand_a1[cs:ce]
            if c_a2_mat is not None and split.cand_a2 is not None:
                c_a2_mat[b, :cl] = split.cand_a2[cs:ce]
            if c_a3_cos_mat is not None and split.cand_a3_cos is not None and c_a3_bits_mat is not None and split.cand_a3_cat_bits is not None:
                c_a3_cos_mat[b, :cl] = split.cand_a3_cos[cs:ce]
                c_a3_bits_mat[b, :cl] = split.cand_a3_cat_bits[cs:ce].astype(np.int32)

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

        c_valid_t = torch.from_numpy(c_valid_mat).to(dev)
        c_valid_f = c_valid_t.unsqueeze(-1).to(torch.float32)
        c_item_t = torch.from_numpy(c_item_mat).to(dev, dtype=torch.long)
        raw_x37_t = torch.from_numpy(c_x37_mat).to(dev)
        raw_d7 = torch.from_numpy(c_dense7_mat).to(dev)

        out: dict[str, torch.Tensor] = {
            "cand_valid": c_valid_t,
            "cand_is_pos": torch.from_numpy(c_pos_mat).to(dev),
            "cand_bp": torch.from_numpy(c_bp_mat).to(dev) * c_valid_t.to(torch.float32),
            "cand_raw_x37": raw_x37_t * c_valid_f,
            "cand_x37_norm": ((raw_x37_t - self.mean_37) / self.std_37) * c_valid_f,
            "cand_raw_dense7": raw_d7 * c_valid_f,
            "cand_feat_dense7_norm": ((raw_d7 - self.mean_dense7) / self.std_dense7) * c_valid_f,
            "cand_item_key": torch.where(c_valid_t, self.item_raw_key[c_item_t], torch.full_like(c_item_t, -3)),
            "gold_idx": torch.from_numpy(split.gold_idx[indices]).to(dev, dtype=torch.long),
            "trap": torch.from_numpy(split.trap[indices]).to(dev, dtype=torch.bool),
            "has_jina": torch.full((bsz,), 1.0 if split_has_jina else 0.0, dtype=torch.float32, device=dev),
        }
        if split.is_repeat_sess is not None:
            out["is_repeat_sess"] = torch.from_numpy(split.is_repeat_sess[indices]).to(dev, dtype=torch.bool)
        if t_lp_mat is not None:
            out["teacher_log_probs"] = torch.from_numpy(t_lp_mat).to(dev)
        if split.teacher_gate_probs is not None:
            out["teacher_gate_probs"] = torch.from_numpy(split.teacher_gate_probs[indices]).to(dev, dtype=torch.float32)

        if c_w2v8_mat is not None:
            raw_w2v8 = torch.from_numpy(c_w2v8_mat).to(dev)
            out["cand_raw_w2v8"] = raw_w2v8 * c_valid_f
            out["cand_feat_w2v8_norm"] = ((raw_w2v8 - self.mean_w2v8) / self.std_w2v8) * c_valid_f

        if self.use_jina and c_jina8_mat is not None:
            raw_j8 = torch.from_numpy(c_jina8_mat).to(dev)
            out["cand_raw_jina8"] = raw_j8 * c_valid_f
            out["cand_feat_jina8_norm"] = (
                ((raw_j8 - self.mean_jina8) / self.std_jina8) * c_valid_f
                if (split_has_jina and self.mean_jina8 is not None and self.std_jina8 is not None)
                else torch.zeros_like(raw_j8)
            )
        if self.use_jina_emb and c_jina_emb_mat is not None:
            out["cand_jina_emb"] = torch.from_numpy(c_jina_emb_mat).to(dev) * c_valid_f

        for flag, mat, m_t, s_t, tag in (
            (self.use_block_a, c_ba_mat, self.mean_block_a, self.std_block_a, "block_a"),
            (self.use_block_b, c_bb_mat, self.mean_block_b, self.std_block_b, "block_b"),
            (self.use_block_c, c_bc_mat, self.mean_block_c, self.std_block_c, "block_c"),
            (self.use_block_e, c_be_mat, self.mean_block_e, self.std_block_e, "block_e"),
            (self.use_a1, c_a1_mat, self.mean_a1, self.std_a1, "a1"),
            (self.use_a2, c_a2_mat, self.mean_a2, self.std_a2, "a2"),
        ):
            if flag and mat is not None:
                assert m_t is not None and s_t is not None, f"Missing norm stats for {tag}"
                raw_b = torch.from_numpy(mat).to(dev)
                out[f"cand_raw_{tag}"] = raw_b * c_valid_f
                out[f"cand_{tag}_norm"] = torch.clamp((raw_b - m_t) / s_t, -8.0, 8.0) * c_valid_f

        if self.use_a3 and c_a3_cos_mat is not None and c_a3_bits_mat is not None:
            assert split.sess_a3_act is not None and split.sess_a3_rec is not None and split.sess_a3_qcos is not None
            bits_t = torch.from_numpy(c_a3_bits_mat).to(dev, dtype=torch.int32)
            cat_m = ((bits_t.unsqueeze(-1) >> self._bit_shifts.view(1, 1, -1)) & 1).to(torch.float32) * c_valid_f
            out["cand_a3_cos"] = torch.from_numpy(c_a3_cos_mat).to(dev) * c_valid_f
            out["cand_a3_cat_match"] = cat_m
            out["sess_a3_act"] = torch.from_numpy(np.asarray(split.sess_a3_act[indices], dtype=np.int64)).to(dev)
            out["sess_a3_rec"] = torch.from_numpy(np.asarray(split.sess_a3_rec[indices], dtype=np.float32)).to(dev)
            out["sess_a3_qcos"] = torch.from_numpy(np.asarray(split.sess_a3_qcos[indices], dtype=np.float32)).to(dev)

        if self.use_block_e:
            out["sess_block_e"] = (
                torch.from_numpy(np.asarray(split.sess_block_e[indices], dtype=np.float32)).to(dev)
                if split.sess_block_e is not None
                else torch.zeros((bsz, SESS_DEMO_DIM), dtype=torch.float32, device=dev)
            )

        if self.use_e1:
            assert split.sess_persona12 is not None and self.mean_persona12 is not None and self.std_persona12 is not None
            raw_p12 = torch.from_numpy(np.asarray(split.sess_persona12[indices], dtype=np.float32)).to(dev)
            out["sess_persona12_norm"] = (raw_p12 - self.mean_persona12) / self.std_persona12

        if self.need_hist_seq:
            assert h_item_mat is not None and h_qidx_mat is not None and h_type_mat is not None
            assert h_rec_mat is not None and h_valid_mat is not None and h_lens is not None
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

            if self.use_w2v and self.item_w2v is not None and self.query_w2v is not None:
                out["query_w2v"] = self.query_w2v[q_bank_t].float()
                out["cand_w2v"] = self.item_w2v[c_item_t].float() * c_valid_f
                out["hist_w2v"] = (
                    torch.where((h_type_t == 3).unsqueeze(-1), self.query_w2v[h_qidx_t], self.item_w2v[h_item_t]).float()
                    * h_valid_t.unsqueeze(-1).to(torch.float32)
                )
        return out
