"""GPU Collator for `DPSESTRanker` with strict `PERMITTED_PURE_NEURAL_BATCH_KEYS` enforcement for Arms S0..S3."""
from __future__ import annotations

import numpy as np
import torch

from . import CLOSED_DPSEST_ARMS, JINA_EMB_DIM, L_EV_DEFAULT, L_Q_DEFAULT, MRL_DIM, PURE_NEURAL_ARMS
from .market_prior import DPSESTBanks, DPSESTNormStats, DPSESTSplit, MARKET_PRIOR_DIM, assert_pure_neural_split_clean

PERMITTED_PURE_NEURAL_BATCH_KEYS: frozenset[str] = frozenset(
    {
        "cand_valid",
        "gold_idx",
        "cand_is_pos",
        "trap",
        "is_repeat_sess",
        "has_jina",
        "cand_bp",
        "cand_market29_raw",
        "cand_market29_norm",
        "cand_jina_emb",
        "cand_qwen_mrl",
        "cand_has_qwen",
        "query_qwen_mrl",
        "query_has_qwen",
        "ev_qwen_mrl",
        "ev_valid",
        "ev_has_qwen",
        "ev_action",
        "ev_log_dt",
        "ev_rel5",
        "qtraj_qwen_mrl",
        "qtraj_valid",
        "qtraj_has_qwen",
        "qtraj_log_dt",
        "qtraj_had_click",
        "qtraj_had_buy",
        "qtraj_same_q",
        "teacher_log_probs",
        "teacher_gate_probs",
    }
)


class DPSESTGPUCollator:
    """High-throughput GPU collator keeping frozen Qwen3-8B-MRL256 & boolean relation lookup tables in VRAM."""

    def __init__(
        self,
        arm: str,
        banks: DPSESTBanks,
        norm: DPSESTNormStats,
        device: str = "cuda",
    ) -> None:
        if arm not in CLOSED_DPSEST_ARMS:
            raise ValueError(f"Unknown arm={arm!r}")
        self.arm = arm
        self.is_pure_neural = arm in PURE_NEURAL_ARMS
        self.use_v12 = arm == "dp_s4_plus_v12"
        self.use_stream = arm != "dp_s0_market_only"
        self.dev = torch.device(device)

        self.item_mrl_gpu = torch.as_tensor(banks.item_qwen_mrl256, dtype=torch.float16, device=self.dev)
        self.query_mrl_gpu = torch.as_tensor(banks.query_qwen_mrl256, dtype=torch.float16, device=self.dev)
        self.n_i_mrl = int(self.item_mrl_gpu.shape[0])
        self.n_q_mrl = int(self.query_mrl_gpu.shape[0])

        self.ext_cat_gpu = torch.as_tensor(banks.ext_item_cat_id, dtype=torch.int32, device=self.dev)
        self.ext_br_gpu = torch.as_tensor(banks.ext_item_brand_id, dtype=torch.int32, device=self.dev)
        self.ext_sel_gpu = torch.as_tensor(banks.ext_item_seller_id, dtype=torch.int32, device=self.dev)
        self.n_ext_rel = int(self.ext_cat_gpu.shape[0])

        self.mean_m29 = torch.as_tensor(norm.mean_market29, dtype=torch.float32, device=self.dev)
        self.inv_std_m29 = torch.as_tensor(1.0 / np.maximum(norm.std_market29, 1e-5), dtype=torch.float32, device=self.dev)

        if self.use_v12:
            assert banks.item_raw_key is not None and banks.item_w2v is not None and banks.query_w2v is not None
            self.v12_irk_gpu = torch.as_tensor(banks.item_raw_key, dtype=torch.int64, device=self.dev)
            self.v12_iw2v_gpu = torch.as_tensor(banks.item_w2v, dtype=torch.float16, device=self.dev)
            self.v12_qw2v_gpu = torch.as_tensor(banks.query_w2v, dtype=torch.float16, device=self.dev)
            self.n_v12_items = int(self.v12_irk_gpu.shape[0])
            self.n_v12_queries = int(self.v12_qw2v_gpu.shape[0])
            assert norm.mean_37 is not None and norm.std_37 is not None
            assert norm.mean_w2v8 is not None and norm.std_w2v8 is not None
            assert norm.mean_dense7 is not None and norm.std_dense7 is not None
            assert norm.mean_jina8 is not None and norm.std_jina8 is not None
            assert norm.mean_persona12 is not None and norm.std_persona12 is not None
            assert norm.mean_block_a is not None and norm.std_block_a is not None
            assert norm.mean_block_b is not None and norm.std_block_b is not None
            assert norm.mean_block_c is not None and norm.std_block_c is not None
            self.m37 = torch.as_tensor(norm.mean_37, dtype=torch.float32, device=self.dev)
            self.is37 = torch.as_tensor(1.0 / np.maximum(norm.std_37, 1e-5), dtype=torch.float32, device=self.dev)
            self.mw8 = torch.as_tensor(norm.mean_w2v8, dtype=torch.float32, device=self.dev)
            self.isw8 = torch.as_tensor(1.0 / np.maximum(norm.std_w2v8, 1e-5), dtype=torch.float32, device=self.dev)
            self.md7 = torch.as_tensor(norm.mean_dense7, dtype=torch.float32, device=self.dev)
            self.isd7 = torch.as_tensor(1.0 / np.maximum(norm.std_dense7, 1e-5), dtype=torch.float32, device=self.dev)
            self.mj8 = torch.as_tensor(norm.mean_jina8, dtype=torch.float32, device=self.dev)
            self.isj8 = torch.as_tensor(1.0 / np.maximum(norm.std_jina8, 1e-5), dtype=torch.float32, device=self.dev)
            self.mp12 = torch.as_tensor(norm.mean_persona12, dtype=torch.float32, device=self.dev)
            self.isp12 = torch.as_tensor(1.0 / np.maximum(norm.std_persona12, 1e-5), dtype=torch.float32, device=self.dev)
            self.mba = torch.as_tensor(norm.mean_block_a, dtype=torch.float32, device=self.dev)
            self.isba = torch.as_tensor(1.0 / np.maximum(norm.std_block_a, 1e-5), dtype=torch.float32, device=self.dev)
            self.mbb = torch.as_tensor(norm.mean_block_b, dtype=torch.float32, device=self.dev)
            self.isbb = torch.as_tensor(1.0 / np.maximum(norm.std_block_b, 1e-5), dtype=torch.float32, device=self.dev)
            self.mbc = torch.as_tensor(norm.mean_block_c, dtype=torch.float32, device=self.dev)
            self.isbc = torch.as_tensor(1.0 / np.maximum(norm.std_block_c, 1e-5), dtype=torch.float32, device=self.dev)

    def collate(self, split: DPSESTSplit, row_indices: np.ndarray) -> dict[str, torch.Tensor]:
        if self.is_pure_neural:
            assert_pure_neural_split_clean(split, self.arm)
        idx = np.asarray(row_indices, dtype=np.int64)
        bsz = int(len(idx))
        starts = split.cand_indptr[idx]
        ends = split.cand_indptr[idx + 1]
        lens = ends - starts
        max_c = max(1, int(lens.max()))

        c_val_np = np.zeros((bsz, max_c), dtype=np.bool_)
        c_lid_np = np.zeros((bsz, max_c), dtype=np.int32)
        c_pos_np = np.zeros((bsz, max_c), dtype=np.bool_)
        c_bp_np = np.zeros((bsz, max_c), dtype=np.float32)
        c_m29_np = np.zeros((bsz, max_c, MARKET_PRIOR_DIM), dtype=np.float16)
        c_jemb_np = np.zeros((bsz, max_c, JINA_EMB_DIM), dtype=np.float16)
        has_tlp = split.teacher_log_probs is not None
        c_tlp_np = np.zeros((bsz, max_c), dtype=np.float32) if has_tlp else None

        for b_i, r_i in enumerate(idx.tolist()):
            cs, ce = int(starts[b_i]), int(ends[b_i])
            nc = ce - cs
            c_val_np[b_i, :nc] = True
            c_lid_np[b_i, :nc] = split.cand_ext_lid[cs:ce]
            c_pos_np[b_i, :nc] = split.cand_is_pos[cs:ce]
            c_bp_np[b_i, :nc] = split.cand_bp[cs:ce]
            c_m29_np[b_i, :nc] = split.cand_market29[cs:ce]
            if split.has_jina and split.cand_jina_emb is not None:
                c_jemb_np[b_i, :nc] = split.cand_jina_emb[cs:ce]
            if c_tlp_np is not None and split.teacher_log_probs is not None:
                c_tlp_np[b_i, :nc] = split.teacher_log_probs[cs:ce]

        c_valid = torch.as_tensor(c_val_np, dtype=torch.bool, device=self.dev)
        c_valid_f = c_valid.unsqueeze(-1).float()
        c_lid_t = torch.as_tensor(c_lid_np, dtype=torch.long, device=self.dev)
        q_idx_t = torch.as_tensor(split.query_bank_idx[idx], dtype=torch.long, device=self.dev)

        c_has_qwen = c_valid & (c_lid_t > 0) & (c_lid_t < self.n_i_mrl)
        c_qwen_idx = torch.where(c_has_qwen, c_lid_t, torch.zeros_like(c_lid_t))
        cand_qwen = self.item_mrl_gpu[c_qwen_idx].float() * c_has_qwen.unsqueeze(-1).float()

        q_has_qwen = (q_idx_t > 0) & (q_idx_t < self.n_q_mrl)
        q_qwen_idx = torch.where(q_has_qwen, q_idx_t, torch.zeros_like(q_idx_t))
        query_qwen = self.query_mrl_gpu[q_qwen_idx].float() * q_has_qwen.unsqueeze(-1).float()

        m29_raw = torch.as_tensor(c_m29_np, dtype=torch.float32, device=self.dev) * c_valid_f
        m29_norm = ((m29_raw - self.mean_m29) * self.inv_std_m29) * c_valid_f
        if not split.has_jina:
            m29_norm[..., 25:29] = 0.0

        batch: dict[str, torch.Tensor] = {
            "cand_valid": c_valid,
            "gold_idx": torch.as_tensor(split.gold_idx[idx], dtype=torch.long, device=self.dev),
            "cand_is_pos": torch.as_tensor(c_pos_np, dtype=torch.bool, device=self.dev),
            "trap": torch.as_tensor(split.trap[idx], dtype=torch.bool, device=self.dev),
            "is_repeat_sess": torch.as_tensor(split.is_repeat_sess[idx], dtype=torch.bool, device=self.dev),
            "has_jina": torch.full((bsz,), 1.0 if split.has_jina else 0.0, dtype=torch.float32, device=self.dev),
            "cand_bp": torch.as_tensor(c_bp_np, dtype=torch.float32, device=self.dev) * c_valid.float(),
            "cand_market29_raw": m29_raw,
            "cand_market29_norm": m29_norm,
            "cand_jina_emb": torch.as_tensor(c_jemb_np, dtype=torch.float32, device=self.dev) * c_valid_f,
            "cand_qwen_mrl": cand_qwen,
            "cand_has_qwen": c_has_qwen,
            "query_qwen_mrl": query_qwen,
            "query_has_qwen": q_has_qwen,
        }
        if c_tlp_np is not None and split.teacher_gate_probs is not None:
            batch["teacher_log_probs"] = torch.as_tensor(c_tlp_np, dtype=torch.float32, device=self.dev)
            batch["teacher_gate_probs"] = torch.as_tensor(split.teacher_gate_probs[idx], dtype=torch.float32, device=self.dev)

        if self.use_stream:
            assert split.ev_ext_lid is not None and split.ev_action is not None
            assert split.ev_log_dt is not None and split.ev_same_query is not None
            assert split.qtraj_q_idx is not None and split.qtraj_log_dt is not None and split.qtraj_flags is not None

            ev_lid_t = torch.as_tensor(split.ev_ext_lid[idx], dtype=torch.long, device=self.dev)
            ev_act_t = torch.as_tensor(split.ev_action[idx], dtype=torch.long, device=self.dev)
            ev_ldt_t = torch.as_tensor(split.ev_log_dt[idx], dtype=torch.float32, device=self.dev)
            ev_sq_t = torch.as_tensor(split.ev_same_query[idx] > 0, dtype=torch.bool, device=self.dev)

            ev_valid = ev_act_t > 0
            ev_has_qwen = ev_valid & (ev_lid_t > 0) & (ev_lid_t < self.n_i_mrl)
            ev_qwen_idx = torch.where(ev_has_qwen, ev_lid_t, torch.zeros_like(ev_lid_t))
            ev_qwen = self.item_mrl_gpu[ev_qwen_idx].float() * ev_has_qwen.unsqueeze(-1).float()

            # Compute 5 boolean equality relations strictly inside collator; NEVER expose raw IDs to model!
            c_in_rel = c_valid & (c_lid_t > 0) & (c_lid_t < self.n_ext_rel)
            e_in_rel = ev_valid & (ev_lid_t > 0) & (ev_lid_t < self.n_ext_rel)
            c_rlid = torch.where(c_in_rel, c_lid_t, torch.zeros_like(c_lid_t))
            e_rlid = torch.where(e_in_rel, ev_lid_t, torch.zeros_like(ev_lid_t))
            pair_ok = c_valid.unsqueeze(2) & ev_valid.unsqueeze(1)

            c_cat, e_cat = self.ext_cat_gpu[c_rlid], self.ext_cat_gpu[e_rlid]
            c_br, e_br = self.ext_br_gpu[c_rlid], self.ext_br_gpu[e_rlid]
            c_sel, e_sel = self.ext_sel_gpu[c_rlid], self.ext_sel_gpu[e_rlid]

            r_item = pair_ok & (c_lid_t.unsqueeze(2) > 0) & (c_lid_t.unsqueeze(2) == ev_lid_t.unsqueeze(1))
            r_cat = pair_ok & (c_cat.unsqueeze(2) > 0) & (c_cat.unsqueeze(2) == e_cat.unsqueeze(1))
            r_br = pair_ok & (c_br.unsqueeze(2) > 0) & (c_br.unsqueeze(2) == e_br.unsqueeze(1))
            r_sel = pair_ok & (c_sel.unsqueeze(2) > 0) & (c_sel.unsqueeze(2) == e_sel.unsqueeze(1))
            r_q = pair_ok & ev_sq_t.unsqueeze(1)
            ev_rel5 = torch.stack([r_item, r_cat, r_br, r_sel, r_q], dim=-1).float()

            qt_q_t = torch.as_tensor(split.qtraj_q_idx[idx], dtype=torch.long, device=self.dev)
            qt_ldt_t = torch.as_tensor(split.qtraj_log_dt[idx], dtype=torch.float32, device=self.dev)
            qt_flg_t = torch.as_tensor(split.qtraj_flags[idx], dtype=torch.long, device=self.dev)
            qt_valid = (qt_flg_t & 8) > 0
            qt_has_qwen = qt_valid & (qt_q_t > 0) & (qt_q_t < self.n_q_mrl)
            qt_qwen_idx = torch.where(qt_has_qwen, qt_q_t, torch.zeros_like(qt_q_t))
            qt_qwen = self.query_mrl_gpu[qt_qwen_idx].float() * qt_has_qwen.unsqueeze(-1).float()

            batch.update(
                {
                    "ev_qwen_mrl": ev_qwen,
                    "ev_valid": ev_valid,
                    "ev_has_qwen": ev_has_qwen,
                    "ev_action": ev_act_t,
                    "ev_log_dt": ev_ldt_t * ev_valid.float(),
                    "ev_rel5": ev_rel5,
                    "qtraj_qwen_mrl": qt_qwen,
                    "qtraj_valid": qt_valid,
                    "qtraj_has_qwen": qt_has_qwen,
                    "qtraj_log_dt": qt_ldt_t * qt_valid.float(),
                    "qtraj_had_click": ((qt_flg_t & 1) > 0).float() * qt_valid.float(),
                    "qtraj_had_buy": ((qt_flg_t & 2) > 0).float() * qt_valid.float(),
                    "qtraj_same_q": ((qt_flg_t & 4) > 0).float() * qt_valid.float(),
                }
            )
        else:
            batch.update(
                {
                    "ev_qwen_mrl": torch.zeros((bsz, 1, MRL_DIM), dtype=torch.float32, device=self.dev),
                    "ev_valid": torch.zeros((bsz, 1), dtype=torch.bool, device=self.dev),
                    "ev_has_qwen": torch.zeros((bsz, 1), dtype=torch.bool, device=self.dev),
                    "ev_action": torch.zeros((bsz, 1), dtype=torch.long, device=self.dev),
                    "ev_log_dt": torch.zeros((bsz, 1), dtype=torch.float32, device=self.dev),
                    "ev_rel5": torch.zeros((bsz, max_c, 1, 5), dtype=torch.float32, device=self.dev),
                    "qtraj_qwen_mrl": torch.zeros((bsz, 1, MRL_DIM), dtype=torch.float32, device=self.dev),
                    "qtraj_valid": torch.zeros((bsz, 1), dtype=torch.bool, device=self.dev),
                    "qtraj_has_qwen": torch.zeros((bsz, 1), dtype=torch.bool, device=self.dev),
                    "qtraj_log_dt": torch.zeros((bsz, 1), dtype=torch.float32, device=self.dev),
                    "qtraj_had_click": torch.zeros((bsz, 1), dtype=torch.float32, device=self.dev),
                    "qtraj_had_buy": torch.zeros((bsz, 1), dtype=torch.float32, device=self.dev),
                    "qtraj_same_q": torch.zeros((bsz, 1), dtype=torch.float32, device=self.dev),
                }
            )

        if self.use_v12:
            self._attach_s4_v12_tensors(batch, split, idx, starts, ends, max_c, c_valid, c_valid_f, c_lid_t, q_idx_t)
        else:
            extra_keys = set(batch.keys()) - PERMITTED_PURE_NEURAL_BATCH_KEYS
            if extra_keys:
                raise AssertionError(f"PURE NEURAL BATCH VIOLATION on arm={self.arm}: unexpected keys {sorted(extra_keys)}")
        return batch

    def _attach_s4_v12_tensors(
        self, batch: dict[str, torch.Tensor], split: DPSESTSplit, idx: np.ndarray,
        starts: np.ndarray, ends: np.ndarray, max_c: int,
        c_valid: torch.Tensor, c_valid_f: torch.Tensor, c_lid_t: torch.Tensor, q_idx_t: torch.Tensor,
    ) -> None:
        assert split.v12_cand_x37 is not None and split.v12_cand_w2v8 is not None
        assert split.v12_cand_dense7 is not None and split.v12_cand_jina8 is not None
        assert split.v12_sess_persona12 is not None
        assert split.v12_cand_block_a is not None and split.v12_cand_block_b is not None and split.v12_cand_block_c is not None
        assert split.v12_hist_indptr is not None and split.v12_hist_local_item is not None
        assert split.v12_hist_type_id is not None and split.v12_hist_recency is not None

        bsz = len(idx)
        x37_np = np.zeros((bsz, max_c, 37), dtype=np.float16)
        w8_np = np.zeros((bsz, max_c, 8), dtype=np.float16)
        d7_np = np.zeros((bsz, max_c, 7), dtype=np.float16)
        j8_np = np.zeros((bsz, max_c, 8), dtype=np.float16)
        ba_np = np.zeros((bsz, max_c, 16), dtype=np.float16)
        bb_np = np.zeros((bsz, max_c, 18), dtype=np.float16)
        bc_np = np.zeros((bsz, max_c, 12), dtype=np.float16)

        h_starts = split.v12_hist_indptr[idx]
        h_ends = split.v12_hist_indptr[idx + 1]
        h_lens = h_ends - h_starts
        max_h = max(1, int(h_lens.max()))
        h_val_np = np.zeros((bsz, max_h), dtype=np.bool_)
        h_lid_np = np.zeros((bsz, max_h), dtype=np.int32)
        h_typ_np = np.zeros((bsz, max_h), dtype=np.uint8)
        h_rec_np = np.zeros((bsz, max_h), dtype=np.float16)

        for b_i, r_i in enumerate(idx.tolist()):
            cs, ce = int(starts[b_i]), int(ends[b_i])
            nc = ce - cs
            x37_np[b_i, :nc] = split.v12_cand_x37[cs:ce]
            w8_np[b_i, :nc] = split.v12_cand_w2v8[cs:ce]
            d7_np[b_i, :nc] = split.v12_cand_dense7[cs:ce]
            j8_np[b_i, :nc] = split.v12_cand_jina8[cs:ce]
            ba_np[b_i, :nc] = split.v12_cand_block_a[cs:ce]
            bb_np[b_i, :nc] = split.v12_cand_block_b[cs:ce]
            bc_np[b_i, :nc] = split.v12_cand_block_c[cs:ce]
            hs, he = int(h_starts[b_i]), int(h_ends[b_i])
            nh = he - hs
            if nh > 0:
                h_val_np[b_i, :nh] = True
                h_lid_np[b_i, :nh] = split.v12_hist_local_item[hs:he]
                h_typ_np[b_i, :nh] = split.v12_hist_type_id[hs:he]
                h_rec_np[b_i, :nh] = split.v12_hist_recency[hs:he]

        rx37 = torch.as_tensor(x37_np, dtype=torch.float32, device=self.dev) * c_valid_f
        rw8 = torch.as_tensor(w8_np, dtype=torch.float32, device=self.dev) * c_valid_f
        rd7 = torch.as_tensor(d7_np, dtype=torch.float32, device=self.dev) * c_valid_f
        rj8 = torch.as_tensor(j8_np, dtype=torch.float32, device=self.dev) * c_valid_f
        rba = torch.as_tensor(ba_np, dtype=torch.float32, device=self.dev) * c_valid_f
        rbb = torch.as_tensor(bb_np, dtype=torch.float32, device=self.dev) * c_valid_f
        rbc = torch.as_tensor(bc_np, dtype=torch.float32, device=self.dev) * c_valid_f
        p12 = torch.as_tensor(split.v12_sess_persona12[idx], dtype=torch.float32, device=self.dev)

        c_in_v12 = c_valid & (c_lid_t > 0) & (c_lid_t < self.n_v12_items)
        c_v12_idx = torch.where(c_in_v12, c_lid_t, torch.zeros_like(c_lid_t))
        q_in_v12 = (q_idx_t > 0) & (q_idx_t < self.n_v12_queries)
        q_v12_idx = torch.where(q_in_v12, q_idx_t, torch.zeros_like(q_idx_t))

        h_valid = torch.as_tensor(h_val_np, dtype=torch.bool, device=self.dev)
        h_lid_t = torch.as_tensor(h_lid_np, dtype=torch.long, device=self.dev)
        h_in_v12 = h_valid & (h_lid_t > 0) & (h_lid_t < self.n_v12_items)
        h_v12_idx = torch.where(h_in_v12, h_lid_t, torch.zeros_like(h_lid_t))

        batch.update(
            {
                "cand_raw_x37": rx37, "cand_x37_norm": ((rx37 - self.m37) * self.is37) * c_valid_f,
                "cand_raw_w2v8": rw8, "cand_feat_w2v8_norm": ((rw8 - self.mw8) * self.isw8) * c_valid_f,
                "cand_raw_dense7": rd7, "cand_feat_dense7_norm": ((rd7 - self.md7) * self.isd7) * c_valid_f,
                "cand_raw_jina8": rj8, "cand_feat_jina8_norm": ((rj8 - self.mj8) * self.isj8) * c_valid_f,
                "sess_persona12_norm": (p12 - self.mp12) * self.isp12,
                "cand_raw_block_a": rba, "cand_block_a_norm": ((rba - self.mba) * self.isba) * c_valid_f,
                "cand_raw_block_b": rbb, "cand_block_b_norm": ((rbb - self.mbb) * self.isbb) * c_valid_f,
                "cand_raw_block_c": rbc, "cand_block_c_norm": ((rbc - self.mbc) * self.isbc) * c_valid_f,
                "cand_w2v": self.v12_iw2v_gpu[c_v12_idx].float() * c_in_v12.unsqueeze(-1).float(),
                "query_w2v": self.v12_qw2v_gpu[q_v12_idx].float() * q_in_v12.unsqueeze(-1).float(),
                "cand_item_key": self.v12_irk_gpu[c_v12_idx],
                "hist_valid": h_valid,
                "hist_lengths": torch.as_tensor(h_lens, dtype=torch.long, device=self.dev),
                "hist_type_id": torch.as_tensor(h_typ_np, dtype=torch.long, device=self.dev),
                "hist_recency": torch.as_tensor(h_rec_np, dtype=torch.float32, device=self.dev),
                "hist_w2v": self.v12_iw2v_gpu[h_v12_idx].float() * h_in_v12.unsqueeze(-1).float(),
                "hist_item_key": self.v12_irk_gpu[h_v12_idx],
            }
        )
