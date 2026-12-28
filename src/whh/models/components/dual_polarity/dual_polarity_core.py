"""Strictly causal mathematical primitives for V13 Block A+ (Sub-blocks A1, A2, and A3)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import A3_TIMELINE_LEN, BLOCK_A1_DIM, BLOCK_A2_DIM, TRAIN_CUT

MAX_BUY_HIST, MAX_CLK_HIST, MAX_REJ_HIST, MAX_SKIP_HIST = 32, 32, 32, 48


def within_session_zscore(vec: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Zero-mean unit-std within a candidate slate; returns all-zeros if variance ~0."""
    v = np.asarray(vec, dtype=np.float32)
    if v.size <= 1:
        return np.zeros_like(v, dtype=np.float32)
    sd = float(v.std())
    if sd <= 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    return ((v - float(v.mean())) / (sd + eps)).astype(np.float32)


def within_session_rank_pct(vec: np.ndarray) -> np.ndarray:
    """Tie-invariant within-session rank percentile in [0.0, 1.0] (0.5 if constant or size<=1)."""
    v = np.asarray(vec, dtype=np.float64)
    n = v.size
    if n <= 1 or float(v.max() - v.min()) <= 1e-8:
        return np.full(n, 0.5, dtype=np.float32)
    order = np.argsort(v, kind="mergesort")
    v_sorted = v[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(v_sorted[j] - v_sorted[i]) <= 1e-9:
            j += 1
        avg_rk = 0.5 * float(i + (j - 1))
        ranks[order[i:j]] = avg_rk / float(n - 1)
        i = j
    return ranks.astype(np.float32)


@dataclass
class SessionCausalBuckets:
    """Compact `< T` causal user history buckets & 16-event action timeline for one session."""

    bought_lids: np.ndarray  # [<=32] int32
    clicked_lids: np.ndarray  # [<=32] int32
    rejected_lids: np.ndarray  # [<=32] int32 (clicked <T and NEVER bought <T)
    skipped_lids: np.ndarray  # [<=48] int32 (exposed <T and NEVER clicked/bought <T)
    tl_lids: np.ndarray  # [16] int32 (0 = pad)
    tl_act: np.ndarray  # [16] uint8 (0=pad, 1=bought, 2=clicked_nobuy, 3=skipped)
    tl_rec: np.ndarray  # [16, 2] float16 ([log1p(T - t)/14, log1p(cnt)])


def extract_user_aplus_history_for_session(
    sid: int,
    T: int,
    prior_user_sessions: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
) -> SessionCausalBuckets:
    """Extracts strictly `< T` (`ev_t < T` & `ev_sid != sid`) A1 sets and A3 16-step timeline.

    HARD ASSERTS zero future or same-session events on 100% of user history rows!
    """
    buy_last_t: dict[int, int] = {}
    buy_cnt: dict[int, int] = {}
    clk_last_t: dict[int, int] = {}
    clk_cnt: dict[int, int] = {}
    skip_last_t: dict[int, int] = {}
    skip_cnt: dict[int, int] = {}
    sampled_skip_lids: set[int] = set()

    prev_t = -1
    for ev_t, ev_sid, ev_cands, ev_clk, ev_pur in prior_user_sessions:
        if ev_t >= T:
            raise AssertionError(f"HARD CAUSAL VIOLATION (sid={sid}, T={T}): future/equal event ev_t={ev_t} >= T")
        if ev_sid == sid:
            raise AssertionError(f"HARD SAME-SESSION LEAKAGE (sid={sid}): ev_sid == sid")
        if ev_t < prev_t:
            raise AssertionError(f"Non-chronological prior sessions (sid={sid}): {ev_t} < {prev_t}")
        prev_t = ev_t

        p_list = [int(x) for x in ev_pur if int(x) > 0]
        k_list = [int(x) for x in ev_clk if int(x) > 0]
        c_list = [int(x) for x in ev_cands if int(x) > 0]

        pur_set = set(p_list)
        eng_set = set(k_list) | pur_set
        for lid in pur_set:
            buy_last_t[lid] = ev_t
            buy_cnt[lid] = buy_cnt.get(lid, 0) + 1
        for lid in eng_set:
            clk_last_t[lid] = ev_t
            clk_cnt[lid] = clk_cnt.get(lid, 0) + 1

        ses_skips: list[int] = []
        seen_c: set[int] = set()
        for lid in c_list:
            if lid in seen_c or lid in eng_set:
                continue
            seen_c.add(lid)
            skip_last_t[lid] = ev_t
            skip_cnt[lid] = skip_cnt.get(lid, 0) + 1
            ses_skips.append(lid)

        # Keep up to 2 representative skipped items per prior session for the 16-step timeline
        # (prioritizing repeatedly-skipped items first, then top-exposed position) so skips never drown out clicks/buys
        if ses_skips:
            ses_skips.sort(key=lambda x: -skip_cnt[x])
            for lid in ses_skips[:2]:
                sampled_skip_lids.add(lid)

    bought_sorted = sorted(buy_last_t.keys(), key=lambda k: (-buy_last_t[k], -buy_cnt[k]))[:MAX_BUY_HIST]
    clicked_sorted = sorted(clk_last_t.keys(), key=lambda k: (-clk_last_t[k], -clk_cnt[k]))[:MAX_CLK_HIST]
    rej_keys = [k for k in clk_last_t if k not in buy_last_t]
    rejected_sorted = sorted(rej_keys, key=lambda k: (-clk_last_t[k], -clk_cnt[k]))[:MAX_REJ_HIST]
    pure_skip_keys = [k for k in skip_last_t if (k not in clk_last_t and k not in buy_last_t)]
    skipped_sorted = sorted(
        pure_skip_keys,
        key=lambda k: (-(1 if skip_cnt[k] >= 2 else 0), -skip_last_t[k], -skip_cnt[k]),
    )[:MAX_SKIP_HIST]

    # Build chronological 16-event mixed timeline across (1=bought, 2=clicked_nobuy, 3=skipped)
    tl_events: list[tuple[int, int, int, int]] = []  # (last_t, act_id, lid, cnt)
    for lid in buy_last_t:
        tl_events.append((buy_last_t[lid], 1, lid, buy_cnt[lid]))
    for lid in rej_keys:
        tl_events.append((clk_last_t[lid], 2, lid, clk_cnt[lid]))
    tl_skip_pool = [k for k in pure_skip_keys if (k in sampled_skip_lids or skip_cnt[k] >= 2)]
    for lid in tl_skip_pool:
        tl_events.append((skip_last_t[lid], 3, lid, skip_cnt[lid]))

    # Sort descending by time (tie-break: bought > clicked_nobuy > skipped) to select 16 most recent, then sort ascending
    tl_events.sort(key=lambda x: (-x[0], x[1], -x[3]))
    recent16 = sorted(tl_events[:A3_TIMELINE_LEN], key=lambda x: (x[0], x[1]))

    tl_lids = np.zeros(A3_TIMELINE_LEN, dtype=np.int32)
    tl_act = np.zeros(A3_TIMELINE_LEN, dtype=np.uint8)
    tl_rec = np.zeros((A3_TIMELINE_LEN, 2), dtype=np.float16)
    for idx, (ev_t, act_id, lid, cnt) in enumerate(recent16):
        assert ev_t < T, f"Timeline causal violation: ev_t={ev_t} >= T={T}"
        tl_lids[idx] = lid
        tl_act[idx] = act_id
        tl_rec[idx, 0] = np.float16(math.log1p(max(0, T - ev_t)) / 14.0)
        tl_rec[idx, 1] = np.float16(math.log1p(cnt))

    return SessionCausalBuckets(
        bought_lids=np.array(bought_sorted, dtype=np.int32),
        clicked_lids=np.array(clicked_sorted, dtype=np.int32),
        rejected_lids=np.array(rejected_sorted, dtype=np.int32),
        skipped_lids=np.array(skipped_sorted, dtype=np.int32),
        tl_lids=tl_lids,
        tl_act=tl_act,
        tl_rec=tl_rec,
    )


class CausalClickbaitFunnelTracker:
    """Strictly `< bucket` (`< TRAIN_CUT`) global click-without-buy & impression-skip funnel tracker (Sub-block A2)."""

    def __init__(self, n_local_items: int, n_qi_pairs: int, n_sellers: int, train_cut: int = TRAIN_CUT) -> None:
        self.train_cut = int(train_cut)
        self.item_imp = np.zeros(n_local_items + 1, dtype=np.float32)
        self.item_clk = np.zeros(n_local_items + 1, dtype=np.float32)
        self.item_pur = np.zeros(n_local_items + 1, dtype=np.float32)
        self.qi_clk = np.zeros(n_qi_pairs + 1, dtype=np.float32)
        self.qi_pur = np.zeros(n_qi_pairs + 1, dtype=np.float32)
        self.sel_clk = np.zeros(n_sellers + 1, dtype=np.float32)
        self.sel_pur = np.zeros(n_sellers + 1, dtype=np.float32)
        self.cur_edge = 0
        self.max_event_t = -1

    def advance_bucket(
        self, next_edge: int, max_bucket_t: int, imp_lids: np.ndarray, clk_lids: np.ndarray, pur_lids: np.ndarray,
        clk_sels: np.ndarray, pur_sels: np.ndarray, clk_qids: np.ndarray, pur_qids: np.ndarray,
    ) -> None:
        if next_edge > self.train_cut:
            raise AssertionError(f"HARD SEAL VIOLATION in A2: next_edge={next_edge} > TRAIN_CUT={self.train_cut}")
        if next_edge < self.cur_edge:
            raise AssertionError(f"Backward bucket edge in A2: {next_edge} < {self.cur_edge}")
        if max_bucket_t >= next_edge:
            raise AssertionError(f"Causal leak into A2 bucket: max_bucket_t={max_bucket_t} >= next_edge={next_edge}")
        if max_bucket_t > self.max_event_t:
            self.max_event_t = max_bucket_t
        for arr, dst in (
            (imp_lids, self.item_imp), (clk_lids, self.item_clk), (pur_lids, self.item_pur),
            (clk_sels, self.sel_clk), (pur_sels, self.sel_pur), (clk_qids, self.qi_clk), (pur_qids, self.qi_pur),
        ):
            if arr.size > 0 and np.any(arr > 0):
                np.add.at(dst, arr[arr > 0], 1.0)
        self.cur_edge = int(next_edge)

    def featurize_session(
        self, T_session: int, cand_lids: np.ndarray, cand_qids: np.ndarray, cand_sels: np.ndarray,
    ) -> np.ndarray:
        """Computes `[n_c, 12]` Sub-block A2 strictly from `< cur_edge <= T_session` counters."""
        if self.cur_edge > T_session:
            raise AssertionError(f"HARD CAUSAL VIOLATION in A2: cur_edge={self.cur_edge} > T_session={T_session}")
        n_c = int(len(cand_lids))
        out = np.zeros((n_c, BLOCK_A2_DIM), dtype=np.float32)
        if n_c == 0:
            return out

        m_it = (cand_lids > 0).astype(np.float32)
        m_qi = (cand_qids > 0).astype(np.float32)
        m_sl = (cand_sels > 0).astype(np.float32)

        i_imp = self.item_imp[cand_lids]
        i_clk = self.item_clk[cand_lids]
        i_pur = self.item_pur[cand_lids]
        q_clk = self.qi_clk[cand_qids]
        q_pur = self.qi_pur[cand_qids]
        s_clk = self.sel_clk[cand_sels]
        s_pur = self.sel_pur[cand_sels]

        r_icnb = (np.maximum(0.0, i_clk - i_pur) / (i_clk + 10.0)) * m_it
        r_qcnb = (np.maximum(0.0, q_clk - q_pur) / (q_clk + 5.0)) * m_qi
        r_scnb = (np.maximum(0.0, s_clk - s_pur) / (s_clk + 20.0)) * m_sl
        r_iskp = (np.maximum(0.0, i_imp - i_clk) / (i_imp + 20.0)) * m_it

        out[:, 0] = r_icnb
        out[:, 1] = r_qcnb
        out[:, 2] = r_scnb
        out[:, 3] = r_iskp
        for col in range(4):
            out[:, 4 + col] = within_session_zscore(out[:, col])
            out[:, 8 + col] = within_session_rank_pct(out[:, col])
        return out


def compute_batch_a1_and_a3_torch(
    cand_lids_list: list[np.ndarray],
    q_bids: np.ndarray,
    buckets_list: list[SessionCausalBuckets],
    local_item_cat: np.ndarray,
    sub_lids_sorted: np.ndarray,
    sub_item_embs_gpu: torch.Tensor,
    q_embs_gpu: torch.Tensor,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Batched GPU Tensor-Core cosine extractor for Sub-block A1 (16d) and Sub-block A3 (16-step timeline)."""
    bsz = len(cand_lids_list)
    dev = sub_item_embs_gpu.device
    dt = sub_item_embs_gpu.dtype
    max_c = max((len(x) for x in cand_lids_list), default=1)
    max_c = max(1, max_c)

    def _map_sub(arr_1d: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(sub_lids_sorted, arr_1d)
        return np.clip(pos, 0, len(sub_lids_sorted) - 1)

    c_pos = np.zeros((bsz, max_c), dtype=np.int64)
    c_val = np.zeros((bsz, max_c), dtype=np.bool_)
    b_pos = np.zeros((bsz, MAX_BUY_HIST), dtype=np.int64)
    b_val = np.zeros((bsz, MAX_BUY_HIST), dtype=np.bool_)
    k_pos = np.zeros((bsz, MAX_CLK_HIST), dtype=np.int64)
    k_val = np.zeros((bsz, MAX_CLK_HIST), dtype=np.bool_)
    r_pos = np.zeros((bsz, MAX_REJ_HIST), dtype=np.int64)
    r_val = np.zeros((bsz, MAX_REJ_HIST), dtype=np.bool_)
    s_pos = np.zeros((bsz, MAX_SKIP_HIST), dtype=np.int64)
    s_val = np.zeros((bsz, MAX_SKIP_HIST), dtype=np.bool_)
    tl_pos = np.zeros((bsz, A3_TIMELINE_LEN), dtype=np.int64)
    tl_val = np.zeros((bsz, A3_TIMELINE_LEN), dtype=np.bool_)

    cat_bits_out: list[np.ndarray] = []
    shifts = (1 << np.arange(A3_TIMELINE_LEN, dtype=np.uint32)).astype(np.uint32)

    for i in range(bsz):
        cl = cand_lids_list[i]
        nc = len(cl)
        if nc > 0:
            c_pos[i, :nc] = _map_sub(cl)
            c_val[i, :nc] = cl > 0
        bk = buckets_list[i]
        for src, p_mat, v_mat in (
            (bk.bought_lids, b_pos, b_val),
            (bk.clicked_lids, k_pos, k_val),
            (bk.rejected_lids, r_pos, r_val),
            (bk.skipped_lids, s_pos, s_val),
        ):
            m = len(src)
            if m > 0:
                p_mat[i, :m] = _map_sub(src)
                v_mat[i, :m] = src > 0
        t_v = bk.tl_lids > 0
        if np.any(t_v):
            tl_pos[i] = _map_sub(bk.tl_lids)
            tl_val[i] = t_v
        c_cats = local_item_cat[cl]
        h_cats = local_item_cat[bk.tl_lids]
        cm = (c_cats[:, None] > 0) & (c_cats[:, None] == h_cats[None, :]) & t_v[None, :]
        cat_bits_out.append((cm.astype(np.uint32) @ shifts).astype(np.uint16))

    with torch.inference_mode():
        ce = F.normalize(sub_item_embs_gpu[torch.from_numpy(c_pos).to(dev)].float(), p=2, dim=-1).to(dt)
        te = F.normalize(sub_item_embs_gpu[torch.from_numpy(tl_pos).to(dev)].float(), p=2, dim=-1).to(dt)
        qe = F.normalize(q_embs_gpu[torch.from_numpy(q_bids).to(dev, dtype=torch.long)].float(), p=2, dim=-1).to(dt)

        def _pool_max_mean(p_np: np.ndarray, v_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            he = F.normalize(sub_item_embs_gpu[torch.from_numpy(p_np).to(dev)].float(), p=2, dim=-1).to(dt)
            sim = torch.bmm(ce, he.transpose(1, 2)).float()  # [B, max_c, M]
            vm = torch.from_numpy(v_np).to(dev)  # [B, M]
            has_any = vm.any(dim=1)  # [B]
            vm3 = vm.unsqueeze(1)
            mx = torch.where(vm3, sim, torch.full_like(sim, -1e9)).max(dim=-1).values
            mx = torch.where(has_any.unsqueeze(1), mx, torch.zeros_like(mx))
            mn = (sim * vm3.float()).sum(dim=-1) / vm3.float().sum(dim=-1).clamp(min=1.0)
            mn = torch.where(has_any.unsqueeze(1), mn, torch.zeros_like(mn))
            return mx.cpu().numpy(), mn.cpu().numpy()

        max_b, _ = _pool_max_mean(b_pos, b_val)
        max_k, _ = _pool_max_mean(k_pos, k_val)
        max_r, mean_r = _pool_max_mean(r_pos, r_val)
        max_s, mean_s = _pool_max_mean(s_pos, s_val)

        tl_vm = torch.from_numpy(tl_val).to(dev)
        tl_cand_sim = (torch.bmm(ce, te.transpose(1, 2)).float() * tl_vm.unsqueeze(1).float()).cpu().numpy()
        has_q_t = (torch.from_numpy(q_bids > 0).to(dev)).unsqueeze(1) & tl_vm
        q_tl_sim = ((qe.unsqueeze(1) * te).sum(dim=-1).float() * has_q_t.float()).cpu().numpy().astype(np.float16)

    a1_out: list[np.ndarray] = []
    a3_cos_out: list[np.ndarray] = []
    for i in range(bsz):
        nc = len(cand_lids_list[i])
        cm_f = c_val[i, :nc].astype(np.float32)
        f1 = np.zeros((nc, BLOCK_A1_DIM), dtype=np.float32)
        f1[:, 0] = 1.0 if np.any(b_val[i]) else 0.0
        f1[:, 1] = 1.0 if np.any(r_val[i]) else 0.0
        f1[:, 2] = 1.0 if np.any(s_val[i]) else 0.0
        f1[:, 3] = 1.0 if np.any(k_val[i]) else 0.0
        f1[:, 4] = np.clip(max_r[i, :nc], -1.0, 1.0) * cm_f
        f1[:, 5] = np.clip(mean_r[i, :nc], -1.0, 1.0) * cm_f
        f1[:, 6] = np.clip(max_s[i, :nc], -1.0, 1.0) * cm_f
        f1[:, 7] = np.clip(mean_s[i, :nc], -1.0, 1.0) * cm_f
        f1[:, 8] = np.clip(max_b[i, :nc], -1.0, 1.0) * cm_f
        f1[:, 9] = np.clip(max_k[i, :nc], -1.0, 1.0) * cm_f
        f1[:, 10] = f1[:, 8] - f1[:, 4]  # max_cos_bought - max_cos_rejected_nobuy
        f1[:, 11] = f1[:, 8] - f1[:, 6]  # max_cos_bought - max_cos_skipped
        f1[:, 12] = f1[:, 9] - f1[:, 6]  # max_cos_clicked - max_cos_skipped
        f1[:, 13] = within_session_zscore(f1[:, 4])
        f1[:, 14] = within_session_zscore(f1[:, 6])
        f1[:, 15] = within_session_zscore(f1[:, 8] + 0.5 * f1[:, 9] - 0.75 * f1[:, 4] - 0.5 * f1[:, 6])
        a1_out.append(f1.astype(np.float16))
        a3_cos_out.append((np.clip(tl_cand_sim[i, :nc], -1.0, 1.0) * cm_f[:, None]).astype(np.float16))

    return a1_out, a3_cos_out, cat_bits_out, q_tl_sim
