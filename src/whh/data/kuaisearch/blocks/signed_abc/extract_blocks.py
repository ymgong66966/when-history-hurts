"""Zero-leakage causal feature extractors for V12 Track-1 Blocks A, B, and C."""
from __future__ import annotations

import bisect
import collections
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import (
    BLOCK_A_DIM,
    BLOCK_B_DIM,
    BLOCK_C_DIM,
    N_TIME_SLICES,
    TRAIN_CUT,
     WARMUP_CUT,
)
from .data_cache import CleanCSRSplit
from .metrics import cgroup_mem_gb
from .paths import format_cst_eta

BAD_STR = frozenset(
    {"null", "none", "其他", "无", "无品牌", "others", "other", "品牌", "暂无", "不详", "-", "unknown", ""}
)
QWEN3_QUERY_TASK = "Given a web search query, retrieve relevant passages that answer the query"
CHAIN_WINDOW_TIME_UNITS = 15_000


def clean_text_field(val: str | None, is_null_flag: str | None = None) -> str:
    if is_null_flag and str(is_null_flag).lower() == "true":
        return ""
    s = " ".join((val or "").split())
    return "" if s.lower() in BAD_STR else s


def char_bigrams_set(text: str) -> set[str]:
    s = "".join(ch for ch in (text or "").lower() if not ch.isspace())
    if not s:
        return set()
    if len(s) == 1:
        return {s}
    return {s[k : k + 2] for k in range(len(s) - 1)}


def char_bigram_jaccard(q1: str, q2: str) -> float:
    b1 = char_bigrams_set(q1)
    b2 = char_bigrams_set(q2)
    if not b1 or not b2:
        return 0.0
    un = len(b1 | b2)
    return float(len(b1 & b2)) / float(un) if un > 0 else 0.0


def within_session_zscore(vec: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Zero-mean unit-std within a candidate slate; returns all-zeros if slate variance is ~0."""
    v = np.asarray(vec, dtype=np.float32)
    if v.size <= 1:
        return np.zeros_like(v, dtype=np.float32)
    sd = float(v.std())
    if sd <= 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    mu = float(v.mean())
    return ((v - mu) / (sd + eps)).astype(np.float32)


def compute_session_block_a(
    sid: int,
    T: int,
    cand_raw_keys: np.ndarray,
    prior_user_sessions: list[tuple[int, int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]],
    item_seller_dense: np.ndarray,
    item_cat_dense: np.ndarray,
    item_brand_dense: np.ndarray,
    return_raw_counts: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
    """Computes Block A (`neg_fatigue`, 16 dims) for a single target session `(sid, T, C_s)`.

    `prior_user_sessions` holds strictly `< T` prior sessions `(ev_t, ev_sid, cands, clicked, purchased)`
    sorted chronologically ascending by `ev_t`.
    HARD ASSERTS `ev_t < T` and `ev_sid != sid` on 100% of user exposure events.
    """
    n_c = int(len(cand_raw_keys))
    out = np.zeros((n_c, BLOCK_A_DIM), dtype=np.float32)
    if n_c == 0:
        return out, None

    imp_cnt: dict[int, int] = {}
    skip_cnt: dict[int, int] = {}
    clk_cnt: dict[int, int] = {}
    clk_nobuy_cnt: dict[int, int] = {}
    buy_cnt: dict[int, int] = {}
    consec_skips: dict[int, int] = {}
    last_imp_t: dict[int, int] = {}
    last_skip_t: dict[int, int] = {}

    sel_imp: dict[int, int] = {}
    sel_skip: dict[int, int] = {}
    cat_imp: dict[int, int] = {}
    cat_skip: dict[int, int] = {}
    br_imp: dict[int, int] = {}
    br_skip: dict[int, int] = {}

    max_dense_ik = len(item_seller_dense)
    prev_ev_t = -1
    for ev_t, ev_sid, ev_cands, ev_clk, ev_pur in prior_user_sessions:
        if ev_t >= T:
            raise AssertionError(f"HARD CAUSAL VIOLATION in Block A (sid={sid}, T={T}): ev_t={ev_t} >= T")
        if ev_sid == sid:
            raise AssertionError(f"HARD SAME-SESSION LEAKAGE in Block A (sid={sid}): ev_sid == sid")
        if ev_t < prev_ev_t:
            raise AssertionError(f"Non-chronological prior sessions in Block A (sid={sid}): {ev_t} < {prev_ev_t}")
        prev_ev_t = ev_t

        clk_set = set(ev_clk)
        pur_set = set(ev_pur)
        exposed = set(ev_cands) | clk_set | pur_set
        for k in exposed:
            imp_cnt[k] = imp_cnt.get(k, 0) + 1
            last_imp_t[k] = ev_t
            in_clk = k in clk_set
            in_pur = k in pur_set
            engaged = in_clk or in_pur
            if in_pur:
                buy_cnt[k] = buy_cnt.get(k, 0) + 1
            if engaged:
                clk_cnt[k] = clk_cnt.get(k, 0) + 1
                consec_skips[k] = 0
            else:
                skip_cnt[k] = skip_cnt.get(k, 0) + 1
                last_skip_t[k] = ev_t
                consec_skips[k] = consec_skips.get(k, 0) + 1
            if in_clk and (not in_pur):
                clk_nobuy_cnt[k] = clk_nobuy_cnt.get(k, 0) + 1

            if 0 <= k < max_dense_ik:
                sk = int(item_seller_dense[k])
                if sk > 0:
                    sel_imp[sk] = sel_imp.get(sk, 0) + 1
                    if not engaged:
                        sel_skip[sk] = sel_skip.get(sk, 0) + 1
                ck = int(item_cat_dense[k])
                if ck > 0:
                    cat_imp[ck] = cat_imp.get(ck, 0) + 1
                    if not engaged:
                        cat_skip[ck] = cat_skip.get(ck, 0) + 1
                bk = int(item_brand_dense[k])
                if bk > 0:
                    br_imp[bk] = br_imp.get(bk, 0) + 1
                    if not engaged:
                        br_skip[bk] = br_skip.get(bk, 0) + 1

    raw_imp = np.zeros(n_c, dtype=np.int32)
    raw_skip = np.zeros(n_c, dtype=np.int32)
    raw_cnb = np.zeros(n_c, dtype=np.int32)
    raw_consec = np.zeros(n_c, dtype=np.int32)

    for i in range(n_c):
        c = int(cand_raw_keys[i])
        ic = imp_cnt.get(c, 0)
        sc = skip_cnt.get(c, 0)
        cc = clk_cnt.get(c, 0)
        cnb = clk_nobuy_cnt.get(c, 0)
        bc = buy_cnt.get(c, 0)
        cs_k = consec_skips.get(c, 0)
        if sc != max(0, ic - cc):
            raise AssertionError(f"Skip count invariant violated on item {c}: skip={sc}, imp={ic}, clk={cc}")

        raw_imp[i] = ic
        raw_skip[i] = sc
        raw_cnb[i] = cnb
        raw_consec[i] = cs_k

        l_imp = math.log1p(ic)
        l_skip = math.log1p(sc)
        l_cnb = math.log1p(cnb)
        skip_rate = (sc + 0.5) / (ic + 1.0)
        cnb_rate = (cnb + 0.5) / (cc + 1.0)
        imp_gap = (math.log1p(max(0, T - last_imp_t[c])) / 14.0) if ic > 0 else 1.0
        skip_gap = (math.log1p(max(0, T - last_skip_t[c])) / 14.0) if sc > 0 else 1.0
        l_consec = math.log1p(cs_k)

        sk = int(item_seller_dense[c]) if (0 <= c < max_dense_ik) else 0
        ck = int(item_cat_dense[c]) if (0 <= c < max_dense_ik) else 0
        bk = int(item_brand_dense[c]) if (0 <= c < max_dense_ik) else 0

        s_ic = sel_imp.get(sk, 0) if sk > 0 else 0
        s_sc = sel_skip.get(sk, 0) if sk > 0 else 0
        c_ic = cat_imp.get(ck, 0) if ck > 0 else 0
        c_sc = cat_skip.get(ck, 0) if ck > 0 else 0
        b_ic = br_imp.get(bk, 0) if bk > 0 else 0
        b_sc = br_skip.get(bk, 0) if bk > 0 else 0

        out[i, 0] = l_imp
        out[i, 1] = l_skip
        out[i, 2] = l_cnb
        out[i, 3] = skip_rate
        out[i, 4] = cnb_rate
        out[i, 5] = imp_gap
        out[i, 6] = skip_gap
        out[i, 7] = l_consec
        out[i, 8] = math.log1p(s_ic)
        out[i, 9] = (s_sc + 1.0) / (s_ic + 2.0)
        out[i, 10] = math.log1p(c_ic)
        out[i, 11] = (c_sc + 1.0) / (c_ic + 2.0)
        out[i, 12] = (b_sc + 1.0) / (b_ic + 2.0)
        out[i, 15] = math.log1p(sc + 2.0 * cnb) - 2.0 * math.log1p(bc)

    out[:, 13] = within_session_zscore(out[:, 1])
    out[:, 14] = within_session_zscore(out[:, 2])

    raw_dict = None
    if return_raw_counts:
        raw_dict = {
            "raw_imp_cnt": raw_imp,
            "raw_skip_cnt": raw_skip,
            "raw_clk_nobuy_cnt": raw_cnb,
            "raw_consec_skips": raw_consec,
        }
    return out, raw_dict


class ChronologicalDecayTracker:
    """Strictly `< T_ref` (`< TRAIN_CUT`) multi-horizon exponential decay & velocity tracker for Block B.

    Horizons:
      - short:  half-life = 0.03 * TRAIN_CUT (~46,394 time_index units)
      - medium: half-life = 0.12 * TRAIN_CUT (~185,577 time_index units)
      - long:   half-life = 0.35 * TRAIN_CUT (~541,267 time_index units)
      - all:    unweighted `< T_ref` cumulative count

    Every horizon's count is rate-normalized by `(canonical_train_sessions / decayed_global_session_mass[h])`
    so stationary items have `velocity == 0.0` invariant to chronological position `T_ref`.
    """

    def __init__(
        self,
        n_local_items: int,
        n_sellers: int,
        n_cats: int,
        n_qi_pairs: int,
        canonical_train_sessions: float,
        train_cut: int = TRAIN_CUT,
    ) -> None:
        self.train_cut = int(train_cut)
        self.canon_n = max(1.0, float(canonical_train_sessions))
        self.half_lives = (
            0.03 * float(train_cut),
            0.12 * float(train_cut),
            0.35 * float(train_cut),
        )
        self.lambdas = tuple(math.log(2.0) / hl for hl in self.half_lives)

        # Columns: [0..2]=short(imp,clk,pur), [3..5]=med(imp,clk,pur), [6..8]=long(imp,clk,pur), [9..11]=all(imp,clk,pur)
        self.item_state = np.zeros((n_local_items + 1, 12), dtype=np.float32)
        self.seller_state = np.zeros((n_sellers + 1, 12), dtype=np.float32)
        self.cat_state = np.zeros((n_cats + 1, 12), dtype=np.float32)
        # QI columns: [0..1]=short(clk,pur), [2..3]=med(clk,pur), [4..5]=long(clk,pur), [6..7]=all(clk,pur)
        self.qi_state = np.zeros((n_qi_pairs + 1, 8), dtype=np.float32)
        self.mass = np.zeros(4, dtype=np.float64)  # [short, med, long, all]
        self.cur_t_ref = 0

    def advance_slice(
        self,
        next_edge: int,
        ses_times: np.ndarray,
        imp_lids: np.ndarray,
        imp_dt: np.ndarray,
        clk_lids: np.ndarray,
        clk_dt: np.ndarray,
        pur_lids: np.ndarray,
        pur_dt: np.ndarray,
        imp_sel: np.ndarray,
        clk_sel: np.ndarray,
        pur_sel: np.ndarray,
        imp_cat: np.ndarray,
        clk_cat: np.ndarray,
        pur_cat: np.ndarray,
        clk_qi: np.ndarray,
        clk_qi_dt: np.ndarray,
        pur_qi: np.ndarray,
        pur_qi_dt: np.ndarray,
    ) -> None:
        """Advances running state strictly from `self.cur_t_ref` to `next_edge <= TRAIN_CUT`."""
        if next_edge > self.train_cut:
            raise AssertionError(f"HARD SEAL VIOLATION in Block B: next_edge={next_edge} > TRAIN_CUT={self.train_cut}")
        if next_edge < self.cur_t_ref:
            raise AssertionError(f"Backward slice advance: {next_edge} < {self.cur_t_ref}")
        if ses_times.size > 0 and int(ses_times.max()) >= next_edge:
            raise AssertionError(f"Causal leak into slice: max(ses_times)={int(ses_times.max())} >= {next_edge}")

        step_dt = float(next_edge - self.cur_t_ref)
        for h_i, lam in enumerate(self.lambdas):
            decay_f = math.exp(-lam * step_dt)
            c0 = h_i * 3
            self.item_state[:, c0 : c0 + 3] *= decay_f
            self.seller_state[:, c0 : c0 + 3] *= decay_f
            self.cat_state[:, c0 : c0 + 3] *= decay_f
            q0 = h_i * 2
            self.qi_state[:, q0 : q0 + 2] *= decay_f
            self.mass[h_i] *= decay_f
            if ses_times.size > 0:
                self.mass[h_i] += float(np.exp(-lam * (float(next_edge) - ses_times.astype(np.float64))).sum())

        self.mass[3] += float(ses_times.size)

        for kind_off, lids, dt_arr, sels, cats in (
            (0, imp_lids, imp_dt, imp_sel, imp_cat),
            (1, clk_lids, clk_dt, clk_sel, clk_cat),
            (2, pur_lids, pur_dt, pur_sel, pur_cat),
        ):
            if lids.size == 0:
                continue
            valid_l = lids > 0
            valid_s = sels > 0
            valid_c = cats > 0
            dt_f = dt_arr.astype(np.float32)
            for h_i, lam in enumerate(self.lambdas):
                w = np.exp(-np.float32(lam) * dt_f)
                col = h_i * 3 + kind_off
                if np.any(valid_l):
                    np.add.at(self.item_state[:, col], lids[valid_l], w[valid_l])
                if np.any(valid_s):
                    np.add.at(self.seller_state[:, col], sels[valid_s], w[valid_s])
                if np.any(valid_c):
                    np.add.at(self.cat_state[:, col], cats[valid_c], w[valid_c])
            col_all = 9 + kind_off
            if np.any(valid_l):
                np.add.at(self.item_state[:, col_all], lids[valid_l], 1.0)
            if np.any(valid_s):
                np.add.at(self.seller_state[:, col_all], sels[valid_s], 1.0)
            if np.any(valid_c):
                np.add.at(self.cat_state[:, col_all], cats[valid_c], 1.0)

        for q_off, qids, q_dt in ((0, clk_qi, clk_qi_dt), (1, pur_qi, pur_qi_dt)):
            if qids.size == 0:
                continue
            q_dt_f = q_dt.astype(np.float32)
            for h_i, lam in enumerate(self.lambdas):
                w = np.exp(-np.float32(lam) * q_dt_f)
                np.add.at(self.qi_state[:, h_i * 2 + q_off], qids, w)
            np.add.at(self.qi_state[:, 6 + q_off], qids, 1.0)

        self.cur_t_ref = next_edge

    def featurize_session(
        self,
        cand_lids: np.ndarray,
        cand_sels: np.ndarray,
        cand_cats: np.ndarray,
        cand_qids: np.ndarray,
    ) -> np.ndarray:
        """Computes `[n_c, 18]` Block B features strictly from current `< cur_t_ref` state."""
        n_c = len(cand_lids)
        out = np.zeros((n_c, BLOCK_B_DIM), dtype=np.float32)
        if n_c == 0 or self.mass[3] <= 0.0:
            return out

        scales = np.array([self.canon_n / max(1.0, self.mass[h]) for h in range(4)], dtype=np.float32)
        sc_s, sc_m, sc_l, sc_a = float(scales[0]), float(scales[1]), float(scales[2]), float(scales[3])

        it = self.item_state[cand_lids]  # [n_c, 12]
        sl = self.seller_state[cand_sels]  # [n_c, 12]
        ct = self.cat_state[cand_cats]  # [n_c, 12]
        qi = self.qi_state[cand_qids]  # [n_c, 8]

        r_s_imp, r_s_clk, r_s_pur = it[:, 0] * sc_s, it[:, 1] * sc_s, it[:, 2] * sc_s
        r_m_pur = it[:, 5] * sc_m
        r_l_pur = it[:, 8] * sc_l
        r_a_imp, r_a_clk, r_a_pur = it[:, 9] * sc_a, it[:, 10] * sc_a, it[:, 11] * sc_a

        # Mask out padding/unmapped local_item == 0
        m_it = (cand_lids > 0).astype(np.float32)
        m_sl = (cand_sels > 0).astype(np.float32)
        m_ct = (cand_cats > 0).astype(np.float32)
        m_qi = (cand_qids > 0).astype(np.float32)

        l_s_pur = np.log1p(np.maximum(0.0, r_s_pur)) * m_it
        l_m_pur = np.log1p(np.maximum(0.0, r_m_pur)) * m_it
        l_l_pur = np.log1p(np.maximum(0.0, r_l_pur)) * m_it
        l_a_pur = np.log1p(np.maximum(0.0, r_a_pur)) * m_it

        l_s_clk = np.log1p(np.maximum(0.0, r_s_clk)) * m_it
        l_a_clk = np.log1p(np.maximum(0.0, r_a_clk)) * m_it
        l_s_imp = np.log1p(np.maximum(0.0, r_s_imp)) * m_it
        l_a_imp = np.log1p(np.maximum(0.0, r_a_imp)) * m_it

        qi_s_clk, qi_s_pur = qi[:, 0] * sc_s * m_qi, qi[:, 1] * sc_s * m_qi
        qi_a_clk, qi_a_pur = qi[:, 6] * sc_a * m_qi, qi[:, 7] * sc_a * m_qi

        sl_s_pur, sl_a_pur = sl[:, 2] * sc_s * m_sl, sl[:, 11] * sc_a * m_sl
        ct_s_pur, ct_a_pur = ct[:, 2] * sc_s * m_ct, ct[:, 11] * sc_a * m_ct

        out[:, 0] = l_s_pur
        out[:, 1] = l_s_clk
        out[:, 2] = (r_s_pur + 0.5) / (r_s_clk + 15.0)
        out[:, 3] = (r_s_clk + 1.0) / (r_s_imp + 20.0)
        out[:, 4] = l_m_pur
        out[:, 5] = l_l_pur
        out[:, 6] = l_s_pur - l_a_pur
        out[:, 7] = l_s_pur - l_m_pur
        out[:, 8] = l_m_pur - l_a_pur
        out[:, 9] = l_s_clk - l_a_clk
        out[:, 10] = l_s_imp - l_a_imp
        out[:, 11] = np.log1p(np.maximum(0.0, qi_s_pur))
        out[:, 12] = (
            np.log1p(np.maximum(0.0, qi_s_pur + 0.2 * qi_s_clk))
            - np.log1p(np.maximum(0.0, qi_a_pur + 0.2 * qi_a_clk))
        ) * m_qi
        out[:, 13] = np.log1p(np.maximum(0.0, sl_s_pur))
        out[:, 14] = (np.log1p(np.maximum(0.0, sl_s_pur)) - np.log1p(np.maximum(0.0, sl_a_pur))) * m_sl
        out[:, 15] = (np.log1p(np.maximum(0.0, ct_s_pur)) - np.log1p(np.maximum(0.0, ct_a_pur))) * m_ct
        out[:, 16] = within_session_zscore(out[:, 0])
        out[:, 17] = within_session_zscore(out[:, 6])
        return out


class _DeltaQueryDS(Dataset):
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


def encode_missing_qwen3_queries_gpu(
    missing_queries: list[str],
    model_dir: str | Path,
    batch_size: int = 512,
    max_length: int = 48,
    device: str = "cuda",
    log_fn=print,
) -> np.ndarray:
    """Encodes missing `< T` prior query strings with frozen `Qwen3-Embedding-8B` in bf16."""
    from transformers import AutoModel, AutoTokenizer

    n = len(missing_queries)
    if n == 0:
        return np.zeros((0, 4096), dtype=np.float16)

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(str(model_dir), padding_side="left", trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mod = AutoModel.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16 if use_cuda else torch.float32,
        trust_remote_code=True,
    ).to(device).eval()
    dim = int(mod.config.hidden_size)

    wrapped = [f"Instruct: {QWEN3_QUERY_TASK}\nQuery:{q}" for q in missing_queries]
    order = sorted(range(n), key=lambda i: len(wrapped[i]))
    sorted_s = [wrapped[i] for i in order]
    out = np.zeros((n, dim), dtype=np.float16)

    def _col(bs: list[str]):
        return tok(bs, padding=True, truncation=True, max_length=max_length, return_tensors="pt")

    loader = DataLoader(
        _DeltaQueryDS(sorted_s),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2 if use_cuda else 0,
        collate_fn=_col,
        pin_memory=use_cuda,
    )
    t0 = time.time()
    cur = 0
    with torch.inference_mode():
        for b_i, enc in enumerate(loader, start=1):
            bsz = int(enc["input_ids"].shape[0])
            inp = enc["input_ids"].to(device, non_blocking=True)
            am = enc["attention_mask"].to(device, non_blocking=True)
            if use_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hs = mod(input_ids=inp, attention_mask=am).last_hidden_state
            else:
                hs = mod(input_ids=inp, attention_mask=am).last_hidden_state
            left_pad = bool((am[:, -1].sum() == am.shape[0]).item())
            if left_pad:
                pooled = hs[:, -1]
            else:
                seq_lens = am.sum(dim=1) - 1
                pooled = hs[torch.arange(bsz, device=hs.device), seq_lens]
            vec = F.normalize(pooled.float(), p=2, dim=-1)
            orig_idx = np.array(order[cur : cur + bsz], dtype=np.int64)
            out[orig_idx] = vec.cpu().numpy().astype(np.float16)
            cur += bsz
            if b_i % 20 == 0 or cur == n:
                el = max(1e-6, time.time() - t0)
                rem = (n - cur) / max(1e-6, cur / el)
                log_fn(f"[qwen3-qreform-delta] {cur}/{n} ({cur/el:.0f} q/s | ETA={format_cst_eta(rem)} | mem={cgroup_mem_gb()}GB)")

    del mod, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def compute_split_block_c_q_reform(
    split: CleanCSRSplit,
    item_raw_key: np.ndarray,
    ses_time_and_query: dict[int, tuple[int, str]],
    prior_queries_by_sid: dict[int, list[tuple[int, str]]],
    prev1_engaged_by_sid: dict[int, tuple[list[int], set[int]]],
    query_to_qbid: dict[str, int],
    item_qwen3_emb: np.ndarray,
    query_qwen3_emb: np.ndarray,
    device: str = "cuda",
    chunk_sessions: int = 1024,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Computes Block C (`q_reform`, 12 dims) on GPU using frozen `Qwen3-Embedding-8B` banks."""
    n_sess = len(split)
    c_tot = int(split.cand_indptr[-1])
    out = np.zeros((c_tot, BLOCK_C_DIM), dtype=np.float16)
    use_dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    dim = int(query_qwen3_emb.shape[1])

    q_bank_gpu = torch.from_numpy(np.asarray(query_qwen3_emb)).to(use_dev, dtype=torch.float16)

    meta_per_row: list[dict[str, Any]] = []
    q_cur_ids = np.zeros(n_sess, dtype=np.int32)
    q_p1_ids = np.zeros(n_sess, dtype=np.int32)
    q_p2_ids = np.zeros(n_sess, dtype=np.int32)
    q_p3_ids = np.zeros(n_sess, dtype=np.int32)
    has_qt_arr = np.zeros(n_sess, dtype=np.bool_)
    has_p1_arr = np.zeros(n_sess, dtype=np.bool_)
    has_p2_arr = np.zeros(n_sess, dtype=np.bool_)
    has_p3_arr = np.zeros(n_sess, dtype=np.bool_)
    same_q_arr = np.zeros(n_sess, dtype=np.float32)
    jacc_arr = np.zeros(n_sess, dtype=np.float32)
    gap_arr = np.ones(n_sess, dtype=np.float32)
    chain_arr = np.zeros(n_sess, dtype=np.float32)

    for r_i in range(n_sess):
        sid = int(split.session_ids[r_i])
        T, qt_str = ses_time_and_query[sid]
        pqs = prior_queries_by_sid.get(sid, [])
        for qt_ev, _ in pqs:
            if qt_ev >= T:
                raise AssertionError(f"HARD CAUSAL VIOLATION in Block C (sid={sid}, T={T}): qt_ev={qt_ev} >= T")

        qt_clean = qt_str.strip()
        q_cur_bid = int(split.query_bank_idx[r_i])
        if q_cur_bid > 0 and qt_clean:
            q_cur_ids[r_i] = q_cur_bid
            has_qt_arr[r_i] = True

        chain_cnt = sum(1 for qt_ev, _ in pqs if 0 < (T - qt_ev) <= CHAIN_WINDOW_TIME_UNITS)
        chain_arr[r_i] = math.log1p(chain_cnt)

        last3 = pqs[-3:]  # chronological ascending -> [-1] is q_{t-1}
        p1_s = p2_s = p3_s = ""
        p1_t = -1
        if len(last3) >= 1:
            p1_t, p1_s = last3[-1]
            bid1 = query_to_qbid.get(p1_s, 0)
            if bid1 > 0:
                q_p1_ids[r_i] = bid1
                has_p1_arr[r_i] = True
                gap_arr[r_i] = math.log1p(max(0, T - p1_t)) / 14.0
                if qt_clean:
                    same_q_arr[r_i] = 1.0 if (qt_clean.lower() == p1_s.strip().lower()) else 0.0
                    jacc_arr[r_i] = char_bigram_jaccard(qt_clean, p1_s)
        if len(last3) >= 2:
            _, p2_s = last3[-2]
            bid2 = query_to_qbid.get(p2_s, 0)
            if bid2 > 0:
                q_p2_ids[r_i] = bid2
                has_p2_arr[r_i] = True
        if len(last3) >= 3:
            _, p3_s = last3[-3]
            bid3 = query_to_qbid.get(p3_s, 0)
            if bid3 > 0:
                q_p3_ids[r_i] = bid3
                has_p3_arr[r_i] = True

        if split.name == "dev5000":
            meta_per_row.append(
                {
                    "sid": sid,
                    "T": T,
                    "q_t": qt_clean,
                    "q_prev1": p1_s,
                    "q_prev2": p2_s,
                    "q_prev3": p3_s,
                    "t_prev1": p1_t,
                    "time_gap_raw": (T - p1_t) if p1_t >= 0 else -1,
                }
            )

    # Batched GPU cosine computation across sessions
    with torch.inference_mode():
        for st_i in range(0, n_sess, chunk_sessions):
            en_i = min(n_sess, st_i + chunk_sessions)
            b_len = en_i - st_i
            cs0 = int(split.cand_indptr[st_i])
            ceN = int(split.cand_indptr[en_i])
            flat_lids = split.cand_local_item[cs0:ceN]

            # Gather unique local item IDs for this chunk + prev1 engaged items to avoid copying 18GB item bank to GPU
            prev1_lids_batch: list[list[int]] = []
            prev1_raw_batch: list[set[int]] = []
            extra_lids: list[int] = []
            for r_i in range(st_i, en_i):
                sid = int(split.session_ids[r_i])
                plids, praw = prev1_engaged_by_sid.get(sid, ([], set()))
                prev1_lids_batch.append(plids)
                prev1_raw_batch.append(praw)
                extra_lids.extend(plids)

            if extra_lids:
                all_req_lids = np.unique(np.concatenate([flat_lids, np.array(extra_lids, dtype=np.int32)]))
            else:
                all_req_lids = np.unique(flat_lids)
            sub_embs_cpu = np.asarray(item_qwen3_emb[all_req_lids], dtype=np.float16)
            sub_embs_gpu = torch.from_numpy(sub_embs_cpu).to(use_dev, dtype=torch.float32)

            # Map flat_lids to [0..len(all_req_lids)-1]
            cand_pos_in_sub = np.searchsorted(all_req_lids, flat_lids)
            cand_vecs_gpu = sub_embs_gpu[torch.from_numpy(cand_pos_in_sub).to(use_dev, dtype=torch.long)]  # [N_flat, D]

            # Expand session query indices to flat candidate level
            counts = (split.cand_indptr[st_i + 1 : en_i + 1] - split.cand_indptr[st_i:en_i]).astype(np.int64)
            rep_idx = torch.repeat_interleave(
                torch.arange(b_len, device=use_dev, dtype=torch.long),
                torch.from_numpy(counts).to(use_dev, dtype=torch.long),
            )

            qc_v = q_bank_gpu[torch.from_numpy(q_cur_ids[st_i:en_i]).to(use_dev, dtype=torch.long)].float()
            qp1_v = q_bank_gpu[torch.from_numpy(q_p1_ids[st_i:en_i]).to(use_dev, dtype=torch.long)].float()
            qp2_v = q_bank_gpu[torch.from_numpy(q_p2_ids[st_i:en_i]).to(use_dev, dtype=torch.long)].float()
            qp3_v = q_bank_gpu[torch.from_numpy(q_p3_ids[st_i:en_i]).to(use_dev, dtype=torch.long)].float()

            cos_qt_p1 = (qc_v * qp1_v).sum(dim=-1).cpu().numpy()  # [b_len]
            cos_cur = (cand_vecs_gpu * qc_v[rep_idx]).sum(dim=-1).cpu().numpy()
            cos_p1 = (cand_vecs_gpu * qp1_v[rep_idx]).sum(dim=-1).cpu().numpy()
            cos_p2 = (cand_vecs_gpu * qp2_v[rep_idx]).sum(dim=-1).cpu().numpy()
            cos_p3 = (cand_vecs_gpu * qp3_v[rep_idx]).sum(dim=-1).cpu().numpy()

            local_off = 0
            for loc_b, r_i in enumerate(range(st_i, en_i)):
                cs = int(split.cand_indptr[r_i])
                ce = int(split.cand_indptr[r_i + 1])
                nc = ce - cs
                sl = slice(local_off, local_off + nc)
                c_raw = item_raw_key[split.cand_local_item[cs:ce]]
                x37_seg = split.cand_x37[cs:ce]
                is_old = (x37_seg[:, 0] > 0.5) | (x37_seg[:, 1] > 0.5)

                has_qt = bool(has_qt_arr[r_i])
                has_p1 = bool(has_p1_arr[r_i])
                has_p2 = bool(has_p2_arr[r_i])
                has_p3 = bool(has_p3_arr[r_i])

                f_mat = np.zeros((nc, BLOCK_C_DIM), dtype=np.float32)
                f_mat[:, 0] = 1.0 if has_p1 else 0.0
                f_mat[:, 1] = same_q_arr[r_i]
                f_mat[:, 2] = jacc_arr[r_i]
                f_mat[:, 3] = gap_arr[r_i]

                c1 = cos_p1[sl] if has_p1 else np.zeros(nc, dtype=np.float32)
                f_mat[:, 4] = c1

                if has_qt and has_p1:
                    dq = cos_cur[sl] - c1
                    f_mat[:, 5] = dq
                    f_mat[:, 6] = within_session_zscore(dq)
                    if bool(np.any(is_old)):
                        f_mat[:, 7] = dq - float(dq[is_old].max())
                    f_mat[:, 8] = float(max(0.0, 1.0 - float(cos_qt_p1[loc_b])))

                prev_list = []
                if has_p1:
                    prev_list.append(c1)
                if has_p2:
                    prev_list.append(cos_p2[sl])
                if has_p3:
                    prev_list.append(cos_p3[sl])
                if prev_list:
                    f_mat[:, 9] = np.maximum.reduce(prev_list)

                f_mat[:, 10] = chain_arr[r_i]

                plids = prev1_lids_batch[loc_b]
                praw = prev1_raw_batch[loc_b]
                if plids or praw:
                    ov = np.zeros(nc, dtype=np.float32)
                    if plids:
                        p_pos = np.searchsorted(all_req_lids, np.array(plids, dtype=np.int32))
                        p_vecs = sub_embs_gpu[torch.from_numpy(p_pos).to(use_dev, dtype=torch.long)]  # [P, D]
                        c_vecs = cand_vecs_gpu[local_off : local_off + nc]  # [nc, D]
                        sim_p = (c_vecs @ p_vecs.T).max(dim=1).values.cpu().numpy()
                        ov = np.maximum(ov, sim_p)
                    if praw:
                        for j_c, rk_c in enumerate(c_raw.tolist()):
                            if int(rk_c) in praw:
                                ov[j_c] = 1.0
                    f_mat[:, 11] = np.clip(ov, -1.0, 1.0)

                out[cs:ce] = f_mat.astype(np.float16)
                local_off += nc

    return out, meta_per_row
