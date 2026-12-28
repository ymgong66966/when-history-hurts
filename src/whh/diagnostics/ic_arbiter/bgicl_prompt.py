"""Innovation 1 — Behavior-Grounded Joint Prompt Serialization (`BG-ICL`).

100% strictly causal (`< T` user history & `< TRAIN_CUT` training-set funnel quantiles),
100% label-blind (`gold_idx`, `cand_is_pos`, `cls_list`, `trap`, and `product_key` NEVER touched!).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from .data import (
    CleanCSRSplit,
    SessionHistoryItem,
    TextAndHistoryBanks,
    extract_causal_history_top_h,
    get_pure_session_query,
)

LETTERS_12: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L")
DECISION_PROMPT_LINE = "综合查询语义、用户复购习惯与候选差异，最可能购买的编号是:"


def _clean_inline_text(s: str, max_chars: int) -> str:
    cleaned = " ".join((s or "").replace("<|im_start|>", "").replace("<|im_end|>", "").split())
    return (cleaned if cleaned else "商品")[:max_chars]


def verify_single_token_letter_ids(tokenizer: Any, max_k: int = 12) -> list[int]:
    """Verifies that `A .. L` each map to a distinct single token at `<|im_start|>assistant\\n` and returns their token IDs."""
    if max_k > len(LETTERS_12):
        raise ValueError(f"max_k={max_k} exceeds LETTERS_12={len(LETTERS_12)}")
    ids: list[int] = []
    prefix_probe = f"\n{DECISION_PROMPT_LINE}<|im_end|>\n<|im_start|>assistant\n"
    base_toks = tokenizer.encode(prefix_probe, add_special_tokens=False)
    for idx in range(max_k):
        ch = LETTERS_12[idx]
        raw_ids = tokenizer.encode(ch, add_special_tokens=False)
        if len(raw_ids) != 1:
            raise AssertionError(f"Candidate label {ch!r} is not a single token: got {raw_ids}")
        probe_ids = tokenizer.encode(prefix_probe + ch, add_special_tokens=False)
        if len(probe_ids) != len(base_toks) + 1 or probe_ids[-1] != raw_ids[0]:
            raise AssertionError(
                f"BPE boundary merge detected on {ch!r}: base={base_toks[-3:]} vs probe={probe_ids[-4:]}"
            )
        ids.append(int(raw_ids[0]))
    if len(set(ids)) != max_k:
        raise AssertionError(f"Duplicate token IDs among LETTERS_12: {ids}")
    return ids


@dataclass(frozen=True)
class CausalFunnelQuantiles:
    """Strictly `< TRAIN_CUT` catalog funnel quantile cutoffs fitted ONLY on `train_split.cand_x37` (`0%` label or dev5000 touch)."""

    q80_item_cvr: float
    q80_qitem_cvr: float
    q85_item_pop: float

    @classmethod
    def fit_from_train_split(cls, train_split: CleanCSRSplit, max_sample: int = 500_000) -> CausalFunnelQuantiles:
        """Computes 80th/85th percentile conversion & popularity cutoffs strictly on `< TRAIN_CUT` `train_split.cand_x37`."""
        x37 = train_split.cand_x37
        n = int(x37.shape[0])
        if n > max_sample:
            step = max(1, n // max_sample)
            sub = x37[::step]
        else:
            sub = x37
        cvr_col = sub[:, 25].astype(np.float64)
        qcvr_col = sub[:, 30].astype(np.float64)
        pop_col = sub[:, 13].astype(np.float64)
        return cls(
            q80_item_cvr=max(0.12, float(np.percentile(cvr_col, 80.0))),
            q80_qitem_cvr=max(0.12, float(np.percentile(qcvr_col, 80.0))),
            q85_item_pop=max(0.20, float(np.percentile(pop_col, 85.0))),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "q80_item_cvr": round(float(self.q80_item_cvr), 5),
            "q80_qitem_cvr": round(float(self.q80_qitem_cvr), 5),
            "q85_item_pop": round(float(self.q85_item_pop), 5),
        }


def build_candidate_causal_badges(
    x37_row: np.ndarray,
    quantiles: CausalFunnelQuantiles,
) -> str:
    """Computes discrete behavior-grounded causal badges strictly from `< T` `cand_x37` & `< TRAIN_CUT` quantiles.

    Column provenance in `cand_x37` (verified in `build_cache_cli.py`):
      - `x[0]`: exact `< T` prior purchase (`1.0 if c in hb`)
      - `x[1]`: exact `< T` prior click (`1.0 if c in hc`)
      - `x[2]`: `< T` step recency `1 / (1 + hmin)` (`>= 0.14` => within ~6 recent events)
      - `x[4]`: `< T` log time age `log1p(T - hlast) / 14` (`<= 0.45` => recent)
      - `x[5]`: `< T` same brand (`br in hbr`)
      - `x[6]`, `x[7]`: `< T` same L3 category as prior purchases / clicks (`l3 in hl3b / hl3c`)
      - `x[13]`: `< TRAIN_CUT` item purchase popularity `log1p(ip) / 5`
      - `x[25]`, `x[30]`: `< TRAIN_CUT` item & query-item conversion rates
    """
    is_buy = float(x37_row[0]) > 0.5
    is_clk = float(x37_row[1]) > 0.5
    is_recent = (float(x37_row[2]) >= 0.14) or (float(x37_row[4]) <= 0.45)

    badges: list[str] = []
    if is_buy:
        badges.append("[已购·近]" if is_recent else "[已购·旧]")
    elif is_clk:
        badges.append("[已点·近]" if is_recent else "[已点·旧]")
    else:
        badges.append("[新品]")

    if (float(x37_row[6]) > 0.5) or (float(x37_row[7]) > 0.5):
        badges.append("[同品类中]")
    if float(x37_row[5]) > 0.5:
        badges.append("[同品牌]")

    if (float(x37_row[25]) >= quantiles.q80_item_cvr) or (float(x37_row[30]) >= quantiles.q80_qitem_cvr):
        badges.append("[高转化]")
    elif float(x37_row[13]) >= quantiles.q85_item_pop:
        badges.append("[热销]")

    return "".join(badges)


@dataclass
class BGICLSessionPromptInputs:
    """100% label-blind extracted prompt inputs for a single session's blind Top-12 slice."""

    pure_query: str
    rep_pct: int
    n_hist_events: int
    hist_items: list[SessionHistoryItem]
    cand_titles: list[str]
    cand_badges: list[str]
    cand_is_old: np.ndarray  # [K_eff] bool in canonical 0..K_eff-1 order


def extract_bgicl_session_prompt_inputs(
    split: CleanCSRSplit,
    row_i: int,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    banks: TextAndHistoryBanks,
    quantiles: CausalFunnelQuantiles,
    is_dev: bool,
    max_h: int = 5,
) -> BGICLSessionPromptInputs:
    """100% LABEL-BLIND prompt input extractor (`gold_idx`, `cand_is_pos`, `cls_list`, `trap` NEVER read!)."""
    ss, se = int(sel_indptr[row_i]), int(sel_indptr[row_i + 1])
    g_idx = sel_global[ss:se]
    lids = split.cand_local_item[g_idx]
    c_titles = [banks.item_titles[int(lid)] for lid in lids.tolist()]

    x37 = split.cand_x37[g_idx]
    is_old = ((x37[:, 0] > 0.5) | (x37[:, 1] > 0.5)).astype(np.bool_)
    c_badges = [build_candidate_causal_badges(x37[k], quantiles) for k in range(len(c_titles))]

    u_rep = float(np.clip(float(x37[0, 16]), 0.0, 1.0)) if len(x37) > 0 else 0.0
    rep_pct = int(round(100.0 * u_rep))

    n_seq = int(split.hist_indptr[row_i + 1] - split.hist_indptr[row_i])
    n_prior_buys = int(round(math.expm1(max(0.0, 4.0 * float(x37[0, 19]))))) if len(x37) > 0 else 0
    n_hist_events = max(n_seq, n_prior_buys)

    pure_q = get_pure_session_query(split, row_i, banks)
    hist_items = extract_causal_history_top_h(split, row_i, banks, is_dev=is_dev, max_h=max_h)

    return BGICLSessionPromptInputs(
        pure_query=pure_q,
        rep_pct=rep_pct,
        n_hist_events=n_hist_events,
        hist_items=hist_items,
        cand_titles=c_titles,
        cand_badges=c_badges,
        cand_is_old=is_old,
    )


@dataclass
class TokenizedBGICLSession:
    """Single tokenized BG-ICL multi-candidate prompt with exact decision position, candidate span positions,
    canonical `is_old`, and inverse permutation `inv_perm`.
    """

    prompt_text: str
    input_ids: list[int]
    decision_pos: int
    span_end_pos: list[int]  # len K_eff, in slot order [A..L]
    inv_perm: list[int]  # len K_eff: inv_perm[orig_idx] = slot_m in [0..K_eff-1]
    cand_is_old: list[bool]  # len K_eff, in canonical orig_idx order [0..K_eff-1]
    k_eff: int


def build_and_tokenize_bgicl_session(
    tokenizer: Any,
    inp: BGICLSessionPromptInputs,
    perm_order: Sequence[int],
    max_query_chars: int = 48,
    max_hist_chars: int = 32,
    max_cand_chars: int = 42,
) -> TokenizedBGICLSession:
    """Builds exact Innovation-1 Behavior-Grounded Joint Prompt and extracts exact token readout indices."""
    k_eff = len(inp.cand_titles)
    if not (1 <= k_eff <= len(LETTERS_12)):
        raise ValueError(f"Expected 1 <= K <= 12 candidates, got {k_eff}")
    if len(perm_order) != k_eff or sorted(int(x) for x in perm_order) != list(range(k_eff)):
        raise ValueError(f"Invalid permutation {perm_order} for k_eff={k_eff}")

    q_disp = _clean_inline_text(inp.pure_query, max_query_chars) if (inp.pure_query and inp.pure_query.strip()) else "(空查询)"
    if inp.hist_items:
        h_parts = [
            f"{'[买]' if h.is_buy else '[点]'}{_clean_inline_text(h.title, max_hist_chars)}"
            for h in list(inp.hist_items)[:5]
        ]
        hist_str = " | ".join(h_parts)
    else:
        hist_str = "无"

    header_str = (
        "<|im_start|>system\n"
        "你是电商搜索个性化排序专家。请综合查询语义、用户历史复购习惯与候选商品因果特征差异，"
        "仅输出最可能购买的单个候选字母编号(A-L)，不要输出其他文字。<|im_end|>\n"
        "<|im_start|>user\n"
        f"查询: {q_disp}\n"
        f"用户画像: 历史复购率={int(inp.rep_pct)}%, 历史事件={int(inp.n_hist_events)}条; 最近行为: {hist_str}\n"
        "候选商品(随机顺序):"
    )
    footer_str = f"\n{DECISION_PROMPT_LINE}<|im_end|>\n<|im_start|>assistant\n"

    all_ids: list[int] = list(tokenizer.encode(header_str, add_special_tokens=False))
    span_end_pos: list[int] = []
    cand_lines: list[str] = []

    inv_perm = [0] * k_eff
    for slot_m, orig_i_raw in enumerate(perm_order):
        orig_i = int(orig_i_raw)
        inv_perm[orig_i] = slot_m
        letter = LETTERS_12[slot_m]
        badges = inp.cand_badges[orig_i]
        ti = _clean_inline_text(inp.cand_titles[orig_i], max_cand_chars)
        line_str = f"\n[{letter}] {badges} {ti}"
        cand_lines.append(line_str)
        seg_ids = tokenizer.encode(line_str, add_special_tokens=False)
        if not seg_ids:
            raise AssertionError(f"Empty token segment for candidate line: {line_str!r}")
        all_ids.extend(seg_ids)
        span_end_pos.append(len(all_ids) - 1)

    footer_ids = tokenizer.encode(footer_str, add_special_tokens=False)
    if not footer_ids:
        raise AssertionError("Empty footer token IDs")
    all_ids.extend(footer_ids)
    decision_pos = len(all_ids) - 1

    prompt_text = header_str + "".join(cand_lines) + footer_str
    return TokenizedBGICLSession(
        prompt_text=prompt_text,
        input_ids=all_ids,
        decision_pos=decision_pos,
        span_end_pos=span_end_pos,
        inv_perm=inv_perm,
        cand_is_old=[bool(x) for x in inp.cand_is_old.tolist()],
        k_eff=k_eff,
    )


def collate_tokenized_bgicl_batch(
    items: Sequence[TokenizedBGICLSession],
    pad_token_id: int,
    max_k: int = 12,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Right-pads a batch of `TokenizedBGICLSession` so causal RoPE `position_ids` are natural `0..L_i-1`."""
    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty BG-ICL batch")
    max_len = max(len(it.input_ids) for it in items)

    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    decision_pos = torch.zeros((bsz,), dtype=torch.long)
    span_end_pos = torch.zeros((bsz, max_k), dtype=torch.long)
    cand_valid = torch.zeros((bsz, max_k), dtype=torch.bool)
    cand_is_old = torch.zeros((bsz, max_k), dtype=torch.bool)
    inv_perm = torch.zeros((bsz, max_k), dtype=torch.long)

    for b, it in enumerate(items):
        L = len(it.input_ids)
        input_ids[b, :L] = torch.tensor(it.input_ids, dtype=torch.long)
        attention_mask[b, :L] = 1
        decision_pos[b] = int(it.decision_pos)
        k_b = int(it.k_eff)
        cand_valid[b, :k_b] = True
        cand_is_old[b, :k_b] = torch.tensor(it.cand_is_old, dtype=torch.bool)
        span_end_pos[b, :k_b] = torch.tensor(it.span_end_pos, dtype=torch.long)
        inv_perm[b, :k_b] = torch.tensor(it.inv_perm, dtype=torch.long)
        for rem_k in range(k_b, max_k):
            inv_perm[b, rem_k] = rem_k

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "decision_pos": decision_pos,
        "span_end_pos": span_end_pos,
        "cand_valid": cand_valid,
        "cand_is_old": cand_is_old,
        "inv_perm": inv_perm,
    }
    if device is not None:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    return batch
