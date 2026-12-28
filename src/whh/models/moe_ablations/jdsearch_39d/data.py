"""Strict train-only 39-dim JDsearch exact_mem24 feature loader, no_hist masking, and GPU batching."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

FEATURE_NAMES_39: tuple[str, ...] = (
    "exact_buy",                       # 0  [HIST]
    "exact_cart_follow",               # 1  [HIST]
    "exact_clk",                       # 2  [HIST]
    "recency_inv_rank",                # 3  [HIST]
    "log_hist_item_cnt",               # 4  [HIST]
    "log_age_gap",                     # 5  [HIST]
    "same_brand",                      # 6  [HIST]
    "same_cat_buy",                    # 7  [HIST]
    "same_cat_cf",                     # 8  [HIST]
    "same_cat_clk",                    # 9  [HIST]
    "same_shop",                       # 10 [HIST]
    "max_jaccard_buy_cf",              # 11 [HIST]
    "max_jaccard_clk",                 # 12 [HIST]
    "cross_jaccard_buy_non_hbcf",      # 13 [HIST]
    "cross_jaccard_clk_non_hk",        # 14 [HIST]
    "log_oou_hist_all",                # 15 [NON-HIST: train-only OOU item prior]
    "log_oou_hist_pur",                # 16 [NON-HIST: train-only OOU item prior]
    "log_oou_hist_cf",                 # 17 [NON-HIST: train-only OOU item prior]
    "oou_hist_pur_share",              # 18 [NON-HIST: train-only OOU item prior]
    "neg_log_bm25_rk",                 # 19 [NON-HIST: train-only IDF BM25]
    "bm25_within_sess_z",              # 20 [NON-HIST: train-only IDF BM25]
    "user_repeat_rate",                # 21 [HIST]
    "user_buy_rate",                   # 22 [HIST]
    "user_cat_concentration",          # 23 [HIST]
    "log_user_prior_len",              # 24 [HIST]
    "session_has_hist_cand",           # 25 [HIST]
    "log_oou_sess_imp",                # 26 [NON-HIST: train-only OOU session funnel]
    "log_oou_sess_pos",                # 27 [NON-HIST: train-only OOU session funnel]
    "smoothed_oou_item_ctr",           # 28 [NON-HIST: train-only OOU session funnel]
    "smoothed_oou_item_pur_rate_x10",  # 29 [NON-HIST: train-only OOU session funnel]
    "log_oou_qi_imp",                  # 30 [NON-HIST: train-only OOU query-item funnel]
    "log_oou_qi_pos",                  # 31 [NON-HIST: train-only OOU query-item funnel]
    "smoothed_oou_qi_ctr",             # 32 [NON-HIST: train-only OOU query-item funnel]
    "log_oou_shop_pop",                # 33 [NON-HIST: train-only OOU shop funnel]
    "smoothed_oou_shop_ctr",           # 34 [NON-HIST: train-only OOU shop funnel]
    "smoothed_oou_shop_pur_rate",      # 35 [NON-HIST: train-only OOU shop funnel]
    "bp_centered",                     # 36 [NON-HIST: centered base_prior]
    "bp_vs_session_max",               # 37 [NON-HIST: base_prior - session_max]
    "bp_vs_old_max",                   # 38 [HIST: base_prior - max(base_prior[in_M])]
)

HIST_COL_INDICES: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    21, 22, 23, 24, 25, 38,
)

NON_HIST_COL_INDICES: tuple[int, ...] = (
    15, 16, 17, 18, 19, 20,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37,
)

assert len(FEATURE_NAMES_39) == 39
assert len(HIST_COL_INDICES) + len(NON_HIST_COL_INDICES) == 39
assert set(HIST_COL_INDICES).isdisjoint(set(NON_HIST_COL_INDICES))
assert set(HIST_COL_INDICES) | set(NON_HIST_COL_INDICES) == set(range(39))

NON_HIST_MASK_39_NP: np.ndarray = np.array(
    [0.0 if i in HIST_COL_INDICES else 1.0 for i in range(39)],
    dtype=np.float32,
)


def apply_no_hist_mask_np(x: np.ndarray) -> np.ndarray:
    """Zeroes out all 21 user-history columns along the last axis."""
    if x.shape[-1] != 39:
        raise ValueError(f"Expected last dim 39, got {x.shape}")
    return x * NON_HIST_MASK_39_NP


@dataclass
class JDSplitArrays:
    split: str
    X: np.ndarray
    base_prior: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    lengths: np.ndarray
    sids: np.ndarray
    users: np.ndarray
    cls: np.ndarray
    trap: np.ndarray
    has_purch: np.ndarray
    cls_pur: np.ndarray
    trap_pur: np.ndarray
    v6_cls: np.ndarray
    rk_mp: np.ndarray
    rk_pop: np.ndarray
    rk_mp_pur: np.ndarray
    rk_pop_pur: np.ndarray

    @property
    def n_sessions(self) -> int:
        return int(self.sids.shape[0])

    @property
    def total_candidates(self) -> int:
        return int(self.X.shape[0])

    def validate(self) -> None:
        n = self.n_sessions
        tot = self.total_candidates
        if self.X.ndim != 2 or self.X.shape[1] != 39:
            raise AssertionError(f"[{self.split}] Invalid X shape: {self.X.shape}")
        if self.base_prior.shape != (tot,) or self.labels.shape != (tot,):
            raise AssertionError(f"[{self.split}] Mismatched base_prior/labels shape vs total={tot}")
        for name in ("offsets", "lengths", "sids", "users", "cls", "trap", "has_purch", "v6_cls", "rk_mp", "rk_pop"):
            arr = getattr(self, name)
            if arr.shape != (n,):
                raise AssertionError(f"[{self.split}] {name} shape {arr.shape} != ({n},)")
        if int(self.lengths.sum()) != tot:
            raise AssertionError(f"[{self.split}] sum(lengths)={int(self.lengths.sum())} != {tot}")
        if n > 0:
            exp_off = np.zeros(n, dtype=np.int64)
            if n > 1:
                exp_off[1:] = np.cumsum(self.lengths[:-1], dtype=np.int64)
            if not np.array_equal(self.offsets, exp_off):
                raise AssertionError(f"[{self.split}] Offsets are not contiguous prefix sums of lengths")
        if np.any(self.lengths < 1):
            raise AssertionError(f"[{self.split}] Found empty session with length < 1")


def load_jd39_npz(
    npz_path: str | Path,
    splits: Sequence[str] = ("train", "dev", "test"),
) -> dict[str, JDSplitArrays]:
    out: dict[str, JDSplitArrays] = {}
    with np.load(str(npz_path), allow_pickle=False) as archive:
        for sp in splits:
            pack = JDSplitArrays(
                split=sp,
                X=np.asarray(archive[f"{sp}_X"], dtype=np.float32),
                base_prior=np.asarray(archive[f"{sp}_base_prior"], dtype=np.float32),
                labels=np.asarray(archive[f"{sp}_labels"], dtype=np.float32),
                offsets=np.asarray(archive[f"{sp}_offsets"], dtype=np.int64),
                lengths=np.asarray(archive[f"{sp}_lengths"], dtype=np.int32),
                sids=np.asarray(archive[f"{sp}_sids"], dtype=np.int64),
                users=np.asarray(archive[f"{sp}_users"]),
                cls=np.asarray(archive[f"{sp}_cls"]),
                trap=np.asarray(archive[f"{sp}_trap"], dtype=bool),
                has_purch=np.asarray(archive[f"{sp}_has_purch"], dtype=bool),
                cls_pur=np.asarray(archive[f"{sp}_cls_pur"]),
                trap_pur=np.asarray(archive[f"{sp}_trap_pur"], dtype=bool),
                v6_cls=np.asarray(archive[f"{sp}_v6_cls"]),
                rk_mp=np.asarray(archive[f"{sp}_rk_mp"], dtype=np.int32),
                rk_pop=np.asarray(archive[f"{sp}_rk_pop"], dtype=np.int32),
                rk_mp_pur=np.asarray(archive[f"{sp}_rk_mp_pur"], dtype=np.int32),
                rk_pop_pur=np.asarray(archive[f"{sp}_rk_pop_pur"], dtype=np.int32),
            )
            pack.validate()
            out[sp] = pack
    return out


def compute_train_zscore_stats(
    train_x: np.ndarray,
    chunk_size: int = 500_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly train-only two-pass float64 mean & std over candidate rows."""
    if train_x.ndim != 2 or train_x.shape[1] != 39:
        raise ValueError(f"Expected (N, 39) train_x, got {train_x.shape}")
    n = int(train_x.shape[0])
    sum1 = np.zeros(39, dtype=np.float64)
    for st in range(0, n, chunk_size):
        sum1 += train_x[st : st + chunk_size].astype(np.float64).sum(axis=0)
    mean64 = sum1 / float(max(1, n))

    sum_sq = np.zeros(39, dtype=np.float64)
    for st in range(0, n, chunk_size):
        diff = train_x[st : st + chunk_size].astype(np.float64) - mean64
        sum_sq += (diff * diff).sum(axis=0)
    std64 = np.sqrt(np.maximum(sum_sq / float(max(1, n)), 1e-12))
    std64 = np.where(std64 < 1e-6, 1.0, std64)
    return mean64.astype(np.float32), std64.astype(np.float32)


def standardize_39(
    x: np.ndarray,
    mean39: np.ndarray,
    std39: np.ndarray,
    chunk_size: int = 500_000,
) -> np.ndarray:
    """Chunked float32 z-score standardization avoiding transient float64 full-array copies."""
    out = np.empty_like(x, dtype=np.float32)
    m = mean39.astype(np.float32).reshape(1, 39)
    inv_s = (1.0 / np.maximum(std39.astype(np.float32), 1e-6)).reshape(1, 39)
    for st in range(0, int(x.shape[0]), chunk_size):
        en = min(int(x.shape[0]), st + chunk_size)
        out[st:en] = (x[st:en] - m) * inv_s
    return out


def compute_session_old_new_counts(pack: JDSplitArrays) -> tuple[np.ndarray, np.ndarray]:
    """Returns exact per-session (n_old, n_new) counts using exact_mem24 membership cols 0..2."""
    is_old_flat = (pack.X[:, 0] > 0.5) | (pack.X[:, 1] > 0.5) | (pack.X[:, 2] > 0.5)
    n = pack.n_sessions
    n_old = np.empty(n, dtype=np.int32)
    for i, (o, l) in enumerate(zip(pack.offsets, pack.lengths)):
        n_old[i] = int(is_old_flat[o : o + l].sum())
    n_new = pack.lengths.astype(np.int32) - n_old
    return n_old, n_new


class GPUListwiseSplit:
    """Device-resident contiguous session tensor pack with vectorized padded batch gathering."""

    def __init__(
        self,
        pack: JDSplitArrays,
        mean39: np.ndarray,
        std39: np.ndarray,
        device: str | torch.device = "cpu",
    ) -> None:
        self.split = pack.split
        self.n_sessions = pack.n_sessions
        self.total_cands = pack.total_candidates
        self.device = torch.device(device)

        x_norm_np = standardize_39(pack.X, mean39, std39)
        self.x_raw = torch.from_numpy(pack.X).to(self.device)
        self.x_norm = torch.from_numpy(x_norm_np).to(self.device)
        # Col 36 is bp_centered = base_prior - mean(base_prior) within session (100% non-history)
        self.bp_centered = self.x_raw[:, 36].contiguous()
        self.labels = torch.from_numpy(pack.labels).to(self.device)
        self.offsets = torch.from_numpy(pack.offsets).to(self.device)
        self.lengths = torch.from_numpy(pack.lengths.astype(np.int64)).to(self.device)
        self.lengths_cpu = pack.lengths.astype(np.int32).copy()

    def gather_batch(self, batch_sids: torch.Tensor) -> dict[str, torch.Tensor]:
        if batch_sids.device != self.device:
            batch_sids = batch_sids.to(self.device)
        lens = self.lengths[batch_sids]  # [B]
        offs = self.offsets[batch_sids]  # [B]
        max_m = int(lens.max().item())
        pos = torch.arange(max_m, device=self.device, dtype=torch.int64).unsqueeze(0)  # [1, M]
        cand_valid = pos < lens.unsqueeze(1)  # [B, M]
        flat_idx = (offs.unsqueeze(1) + pos).clamp(max=max(0, self.total_cands - 1))

        valid_f = cand_valid.to(torch.float32)
        valid_3d = valid_f.unsqueeze(-1)

        x_raw_b = self.x_raw[flat_idx] * valid_3d
        x_norm_b = self.x_norm[flat_idx] * valid_3d
        bp_b = self.bp_centered[flat_idx] * valid_f
        lbl_b = self.labels[flat_idx] * valid_f

        lbl_sum = lbl_b.sum(dim=1, keepdim=True).clamp(min=1e-8)
        target_q = lbl_b / lbl_sum

        return {
            "cand_valid": cand_valid,
            "cand_x_raw": x_raw_b,
            "cand_x_norm": x_norm_b,
            "cand_bp": bp_b,
            "cand_labels": lbl_b,
            "target_q": target_q,
        }
