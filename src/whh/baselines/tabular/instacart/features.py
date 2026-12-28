"""Strictly causal 37-dimensional feature pipeline for Instacart English Benchmark (`english_bench/build/v2`).

Hard zero-leakage & benchmark-audit guardrail invariants enforced at runtime:
1. NEVER loads or touches `item_key_map.parquet`, `seller_key_map.parquet`, or any `product_key` clustered ID
   (Guardrail b: only raw stable `item_key` is ever read; co-purchase stats are fit strictly on `train` users'
   prior orders `< N_u` only).
2. NEVER loads, touches, counts, or evaluates `release_split == "dev_holdout"` (filtered out at PyArrow scan boundary).
3. Exclusively uses `first_positive_rank` (`first_gold_idx`, first purchase row per `session_id` in `labels.parquet` /
   `sessions.purchased[0]`) across training, `dev5000` checkpoint selection, `test` evaluation, and `ranks*.parquet`
   export — NEVER `best_positive_rank` over multi-purchase sets (Guardrail a).
4. Fits ALL text vocabulary, BM25 document frequencies (`cat_df`), and `avgdl` STRICTLY on `train`-split active items
   (`train` prior events `< N_u` union `train` session candidates) ONLY — never scanning `dev5000`, `dev_holdout`, or
   `test` rows/items for vocabulary or IDF (Guardrail c).
5. NEVER compares `session.query` against `items.category_l1/l2/l3/category_key` (query interacts strictly with
   `items.title` `product_name` ONLY), and NEVER uses `sessions.parquet` `candidates` or `purchased` for feature
   counters.
"""
from __future__ import annotations

import collections
import dataclasses
import gc
import json
import math
import os
import random
import re
import time
from typing import Any, Callable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp

from whh.baselines.tabular.features import augment_row_37

BANNED_MAP_FILES: tuple[str, ...] = ("item_key_map.parquet", "seller_key_map.parquet")
FEATURE_WHITELIST_SESSION_COLS: tuple[str, ...] = (
    "session_id",
    "user_key",
    "time_index",
    "query",
    "candidates",
    "purchased",
)
BANNED_EVAL_SESSION_FEATURE_COLS: tuple[str, ...] = (
    "cls",
    "trap",
    "n_positives_in_memory",
    "n_old_in_candidates",
)
ALLOWED_PARQUET_FILES: tuple[str, ...] = (
    "items.parquet",
    "train_prior_pop.parquet",
    "sessions.parquet",
    "labels.parquet",
    "user_events.parquet",
)

BM25_K1 = 1.2
BM25_B = 0.75
COPURCHASE_TOP_K = 64

FEATURE_NAMES_INSTACART_37: tuple[str, ...] = (
    # [0..12]: 13 strictly-prior (< T) user history & catalog/lexical transfer features
    "exact_buy",
    "repeat_2plus_buy",
    "recency_inv_event_rank",
    "log_hist_item_cnt",
    "log_order_age_gap",
    "user_item_order_rate",
    "same_cat_buy",
    "user_cat_share",
    "recent3_same_cat_buy",
    "max_jaccard_buy_recent",
    "max_jaccard_buy_staple",
    "cross_jaccard_recent_non_mem",
    "cross_jaccard_staple_non_mem",
    # [13..15]: 3 basic train-prior popularity & train-IDF title-only English BM25 features
    "log_item_pur_prior",
    "neg_log_bm25_rk",
    "bm25_within_sess_z",
    # [16..20]: 5 user/session prior shopping context features
    "user_repeat_rate",
    "log_user_prior_orders",
    "user_aisle_concentration",
    "log_user_prior_len",
    "session_has_hist_cand",
    # [21..33]: 13 rich strictly-causal train-prior item funnel, title-query lexical & basket co-purchase features
    "log_item_distinct_users",
    "log_item_reorder_cnt",
    "smoothed_item_user_reorder_prob",
    "smoothed_item_event_reorder_share",
    "smoothed_item_early_cart_rate",
    "query_title_token_recall",
    "query_title_word_jaccard",
    "query_title_char3_jaccard",
    "raw_bm25_scaled",
    "log_pop_x_char3_jaccard",
    "recent3_user_cat_share",
    "recent3_orders_buy_cnt",
    "max_copurchase_cosine_non_self",
    # [34..36]: 3 within-session relative base_prior features (aug37)
    "bp_centered",
    "bp_vs_session_max",
    "bp_vs_old_max",
)
assert len(FEATURE_NAMES_INSTACART_37) == 37
assert len(set(FEATURE_NAMES_INSTACART_37)) == 37

FEATURE_DOCUMENTATION_INSTACART_37: list[dict[str, Any]] = [
    {"idx": 0, "name": "exact_buy", "kuaisearch_slot": "exact_buy", "formula": "1[c in M_u(<T)]", "source": "user_events (<T, item_key only)"},
    {"idx": 1, "name": "repeat_2plus_buy", "kuaisearch_slot": "exact_clk", "formula": "1[count_u(<T, c) >= 2]", "source": "user_events (<T, item_key only)"},
    {"idx": 2, "name": "recency_inv_event_rank", "kuaisearch_slot": "recency_inv_rank", "formula": "1 / (1 + min_event_dist_from_T(c)) if c in M_u(<T) else 0", "source": "user_events (<T)"},
    {"idx": 3, "name": "log_hist_item_cnt", "kuaisearch_slot": "log_hist_item_cnt", "formula": "log1p(count_u(<T, c)) / 3.0", "source": "user_events (<T)"},
    {"idx": 4, "name": "log_order_age_gap", "kuaisearch_slot": "log_age_gap", "formula": "log1p(max(0, T - last_order_u(c))) / 4.0 if c in M_u(<T) else 1.0", "source": "user_events (<T)"},
    {"idx": 5, "name": "user_item_order_rate", "kuaisearch_slot": "same_brand", "formula": "count_u(<T, c) / max(1, n_prior_orders_u)", "source": "user_events (<T)"},
    {"idx": 6, "name": "same_cat_buy", "kuaisearch_slot": "same_l3_buy", "formula": "1[category_l3(c) in cats(M_u(<T))] (department-coarsened in v2; user history ONLY, never session.query)", "source": "items.category_l3 x user_events (<T)"},
    {"idx": 7, "name": "user_cat_share", "kuaisearch_slot": "same_l3_clk", "formula": "user_cat_event_cnt(<T, category_l3(c)) / max(1, n_prior_events_u)", "source": "items.category_l3 x user_events (<T)"},
    {"idx": 8, "name": "recent3_same_cat_buy", "kuaisearch_slot": "same_seller", "formula": "1[category_l1(c) in cats_last3_orders(<T)] (distinct active-window category match even when category_l1==category_l3==department in v2)", "source": "items.category_l1 x user_events (<T)"},
    {"idx": 9, "name": "max_jaccard_buy_recent", "kuaisearch_slot": "max_jaccard_buy", "formula": "max_{h in Top10RecentDistinct(M_u(<T))} WordJaccard(title(c), title(h))", "source": "items.title x user_events (<T)"},
    {"idx": 10, "name": "max_jaccard_buy_staple", "kuaisearch_slot": "max_jaccard_clk", "formula": "max_{h in Top10Frequent(M_u(<T))} WordJaccard(title(c), title(h))", "source": "items.title x user_events (<T)"},
    {"idx": 11, "name": "cross_jaccard_recent_non_mem", "kuaisearch_slot": "cross_jaccard_buy_non_hb", "formula": "max_jaccard_buy_recent if c not in M_u(<T) else 0.0", "source": "items.title x user_events (<T)"},
    {"idx": 12, "name": "cross_jaccard_staple_non_mem", "kuaisearch_slot": "cross_jaccard_clk_non_hk", "formula": "max_jaccard_buy_staple if c not in M_u(<T) else 0.0", "source": "items.title x user_events (<T)"},
    {"idx": 13, "name": "log_item_pur_prior", "kuaisearch_slot": "log_item_pur_prior", "formula": "log1p(train_prior_pop[c]) / 10.0", "source": "train_prior_pop.parquet (train users prior orders < N_u)"},
    {"idx": 14, "name": "neg_log_bm25_rk", "kuaisearch_slot": "neg_log_bm25_rk", "formula": "-log(bm25_within_session_rank(c)) / 4.0 (BM25 IDF & avgdl fit strictly on train-split items ONLY, items.title ONLY)", "source": "sessions.query x items.title (train-only IDF)"},
    {"idx": 15, "name": "bm25_within_sess_z", "kuaisearch_slot": "bm25_within_sess_z", "formula": "(bm25_train_idf(q, title(c)) - sess_mean) / (sess_std + 1e-6)", "source": "sessions.query x items.title (train-only IDF)"},
    {"idx": 16, "name": "user_repeat_rate", "kuaisearch_slot": "user_repeat_rate", "formula": "(n_prior_events_u - |M_u(<T)|) / max(1, n_prior_events_u)", "source": "user_events (<T)"},
    {"idx": 17, "name": "log_user_prior_orders", "kuaisearch_slot": "user_buy_rate", "formula": "log1p(n_prior_orders_u) / 4.5", "source": "user_events (<T)"},
    {"idx": 18, "name": "user_aisle_concentration", "kuaisearch_slot": "user_l3_concentration", "formula": "max_a user_aisle_event_cnt(<T, a) / max(1, n_prior_events_u)", "source": "items.category_l3 x user_events (<T)"},
    {"idx": 19, "name": "log_user_prior_len", "kuaisearch_slot": "log_user_prior_len", "formula": "log1p(n_prior_events_u) / 6.0", "source": "user_events (<T)"},
    {"idx": 20, "name": "session_has_hist_cand", "kuaisearch_slot": "session_has_hist_cand", "formula": "1[|C_s cap M_u(<T)| > 0]", "source": "sessions.candidates x user_events (<T)"},
    {"idx": 21, "name": "log_item_distinct_users", "kuaisearch_slot": "log_item_imp", "formula": "log1p(train_prior_distinct_users[c]) / 10.0", "source": "user_events (train users < N_u ONLY)"},
    {"idx": 22, "name": "log_item_reorder_cnt", "kuaisearch_slot": "log_item_clk", "formula": "log1p(train_prior_pop[c] - train_prior_distinct_users[c]) / 10.0", "source": "user_events (train users < N_u ONLY)"},
    {"idx": 23, "name": "smoothed_item_user_reorder_prob", "kuaisearch_slot": "smoothed_item_ctr", "formula": "(train_prior_users_2plus[c] + 1.0) / (train_prior_distinct_users[c] + 10.0)", "source": "user_events (train users < N_u ONLY)"},
    {"idx": 24, "name": "smoothed_item_event_reorder_share", "kuaisearch_slot": "smoothed_item_cvr", "formula": "(train_prior_reorder_cnt[c] + 1.0) / (train_prior_pop[c] + 10.0)", "source": "user_events (train users < N_u ONLY)"},
    {"idx": 25, "name": "smoothed_item_early_cart_rate", "kuaisearch_slot": "smoothed_item_purch_rate_x10", "formula": "(train_prior_cart_pos_le3[c] + 1.0) / (train_prior_pop[c] + 10.0)", "source": "user_events.add_to_cart_order (train users < N_u ONLY)"},
    {"idx": 26, "name": "query_title_token_recall", "kuaisearch_slot": "log_qi_imp", "formula": "|tokens(q) cap tokens(title(c))| / max(1, |tokens(q)|) (title ONLY)", "source": "sessions.query x items.title"},
    {"idx": 27, "name": "query_title_word_jaccard", "kuaisearch_slot": "log_qi_clk", "formula": "|tokens(q) cap tokens(title(c))| / max(1, |tokens(q) cup tokens(title(c))|)", "source": "sessions.query x items.title"},
    {"idx": 28, "name": "query_title_char3_jaccard", "kuaisearch_slot": "log_qi_pur", "formula": "Char3GramJaccard(q, title(c)) (title ONLY)", "source": "sessions.query x items.title"},
    {"idx": 29, "name": "raw_bm25_scaled", "kuaisearch_slot": "smoothed_qi_ctr", "formula": "bm25_train_idf(q, title(c)) / 10.0", "source": "sessions.query x items.title (train-only IDF)"},
    {"idx": 30, "name": "log_pop_x_char3_jaccard", "kuaisearch_slot": "smoothed_qi_purch_rate_x10", "formula": "(log1p(train_prior_pop[c]) / 10.0) * Char3GramJaccard(q, title(c))", "source": "train_prior_pop x items.title x sessions.query"},
    {"idx": 31, "name": "recent3_user_cat_share", "kuaisearch_slot": "log_seller_pur", "formula": "user_cat_last3_orders_cnt(<T, category_l1(c)) / max(1, n_last3_orders_events_u)", "source": "items.category_l1 x user_events (<T)"},
    {"idx": 32, "name": "recent3_orders_buy_cnt", "kuaisearch_slot": "smoothed_seller_ctr", "formula": "log1p(count_u_in_last3_orders(<T, c)) / 1.5", "source": "user_events (<T)"},
    {"idx": 33, "name": "max_copurchase_cosine_non_self", "kuaisearch_slot": "smoothed_seller_cvr", "formula": "max_{h in Top15RecentDistinct(M_u(<T)), h != c} co_orders_train_prior(c, h) / sqrt(orders(c)*orders(h) + 25)", "source": "user_events.order_id (train users < N_u ONLY, item_key only)"},
    {"idx": 34, "name": "bp_centered", "kuaisearch_slot": "bp_centered", "formula": "bp - mean(bp), where sc_base = log1p(train_prior_pop[c]) - 0.5*log(bm25_rk)", "source": "aug37"},
    {"idx": 35, "name": "bp_vs_session_max", "kuaisearch_slot": "bp_vs_session_max", "formula": "bp - max(bp)", "source": "aug37"},
    {"idx": 36, "name": "bp_vs_old_max", "kuaisearch_slot": "bp_vs_old_max", "formula": "bp - max(bp[exact_buy == 1]) if any(exact_buy == 1) else 0.0", "source": "aug37"},
]


def tokenize_en(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def char_3grams(text: str) -> set[str]:
    cleaned = " ".join(tokenize_en(text))
    if not cleaned:
        return set()
    padded = f" {cleaned} "
    if len(padded) <= 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def safe_instacart_parquet_path(
    data_dir: str,
    filename: str,
    enforce_no_banned_on_disk: bool = True,
) -> str:
    base = os.path.basename(filename)
    if base in BANNED_MAP_FILES:
        raise PermissionError(f"Access to banned raw key-map file {base!r} is strictly prohibited!")
    if base not in ALLOWED_PARQUET_FILES:
        raise ValueError(f"Unexpected parquet file requested: {base!r}")
    if enforce_no_banned_on_disk:
        for banned in BANNED_MAP_FILES:
            if os.path.exists(os.path.join(data_dir, banned)):
                raise PermissionError(
                    f"Banned key-map file {banned!r} must NOT exist inside local staging dir {data_dir!r}!"
                )
    return os.path.join(data_dir, base)


@dataclasses.dataclass
class CompactInstacartSplit:
    """Contiguous dense split representation using `first_gold_idx` (`first_positive_rank`) exclusively."""

    split_name: str
    sids: np.ndarray  # (N,) int64, strictly ascending
    users: np.ndarray  # (N,) str
    clss: np.ndarray  # (N,) str
    traps: np.ndarray  # (N,) bool
    cands: np.ndarray  # (N, K) int32 (raw stable item_key ONLY)
    first_gold_idx: np.ndarray  # (N,) int32 (0 <= idx < K; canonical single first_positive_rank target!)
    x37: np.ndarray  # (N, K, 37) float32
    base_prior: np.ndarray  # (N, K) float32
    pop_scores: np.ndarray  # (N, K) float64
    bm25_scores: np.ndarray  # (N, K) float64
    mem_pop_scores: np.ndarray  # (N, K) float64
    mem_cnt_pop_scores: np.ndarray  # (N, K) float64

    @property
    def n_sessions(self) -> int:
        return int(self.sids.shape[0])

    @property
    def n_cands(self) -> int:
        return int(self.x37.shape[1])

    def validate(self) -> None:
        n, k, d = self.x37.shape
        if d != 37:
            raise AssertionError(f"Expected 37 features, got {d}")
        if self.sids.shape != (n,):
            raise AssertionError("sids shape mismatch")
        if n > 1 and not bool(np.all(np.diff(self.sids) > 0)):
            raise AssertionError(f"Split {self.split_name} sids must be strictly ascending!")
        if self.cands.shape != (n, k) or self.base_prior.shape != (n, k):
            raise AssertionError("Split 2D array shape mismatch")
        if self.first_gold_idx.shape != (n,):
            raise AssertionError(f"Expected first_gold_idx shape ({n},), got {self.first_gold_idx.shape}")
        if not bool(np.all((self.first_gold_idx >= 0) & (self.first_gold_idx < k))):
            raise AssertionError(f"Invalid first_gold_idx out of bounds [0, {k}) in {self.split_name}!")
        if not bool(np.isfinite(self.x37).all()):
            raise AssertionError(f"Split {self.split_name} x37 contains NaN or Inf!")
        if not bool(np.isfinite(self.base_prior).all()):
            raise AssertionError(f"Split {self.split_name} base_prior contains NaN or Inf!")

    def save_npz(self, path: str) -> None:
        self.validate()
        tmp = f"{path}.tmp.npz"
        np.savez_compressed(
            tmp,
            split_name=np.array(self.split_name),
            sids=self.sids,
            users=np.asarray(self.users, dtype="U32"),
            clss=np.asarray(self.clss, dtype="U32"),
            traps=self.traps,
            cands=self.cands,
            first_gold_idx=self.first_gold_idx.astype(np.int32),
            x37=self.x37,
            base_prior=self.base_prior,
            pop_scores=self.pop_scores,
            bm25_scores=self.bm25_scores,
            mem_pop_scores=self.mem_pop_scores,
            mem_cnt_pop_scores=self.mem_cnt_pop_scores,
        )
        os.replace(tmp, path)

    @classmethod
    def load_npz(cls, path: str) -> CompactInstacartSplit:
        with np.load(path, allow_pickle=False) as z:
            obj = cls(
                split_name=str(z["split_name"].item()),
                sids=z["sids"].astype(np.int64),
                users=z["users"].astype(str),
                clss=z["clss"].astype(str),
                traps=z["traps"].astype(bool),
                cands=z["cands"].astype(np.int32),
                first_gold_idx=z["first_gold_idx"].astype(np.int32),
                x37=z["x37"].astype(np.float32),
                base_prior=z["base_prior"].astype(np.float32),
                pop_scores=z["pop_scores"].astype(np.float64),
                bm25_scores=z["bm25_scores"].astype(np.float64),
                mem_pop_scores=z["mem_pop_scores"].astype(np.float64),
                mem_cnt_pop_scores=z["mem_cnt_pop_scores"].astype(np.float64),
            )
        obj.validate()
        return obj


def compute_train_zscore_stats_compact(
    train_split: CompactInstacartSplit,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass float64 mean & std computed strictly on `train` split candidates only."""
    x = train_split.x37
    n_total = int(x.shape[0]) * int(x.shape[1])
    if n_total <= 0:
        raise ValueError("Empty train_split")
    sum_x = np.zeros(37, dtype=np.float64)
    chunk = 16384
    for start in range(0, x.shape[0], chunk):
        blk = x[start : start + chunk].reshape(-1, 37).astype(np.float64)
        sum_x += blk.sum(axis=0)
    mean = sum_x / float(n_total)

    sum_sq = np.zeros(37, dtype=np.float64)
    for start in range(0, x.shape[0], chunk):
        blk = x[start : start + chunk].reshape(-1, 37).astype(np.float64)
        diff = blk - mean
        sum_sq += (diff * diff).sum(axis=0)
    var = np.maximum(sum_sq / float(n_total), 0.0)
    std = np.maximum(np.sqrt(var), eps)
    return mean.astype(np.float32), std.astype(np.float32)


@dataclasses.dataclass
class GlobalTrainPriorStats:
    """Strictly train-only item, co-purchase, z-score, AND train-only BM25 vocabulary/IDF tables."""

    max_ik: int
    train_pop: np.ndarray  # (max_ik+1,) int64
    item_user_cnt: np.ndarray  # (max_ik+1,) int32
    item_repeat_user_cnt: np.ndarray  # (max_ik+1,) int32
    item_reorder_cnt: np.ndarray  # (max_ik+1,) int32
    item_early_cart_cnt: np.ndarray  # (max_ik+1,) int32
    co_nbrs: np.ndarray  # (max_ik+1, TOP_K) int32
    co_vals: np.ndarray  # (max_ik+1, TOP_K) float32
    train_mean_37: np.ndarray  # (37,) float32
    train_std_37: np.ndarray  # (37,) float32
    train_avgdl: float
    train_n_docs: int
    train_vocab_words: np.ndarray  # (V,) U64
    train_vocab_idfs: np.ndarray  # (V,) float64
    train_vocab_char3: np.ndarray  # (V_c3,) U8

    def get_train_idf_dict(self) -> dict[str, float]:
        return {str(w): float(v) for w, v in zip(self.train_vocab_words.tolist(), self.train_vocab_idfs.tolist())}

    def get_train_char3_set(self) -> set[str]:
        return {str(g) for g in self.train_vocab_char3.tolist()}

    def save_npz(self, path: str) -> None:
        tmp = f"{path}.tmp.npz"
        np.savez_compressed(
            tmp,
            max_ik=np.array(self.max_ik, dtype=np.int64),
            train_pop=self.train_pop,
            item_user_cnt=self.item_user_cnt,
            item_repeat_user_cnt=self.item_repeat_user_cnt,
            item_reorder_cnt=self.item_reorder_cnt,
            item_early_cart_cnt=self.item_early_cart_cnt,
            co_nbrs=self.co_nbrs,
            co_vals=self.co_vals,
            train_mean_37=self.train_mean_37,
            train_std_37=self.train_std_37,
            train_avgdl=np.array(self.train_avgdl, dtype=np.float64),
            train_n_docs=np.array(self.train_n_docs, dtype=np.int64),
            train_vocab_words=np.asarray(self.train_vocab_words, dtype="U64"),
            train_vocab_idfs=np.asarray(self.train_vocab_idfs, dtype=np.float64),
            train_vocab_char3=np.asarray(self.train_vocab_char3, dtype="U8"),
        )
        os.replace(tmp, path)

    @classmethod
    def load_npz(cls, path: str) -> GlobalTrainPriorStats:
        with np.load(path, allow_pickle=False) as z:
            return cls(
                max_ik=int(z["max_ik"].item()),
                train_pop=z["train_pop"].astype(np.int64),
                item_user_cnt=z["item_user_cnt"].astype(np.int32),
                item_repeat_user_cnt=z["item_repeat_user_cnt"].astype(np.int32),
                item_reorder_cnt=z["item_reorder_cnt"].astype(np.int32),
                item_early_cart_cnt=z["item_early_cart_cnt"].astype(np.int32),
                co_nbrs=z["co_nbrs"].astype(np.int32),
                co_vals=z["co_vals"].astype(np.float32),
                train_mean_37=z["train_mean_37"].astype(np.float32),
                train_std_37=z["train_std_37"].astype(np.float32),
                train_avgdl=float(z["train_avgdl"].item()),
                train_n_docs=int(z["train_n_docs"].item()),
                train_vocab_words=z["train_vocab_words"].astype(str),
                train_vocab_idfs=z["train_vocab_idfs"].astype(np.float64),
                train_vocab_char3=z["train_vocab_char3"].astype(str),
            )


def _load_catalog_with_train_only_idf(
    data_dir: str,
    needed_item_keys: set[int],
    train_only_item_keys: set[int] | None = None,
    frozen_train_idf: dict[str, float] | None = None,
    frozen_train_char3_vocab: set[str] | None = None,
    frozen_train_avgdl: float | None = None,
    frozen_train_n_docs: int | None = None,
    enforce_no_banned_on_disk: bool = True,
) -> dict[str, Any]:
    """Load `items.parquet` (`item_key, title, category_l1, category_l3` ONLY — NEVER `product_key`)
    ONLY for `needed_item_keys`, and fit ALL word & char-3gram vocabularies + BM25 IDF STRICTLY on
    `train_only_item_keys` (Guardrail b & c).
    """
    items_tbl = pq.read_table(
        safe_instacart_parquet_path(data_dir, "items.parquet", enforce_no_banned_on_disk),
        columns=["item_key", "title", "category_l1", "category_l3"],
    )
    iks = items_tbl.column("item_key").to_numpy().astype(np.int64)
    titles = items_tbl.column("title").to_pylist()
    depts = items_tbl.column("category_l1").to_pylist()
    aisles = items_tbl.column("category_l3").to_pylist()

    max_ik = int(iks.max())
    dept_vocab: dict[str, int] = {}
    aisle_vocab: dict[str, int] = {}
    ik_dept_id = np.zeros(max_ik + 1, dtype=np.int32)
    ik_aisle_id = np.zeros(max_ik + 1, dtype=np.int32)

    # Pass 1: fit word & char-3gram vocabularies + BM25 DF/avgdl strictly on train_only_item_keys (or use frozen)
    if frozen_train_idf is not None and frozen_train_char3_vocab is not None and frozen_train_avgdl is not None and frozen_train_n_docs is not None:
        cat_idf = frozen_train_idf
        allowed_words = set(cat_idf.keys())
        allowed_c3 = frozen_train_char3_vocab
        avgdl = float(frozen_train_avgdl)
        n_docs_train = int(frozen_train_n_docs)
    else:
        assert train_only_item_keys is not None
        train_df: dict[str, int] = {}
        allowed_c3 = set()
        train_dl_sum = 0.0
        train_doc_cnt = 0
        for ik_raw, ti_raw in zip(iks, titles):
            ik = int(ik_raw)
            if ik not in train_only_item_keys:
                continue
            ti = str(ti_raw or "")
            toks = tokenize_en(ti)
            train_doc_cnt += 1
            train_dl_sum += float(len(toks))
            for w in set(toks):
                train_df[w] = train_df.get(w, 0) + 1
            allowed_c3.update(char_3grams(ti))
        if train_doc_cnt <= 0:
            raise AssertionError("train_only_item_keys yielded 0 training items for BM25 IDF fitting!")
        n_docs_train = train_doc_cnt
        avgdl = max(1.0, train_dl_sum / float(n_docs_train))
        cat_idf = {
            w: math.log(1.0 + (n_docs_train - df + 0.5) / (df + 0.5))
            for w, df in train_df.items()
        }
        allowed_words = set(cat_idf.keys())

    # Pass 2: materialize title representations for needed_item_keys strictly projected onto train-fitted vocabularies!
    title_word_sets: list[frozenset[str]] = [frozenset()] * (max_ik + 1)
    cat_dl = np.zeros(max_ik + 1, dtype=np.float64)
    inv_word: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    inv_c3: dict[str, list[int]] = collections.defaultdict(list)
    word_lens = np.zeros(max_ik + 1, dtype=np.int32)
    c3_lens = np.zeros(max_ik + 1, dtype=np.int32)

    for ik_raw, ti_raw, d_raw, a_raw in zip(iks, titles, depts, aisles):
        ik = int(ik_raw)
        if ik not in needed_item_keys:
            continue
        ti = str(ti_raw or "")
        d_s = str(d_raw or "")
        a_s = str(a_raw or "")
        if d_s:
            ik_dept_id[ik] = dept_vocab.setdefault(d_s, len(dept_vocab) + 1)
        if a_s:
            ik_aisle_id[ik] = aisle_vocab.setdefault(a_s, len(aisle_vocab) + 1)

        toks = [w for w in tokenize_en(ti) if w in allowed_words]
        cat_dl[ik] = float(len(toks))
        tf: dict[str, int] = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        wset = frozenset(tf.keys())
        title_word_sets[ik] = wset
        word_lens[ik] = len(wset)
        for w, cnt in tf.items():
            inv_word[w].append((ik, cnt))

        c3s = frozenset(g for g in char_3grams(ti) if g in allowed_c3)
        c3_lens[ik] = len(c3s)
        for g in c3s:
            inv_c3[g].append(ik)

    return dict(
        max_ik=max_ik,
        n_docs_train=n_docs_train,
        avgdl=avgdl,
        ik_dept_id=ik_dept_id,
        ik_aisle_id=ik_aisle_id,
        title_word_sets=title_word_sets,
        cat_dl=cat_dl,
        cat_idf=cat_idf,
        allowed_words=allowed_words,
        allowed_c3=allowed_c3,
        inv_word=inv_word,
        inv_c3=inv_c3,
        word_lens=word_lens,
        c3_lens=c3_lens,
    )


def _precompute_query_title_tables(
    unique_queries: list[str],
    catalog: dict[str, Any],
) -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute `(n_queries, max_ik + 1)` tables strictly from `query` x `items.title` with train-only IDF."""
    max_ik = int(catalog["max_ik"])
    avgdl = float(catalog["avgdl"])
    cat_dl = catalog["cat_dl"]
    cat_idf = catalog["cat_idf"]
    inv_word = catalog["inv_word"]
    inv_c3 = catalog["inv_c3"]
    word_lens = catalog["word_lens"]
    c3_lens = catalog["c3_lens"]

    n_q = len(unique_queries)
    q_to_id = {q: idx for idx, q in enumerate(unique_queries)}
    bm25_mat = np.zeros((n_q, max_ik + 1), dtype=np.float64)
    tok_rec_mat = np.zeros((n_q, max_ik + 1), dtype=np.float32)
    word_jac_mat = np.zeros((n_q, max_ik + 1), dtype=np.float32)
    c3_jac_mat = np.zeros((n_q, max_ik + 1), dtype=np.float32)

    dl_norm = BM25_K1 * (1.0 - BM25_B + BM25_B * cat_dl / avgdl)

    allowed_words = catalog["allowed_words"]
    allowed_c3 = catalog["allowed_c3"]

    for q_idx, q_str in enumerate(unique_queries):
        q_toks = [w for w in tokenize_en(q_str) if w in allowed_words]
        if q_toks:
            for qt in q_toks:
                idf = cat_idf.get(qt, 0.0)
                postings = inv_word.get(qt)
                if not postings or idf == 0.0:
                    continue
                p_iks = np.array([p[0] for p in postings], dtype=np.int32)
                p_tfs = np.array([p[1] for p in postings], dtype=np.float64)
                bm25_mat[q_idx, p_iks] += idf * (p_tfs * (BM25_K1 + 1.0)) / (p_tfs + dl_norm[p_iks])

            q_wset = set(q_toks)
            hit_w = np.zeros(max_ik + 1, dtype=np.int32)
            for qw in q_wset:
                postings = inv_word.get(qw)
                if postings:
                    p_iks = np.array([p[0] for p in postings], dtype=np.int32)
                    hit_w[p_iks] += 1
            nz = np.flatnonzero(hit_w)
            if nz.size > 0:
                hw = hit_w[nz].astype(np.float32)
                tok_rec_mat[q_idx, nz] = hw / float(len(q_wset))
                union_w = np.maximum(1, len(q_wset) + word_lens[nz] - hit_w[nz]).astype(np.float32)
                word_jac_mat[q_idx, nz] = hw / union_w

        q_c3 = {g for g in char_3grams(q_str) if g in allowed_c3}
        if q_c3:
            hit_c3 = np.zeros(max_ik + 1, dtype=np.int32)
            for g in q_c3:
                p_iks_list = inv_c3.get(g)
                if p_iks_list:
                    hit_c3[np.asarray(p_iks_list, dtype=np.int32)] += 1
            nz3 = np.flatnonzero(hit_c3)
            if nz3.size > 0:
                hc = hit_c3[nz3].astype(np.float32)
                union_c3 = np.maximum(1, len(q_c3) + c3_lens[nz3] - hit_c3[nz3]).astype(np.float32)
                c3_jac_mat[q_idx, nz3] = hc / union_c3

    return q_to_id, bm25_mat, tok_rec_mat, word_jac_mat, c3_jac_mat


def _load_first_positive_by_sid(
    data_dir: str,
    release_splits: list[str],
    enforce_no_banned_on_disk: bool = True,
) -> dict[int, tuple[int, str | None]]:
    """Load canonical `first_positive_rank` target (`first_by[sid]['purchase_item_key']`) from `labels.parquet` if present."""
    labels_p = os.path.join(data_dir, "labels.parquet")
    if not os.path.exists(labels_p):
        return {}
    safe_p = safe_instacart_parquet_path(data_dir, "labels.parquet", enforce_no_banned_on_disk)
    schema_names = set(pq.read_schema(safe_p).names)
    cols = ["session_id", "purchase_item_key"]
    if "target_class_item" in schema_names:
        cols.append("target_class_item")
    filters: list[tuple[str, str, Any]] = []
    if "release_split" in schema_names:
        filters.append(("release_split", "in", release_splits))
    if "row_type" in schema_names:
        filters.append(("row_type", "=", "purchase"))
    tbl = pq.read_table(safe_p, columns=cols, filters=filters or None)
    sids = tbl.column("session_id").to_pylist()
    piks = tbl.column("purchase_item_key").to_pylist()
    clss = tbl.column("target_class_item").to_pylist() if "target_class_item" in cols else [None] * len(sids)

    first_by: dict[int, tuple[int, str | None]] = {}
    for sid_r, pik_r, cls_r in zip(sids, piks, clss):
        sid_i = int(sid_r)
        if sid_i not in first_by:
            first_by[sid_i] = (int(pik_r), str(cls_r) if cls_r is not None else None)
    return first_by


def _build_train_prior_global_stats(
    data_dir: str,
    max_ik: int,
    train_users_sorted: list[str],
    train_user_min_target_ti: dict[str, int],
    enforce_no_banned_on_disk: bool = True,
    log_fn: Callable[[str], None] = print,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, set[int]]:
    """Compute item & co-purchase tables strictly from `train` users' prior orders (`1 <= time_index < N_u`, `item_key` ONLY)."""
    t0 = time.time()
    pop_tbl = pq.read_table(
        safe_instacart_parquet_path(data_dir, "train_prior_pop.parquet", enforce_no_banned_on_disk),
        columns=["item_key", "train_prior_pop"],
    )
    train_pop = np.zeros(max_ik + 1, dtype=np.int64)
    p_iks = pop_tbl.column("item_key").to_numpy().astype(np.int64)
    p_vals = pop_tbl.column("train_prior_pop").to_numpy().astype(np.int64)
    train_pop[p_iks] = p_vals

    ue_path = safe_instacart_parquet_path(data_dir, "user_events.parquet", enforce_no_banned_on_disk)
    ue_schema = set(pq.read_schema(ue_path).names)
    ue_cols = ["user_key", "time_index", "item_key"]
    has_oid = "order_id" in ue_schema
    has_cart = "add_to_cart_order" in ue_schema
    if has_oid:
        ue_cols.append("order_id")
    if has_cart:
        ue_cols.append("add_to_cart_order")
    ue_filters = [("part", "=", "train")] if "part" in ue_schema else None

    ue_tbl = pq.read_table(ue_path, columns=ue_cols, filters=ue_filters)
    train_users_pa = pa.array(train_users_sorted, type=pa.string())
    uid_idx_pa = pc.index_in(ue_tbl.column("user_key"), value_set=train_users_pa)
    ue_tr = ue_tbl.filter(pc.is_valid(uid_idx_pa))
    del ue_tbl

    uid_tr = pc.index_in(ue_tr.column("user_key"), value_set=train_users_pa).to_numpy(zero_copy_only=False).astype(np.int32)
    ti_tr = ue_tr.column("time_index").to_numpy().astype(np.int32)
    ik_tr = ue_tr.column("item_key").to_numpy().astype(np.int32)
    oid_tr = (
        ue_tr.column("order_id").to_numpy().astype(np.int64)
        if has_oid
        else (uid_tr.astype(np.int64) * 1_000_000 + ti_tr.astype(np.int64))
    )
    cart_tr = (
        ue_tr.column("add_to_cart_order").to_numpy().astype(np.int32)
        if has_cart
        else np.ones_like(ti_tr, dtype=np.int32)
    )
    del ue_tr

    # Filter strictly < target_session.time_index (and assert 0 violations on train prior orders!)
    min_target_arr = np.array([train_user_min_target_ti[u] for u in train_users_sorted], dtype=np.int32)
    if ti_tr.size > 0 and bool(np.any(ti_tr >= min_target_arr[uid_tr])):
        raise AssertionError("Temporal leakage detected in train user_events: ev_ti >= target_session.time_index!")

    train_prior_iks_set = {int(x) for x in np.unique(ik_tr).tolist()}

    item_early_cart_cnt = np.bincount(ik_tr[cart_tr <= 3], minlength=max_ik + 1).astype(np.int32)

    stride = np.int64(max_ik + 1)
    pair_keys = uid_tr.astype(np.int64) * stride + ik_tr.astype(np.int64)
    uniq_pairs, pair_cnts = np.unique(pair_keys, return_counts=True)
    uniq_iks = (uniq_pairs % stride).astype(np.int32)
    item_user_cnt = np.bincount(uniq_iks, minlength=max_ik + 1).astype(np.int32)
    item_repeat_user_cnt = np.bincount(uniq_iks[pair_cnts >= 2], minlength=max_ik + 1).astype(np.int32)
    item_reorder_cnt = np.maximum(0, train_pop - item_user_cnt.astype(np.int64)).astype(np.int32)
    del pair_keys, uniq_pairs, pair_cnts, uniq_iks

    co_nbrs = np.zeros((max_ik + 1, COPURCHASE_TOP_K), dtype=np.int32)
    co_vals = np.zeros((max_ik + 1, COPURCHASE_TOP_K), dtype=np.float32)
    if oid_tr.size > 0:
        _, oid_idx = np.unique(oid_tr, return_inverse=True)
        oi_keys = oid_idx.astype(np.int64) * stride + ik_tr.astype(np.int64)
        uniq_oi = np.unique(oi_keys)
        rows_o = (uniq_oi // stride).astype(np.int32)
        cols_i = (uniq_oi % stride).astype(np.int32)
        n_orders = int(oid_idx.max()) + 1
        del oid_idx, oi_keys, uniq_oi

        item_order_cnt = np.bincount(cols_i, minlength=max_ik + 1).astype(np.float32)
        min_baskets = 3 if n_orders >= 100 else 1
        active_items = np.flatnonzero(item_order_cnt >= min_baskets).astype(np.int32)
        if active_items.size > 1:
            remap = np.full(max_ik + 1, -1, dtype=np.int32)
            remap[active_items] = np.arange(active_items.size, dtype=np.int32)
            mapped_cols = remap[cols_i]
            keep = mapped_cols >= 0
            B = sp.csr_matrix(
                (np.ones(int(keep.sum()), dtype=np.float32), (rows_o[keep], mapped_cols[keep])),
                shape=(n_orders, int(active_items.size)),
                dtype=np.float32,
            )
            C = (B.T @ B).tocsr()
            C.setdiag(0.0)
            C.eliminate_zeros()
            del B

            act_cnts = item_order_cnt[active_items]
            indptr = C.indptr
            indices = C.indices
            data = C.data
            for a_idx in range(active_items.size):
                st, en = int(indptr[a_idx]), int(indptr[a_idx + 1])
                if en <= st:
                    continue
                nbr_local = indices[st:en]
                co_c = data[st:en]
                denom = np.sqrt(act_cnts[a_idx] * act_cnts[nbr_local] + 25.0)
                cos = (co_c / denom).astype(np.float32)
                if cos.size > COPURCHASE_TOP_K:
                    top_loc = np.argpartition(-cos, COPURCHASE_TOP_K)[:COPURCHASE_TOP_K]
                    top_loc = top_loc[np.argsort(-cos[top_loc])]
                else:
                    top_loc = np.argsort(-cos)
                orig_ik = int(active_items[a_idx])
                k_len = top_loc.size
                co_nbrs[orig_ik, :k_len] = active_items[nbr_local[top_loc]]
                co_vals[orig_ik, :k_len] = cos[top_loc]
            del C
        del rows_o, cols_i
    del uid_tr, oid_tr, ti_tr, cart_tr, ik_tr
    gc.collect()
    log_fn(
        f"Built zero-leakage train-prior item & co-purchase tables in {time.time() - t0:.1f}s "
        f"(max_ik={max_ik}, train_active_prior_items={len(train_prior_iks_set):,}, total_train_prior_pop={int(train_pop.sum()):,})"
    )
    return (
        train_pop,
        item_user_cnt,
        item_repeat_user_cnt,
        item_reorder_cnt,
        item_early_cart_cnt,
        co_nbrs,
        co_vals,
        train_prior_iks_set,
    )


def _index_user_events_for_users(
    data_dir: str,
    target_users_sorted: list[str],
    allowed_parts: list[str],
    enforce_no_banned_on_disk: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load strictly needed users' events into compact CSR-style flat int32 arrays (0 dev_holdout users!)."""
    if not target_users_sorted:
        z = np.zeros(0, dtype=np.int32)
        return np.zeros(1, dtype=np.int64), z, z, z

    ue_path = safe_instacart_parquet_path(data_dir, "user_events.parquet", enforce_no_banned_on_disk)
    ue_schema = set(pq.read_schema(ue_path).names)
    has_cart = "add_to_cart_order" in ue_schema
    cols = ["user_key", "time_index", "item_key"] + (["add_to_cart_order"] if has_cart else [])
    filters = [("part", "in", allowed_parts)] if "part" in ue_schema else None

    ue_tbl = pq.read_table(ue_path, columns=cols, filters=filters)
    users_pa = pa.array(target_users_sorted, type=pa.string())
    uid_pa = pc.index_in(ue_tbl.column("user_key"), value_set=users_pa)
    ue_sub = ue_tbl.filter(pc.is_valid(uid_pa))
    del ue_tbl

    uid_np = pc.index_in(ue_sub.column("user_key"), value_set=users_pa).to_numpy(zero_copy_only=False).astype(np.int32)
    ti_np = ue_sub.column("time_index").to_numpy().astype(np.int32)
    ik_np = ue_sub.column("item_key").to_numpy().astype(np.int32)
    cart_np = (
        ue_sub.column("add_to_cart_order").to_numpy().astype(np.int32)
        if has_cart
        else np.arange(len(ti_np), dtype=np.int32)
    )
    del ue_sub

    order = np.lexsort((cart_np, ti_np, uid_np))
    uid_s = uid_np[order]
    ti_s = ti_np[order]
    ik_s = ik_np[order]
    del uid_np, ti_np, cart_np, ik_np, order

    counts = np.bincount(uid_s, minlength=len(target_users_sorted)).astype(np.int64)
    offsets = np.zeros(len(target_users_sorted) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    return offsets, ti_s, ik_s, counts.astype(np.int32)


def _collect_needed_item_keys_from_sessions_and_events(
    sess_tbl: pa.Table,
    u_to_idx: dict[str, int],
    u_offsets: np.ndarray,
    u_ik: np.ndarray,
) -> set[int]:
    needed: set[int] = set()
    for c_row in sess_tbl.column("candidates").to_pylist():
        needed.update(int(x) for x in c_row)
    for uk in {str(u) for u in sess_tbl.column("user_key").to_pylist()}:
        uidx = u_to_idx.get(uk, -1)
        if uidx >= 0:
            st, en = int(u_offsets[uidx]), int(u_offsets[uidx + 1])
            if en > st:
                needed.update(int(x) for x in np.unique(u_ik[st:en]).tolist())
    return needed


def _build_split_features(
    split_name: str,
    sess_tbl: pa.Table,
    eval_slice_map: dict[int, tuple[str, bool]],
    first_pos_by_sid: dict[int, tuple[int, str | None]],
    catalog: dict[str, Any],
    q_tables: tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    global_stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    user_index: tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray],
    log_fn: Callable[[str], None] = print,
) -> CompactInstacartSplit:
    """Build exact 37-dim causal feature tensor `(N, K, 37)` strictly from `FEATURE_WHITELIST_SESSION_COLS`."""
    t0 = time.time()
    # Hard benchmark-audit build/v2 guardrail: feature builder table MUST NOT contain cls, trap, n_positives_in_memory, or n_old_in_candidates!
    forbidden_present = set(sess_tbl.schema.names) & set(BANNED_EVAL_SESSION_FEATURE_COLS)
    if forbidden_present:
        raise PermissionError(
            f"Ground-truth evaluation columns {sorted(forbidden_present)} are strictly banned from feature extraction table!"
        )

    sids_raw = sess_tbl.column("session_id").to_numpy().astype(np.int64)
    sort_perm = np.argsort(sids_raw, kind="mergesort")
    if not bool(np.array_equal(sort_perm, np.arange(len(sids_raw)))):
        sess_tbl = sess_tbl.take(pa.array(sort_perm))

    sids = sess_tbl.column("session_id").to_numpy().astype(np.int64)
    users_list = sess_tbl.column("user_key").to_pylist()
    tis = sess_tbl.column("time_index").to_numpy().astype(np.int32)
    queries = sess_tbl.column("query").to_pylist()
    cands_list = sess_tbl.column("candidates").to_pylist()
    purch_list = sess_tbl.column("purchased").to_pylist()

    n_sess = len(sids)
    if n_sess == 0:
        raise ValueError(f"Split {split_name} has 0 sessions!")
    k_cands = len(cands_list[0])

    cands_mat = np.empty((n_sess, k_cands), dtype=np.int32)
    first_gold_idx_vec = np.empty(n_sess, dtype=np.int32)
    clss_out: list[str] = []
    traps_out = np.empty(n_sess, dtype=bool)
    x37_mat = np.empty((n_sess, k_cands, 37), dtype=np.float32)
    bp_mat = np.empty((n_sess, k_cands), dtype=np.float32)
    pop_sc_mat = np.empty((n_sess, k_cands), dtype=np.float64)
    bm25_sc_mat = np.empty((n_sess, k_cands), dtype=np.float64)
    mem_pop_sc_mat = np.empty((n_sess, k_cands), dtype=np.float64)
    mem_cnt_sc_mat = np.empty((n_sess, k_cands), dtype=np.float64)

    max_ik = int(catalog["max_ik"])
    ik_dept_id = catalog["ik_dept_id"]
    ik_aisle_id = catalog["ik_aisle_id"]
    title_word_sets = catalog["title_word_sets"]

    q_to_id, bm25_qmat, tok_rec_qmat, word_jac_qmat, c3_jac_qmat = q_tables
    (
        train_pop,
        item_user_cnt,
        item_repeat_user_cnt,
        item_reorder_cnt,
        item_early_cart_cnt,
        co_nbrs,
        co_vals,
    ) = global_stats
    u_to_idx, u_offsets, u_ti, u_ik = user_index

    f13_pop = (np.log1p(train_pop.astype(np.float64)) / 10.0).astype(np.float32)
    f21_u = (np.log1p(item_user_cnt.astype(np.float64)) / 10.0).astype(np.float32)
    f22_ro = (np.log1p(item_reorder_cnt.astype(np.float64)) / 10.0).astype(np.float32)
    f23_urp = ((item_repeat_user_cnt.astype(np.float64) + 1.0) / (item_user_cnt.astype(np.float64) + 10.0)).astype(
        np.float32
    )
    f24_ers = ((item_reorder_cnt.astype(np.float64) + 1.0) / (train_pop.astype(np.float64) + 10.0)).astype(np.float32)
    f25_ec = ((item_early_cart_cnt.astype(np.float64) + 1.0) / (train_pop.astype(np.float64) + 10.0)).astype(
        np.float32
    )
    log1p_pop_f32 = np.log1p(train_pop.astype(np.float64)).astype(np.float32)

    cached_key: tuple[str, int] | None = None
    cached_hist: dict[str, Any] | None = None
    co_scratch = np.zeros(max_ik + 1, dtype=np.float32)

    for row_i in range(n_sess):
        sid = int(sids[row_i])
        uk = str(users_list[row_i])
        T = int(tis[row_i])
        q_str = str(queries[row_i] or "")
        c_row = [int(x) for x in cands_list[row_i]]
        if len(c_row) != k_cands:
            raise ValueError(f"Expected uniform candidate count {k_cands}, got {len(c_row)} for sid={sid}")
        cands = np.asarray(c_row, dtype=np.int32)
        cands_mat[row_i] = cands

        # Guardrail (a): canonical single first_positive_rank target!
        p_row = [int(x) for x in (purch_list[row_i] or [])]
        if sid in first_pos_by_sid:
            first_gold_ik, label_cls = first_pos_by_sid[sid]
            if p_row and first_gold_ik not in p_row:
                raise AssertionError(f"labels.parquet purchase_item_key {first_gold_ik} not in purchased for sid={sid}")
        else:
            if not p_row:
                raise AssertionError(f"Session sid={sid} has no purchased items and no labels.parquet entry!")
            first_gold_ik = p_row[0]
            label_cls = None

        try:
            g_idx = c_row.index(first_gold_ik)
        except ValueError as exc:
            raise AssertionError(f"first_gold_ik={first_gold_ik} missing from candidates for sid={sid}") from exc
        first_gold_idx_vec[row_i] = g_idx

        uk_key = (uk, T)
        if uk_key == cached_key and cached_hist is not None:
            uh = cached_hist
        else:
            uidx = u_to_idx.get(uk, -1)
            if uidx >= 0:
                st, en = int(u_offsets[uidx]), int(u_offsets[uidx + 1])
                ev_tis = u_ti[st:en]
                ev_iks = u_ik[st:en]
                if ev_tis.size > 0 and int(ev_tis[-1]) >= T:
                    cut = int(np.searchsorted(ev_tis, T, side="left"))
                    ev_tis = ev_tis[:cut]
                    ev_iks = ev_iks[:cut]
                if ev_tis.size > 0 and int(ev_tis[-1]) >= T:
                    raise AssertionError(f"Future event leak for user={uk} at T={T}")
            else:
                ev_tis = np.empty(0, dtype=np.int32)
                ev_iks = np.empty(0, dtype=np.int32)

            n_ev = int(ev_iks.size)
            if n_ev == 0:
                uh = dict(
                    n_ev=0,
                    n_recent3_ev=0,
                    n_orders=0,
                    u_rep=0.0,
                    u_aisle_conc=0.0,
                    hcnt={},
                    hlast={},
                    hmin={},
                    recent3_cnt={},
                    aisle_cnt={},
                    recent3_dept_cnt={},
                    recent_wsets=(),
                    staple_wsets=(),
                    recent15_iks=(),
                )
            else:
                hcnt: dict[int, int] = {}
                hlast: dict[int, int] = {}
                hmin: dict[int, int] = {}
                recent3_cnt: dict[int, int] = {}
                aisle_cnt: dict[int, int] = {}
                recent3_dept_cnt: dict[int, int] = {}
                prev_ti = -1
                n_orders = 0
                n_recent3_ev = 0
                recent3_cut = T - 3
                for idx_e in range(n_ev):
                    ik_e = int(ev_iks[idx_e])
                    ti_e = int(ev_tis[idx_e])
                    if ti_e != prev_ti:
                        n_orders += 1
                        prev_ti = ti_e
                    hcnt[ik_e] = hcnt.get(ik_e, 0) + 1
                    hlast[ik_e] = ti_e
                    hmin[ik_e] = n_ev - 1 - idx_e
                    aid_e = int(ik_aisle_id[ik_e])
                    if aid_e > 0:
                        aisle_cnt[aid_e] = aisle_cnt.get(aid_e, 0) + 1
                    if ti_e >= recent3_cut:
                        n_recent3_ev += 1
                        recent3_cnt[ik_e] = recent3_cnt.get(ik_e, 0) + 1
                        did_e = int(ik_dept_id[ik_e])
                        if did_e > 0:
                            recent3_dept_cnt[did_e] = recent3_dept_cnt.get(did_e, 0) + 1

                n_distinct = len(hcnt)
                u_rep = float(n_ev - n_distinct) / float(n_ev)
                u_aisle_conc = float(max(aisle_cnt.values())) / float(n_ev) if aisle_cnt else 0.0

                recent15: list[int] = []
                seen_r: set[int] = set()
                for idx_e in range(n_ev - 1, -1, -1):
                    ik_e = int(ev_iks[idx_e])
                    if ik_e not in seen_r:
                        seen_r.add(ik_e)
                        recent15.append(ik_e)
                        if len(recent15) >= 15:
                            break
                recent_wsets = tuple(title_word_sets[x] for x in recent15[:10] if title_word_sets[x])

                staple_sorted = sorted(hcnt.keys(), key=lambda x: (-hcnt[x], hmin[x]))[:10]
                staple_wsets = tuple(title_word_sets[x] for x in staple_sorted if title_word_sets[x])

                uh = dict(
                    n_ev=n_ev,
                    n_recent3_ev=n_recent3_ev,
                    n_orders=n_orders,
                    u_rep=u_rep,
                    u_aisle_conc=u_aisle_conc,
                    hcnt=hcnt,
                    hlast=hlast,
                    hmin=hmin,
                    recent3_cnt=recent3_cnt,
                    aisle_cnt=aisle_cnt,
                    recent3_dept_cnt=recent3_dept_cnt,
                    recent_wsets=recent_wsets,
                    staple_wsets=staple_wsets,
                    recent15_iks=tuple(recent15),
                )
            cached_key = uk_key
            cached_hist = uh

        hcnt = uh["hcnt"]
        in_mem_arr = np.array([int(c) in hcnt for c in cands], dtype=bool)
        cnt_arr = np.array([hcnt.get(int(c), 0) for c in cands], dtype=np.int32)

        # Attach evaluation-only slice labels AFTER / completely decoupled from feature extraction
        if sid in eval_slice_map:
            s_cls, s_trap = eval_slice_map[sid]
        else:
            if label_cls is not None:
                s_cls = label_cls
            elif first_gold_ik in hcnt:
                s_cls = "repurchase"
            elif int(uh["n_ev"]) == 0:
                s_cls = "no_history"
            elif int(ik_aisle_id[first_gold_ik]) in uh["aisle_cnt"]:
                s_cls = "new_in_bought_category"
            else:
                s_cls = "new_category"
            s_trap = bool((int(uh["n_ev"]) > 0) and bool(in_mem_arr.any()) and (first_gold_ik not in hcnt))
        clss_out.append(s_cls)
        traps_out[row_i] = s_trap

        qid = q_to_id[q_str]
        bm_sc = bm25_qmat[qid, cands]
        q_trec = tok_rec_qmat[qid, cands]
        q_wjac = word_jac_qmat[qid, cands]
        q_c3jac = c3_jac_qmat[qid, cands]

        pop_sc = train_pop[cands].astype(np.float64)
        pop_sc_mat[row_i] = pop_sc
        bm25_sc_mat[row_i] = bm_sc
        mem_pop_sc_mat[row_i] = np.where(in_mem_arr, 1e9, 0.0) + pop_sc
        mem_cnt_sc_mat[row_i] = np.where(in_mem_arr, 1e9 * cnt_arr.astype(np.float64), 0.0) + pop_sc

        rng_bm = random.Random(f"inst-bm25-{sid}")
        bm_order = sorted(range(k_cands), key=lambda idx: -float(bm_sc[idx]) - 1e-9 * rng_bm.random())
        bm_rk = np.empty(k_cands, dtype=np.float32)
        for rk_pos, ci in enumerate(bm_order, start=1):
            bm_rk[ci] = float(rk_pos)
        bm_f32 = bm_sc.astype(np.float32)
        bmm = float(bm_f32.mean())
        bms = float(bm_f32.std()) + 1e-6

        sc_base = log1p_pop_f32[cands] - 0.5 * np.log(bm_rk)
        bp = (sc_base - float(sc_base.mean())).astype(np.float32)
        bp_mat[row_i] = bp

        recent15_iks = uh["recent15_iks"]
        touched_iks: list[np.ndarray] = []
        for h_ik in recent15_iks:
            nbr_row = co_nbrs[h_ik]
            val_row = co_vals[h_ik]
            nz_mask = nbr_row > 0
            if bool(nz_mask.any()):
                nb = nbr_row[nz_mask]
                vl = val_row[nz_mask]
                co_scratch[nb] = np.maximum(co_scratch[nb], vl)
                touched_iks.append(nb)
        cand_copurch = co_scratch[cands].copy()
        for nb in touched_iks:
            co_scratch[nb] = 0.0

        n_ev = int(uh["n_ev"])
        n_r3_ev = int(uh["n_recent3_ev"])
        n_orders = int(uh["n_orders"])
        inv_nev = 1.0 / float(n_ev) if n_ev > 0 else 0.0
        inv_nr3ev = 1.0 / float(n_r3_ev) if n_r3_ev > 0 else 0.0
        inv_nord = 1.0 / float(n_orders) if n_orders > 0 else 0.0
        has_h = 1.0 if bool(in_mem_arr.any()) else 0.0
        u_rep = float(uh["u_rep"])
        log_u_ord = math.log1p(n_orders) / 4.5
        u_aconc = float(uh["u_aisle_conc"])
        log_u_len = math.log1p(n_ev) / 6.0

        hlast = uh["hlast"]
        hmin = uh["hmin"]
        recent3_cnt = uh["recent3_cnt"]
        aisle_cnt = uh["aisle_cnt"]
        recent3_dept_cnt = uh["recent3_dept_cnt"]
        recent_wsets = uh["recent_wsets"]
        staple_wsets = uh["staple_wsets"]

        feats = np.empty((k_cands, 34), dtype=np.float32)
        feats[:, 0] = in_mem_arr.astype(np.float32)
        feats[:, 1] = (cnt_arr >= 2).astype(np.float32)
        feats[:, 3] = np.log1p(cnt_arr.astype(np.float32)) / 3.0
        feats[:, 5] = cnt_arr.astype(np.float32) * inv_nord
        feats[:, 13] = f13_pop[cands]
        feats[:, 14] = -np.log(bm_rk) / 4.0
        feats[:, 15] = (bm_f32 - bmm) / bms
        feats[:, 16] = u_rep
        feats[:, 17] = log_u_ord
        feats[:, 18] = u_aconc
        feats[:, 19] = log_u_len
        feats[:, 20] = has_h
        feats[:, 21] = f21_u[cands]
        feats[:, 22] = f22_ro[cands]
        feats[:, 23] = f23_urp[cands]
        feats[:, 24] = f24_ers[cands]
        feats[:, 25] = f25_ec[cands]
        feats[:, 26] = q_trec
        feats[:, 27] = q_wjac
        feats[:, 28] = q_c3jac
        feats[:, 29] = bm_f32 / 10.0
        feats[:, 30] = f13_pop[cands] * q_c3jac
        feats[:, 33] = cand_copurch

        for i in range(k_cands):
            c = int(cands[i])
            in_m = bool(in_mem_arr[i])
            feats[i, 2] = (1.0 / (1.0 + float(hmin[c]))) if in_m else 0.0
            feats[i, 4] = (math.log1p(max(0, T - hlast[c])) / 4.0) if in_m else 1.0

            aid_c = int(ik_aisle_id[c])
            ac = aisle_cnt.get(aid_c, 0)
            feats[i, 6] = 1.0 if ac > 0 else 0.0
            feats[i, 7] = float(ac) * inv_nev

            did_c = int(ik_dept_id[c])
            r3_dc = recent3_dept_cnt.get(did_c, 0)
            feats[i, 8] = 1.0 if r3_dc > 0 else 0.0
            feats[i, 31] = float(r3_dc) * inv_nr3ev

            r3c = recent3_cnt.get(c, 0)
            feats[i, 32] = math.log1p(r3c) / 1.5 if r3c > 0 else 0.0

            cw = title_word_sets[c]
            if cw and recent_wsets:
                mjr = max(len(cw & hw) / len(cw | hw) for hw in recent_wsets)
            else:
                mjr = 0.0
            if cw and staple_wsets:
                mjs = max(len(cw & hw) / len(cw | hw) for hw in staple_wsets)
            else:
                mjs = 0.0
            feats[i, 9] = mjr
            feats[i, 10] = mjs
            feats[i, 11] = 0.0 if in_m else mjr
            feats[i, 12] = 0.0 if in_m else mjs

        x37_mat[row_i] = augment_row_37(feats, bp)

        if (row_i + 1) % 50000 == 0 or (row_i + 1) == n_sess:
            log_fn(
                f"  [{split_name}] built {row_i + 1:,}/{n_sess:,} sessions "
                f"({time.time() - t0:.1f}s, {(row_i + 1) / max(1e-3, time.time() - t0):,.0f} sess/s)"
            )

    split_obj = CompactInstacartSplit(
        split_name=split_name,
        sids=sids,
        users=np.asarray(users_list, dtype=str),
        clss=np.asarray(clss_out, dtype=str),
        traps=traps_out,
        cands=cands_mat,
        first_gold_idx=first_gold_idx_vec,
        x37=x37_mat,
        base_prior=bp_mat,
        pop_scores=pop_sc_mat,
        bm25_scores=bm25_sc_mat,
        mem_pop_scores=mem_pop_sc_mat,
        mem_cnt_pop_scores=mem_cnt_sc_mat,
    )
    split_obj.validate()
    return split_obj


def _load_eval_only_slice_map(
    sess_path: str,
    release_split: str,
) -> dict[int, tuple[str, bool]]:
    """Read `cls` and `trap` strictly for post-prediction evaluation slicing ONLY (never passed into feature table)."""
    schema_names = set(pq.read_schema(sess_path).names)
    if "cls" not in schema_names or "trap" not in schema_names:
        return {}
    tbl = pq.read_table(
        sess_path,
        columns=["session_id", "cls", "trap"],
        filters=[("release_split", "=", release_split)],
    )
    return {
        int(sid): (str(c), bool(tr))
        for sid, c, tr in zip(
            tbl.column("session_id").to_pylist(),
            tbl.column("cls").to_pylist(),
            tbl.column("trap").to_pylist(),
        )
    }


def build_stage0_train_and_dev5000(
    data_dir: str,
    dev5000_json_path: str,
    enforce_no_banned_on_disk: bool = True,
    expected_dev5000_mrrs: dict[str, float] | None = None,
    log_fn: Callable[[str], None] = print,
) -> tuple[CompactInstacartSplit, CompactInstacartSplit, GlobalTrainPriorStats, dict[str, Any]]:
    """Build strictly causal `train` & `dev5000` 37-dim datasets (`first_positive_rank`, train-only IDF, 0 `dev_holdout`/`test`)."""
    from whh.baselines.tabular.instacart.metrics import evaluate_instacart_scores

    t0 = time.time()
    with open(dev5000_json_path, "r", encoding="utf-8") as fh:
        dev5000_meta = json.load(fh)
    raw_dev_list = dev5000_meta.get("session_ids") or dev5000_meta.get("dev5000")
    if raw_dev_list is None:
        raise ValueError(f"Expected 'session_ids' or 'dev5000' key in {dev5000_json_path}")
    locked_dev5000_sids = sorted(int(x) for x in raw_dev_list)

    sess_path = safe_instacart_parquet_path(data_dir, "sessions.parquet", enforce_no_banned_on_disk)
    sess_schema_names = set(pq.read_schema(sess_path).names)
    rs_only = pq.read_table(sess_path, columns=["release_split"]).column("release_split").to_pylist()
    split_counts = collections.Counter(str(x) for x in rs_only)
    del rs_only
    log_fn(f"Verified sessions.parquet release_split counts (audit-only): {dict(split_counts)}")

    # Feature extraction reads ONLY FEATURE_WHITELIST_SESSION_COLS (never cls, trap, n_positives_in_memory, n_old_in_candidates!)
    sess_cols = list(FEATURE_WHITELIST_SESSION_COLS)
    tr_tbl = pq.read_table(sess_path, columns=sess_cols, filters=[("release_split", "=", "train")])
    dv_tbl = pq.read_table(sess_path, columns=sess_cols, filters=[("release_split", "=", "dev5000")])
    dv_eval_slice_map = _load_eval_only_slice_map(sess_path, "dev5000")

    dv_sids_loaded = sorted(int(x) for x in dv_tbl.column("session_id").to_pylist())
    if dv_sids_loaded != locked_dev5000_sids:
        raise AssertionError(
            f"release_split=='dev5000' session_ids ({len(dv_sids_loaded)}) != dev5000_session_ids.json ({len(locked_dev5000_sids)})!"
        )
    tr_sids_set = set(int(x) for x in tr_tbl.column("session_id").to_pylist())
    if tr_sids_set & set(dv_sids_loaded):
        raise AssertionError("Session overlap detected between train and dev5000!")

    tr_users_sorted = sorted({str(u) for u in tr_tbl.column("user_key").to_pylist()})
    dv_users_sorted = sorted({str(u) for u in dv_tbl.column("user_key").to_pylist()})
    if set(tr_users_sorted) & set(dv_users_sorted):
        raise AssertionError("User overlap detected between train and dev5000!")

    tr_user_min_ti: dict[str, int] = {}
    for u, ti in zip(tr_tbl.column("user_key").to_pylist(), tr_tbl.column("time_index").to_pylist()):
        u_s = str(u)
        t_i = int(ti)
        if u_s not in tr_user_min_ti or t_i < tr_user_min_ti[u_s]:
            tr_user_min_ti[u_s] = t_i

    first_pos_by_sid = _load_first_positive_by_sid(
        data_dir, ["train", "dev5000"], enforce_no_banned_on_disk=enforce_no_banned_on_disk
    )

    items_ik_only = pq.read_table(
        safe_instacart_parquet_path(data_dir, "items.parquet", enforce_no_banned_on_disk),
        columns=["item_key"],
    ).column("item_key").to_numpy()
    max_ik = int(items_ik_only.max())
    del items_ik_only

    (
        train_pop,
        item_user_cnt,
        item_repeat_user_cnt,
        item_reorder_cnt,
        item_early_cart_cnt,
        co_nbrs,
        co_vals,
        train_prior_iks_set,
    ) = _build_train_prior_global_stats(
        data_dir=data_dir,
        max_ik=max_ik,
        train_users_sorted=tr_users_sorted,
        train_user_min_target_ti=tr_user_min_ti,
        enforce_no_banned_on_disk=enforce_no_banned_on_disk,
        log_fn=log_fn,
    )
    global_tuple = (
        train_pop,
        item_user_cnt,
        item_repeat_user_cnt,
        item_reorder_cnt,
        item_early_cart_cnt,
        co_nbrs,
        co_vals,
    )

    active_users_sorted = sorted(set(tr_users_sorted) | set(dv_users_sorted))
    log_fn(f"Indexing strictly-prior user_events for {len(active_users_sorted):,} train+dev5000 users (0 dev_holdout, 0 test)...")
    u_offsets, u_ti, u_ik, _ = _index_user_events_for_users(
        data_dir=data_dir,
        target_users_sorted=active_users_sorted,
        allowed_parts=["train", "dev"],
        enforce_no_banned_on_disk=enforce_no_banned_on_disk,
    )
    u_to_idx = {u: i for i, u in enumerate(active_users_sorted)}
    user_index = (u_to_idx, u_offsets, u_ti, u_ik)

    # Guardrail (c): train_only_item_keys comes strictly from train split ONLY!
    train_cand_iks = {int(x) for row in tr_tbl.column("candidates").to_pylist() for x in row}
    train_only_item_keys = train_prior_iks_set | train_cand_iks
    dev_needed_iks = _collect_needed_item_keys_from_sessions_and_events(dv_tbl, u_to_idx, u_offsets, u_ik)
    needed_stage0_iks = train_only_item_keys | dev_needed_iks

    log_fn(
        f"Loading items.parquet ONLY for {len(needed_stage0_iks):,} train+dev5000 items and fitting BM25 IDF "
        f"STRICTLY on {len(train_only_item_keys):,} train-split items (Guardrail c)..."
    )
    catalog = _load_catalog_with_train_only_idf(
        data_dir=data_dir,
        needed_item_keys=needed_stage0_iks,
        train_only_item_keys=train_only_item_keys,
        enforce_no_banned_on_disk=enforce_no_banned_on_disk,
    )

    unique_queries = sorted(
        {str(q or "") for q in tr_tbl.column("query").to_pylist()}
        | {str(q or "") for q in dv_tbl.column("query").to_pylist()}
    )
    q_tables = _precompute_query_title_tables(unique_queries, catalog)

    log_fn(f"Building 37-dim causal features for train ({tr_tbl.num_rows:,} sessions, first_positive_rank)...")
    train_split = _build_split_features(
        "train", tr_tbl, {}, first_pos_by_sid, catalog, q_tables, global_tuple, user_index, log_fn=log_fn
    )
    log_fn(f"Building 37-dim causal features for dev5000 ({dv_tbl.num_rows:,} sessions, first_positive_rank)...")
    dev_split = _build_split_features(
        "dev5000", dv_tbl, dv_eval_slice_map, first_pos_by_sid, catalog, q_tables, global_tuple, user_index, log_fn=log_fn
    )

    train_idf_dict: dict[str, float] = catalog["cat_idf"]
    train_c3_set: set[str] = catalog["allowed_c3"]
    train_avgdl = float(catalog["avgdl"])
    train_n_docs = int(catalog["n_docs_train"])
    vocab_words = np.array(sorted(train_idf_dict.keys()), dtype="U64")
    vocab_idfs = np.array([train_idf_dict[str(w)] for w in vocab_words.tolist()], dtype=np.float64)
    vocab_char3 = np.array(sorted(train_c3_set), dtype="U8")

    del tr_tbl, dv_tbl, u_offsets, u_ti, u_ik, u_to_idx, user_index, q_tables, catalog
    gc.collect()

    log_fn("Computing train-only float64 two-pass z-score statistics (mean_37, std_37)...")
    train_mean_37, train_std_37 = compute_train_zscore_stats_compact(train_split)

    dev_anchors: dict[str, dict[str, float]] = {}
    for arm_name, sc_mat in [
        ("pop", dev_split.pop_scores),
        ("bm25", dev_split.bm25_scores),
        ("mem_pop", dev_split.mem_pop_scores),
        ("mem_cnt_pop", dev_split.mem_cnt_pop_scores),
    ]:
        ev = evaluate_instacart_scores(dev_split, sc_mat, compute_ci=False)
        dev_anchors[arm_name] = {
            "all_mrr_first_pos": ev["summary"]["ALL"]["mrr"],
            "trap_mrr_first_pos": ev["summary"].get("TRAP", {}).get("mrr", 0.0),
            "all_mrr_analytic_first_pos": ev["analytic_tie_metrics"]["ALL"]["mrr"],
        }
    log_fn(f"Step-0 dev5000 first_positive_rank anchor check: {json.dumps(dev_anchors)}")

    if expected_dev5000_mrrs is not None:
        for arm_name, exp_mrr in expected_dev5000_mrrs.items():
            got_mrr = dev_anchors[arm_name]["all_mrr_analytic_first_pos"]
            if round(got_mrr, 4) != round(exp_mrr, 4):
                raise AssertionError(
                    f"dev5000 Step-0 {arm_name} analytic first_pos MRR mismatch: got {got_mrr:.4f}, expected {exp_mrr:.4f}"
                )

    global_stats_obj = GlobalTrainPriorStats(
        max_ik=max_ik,
        train_pop=train_pop,
        item_user_cnt=item_user_cnt,
        item_repeat_user_cnt=item_repeat_user_cnt,
        item_reorder_cnt=item_reorder_cnt,
        item_early_cart_cnt=item_early_cart_cnt,
        co_nbrs=co_nbrs,
        co_vals=co_vals,
        train_mean_37=train_mean_37,
        train_std_37=train_std_37,
        train_avgdl=train_avgdl,
        train_n_docs=train_n_docs,
        train_vocab_words=vocab_words,
        train_vocab_idfs=vocab_idfs,
        train_vocab_char3=vocab_char3,
    )

    # Diagnostic check for candidate-pool min-pop positive bias (logged transparently on Stage-0!)
    dv_first_pos_mask = np.zeros_like(dev_split.cands, dtype=bool)
    dv_first_pos_mask[np.arange(dev_split.n_sessions), dev_split.first_gold_idx] = True
    min_pop_is_gold = float(
        ((dev_split.pop_scores == dev_split.pop_scores.min(axis=1, keepdims=True)) & dv_first_pos_mask).any(axis=1).mean()
    )
    log_fn(
        f"Stage-0 candidate-pool sanity check: P(min_pop_cand == first_gold on dev5000) = {min_pop_is_gold:.4f} "
        f"(expected ~0.02 under uniform random negatives vs ~0.47 under build/v1 oracle)"
    )

    meta = dict(
        benchmark="english_bench_instacart",
        rank_convention="first_positive_rank",
        second_pi_guardrails=dict(
            a_first_positive_rank_exclusively=True,
            b_raw_item_key_only_no_cross_split_clustering=True,
            c_train_only_vocabulary_and_bm25_idf=True,
            train_idf_n_docs=train_n_docs,
            train_idf_vocab_size=int(len(vocab_words)),
        ),
        split_counts_in_sessions_parquet=dict(split_counts),
        n_train_sessions=train_split.n_sessions,
        n_train_users=len(tr_users_sorted),
        n_dev5000_sessions=dev_split.n_sessions,
        n_dev5000_users=len(dv_users_sorted),
        n_dev_holdout_excluded=int(split_counts.get("dev_holdout", 0)),
        dev_holdout_touched=False,
        test_loaded_during_stage0_or_training=False,
        banned_key_maps_loaded=False,
        query_compared_to_item_category=False,
        sessions_parquet_used_for_feature_counters=False,
        dev5000_min_pop_is_first_gold_rate=round(min_pop_is_gold, 4),
        candidate_k=train_split.n_cands,
        feature_dim=37,
        feature_names=list(FEATURE_NAMES_INSTACART_37),
        feature_documentation=FEATURE_DOCUMENTATION_INSTACART_37,
        dev5000_step0_anchor_mrrs=dev_anchors,
        stage0_wall_sec=round(time.time() - t0, 2),
    )
    return train_split, dev_split, global_stats_obj, meta


def build_locked_test_split(
    data_dir: str,
    global_stats_obj: GlobalTrainPriorStats,
    enforce_no_banned_on_disk: bool = True,
    expected_test_mrrs: dict[str, float] | None = None,
    log_fn: Callable[[str], None] = print,
) -> tuple[CompactInstacartSplit, dict[str, Any]]:
    """Build `release_split == 'test'` ONLY after `dev5000_selection_lock.json` is frozen, using frozen train-only IDF."""
    from whh.baselines.tabular.instacart.metrics import evaluate_instacart_scores

    t0 = time.time()
    sess_path = safe_instacart_parquet_path(data_dir, "sessions.parquet", enforce_no_banned_on_disk)
    sess_cols = list(FEATURE_WHITELIST_SESSION_COLS)

    te_tbl = pq.read_table(sess_path, columns=sess_cols, filters=[("release_split", "=", "test")])
    te_eval_slice_map = _load_eval_only_slice_map(sess_path, "test")
    te_users_sorted = sorted({str(u) for u in te_tbl.column("user_key").to_pylist()})

    first_pos_by_sid = _load_first_positive_by_sid(
        data_dir, ["test"], enforce_no_banned_on_disk=enforce_no_banned_on_disk
    )

    u_offsets, u_ti, u_ik, _ = _index_user_events_for_users(
        data_dir=data_dir,
        target_users_sorted=te_users_sorted,
        allowed_parts=["test"],
        enforce_no_banned_on_disk=enforce_no_banned_on_disk,
    )
    u_to_idx = {u: i for i, u in enumerate(te_users_sorted)}
    user_index = (u_to_idx, u_offsets, u_ti, u_ik)

    test_needed_iks = _collect_needed_item_keys_from_sessions_and_events(te_tbl, u_to_idx, u_offsets, u_ik)
    catalog = _load_catalog_with_train_only_idf(
        data_dir=data_dir,
        needed_item_keys=test_needed_iks,
        train_only_item_keys=None,
        frozen_train_idf=global_stats_obj.get_train_idf_dict(),
        frozen_train_char3_vocab=global_stats_obj.get_train_char3_set(),
        frozen_train_avgdl=global_stats_obj.train_avgdl,
        frozen_train_n_docs=global_stats_obj.train_n_docs,
        enforce_no_banned_on_disk=enforce_no_banned_on_disk,
    )
    unique_queries = sorted({str(q or "") for q in te_tbl.column("query").to_pylist()})
    q_tables = _precompute_query_title_tables(unique_queries, catalog)

    global_tuple = (
        global_stats_obj.train_pop,
        global_stats_obj.item_user_cnt,
        global_stats_obj.item_repeat_user_cnt,
        global_stats_obj.item_reorder_cnt,
        global_stats_obj.item_early_cart_cnt,
        global_stats_obj.co_nbrs,
        global_stats_obj.co_vals,
    )
    log_fn(
        f"Building locked test 37-dim features ({te_tbl.num_rows:,} sessions across {len(te_users_sorted):,} users, first_positive_rank)..."
    )
    test_split = _build_split_features(
        "test", te_tbl, te_eval_slice_map, first_pos_by_sid, catalog, q_tables, global_tuple, user_index, log_fn=log_fn
    )

    test_anchors: dict[str, dict[str, float]] = {}
    for arm_name, sc_mat in [
        ("pop", test_split.pop_scores),
        ("bm25", test_split.bm25_scores),
        ("mem_pop", test_split.mem_pop_scores),
        ("mem_cnt_pop", test_split.mem_cnt_pop_scores),
    ]:
        ev = evaluate_instacart_scores(test_split, sc_mat, compute_ci=False)
        test_anchors[arm_name] = {
            "all_mrr_first_pos": ev["summary"]["ALL"]["mrr"],
            "trap_mrr_first_pos": ev["summary"].get("TRAP", {}).get("mrr", 0.0),
            "all_mrr_analytic_first_pos": ev["analytic_tie_metrics"]["ALL"]["mrr"],
        }
    log_fn(f"Step-0 test first_positive_rank anchor check: {json.dumps(test_anchors)}")

    if expected_test_mrrs is not None:
        for arm_name, exp_mrr in expected_test_mrrs.items():
            got_mrr = test_anchors[arm_name]["all_mrr_analytic_first_pos"]
            if round(got_mrr, 4) != round(exp_mrr, 4):
                raise AssertionError(
                    f"test Step-0 {arm_name} analytic first_pos MRR mismatch: got {got_mrr:.4f}, expected {exp_mrr:.4f}"
                )

    te_first_pos_mask = np.zeros_like(test_split.cands, dtype=bool)
    te_first_pos_mask[np.arange(test_split.n_sessions), test_split.first_gold_idx] = True
    min_pop_is_gold_te = float(
        ((test_split.pop_scores == test_split.pop_scores.min(axis=1, keepdims=True)) & te_first_pos_mask).any(axis=1).mean()
    )

    test_meta = dict(
        n_test_sessions=test_split.n_sessions,
        n_test_users=len(te_users_sorted),
        rank_convention="first_positive_rank",
        dev_holdout_touched=False,
        test_min_pop_is_first_gold_rate=round(min_pop_is_gold_te, 4),
        test_step0_anchor_mrrs=test_anchors,
        test_feature_build_wall_sec=round(time.time() - t0, 2),
    )
    return test_split, test_meta
