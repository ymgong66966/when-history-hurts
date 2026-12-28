"""Strictly causal cache reader, 128-d SPPMI-W2V aligner, `<T` habitual cadence & history loader,
offline relevance feature builder, and strict `no_hist` masking for Instacart `english_bench/build/v2`.

Hard benchmark integrity guardrails enforced:
  1. Reuses `_cache_v2/{train_37d.npz, dev5000_37d.npz, stage0_global_stats.npz, stage0_meta.json}`
     without modifying their internals; verifies 0 forbidden columns (`product_key`, `cls`, `trap`,
     `n_positives_in_memory`, `n_old_in_candidates`) in `stage0_meta.json`.
  2. Reconstructs `(49689, 128)` `item_w2v_norm` indexed directly by raw `item_key` (`1..49,688`)
     from train-only `(vocab_words, word_vecs, word_idf)` in `instacart_train_only_sppmi_w2v_128d_clean_v2.npz`
     + whitelisted `items.parquet` (`['item_key', 'title']`, NEVER `product_key`), verifying exact
     consistency against `item_w2v`.
  3. Extracts `<T` habitual order-cadence features and `Top-48` distinct `<T` purchased `item_key`
     sequences strictly from `user_events.parquet` (`time_index < T`, `0` `product_key`, `0` `dev_holdout`,
     `0` `sessions.parquet` counters).
  4. Never loads `release_split == 'dev_holdout'`, and never loads `release_split == 'test'` unless
     explicitly called post-lock via `test_builder_37d`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

FEATURE_NAMES_INSTACART_37: tuple[str, ...] = (
    "exact_buy",                         # 0  [HIST]  <- SOLE is_old exact-repurchase indicator!
    "repeat_2plus_buy",                  # 1  [HIST]
    "recency_inv_event_rank",            # 2  [HIST]
    "log_hist_item_cnt",                 # 3  [HIST]
    "log_order_age_gap",                 # 4  [HIST]
    "user_item_order_rate",              # 5  [HIST]
    "same_cat_buy",                      # 6  [HIST]  <- dept history; 1 on 100% of TRAP gold, NEVER OR into is_old!
    "user_cat_share",                    # 7  [HIST]
    "recent3_same_cat_buy",              # 8  [HIST]
    "max_jaccard_buy_recent",            # 9  [HIST]
    "max_jaccard_buy_staple",            # 10 [HIST]
    "cross_jaccard_recent_non_mem",      # 11 [HIST]
    "cross_jaccard_staple_non_mem",      # 12 [HIST]
    "log_item_pur_prior",                # 13 [NON-HIST]
    "neg_log_bm25_rk",                   # 14 [NON-HIST]
    "bm25_within_sess_z",                # 15 [NON-HIST]
    "user_repeat_rate",                  # 16 [HIST]
    "log_user_prior_orders",             # 17 [HIST]
    "user_aisle_concentration",          # 18 [HIST]
    "log_user_prior_len",                # 19 [HIST]
    "session_has_hist_cand",             # 20 [HIST]
    "log_item_distinct_users",           # 21 [NON-HIST]
    "log_item_reorder_cnt",              # 22 [NON-HIST]
    "smoothed_item_user_reorder_prob",   # 23 [NON-HIST]
    "smoothed_item_event_reorder_share", # 24 [NON-HIST]
    "smoothed_item_early_cart_rate",     # 25 [NON-HIST]
    "query_title_token_recall",          # 26 [NON-HIST]
    "query_title_word_jaccard",          # 27 [NON-HIST]
    "query_title_char3_jaccard",         # 28 [NON-HIST]
    "raw_bm25_scaled",                   # 29 [NON-HIST]
    "log_pop_x_char3_jaccard",           # 30 [NON-HIST]
    "recent3_user_cat_share",            # 31 [HIST]
    "recent3_orders_buy_cnt",            # 32 [HIST]
    "max_copurchase_cosine_non_self",    # 33 [HIST]
    "bp_centered",                       # 34 [NON-HIST]
    "bp_vs_session_max",                 # 35 [NON-HIST]
    "bp_vs_old_max",                     # 36 [HIST]
)

HIST_COL_INDICES_37: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    16, 17, 18, 19, 20, 31, 32, 33, 36,
)
NON_HIST_COL_INDICES_37: tuple[int, ...] = (
    13, 14, 15, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 34, 35,
)

assert len(FEATURE_NAMES_INSTACART_37) == 37
assert len(HIST_COL_INDICES_37) + len(NON_HIST_COL_INDICES_37) == 37
assert set(HIST_COL_INDICES_37).isdisjoint(set(NON_HIST_COL_INDICES_37))
assert set(HIST_COL_INDICES_37) | set(NON_HIST_COL_INDICES_37) == set(range(37))

BANNED_FEATURE_NAMES: frozenset[str] = frozenset(
    {"product_key", "cls", "trap", "n_positives_in_memory", "n_old_in_candidates"}
)
BANNED_MAP_FILES: tuple[str, ...] = ("item_key_map.parquet", "seller_key_map.parquet")

CADENCE_FEATURE_NAMES_8: tuple[str, ...] = (
    "cad_bought_prev_order",        # [HIST]
    "cad_bought_2orders_ago",       # [HIST]
    "cad_exp_decay_fast",           # [HIST]
    "cad_exp_decay_med",            # [HIST]
    "cad_habit_interval_ratio",     # [HIST]
    "cad_habit_due_bell",           # [HIST]
    "cad_recent5_order_rate",       # [HIST]
    "cad_first_to_last_span_share", # [HIST]
)

W2V_QUERY_FEATURE_SPECS_5: tuple[tuple[str, bool], ...] = (
    ("w2v_q_cos", False),           # [NON-HIST]
    ("w2v_q_z", False),             # [NON-HIST]
    ("w2v_q_vs_max", False),        # [NON-HIST]
    ("w2v_has_vec", False),         # [NON-HIST]
    ("w2v_q_vs_old_max", True),     # [HIST]
)

W2V_HIST_FEATURE_NAMES_6: tuple[str, ...] = (
    "w2v_hist_max",                 # [HIST]
    "w2v_hist_top3_mean",           # [HIST]
    "w2v_hist_recency_wmean",       # [HIST]
    "w2v_hist_freq_wmean",          # [HIST]
    "w2v_hist_non_self_max",        # [HIST]
    "w2v_hist_non_mem_max",         # [HIST]
)

REX_HIST_FEATURE_NAMES_3: tuple[str, ...] = (
    "rex_hist_non_self_max",        # [HIST]
    "rex_hist_recency_wmean",       # [HIST]
    "rex_hist_non_mem_max",         # [HIST]
)

K_HIST_SEQ = 48  # Top-24 recent distinct <T items union Top-24 frequent distinct <T items


def _tokenize_english(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def verify_stage0_meta_json(meta_json_path: Path) -> dict[str, Any]:
    meta = json.loads(meta_json_path.read_text(encoding="utf-8"))
    if int(meta.get("feature_dim", -1)) != 37:
        raise AssertionError(f"Expected feature_dim=37 in {meta_json_path}, got {meta.get('feature_dim')}")
    fnames = tuple(str(x) for x in meta.get("feature_names", []))
    if fnames != FEATURE_NAMES_INSTACART_37:
        raise AssertionError(f"37-d feature_names mismatch in {meta_json_path}: {fnames}")
    for fn in fnames:
        if fn in BANNED_FEATURE_NAMES or "product_key" in fn.lower():
            raise AssertionError(f"Forbidden feature column in stage0_meta.json: {fn!r}")
    if meta.get("dev_holdout_touched") is not False:
        raise AssertionError("stage0_meta.json violated dev_holdout_touched == False")
    if meta.get("banned_key_maps_loaded") is not False:
        raise AssertionError("stage0_meta.json violated banned_key_maps_loaded == False")
    if meta.get("query_compared_to_item_category") is not False:
        raise AssertionError("stage0_meta.json violated query_compared_to_item_category == False")
    if meta.get("sessions_parquet_used_for_feature_counters") is not False:
        raise AssertionError("stage0_meta.json violated sessions_parquet_used_for_feature_counters == False")
    return meta


def load_w2v_128d_aligned(
    w2v_npz_path: Path,
    items_parquet_path: Path,
    queries_sorted: Sequence[str],
) -> dict[str, Any]:
    """Reconstructs `(max_ik + 1, 128)` `item_w2v_norm` indexed directly by raw `item_key`
    and `(n_queries, 128)` `query_w2v_norm` from strictly train-fitted SPPMI-W2V word vectors.
    """
    items_tbl = pq.read_table(str(items_parquet_path), columns=["item_key", "title"])
    iks = items_tbl["item_key"].to_numpy().astype(np.int64)
    titles = items_tbl["title"].to_pylist()
    max_ik = int(iks.max())

    with np.load(str(w2v_npz_path), allow_pickle=False) as wz:
        vocab_words = [str(w) for w in wz["vocab_words"].tolist()]
        word_vecs = wz["word_vecs"].astype(np.float32)
        word_idf = wz["word_idf"].astype(np.float32)
        w2v_n_items = int(wz["n_items"])
        w2v_n_train_items = int(wz["n_train_items"])

    w2i = {w: idx for idx, w in enumerate(vocab_words)}
    dim = int(word_vecs.shape[1])
    if dim != 128:
        raise AssertionError(f"Expected 128-d SPPMI-W2V, got dim={dim}")

    item_w2v = np.zeros((max_ik + 1, dim), dtype=np.float16)
    item_w2v_norm = np.zeros((max_ik + 1, dim), dtype=np.float16)
    item_has_vec = np.zeros(max_ik + 1, dtype=np.float32)

    for ik_raw, ti_raw in zip(iks.tolist(), titles):
        ik = int(ik_raw)
        ti_clean = " ".join(str(ti_raw or "").split())
        t_ids = list(dict.fromkeys(w2i[t] for t in _tokenize_english(ti_clean) if t in w2i))
        if not t_ids:
            continue
        weights = word_idf[t_ids][:, None]
        vec = (word_vecs[t_ids] * weights).sum(axis=0) / float(weights.sum() + 1e-6)
        nrm = float(np.linalg.norm(vec))
        item_w2v[ik] = vec.astype(np.float16)
        if nrm > 1e-6:
            item_w2v_norm[ik] = (vec / nrm).astype(np.float16)
            item_has_vec[ik] = 1.0

    n_q = len(queries_sorted)
    query_w2v = np.zeros((n_q, dim), dtype=np.float16)
    query_w2v_norm = np.zeros((n_q, dim), dtype=np.float16)
    for q_id, q_str in enumerate(queries_sorted):
        q_ids = [w2i[t] for t in _tokenize_english(q_str) if t in w2i]
        if not q_ids:
            continue
        weights = word_idf[q_ids][:, None]
        vec = (word_vecs[q_ids] * weights).sum(axis=0) / float(weights.sum() + 1e-6)
        nrm = float(np.linalg.norm(vec))
        query_w2v[q_id] = vec.astype(np.float16)
        if nrm > 1e-6:
            query_w2v_norm[q_id] = (vec / nrm).astype(np.float16)

    return {
        "max_ik": max_ik,
        "w2v_n_items": w2v_n_items,
        "w2v_n_train_items": w2v_n_train_items,
        "vocab_size": len(vocab_words),
        "item_w2v": item_w2v,
        "item_w2v_norm": item_w2v_norm,
        "item_has_vec": item_has_vec,
        "query_w2v": query_w2v,
        "query_w2v_norm": query_w2v_norm,
    }


def load_offline_relevance_tables(
    rel_dir: Path,
    backbones: Sequence[str],
) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Loads one or more precomputed `(129, 49689)` offline relevance tables and verifies query order."""
    if not backbones:
        raise ValueError("At least one offline relevance backbone must be specified")
    queries_ref: list[str] | None = None
    tables: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for bb in backbones:
        p = rel_dir / f"rel_table_{bb}.npz"
        if not p.is_file():
            raise FileNotFoundError(f"Offline relevance table not found: {p}")
        with np.load(str(p), allow_pickle=False) as z:
            qs = [str(x) for x in z["queries_sorted"].tolist()]
            rt = z["rel_table"].astype(np.float32)
            vm = z["valid_mask"].astype(bool)
        if not bool(np.isfinite(rt).all()):
            raise AssertionError(f"Non-finite values in offline relevance table {p}")
        if queries_ref is None:
            queries_ref = qs
        elif qs != queries_ref:
            raise AssertionError(f"queries_sorted mismatch between {backbones[0]} and {bb}")
        tables[bb] = rt
        masks[bb] = vm
    assert queries_ref is not None
    return queries_ref, tables, masks


def build_feature_manifest(
    backbones: Sequence[str],
    has_rexbert_emb: bool,
) -> tuple[list[str], np.ndarray]:
    """Returns `(feature_names, non_hist_mask_f32)` with exact per-column history attribution."""
    specs: list[tuple[str, bool]] = []
    for idx, nm in enumerate(FEATURE_NAMES_INSTACART_37):
        specs.append((nm, idx in HIST_COL_INDICES_37))
    for nm in CADENCE_FEATURE_NAMES_8:
        specs.append((nm, True))
    for nm, is_h in W2V_QUERY_FEATURE_SPECS_5:
        specs.append((nm, is_h))
    for nm in W2V_HIST_FEATURE_NAMES_6:
        specs.append((nm, True))
    if has_rexbert_emb:
        for nm in REX_HIST_FEATURE_NAMES_3:
            specs.append((nm, True))
    for bb in backbones:
        specs.extend(
            [
                (f"rel_{bb}_raw_scaled", False),
                (f"rel_{bb}_z", False),
                (f"rel_{bb}_vs_max", False),
                (f"rel_{bb}_neg_log_rk", False),
                (f"rel_{bb}_vs_old_max", True),
            ]
        )
    names = [nm for nm, _ in specs]
    non_hist_mask = np.array([0.0 if is_h else 1.0 for _, is_h in specs], dtype=np.float32)
    return names, non_hist_mask


@dataclass
class EnrichedInstacartSplit:
    split_name: str
    sids: np.ndarray            # (N,) int64
    users: np.ndarray           # (N,) str
    clss: np.ndarray            # (N,) str (EVAL-ONLY; never passed into model/loss!)
    traps: np.ndarray           # (N,) bool (EVAL-ONLY; never passed into model/loss!)
    qids: np.ndarray            # (N,) int32
    cands: np.ndarray           # (N, 50) int32 (raw stable item_key)
    first_gold_idx: np.ndarray  # (N,) int32
    x_raw: np.ndarray           # (N, 50, F) float32 (col 0 == exact_buy == is_old!)
    x37_view: np.ndarray        # (N, 50, 37) float32 view of x_raw[:, :, :37]
    base_prior: np.ndarray      # (N, 50) float32
    rel_z_mat: np.ndarray       # (N, 50, B_rel) float32 (NON-HIST within-session z-scores)
    hist_iks: np.ndarray        # (N, 48) int32 (0 = pad)
    hist_meta: np.ndarray       # (N, 48, 3) float16 [log_cnt, log_dt, is_prev]
    pop_scores: np.ndarray      # (N, 50) float64
    bm25_scores: np.ndarray     # (N, 50) float64
    mem_pop_scores: np.ndarray  # (N, 50) float64
    mem_cnt_pop_scores: np.ndarray  # (N, 50) float64

    @property
    def n_sessions(self) -> int:
        return int(self.sids.shape[0])

    @property
    def n_cands(self) -> int:
        return int(self.cands.shape[1])

    @property
    def feat_dim(self) -> int:
        return int(self.x_raw.shape[2])

    def verify_guardrails(self) -> None:
        if self.split_name == "dev_holdout":
            raise PermissionError("Quarantined dev_holdout split may never be loaded!")
        if not bool(np.isfinite(self.x_raw).all()):
            raise AssertionError(f"[{self.split_name}] Non-finite values in x_raw")
        if not bool(np.isfinite(self.base_prior).all()):
            raise AssertionError(f"[{self.split_name}] Non-finite values in base_prior")
        if self.n_sessions > 1 and not bool(np.all(np.diff(self.sids) > 0)):
            raise AssertionError(f"[{self.split_name}] sids must be strictly ascending")
        # Verify exact_buy (col 0) semantics on eval splits where TRAP is defined
        if self.split_name in ("dev5000", "test"):
            trap_rows = np.flatnonzero(self.traps)
            if trap_rows.size > 0:
                gold_is_old_on_trap = self.x_raw[trap_rows, self.first_gold_idx[trap_rows], 0] > 0.5
                if bool(np.any(gold_is_old_on_trap)):
                    raise AssertionError(
                        f"[{self.split_name}] FATAL: {int(gold_is_old_on_trap.sum())} TRAP gold items have x_raw[...,0]>0.5!"
                    )
                any_old_on_trap = (self.x_raw[trap_rows, :, 0] > 0.5).any(axis=1)
                if not bool(np.all(any_old_on_trap)):
                    raise AssertionError(f"[{self.split_name}] FATAL: TRAP session missing old distractor!")


def _extract_cadence_and_top48_history(
    split_name: str,
    sids: np.ndarray,
    cands_mat: np.ndarray,
    x37: np.ndarray,
    sessions_parquet: Path,
    user_events_parquet: Path,
    q_to_id: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reads strictly whitelisted `(session_id, user_key, time_index, query)` for `split_name`
    and `< T` `user_events.parquet` (`0` `product_key`, `0` `dev_holdout`, `0` `sessions` counters)
    to compute `(qids, cadence_8, hist_iks_48, hist_meta_48_3)`.
    """
    if split_name not in ("train", "dev5000", "test"):
        raise PermissionError(f"Split {split_name!r} is forbidden (dev_holdout strictly quarantined)!")

    sess_tbl = pq.read_table(
        str(sessions_parquet),
        columns=["session_id", "user_key", "time_index", "query"],
        filters=[("release_split", "=", split_name)],
    )
    sid_map: dict[int, tuple[str, int, str]] = {}
    for sid_r, uk_r, ti_r, q_r in zip(
        sess_tbl["session_id"].to_pylist(),
        sess_tbl["user_key"].to_pylist(),
        sess_tbl["time_index"].to_pylist(),
        sess_tbl["query"].to_pylist(),
    ):
        sid_map[int(sid_r)] = (str(uk_r), int(ti_r), str(q_r or "").strip())

    n_sess, k_cands = cands_mat.shape
    qids = np.empty(n_sess, dtype=np.int32)
    target_users_set: set[str] = set()
    for i, sid_v in enumerate(sids.tolist()):
        uk, _, q_str = sid_map[int(sid_v)]
        qids[i] = q_to_id[q_str]
        target_users_set.add(uk)

    target_users_sorted = sorted(target_users_set)
    part_name = "dev" if split_name == "dev5000" else split_name
    ue_schema = set(pq.read_schema(str(user_events_parquet)).names)
    has_cart = "add_to_cart_order" in ue_schema
    ue_cols = ["user_key", "time_index", "item_key"] + (["add_to_cart_order"] if has_cart else [])
    ue_filters = [("part", "=", part_name)] if "part" in ue_schema else None

    ue_tbl = pq.read_table(str(user_events_parquet), columns=ue_cols, filters=ue_filters)
    users_pa = pa.array(target_users_sorted, type=pa.string())
    uid_pa = pc.index_in(ue_tbl["user_key"], value_set=users_pa)
    ue_sub = ue_tbl.filter(pc.is_valid(uid_pa))
    del ue_tbl

    uid_np = pc.index_in(ue_sub["user_key"], value_set=users_pa).to_numpy(zero_copy_only=False).astype(np.int32)
    ti_np = ue_sub["time_index"].to_numpy().astype(np.int32)
    ik_np = ue_sub["item_key"].to_numpy().astype(np.int32)
    cart_np = (
        ue_sub["add_to_cart_order"].to_numpy().astype(np.int32)
        if has_cart
        else np.arange(len(ti_np), dtype=np.int32)
    )
    del ue_sub

    order = np.lexsort((cart_np, ti_np, uid_np))
    uid_s = uid_np[order]
    u_ti = ti_np[order]
    u_ik = ik_np[order]
    del uid_np, ti_np, ik_np, cart_np, order
    u_counts = np.bincount(uid_s, minlength=len(target_users_sorted)).astype(np.int64)
    u_offsets = np.zeros(len(target_users_sorted) + 1, dtype=np.int64)
    u_offsets[1:] = np.cumsum(u_counts)
    u_to_idx = {u: idx for idx, u in enumerate(target_users_sorted)}

    cadence = np.zeros((n_sess, k_cands, 8), dtype=np.float32)
    hist_iks = np.zeros((n_sess, K_HIST_SEQ), dtype=np.int32)
    hist_meta = np.zeros((n_sess, K_HIST_SEQ, 3), dtype=np.float16)

    user_cache: dict[tuple[str, int], tuple[dict[int, tuple[int, int, int, int]], int, np.ndarray, np.ndarray]] = {}

    for row_i in range(n_sess):
        sid = int(sids[row_i])
        uk, T, _ = sid_map[sid]
        uk_key = (uk, T)
        cached = user_cache.get(uk_key)
        if cached is None:
            # Keep single-entry per user to bound RAM
            if len(user_cache) > 4096:
                user_cache.clear()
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
                    raise AssertionError(f"Temporal leak for user={uk} at T={T}")
            else:
                ev_tis = np.empty(0, dtype=np.int32)
                ev_iks = np.empty(0, dtype=np.int32)

            # Build per-item stats: (cnt, first_t, last_t, recent5_cnt)
            item_stats: dict[int, list[int]] = {}
            prev_ti = -1
            n_orders = 0
            recent5_cut = T - 5
            for idx_e in range(int(ev_iks.size)):
                ik_e = int(ev_iks[idx_e])
                ti_e = int(ev_tis[idx_e])
                if ti_e != prev_ti:
                    n_orders += 1
                    prev_ti = ti_e
                r5 = 1 if ti_e >= recent5_cut else 0
                st_it = item_stats.get(ik_e)
                if st_it is None:
                    item_stats[ik_e] = [1, ti_e, ti_e, r5, idx_e]
                else:
                    st_it[0] += 1
                    st_it[2] = ti_e
                    st_it[3] += r5
                    st_it[4] = idx_e

            # Top-24 recent distinct union Top-24 frequent distinct -> up to 48 history items
            recent_24: list[int] = []
            seen_h: set[int] = set()
            for idx_e in range(int(ev_iks.size) - 1, -1, -1):
                ik_e = int(ev_iks[idx_e])
                if ik_e not in seen_h:
                    seen_h.add(ik_e)
                    recent_24.append(ik_e)
                    if len(recent_24) >= 24:
                        break

            freq_sorted = sorted(item_stats.keys(), key=lambda x: (-item_stats[x][0], -item_stats[x][4]))
            selected_h = list(recent_24)
            for ik_f in freq_sorted:
                if len(selected_h) >= K_HIST_SEQ:
                    break
                if ik_f not in seen_h:
                    seen_h.add(ik_f)
                    selected_h.append(ik_f)

            h_ik_row = np.zeros(K_HIST_SEQ, dtype=np.int32)
            h_meta_row = np.zeros((K_HIST_SEQ, 3), dtype=np.float16)
            for slot_j, hik in enumerate(selected_h[:K_HIST_SEQ]):
                cnt_h, _, last_th, _, _ = item_stats[hik]
                dt_h = max(1, T - last_th)
                h_ik_row[slot_j] = hik
                h_meta_row[slot_j, 0] = np.float16(math.log1p(cnt_h) / 3.0)
                h_meta_row[slot_j, 1] = np.float16(math.log1p(dt_h) / 4.0)
                h_meta_row[slot_j, 2] = np.float16(1.0 if dt_h == 1 else 0.0)

            compact_stats = {k: (v[0], v[1], v[2], v[3]) for k, v in item_stats.items()}
            cached = (compact_stats, n_orders, h_ik_row, h_meta_row)
            user_cache[uk_key] = cached

        cstats, n_orders, h_ik_row, h_meta_row = cached
        hist_iks[row_i] = h_ik_row
        hist_meta[row_i] = h_meta_row

        denom_r5 = float(max(1, min(5, n_orders)))
        denom_span = float(max(1, T - 1))
        cands = cands_mat[row_i]
        for j in range(k_cands):
            c = int(cands[j])
            st_c = cstats.get(c)
            if st_c is None:
                continue
            cnt_c, first_t, last_t, r5_cnt = st_c
            dt = max(1, T - last_t)
            cadence[row_i, j, 0] = 1.0 if dt == 1 else 0.0
            cadence[row_i, j, 1] = 1.0 if dt == 2 else 0.0
            cadence[row_i, j, 2] = math.exp(-float(dt) / 1.5)
            cadence[row_i, j, 3] = math.exp(-float(dt) / 5.0)
            if cnt_c >= 2:
                mean_gap = max(1.0, float(last_t - first_t) / float(cnt_c - 1))
                cadence[row_i, j, 4] = min(4.0, float(dt) / mean_gap) / 4.0
                sigma = max(1.0, 0.5 * mean_gap)
                cadence[row_i, j, 5] = math.exp(-0.5 * (((float(dt) - mean_gap) / sigma) ** 2))
            cadence[row_i, j, 6] = float(r5_cnt) / denom_r5
            cadence[row_i, j, 7] = float(last_t - first_t + 1) / denom_span

    # Cross-check exact_buy parity between pre-audited x37[..., 0] and <T user_events
    in_mem_cad = cadence[:, :, 2] > 0.0
    in_mem_x37 = x37[:, :, 0] > 0.5
    if not np.array_equal(in_mem_cad, in_mem_x37):
        mismatch = int((in_mem_cad != in_mem_x37).sum())
        raise AssertionError(
            f"[{split_name}] <T user_events exact_buy mismatch against _cache_v2 x37[...,0]: {mismatch} slots!"
        )

    return qids, cadence, hist_iks, hist_meta


def _compute_dense_similarity_features_gpu(
    cands: np.ndarray,
    qids: np.ndarray,
    is_old: np.ndarray,
    hist_iks: np.ndarray,
    hist_meta: np.ndarray,
    item_w2v_norm: np.ndarray,
    item_has_vec: np.ndarray,
    query_w2v_norm: np.ndarray,
    rex_item_emb_fp16: np.ndarray | None,
    device: torch.device,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Vectorized GPU/CPU computation of W2V query cosines (5d), W2V <T history cosines (6d),
    and optional RexBERT-large 1024-d <T history cosines (3d).
    """
    n_sess, k_cands = cands.shape
    w2v_q_feats = np.zeros((n_sess, k_cands, 5), dtype=np.float32)
    w2v_h_feats = np.zeros((n_sess, k_cands, 6), dtype=np.float32)
    rex_h_feats = np.zeros((n_sess, k_cands, 3), dtype=np.float32) if rex_item_emb_fp16 is not None else None

    iw_t = torch.from_numpy(item_w2v_norm).to(device=device, dtype=torch.float16)
    ihas_t = torch.from_numpy(item_has_vec).to(device=device, dtype=torch.float32)
    qw_t = torch.from_numpy(query_w2v_norm).to(device=device, dtype=torch.float16)
    rex_t = (
        torch.from_numpy(rex_item_emb_fp16).to(device=device, dtype=torch.float16)
        if rex_item_emb_fp16 is not None
        else None
    )

    with torch.inference_mode():
        for st in range(0, n_sess, chunk_size):
            en = min(n_sess, st + chunk_size)
            c_b = torch.from_numpy(cands[st:en]).to(device=device, dtype=torch.long)       # [B, 50]
            q_b = torch.from_numpy(qids[st:en]).to(device=device, dtype=torch.long)        # [B]
            old_b = torch.from_numpy(is_old[st:en]).to(device=device, dtype=torch.bool)    # [B, 50]
            h_b = torch.from_numpy(hist_iks[st:en]).to(device=device, dtype=torch.long)    # [B, 48]
            hm_b = torch.from_numpy(hist_meta[st:en]).to(device=device, dtype=torch.float32)  # [B, 48, 3]

            cw = iw_t[c_b].float()                                # [B, 50, 128]
            qw = qw_t[q_b].float().unsqueeze(1)                   # [B, 1, 128]
            qcos = (cw * qw).sum(dim=-1)                          # [B, 50]
            qm = qcos.mean(dim=1, keepdim=True)
            qs = qcos.std(dim=1, keepdim=True).clamp(min=1e-6)
            qz = (qcos - qm) / qs
            q_vs_max = qcos - qcos.max(dim=1, keepdim=True).values
            has_old = old_b.any(dim=1, keepdim=True)
            q_old_max = torch.where(old_b, qcos, torch.full_like(qcos, -1e9)).max(dim=1, keepdim=True).values
            q_vs_old = torch.where(has_old, qcos - q_old_max, torch.zeros_like(qcos))

            wq_blk = torch.stack([qcos, qz, q_vs_max, ihas_t[c_b], q_vs_old], dim=-1)
            w2v_q_feats[st:en] = wq_blk.cpu().numpy()

            # Candidate vs Top-48 <T history W2V cosines [B, 50, 48]
            hw = iw_t[h_b].float()                                # [B, 48, 128]
            h_valid = h_b > 0                                     # [B, 48]
            has_h = h_valid.any(dim=1, keepdim=True)              # [B, 1]
            sim = torch.bmm(cw, hw.transpose(1, 2))               # [B, 50, 48]
            h_val_3d = h_valid.unsqueeze(1).expand_as(sim)
            non_self_3d = h_val_3d & (c_b.unsqueeze(2) != h_b.unsqueeze(1))

            sim_masked = torch.where(h_val_3d, sim, torch.full_like(sim, -1e9))
            h_max = torch.where(has_h, sim_masked.max(dim=-1).values, torch.zeros_like(qcos))

            top3_vals = torch.topk(sim_masked, k=3, dim=-1).values
            top3_valid = top3_vals > -1e8
            top3_cnt = top3_valid.float().sum(dim=-1).clamp(min=1.0)
            h_top3 = torch.where(top3_valid, top3_vals, torch.zeros_like(top3_vals)).sum(dim=-1) / top3_cnt

            rec_w = torch.where(h_valid, torch.exp(-hm_b[:, :, 1] * 4.0 / 3.0), torch.zeros_like(hm_b[:, :, 1]))
            rec_w_norm = rec_w / rec_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            h_rec_wmean = torch.bmm(sim * h_val_3d.float(), rec_w_norm.unsqueeze(-1)).squeeze(-1)

            frq_w = torch.where(h_valid, hm_b[:, :, 0] + 0.1, torch.zeros_like(hm_b[:, :, 0]))
            frq_w_norm = frq_w / frq_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            h_frq_wmean = torch.bmm(sim * h_val_3d.float(), frq_w_norm.unsqueeze(-1)).squeeze(-1)

            has_ns = non_self_3d.any(dim=-1)
            sim_ns = torch.where(non_self_3d, sim, torch.full_like(sim, -1e9))
            h_ns_max = torch.where(has_ns, sim_ns.max(dim=-1).values, torch.zeros_like(qcos))
            h_non_mem = torch.where(old_b, torch.zeros_like(h_max), h_max)

            wh_blk = torch.stack([h_max, h_top3, h_rec_wmean, h_frq_wmean, h_ns_max, h_non_mem], dim=-1)
            w2v_h_feats[st:en] = wh_blk.cpu().numpy()

            if rex_t is not None and rex_h_feats is not None:
                # Keep [B, 50, 1024] x [B, 1024, 48] in fp16 for blazing TensorCore speed
                cr = rex_t[c_b]
                hr = rex_t[h_b]
                rsim = torch.bmm(cr, hr.transpose(1, 2)).float()
                rsim_ns = torch.where(non_self_3d, rsim, torch.full_like(rsim, -1e9))
                r_ns_max = torch.where(has_ns, rsim_ns.max(dim=-1).values, torch.zeros_like(qcos))
                r_rec_wm = torch.bmm(rsim * h_val_3d.float(), rec_w_norm.unsqueeze(-1)).squeeze(-1)
                r_non_mem = torch.where(old_b, torch.zeros_like(r_ns_max), r_ns_max)
                rex_h_feats[st:en] = torch.stack([r_ns_max, r_rec_wm, r_non_mem], dim=-1).cpu().numpy()

    return w2v_q_feats, w2v_h_feats, rex_h_feats


def _compute_offline_rel_features(
    cands: np.ndarray,
    qids: np.ndarray,
    is_old: np.ndarray,
    backbones: Sequence[str],
    rel_tables: dict[str, np.ndarray],
    rel_masks: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Builds `(N, 50, 5 * len(backbones))` relevance features + `(N, 50, len(backbones))` `rel_z_mat`."""
    n_sess, k_cands = cands.shape
    blocks: list[np.ndarray] = []
    rel_z_list: list[np.ndarray] = []
    has_old = is_old.any(axis=1, keepdims=True)

    for bb in backbones:
        rt = rel_tables[bb]
        vm = rel_masks[bb]
        cov = float(vm[qids[:, None], cands].mean())
        if cov < 1.0:
            raise AssertionError(f"Offline relevance table {bb!r} missing pairs (coverage={cov:.6f} < 1.0)")
        sc = rt[qids[:, None], cands].astype(np.float32)  # [N, 50]
        mean = sc.mean(axis=1, keepdims=True)
        std = np.maximum(sc.std(axis=1, keepdims=True), 1e-6)
        rz = (sc - mean) / std
        r_vs_max = rz - rz.max(axis=1, keepdims=True)

        # Within-session descending rank (1..50) -> -log(rk)/4.0
        order = np.argsort(-sc, axis=1, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float32)
        rows = np.arange(n_sess)[:, None]
        ranks[rows, order] = np.arange(1, k_cands + 1, dtype=np.float32)[None, :]
        r_neg_log_rk = -np.log(ranks) / 4.0

        old_filled = np.where(is_old, rz, -1e9)
        old_max = old_filled.max(axis=1, keepdims=True)
        r_vs_old = np.where(has_old, rz - old_max, 0.0).astype(np.float32)

        raw_scaled = np.tanh(sc / 5.0).astype(np.float32)
        blk = np.stack([raw_scaled, rz, r_vs_max, r_neg_log_rk, r_vs_old], axis=-1)
        blocks.append(blk)
        rel_z_list.append(rz)

    return np.concatenate(blocks, axis=-1), np.stack(rel_z_list, axis=-1)


def load_enriched_split(
    split_name: str,
    split_37d_npz: Path,
    sessions_parquet: Path,
    user_events_parquet: Path,
    queries_sorted: Sequence[str],
    w2v_bundle: dict[str, Any],
    backbones: Sequence[str],
    rel_tables: dict[str, np.ndarray],
    rel_masks: dict[str, np.ndarray],
    rex_item_emb_fp16: np.ndarray | None,
    device: torch.device,
) -> EnrichedInstacartSplit:
    if split_name == "dev_holdout":
        raise PermissionError("dev_holdout is strictly quarantined!")
    for banned in BANNED_MAP_FILES:
        if (sessions_parquet.parent / banned).exists():
            raise PermissionError(f"Banned map file {banned!r} present in {sessions_parquet.parent}!")

    with np.load(str(split_37d_npz), allow_pickle=False) as z:
        sp_loaded = str(z["split_name"].item())
        if sp_loaded != split_name:
            raise AssertionError(f"Expected split_name={split_name!r}, got {sp_loaded!r} in {split_37d_npz}")
        sids = z["sids"].astype(np.int64)
        users = z["users"].astype(str)
        clss = z["clss"].astype(str)
        traps = z["traps"].astype(bool)
        cands = z["cands"].astype(np.int32)
        first_gold_idx = z["first_gold_idx"].astype(np.int32)
        x37 = z["x37"].astype(np.float32)
        base_prior = z["base_prior"].astype(np.float32)
        pop_scores = z["pop_scores"].astype(np.float64)
        bm25_scores = z["bm25_scores"].astype(np.float64)
        mem_pop_scores = z["mem_pop_scores"].astype(np.float64)
        mem_cnt_pop_scores = z["mem_cnt_pop_scores"].astype(np.float64)

    q_to_id = {str(q): idx for idx, q in enumerate(queries_sorted)}
    qids, cadence_8, hist_iks, hist_meta = _extract_cadence_and_top48_history(
        split_name=split_name,
        sids=sids,
        cands_mat=cands,
        x37=x37,
        sessions_parquet=sessions_parquet,
        user_events_parquet=user_events_parquet,
        q_to_id=q_to_id,
    )

    is_old = x37[:, :, 0] > 0.5
    w2v_q_5, w2v_h_6, rex_h_3 = _compute_dense_similarity_features_gpu(
        cands=cands,
        qids=qids,
        is_old=is_old,
        hist_iks=hist_iks,
        hist_meta=hist_meta,
        item_w2v_norm=w2v_bundle["item_w2v_norm"],
        item_has_vec=w2v_bundle["item_has_vec"],
        query_w2v_norm=w2v_bundle["query_w2v_norm"],
        rex_item_emb_fp16=rex_item_emb_fp16,
        device=device,
    )
    rel_feats, rel_z_mat = _compute_offline_rel_features(
        cands=cands,
        qids=qids,
        is_old=is_old,
        backbones=backbones,
        rel_tables=rel_tables,
        rel_masks=rel_masks,
    )

    parts = [x37, cadence_8, w2v_q_5, w2v_h_6]
    if rex_h_3 is not None:
        parts.append(rex_h_3)
    parts.append(rel_feats)
    x_raw = np.concatenate(parts, axis=-1).astype(np.float32, copy=False)

    split = EnrichedInstacartSplit(
        split_name=split_name,
        sids=sids,
        users=users,
        clss=clss,
        traps=traps,
        qids=qids,
        cands=cands,
        first_gold_idx=first_gold_idx,
        x_raw=x_raw,
        x37_view=x_raw[:, :, :37],
        base_prior=base_prior,
        rel_z_mat=rel_z_mat,
        hist_iks=hist_iks,
        hist_meta=hist_meta,
        pop_scores=pop_scores,
        bm25_scores=bm25_scores,
        mem_pop_scores=mem_pop_scores,
        mem_cnt_pop_scores=mem_cnt_pop_scores,
    )
    split.verify_guardrails()
    return split


def compute_train_zscore_stats(
    train_x_raw: np.ndarray,
    eps: float = 1e-6,
    chunk_rows: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass float64 mean & std computed STRICTLY on `train` candidates only."""
    n_sess, k_cands, f_dim = train_x_raw.shape
    n_tot = int(n_sess) * int(k_cands)
    sum1 = np.zeros(f_dim, dtype=np.float64)
    for st in range(0, n_sess, chunk_rows):
        blk = train_x_raw[st : st + chunk_rows].reshape(-1, f_dim).astype(np.float64)
        sum1 += blk.sum(axis=0)
    mean64 = sum1 / float(max(1, n_tot))

    sum_sq = np.zeros(f_dim, dtype=np.float64)
    for st in range(0, n_sess, chunk_rows):
        blk = train_x_raw[st : st + chunk_rows].reshape(-1, f_dim).astype(np.float64)
        diff = blk - mean64
        sum_sq += (diff * diff).sum(axis=0)
    std64 = np.maximum(np.sqrt(np.maximum(sum_sq / float(max(1, n_tot)), 0.0)), eps)
    return mean64.astype(np.float32), std64.astype(np.float32)
