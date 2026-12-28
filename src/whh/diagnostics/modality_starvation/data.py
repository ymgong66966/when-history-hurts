"""Zero-leakage KuaiSearch v1.1 data loader, `< T` (`ev_sid != sid`) signed-history + reformulation prompt extractor,
5-fold user-disjoint OOF Stage-1 anchor loader, and 100% label-blind Top-20 candidate selector.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import (
    TEST_CUT,
    TRAIN_CUT,
    assert_not_banned_file,
    assert_strict_cache_manifest,
    cgroup_mem_gb,
    iter_parquet_batches_safe,
    now_utc_str,
    publish_artifact,
)

BAD_TEXT_TOKENS: tuple[str, ...] = ("<|im_start|>", "<|im_end|>", "<|embed_token|>", "<|rerank_token|>")


def clean_compact_text(text: str | None, max_chars: int) -> str:
    s = str(text or "")
    for tok in BAD_TEXT_TOKENS:
        s = s.replace(tok, " ")
    s = " ".join(s.split())
    return s[:max_chars] if max_chars > 0 else s


def user_key_hash_mod(user_key: str, n_folds: int = 5) -> int:
    digest = hashlib.md5(str(user_key).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) % int(n_folds)


def assign_user_key_hash_folds(user_keys: Sequence[str], n_folds: int = 5) -> np.ndarray:
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    folds = np.array([user_key_hash_mod(str(u), n_folds=n_folds) for u in user_keys], dtype=np.int32)
    assert_zero_user_overlap(user_keys, folds, n_folds=n_folds)
    return folds


def assert_zero_user_overlap(user_keys: Sequence[str], folds: np.ndarray, n_folds: int = 5) -> dict[str, Any]:
    if len(user_keys) != len(folds):
        raise AssertionError(f"Length mismatch: user_keys={len(user_keys)} vs folds={len(folds)}")
    fold_users: list[set[str]] = [set() for _ in range(n_folds)]
    fold_sessions = [0] * n_folds
    for u, f in zip(user_keys, folds.tolist()):
        fi = int(f)
        if not (0 <= fi < n_folds):
            raise AssertionError(f"Invalid fold index {fi} for n_folds={n_folds}")
        fold_users[fi].add(str(u))
        fold_sessions[fi] += 1
    for k in range(n_folds):
        if fold_sessions[k] == 0:
            raise AssertionError(f"Empty fold {k} in user fold assignment")
        for j in range(k + 1, n_folds):
            overlap = fold_users[k].intersection(fold_users[j])
            if overlap:
                raise AssertionError(f"FATAL USER LEAKAGE across fold {k} and fold {j}: {len(overlap)} shared users!")
    return {
        "n_folds": n_folds,
        "total_sessions": len(user_keys),
        "total_unique_users": len(set(str(u) for u in user_keys)),
        "fold_session_counts": fold_sessions,
        "fold_user_counts": [len(s) for s in fold_users],
        "zero_user_overlap_verified": True,
    }


@dataclass
class CleanCSRSplit:
    """Sanitized uncapped CSR split (`product_key` NEVER loaded or stored)."""

    name: str
    session_ids: np.ndarray
    user_keys: list[str]
    cls_list: list[str]
    trap: np.ndarray
    gold_idx: np.ndarray
    mp_rk: np.ndarray
    pb_rk: np.ndarray
    query_bank_idx: np.ndarray
    cand_indptr: np.ndarray
    cand_local_item: np.ndarray

    def __len__(self) -> int:
        return int(len(self.session_ids))

    @property
    def cand_counts(self) -> np.ndarray:
        return self.cand_indptr[1:] - self.cand_indptr[:-1]


@dataclass
class Stage1OOFBundle:
    """5-fold user-disjoint OOF Stage-1 (`oof_stage1_jina_q8b`) logits for `train` and locked `dev5000`."""

    train_oof_logits: np.ndarray
    dev5000_oof_logits: np.ndarray
    manifest: dict[str, Any]


class _CompatBag:
    pass


class _SafeCoreUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats"):
            return _CompatBag
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:
            if module.startswith("numpy._core"):
                return super().find_class(module.replace("numpy._core", "numpy.core", 1), name)
            raise


def _sanitize_raw_split(raw: Any) -> CleanCSRSplit:
    d = raw.__dict__ if hasattr(raw, "__dict__") else dict(raw)
    return CleanCSRSplit(
        name=str(d["name"]),
        session_ids=np.asarray(d["session_ids"], dtype=np.int64),
        user_keys=[str(u) for u in d["user_keys"]],
        cls_list=[str(c) for c in d["cls_list"]],
        trap=np.asarray(d["trap"], dtype=np.bool_),
        gold_idx=np.asarray(d["gold_idx"], dtype=np.int32),
        mp_rk=np.asarray(d["mp_rk"], dtype=np.int32),
        pb_rk=np.asarray(d["pb_rk"], dtype=np.int32),
        query_bank_idx=np.asarray(d["query_bank_idx"], dtype=np.int32),
        cand_indptr=np.asarray(d["cand_indptr"], dtype=np.int64),
        cand_local_item=np.asarray(d["cand_local_item"], dtype=np.int32),
    )


def load_clean_splits_and_titles(
    cache_dir: str | Path,
    text_cache_dir: str | Path,
    expect_dev5000_len: int | None = 5000,
) -> tuple[CleanCSRSplit, CleanCSRSplit, list[str], list[str], np.ndarray, dict[str, Any]]:
    """Loads sanitized `splits_core.pkl` + `text_banks.pkl` (`item_titles`, `query_texts`, `item_raw_key`)."""
    cp = assert_not_banned_file(cache_dir)
    tp = assert_not_banned_file(text_cache_dir)

    manifest = json.loads((cp / "cache_manifest.json").read_text(encoding="utf-8"))
    assert_strict_cache_manifest(manifest, require_w2v=False)

    with open(cp / "splits_core.pkl", "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    if "item_prod_key" in raw_core:
        raise AssertionError("FATAL: item_prod_key was not removed from splits_core.pkl")

    train_split = _sanitize_raw_split(raw_core["train"])
    dev_split = _sanitize_raw_split(raw_core["dev5000"])
    if expect_dev5000_len is not None and len(dev_split) != expect_dev5000_len:
        raise AssertionError(f"Expected {expect_dev5000_len} locked dev5000 sessions, got {len(dev_split)}")
    item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    del raw_core

    with open(tp / "text_banks.pkl", "rb") as fh:
        tb_raw = pickle.load(fh)
    tb_raw.pop("item_prod_key", None)
    item_titles = [str(s) for s in tb_raw["item_titles"]]
    query_texts = [str(s) for s in tb_raw["query_texts"]]
    if "item_raw_key" in tb_raw:
        if not np.array_equal(np.asarray(tb_raw["item_raw_key"], dtype=np.int64), item_raw_key):
            raise AssertionError("item_raw_key mismatch between splits_core.pkl and text_banks.pkl")
    del tb_raw

    return train_split, dev_split, item_titles, query_texts, item_raw_key, manifest


def load_stage1_oof_bundle(
    oof_dir: str | Path,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
) -> Stage1OOFBundle:
    """Loads and validates 5-fold user-disjoint OOF Stage-1 anchor (`oof_manifest.json` + `.npy` arrays)."""
    op = assert_not_banned_file(oof_dir)
    manifest_p = op / "oof_manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing oof_manifest.json in {op}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    hl = manifest.get("hard_locks", {})
    if hl.get("test_19790_touched") is not False or hl.get("dev_holdout_15738_touched") is not False:
        raise AssertionError(f"HARD TEST-SET LOCK violation in oof_manifest.json: {hl}")
    if hl.get("product_key_used") is not False:
        raise AssertionError(f"product_key lock violation in oof_manifest.json: {hl}")
    if hl.get("zero_user_overlap_across_5_folds") is not True:
        raise AssertionError(f"5-fold user-disjoint lock missing in oof_manifest.json: {hl}")

    tr_oof = np.load(op / "train_oof_logits.npy").astype(np.float32)
    dv_oof = np.load(op / "dev5000_oof_logits.npy").astype(np.float32)
    if (op / "train_indptr.npy").exists():
        if not np.array_equal(np.load(op / "train_indptr.npy"), train_split.cand_indptr):
            raise AssertionError("train_indptr.npy mismatch vs train_split.cand_indptr")
    if (op / "dev5000_indptr.npy").exists():
        if not np.array_equal(np.load(op / "dev5000_indptr.npy"), dev_split.cand_indptr):
            raise AssertionError("dev5000_indptr.npy mismatch vs dev_split.cand_indptr")
    if tr_oof.shape != (int(train_split.cand_indptr[-1]),) or not np.all(np.isfinite(tr_oof)):
        raise AssertionError(f"Invalid train_oof_logits shape={tr_oof.shape} or non-finite values")
    if dv_oof.shape != (int(dev_split.cand_indptr[-1]),) or not np.all(np.isfinite(dv_oof)):
        raise AssertionError(f"Invalid dev5000_oof_logits shape={dv_oof.shape} or non-finite values")
    if (op / "train_session_ids.npy").exists():
        if not np.array_equal(np.load(op / "train_session_ids.npy"), train_split.session_ids):
            raise AssertionError("train_session_ids.npy mismatch vs train_split.session_ids")
    if (op / "dev5000_session_ids.npy").exists():
        if not np.array_equal(np.load(op / "dev5000_session_ids.npy"), dev_split.session_ids):
            raise AssertionError("dev5000_session_ids.npy mismatch vs dev_split.session_ids")

    return Stage1OOFBundle(train_oof_logits=tr_oof, dev5000_oof_logits=dv_oof, manifest=manifest)


def format_bare_query(q_t: str | None, max_q_chars: int = 36) -> str:
    """History-blind query formatter for Arm C1 (Plain CE, bare `q_t`)."""
    q_c = clean_compact_text(q_t, max_q_chars)
    return q_c if q_c else "商品推荐"


def format_signed_history_query_prefix(
    q_t: str | None,
    q_prev: str | None,
    top3_bought_titles: Sequence[str],
    top3_click_nobuy_titles: Sequence[str],
    max_q_chars: int = 36,
    max_q_prev_chars: int = 28,
    max_hist_title_chars: int = 28,
    max_hist_items: int = 3,
) -> str:
    """Exact compact causal `< T` (`ev_sid != sid`) query prefix for Arms C2 and C3:
      `当前搜索: {q_t} | 上次搜索: {q_prev} | 曾购买: {top3_bought_titles} | 曾点未买: {top3_click_nobuy_titles}`
    Zero target/badge leakage; tightly token-capped for Top-20 listwise forward+backward on L40S 48GB.
    """
    qt_s = clean_compact_text(q_t, max_q_chars) or "无"
    qp_s = clean_compact_text(q_prev, max_q_prev_chars) or "无"

    b_clean = [clean_compact_text(t, max_hist_title_chars) for t in list(top3_bought_titles)[:max_hist_items]]
    b_clean = [t for t in b_clean if t]
    bought_s = " ; ".join(b_clean) if b_clean else "无"

    c_clean = [clean_compact_text(t, max_hist_title_chars) for t in list(top3_click_nobuy_titles)[:max_hist_items]]
    c_clean = [t for t in c_clean if t]
    cnb_s = " ; ".join(c_clean) if c_clean else "无"

    return f"当前搜索: {qt_s} | 上次搜索: {qp_s} | 曾购买: {bought_s} | 曾点未买: {cnb_s}"


def extract_session_causal_signed_context(
    sid: int,
    T: int,
    q_t: str,
    prior_user_events: Sequence[tuple[int, int, int, int]],
    prior_user_queries: Sequence[tuple[int, int, str]],
    item_to_local: dict[int, int],
    item_titles: Sequence[str],
    max_q_chars: int = 36,
    max_q_prev_chars: int = 28,
    max_hist_title_chars: int = 28,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts `(bare_query, signed_history_query, meta)` strictly from `ev_t < T` & `ev_sid != sid` events.

    Args:
      sid: Target session ID.
      T: Target session `time_index`.
      q_t: Target session query text.
      prior_user_events: Chronological `(ev_t, ev_sid, ty_id, item_key)` with `ty_id == 2` (purchase) or `1` (click).
      prior_user_queries: Chronological `(ev_t, ev_sid, query_str)` (`ev_sid == -1` allowed for `< T` history table rows).
      item_to_local: Map `raw_item_key -> 1-indexed local_id`.
      item_titles: 1-indexed item title bank.

    Hard Asserts:
      - `ev_t < T` and `ev_sid != sid` on 100% of `prior_user_events` and `prior_user_queries`.
      - Disjoint signed sets: no item ever bought `< T` can appear in `曾点未买` (`top3_click_nobuy_titles`), even if re-clicked!
    """
    buy_last_t: dict[int, int] = {}
    clk_last_t: dict[int, int] = {}

    prev_t = -1
    for ev_t, ev_sid, ty_id, ik in prior_user_events:
        if ev_t >= T:
            raise AssertionError(f"HARD CAUSAL VIOLATION (sid={sid}, T={T}): item event ev_t={ev_t} >= T")
        if ev_sid == sid:
            raise AssertionError(f"HARD SAME-SESSION LEAKAGE (sid={sid}): item event ev_sid == sid")
        if ev_t < prev_t:
            raise AssertionError(f"Non-chronological prior_user_events on sid={sid}: {ev_t} < {prev_t}")
        prev_t = ev_t
        if int(ty_id) == 2:
            buy_last_t[int(ik)] = int(ev_t)
        else:
            clk_last_t[int(ik)] = int(ev_t)

    q_prev_str = ""
    best_qt = -1
    for qt, q_sid, qs in prior_user_queries:
        if qt >= T:
            raise AssertionError(f"HARD CAUSAL VIOLATION (sid={sid}, T={T}): query event qt={qt} >= T")
        if q_sid == sid:
            raise AssertionError(f"HARD SAME-SESSION LEAKAGE (sid={sid}): query event q_sid == sid")
        qs_clean = clean_compact_text(qs, max_q_prev_chars)
        if qs_clean and qt >= best_qt:
            best_qt = qt
            q_prev_str = qs_clean

    bought_keys_sorted = sorted(buy_last_t.keys(), key=lambda k: -buy_last_t[k])
    rej_keys_sorted = sorted(
        (k for k in clk_last_t.keys() if k not in buy_last_t),
        key=lambda k: -clk_last_t[k],
    )

    top3_bought: list[str] = []
    for ik in bought_keys_sorted:
        lid = item_to_local.get(int(ik), 0)
        if 0 < lid < len(item_titles):
            ti = clean_compact_text(item_titles[lid], max_hist_title_chars)
            if ti:
                top3_bought.append(ti)
                if len(top3_bought) >= 3:
                    break

    top3_cnb: list[str] = []
    for ik in rej_keys_sorted:
        lid = item_to_local.get(int(ik), 0)
        if 0 < lid < len(item_titles):
            ti = clean_compact_text(item_titles[lid], max_hist_title_chars)
            if ti:
                top3_cnb.append(ti)
                if len(top3_cnb) >= 3:
                    break

    bare_q = format_bare_query(q_t, max_q_chars=max_q_chars)
    signed_q = format_signed_history_query_prefix(
        q_t=q_t,
        q_prev=q_prev_str,
        top3_bought_titles=top3_bought,
        top3_click_nobuy_titles=top3_cnb,
        max_q_chars=max_q_chars,
        max_q_prev_chars=max_q_prev_chars,
        max_hist_title_chars=max_hist_title_chars,
    )
    meta = {
        "has_q_t": bool(clean_compact_text(q_t, max_q_chars)),
        "has_q_prev": bool(q_prev_str),
        "n_bought_titles": len(top3_bought),
        "n_click_nobuy_titles": len(top3_cnb),
    }
    return bare_q, signed_q, meta


def select_blind_topk_for_split(
    cand_indptr: np.ndarray,
    stage1_flat_logits: np.ndarray,
    top_k: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Selects Top-K candidates per session 100% BLINDLY by `stage1_flat_logits`.

    CRITICAL ZERO-LEAKAGE INVARIANT:
    `gold_idx` and `cand_is_pos` are NOT arguments to this function.
    Selected local candidate indices are sorted in ascending original shuffled pool order (`np.sort(top_local)`)
    so listwise cross-attention cannot exploit Stage-1 rank-position shortcuts!
    """
    if top_k < 2:
        raise ValueError(f"top_k must be >= 2, got {top_k}")
    indptr = np.asarray(cand_indptr, dtype=np.int64)
    s1 = np.asarray(stage1_flat_logits, dtype=np.float32)
    if s1.shape != (int(indptr[-1]),):
        raise ValueError(f"stage1_flat_logits shape {s1.shape} != ({int(indptr[-1])},)")
    if not np.all(np.isfinite(s1)):
        raise ValueError("Non-finite stage1_flat_logits in select_blind_topk_for_split")

    n_sess = len(indptr) - 1
    counts = np.minimum(indptr[1:] - indptr[:-1], int(top_k))
    sel_indptr = np.zeros(n_sess + 1, dtype=np.int64)
    np.cumsum(counts, out=sel_indptr[1:])
    sel_global = np.empty(int(sel_indptr[-1]), dtype=np.int64)

    for i in range(n_sess):
        cs, ce = int(indptr[i]), int(indptr[i + 1])
        k_eff = int(counts[i])
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        if (ce - cs) <= top_k:
            sel_global[ss:se] = np.arange(cs, ce, dtype=np.int64)
        else:
            top_local = np.argsort(-s1[cs:ce], kind="mergesort")[:k_eff]
            sel_global[ss:se] = cs + np.sort(top_local)
    return sel_indptr, sel_global


def build_eligible_blind_topk_train_rows(
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    stage1_train_logits: np.ndarray,
    top_k: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identifies `train` rows where `gold_idx` naturally falls inside 100% blind `select_blind_topk_for_split`."""
    sel_indptr, sel_global = select_blind_topk_for_split(cand_indptr, stage1_train_logits, top_k=top_k)
    n_sess = len(gold_idx)
    gold_sub = np.full(n_sess, -1, dtype=np.int32)
    eligible: list[int] = []
    for i in range(n_sess):
        cs = int(cand_indptr[i])
        g_glob = cs + int(gold_idx[i])
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        hits = np.flatnonzero(sel_global[ss:se] == g_glob)
        if len(hits) == 1 and (se - ss) >= 2:
            gold_sub[i] = int(hits[0])
            eligible.append(i)
    return sel_indptr, sel_global, np.array(eligible, dtype=np.int64), gold_sub


def build_signed_history_prompt_cache(
    ks_dir: str | Path,
    cache_dir: str | Path,
    text_cache_dir: str | Path,
    dev_split_json_path: str | Path,
    out_dir: str | Path,
    artifact_out_dir: str | None = None,
    log_fn=print,
) -> dict[str, Any]:
    """Builds & audits strictly `< T` (`ev_sid != sid`) signed-history + reformulation query strings
    for `train` (138,261) and `dev5000` (5,000) with ZERO touch of `dev_holdout_15738`, `test_19790`, or `product_key`.
    """
    t0 = time.time()
    ks_p = assert_not_banned_file(ks_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    dev_splits = json.loads(assert_not_banned_file(dev_split_json_path).read_text(encoding="utf-8"))
    locked_dev5000 = [int(x) for x in dev_splits["dev5000"]]
    dev_holdout_set = {int(x) for x in dev_splits["dev_holdout"]}
    if len(locked_dev5000) != 5000 or len(dev_holdout_set) != 15738:
        raise AssertionError(f"Unexpected dev_split_sids counts: dev5000={len(locked_dev5000)}, holdout={len(dev_holdout_set)}")

    train_split, dev_split, item_titles, query_texts, item_raw_key, _ = load_clean_splits_and_titles(
        cache_dir=cache_dir,
        text_cache_dir=text_cache_dir,
        expect_dev5000_len=5000,
    )
    if dev_split.session_ids.tolist() != locked_dev5000:
        raise AssertionError("FATAL: dev_split.session_ids mismatch vs locked dev_split_sids.json['dev5000']")

    target_sids = set(train_split.session_ids.tolist()) | set(dev_split.session_ids.tolist())
    if not target_sids.isdisjoint(dev_holdout_set):
        raise AssertionError("FATAL: dev_holdout_15738 leaked into target_sids!")

    needed_users = set(train_split.user_keys) | set(dev_split.user_keys)
    item_to_local = {int(ik): lid for lid, ik in enumerate(item_raw_key[1:].tolist(), start=1)}

    log_fn(f"[v14-data] 1/3 Scanning sessions.parquet (< TEST_CUT={TEST_CUT}) for timestamps & user prior queries...")
    ses_time_q: dict[int, tuple[int, str]] = {}
    user_ses_queries: dict[str, list[tuple[int, int, str]]] = collections.defaultdict(list)
    test_rows_skipped = 0
    for batch in iter_parquet_batches_safe(
        ks_p / "sessions.parquet",
        columns=["session_id", "user_key", "time_index", "part", "query"],
        batch_size=500_000,
    ):
        for sid_r, u_r, t_r, p_r, q_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("user_key").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("part").to_pylist(),
            batch.column("query").to_pylist(),
        ):
            t_v = int(t_r)
            if p_r == "test" or t_v >= TEST_CUT:
                test_rows_skipped += 1
                continue
            sid_v = int(sid_r)
            u_s = str(u_r)
            q_s = " ".join(str(q_r or "").split())
            if sid_v in target_sids:
                if sid_v in dev_holdout_set:
                    raise AssertionError(f"FATAL: dev_holdout sid={sid_v} encountered in target_sids")
                ses_time_q[sid_v] = (t_v, q_s)
            if u_s in needed_users and q_s:
                user_ses_queries[u_s].append((t_v, sid_v, q_s))

    if len(ses_time_q) != len(target_sids):
        raise AssertionError(f"Missing target sessions in sessions.parquet: found {len(ses_time_q)}/{len(target_sids)}")
    for u_s in user_ses_queries:
        user_ses_queries[u_s].sort(key=lambda x: x[0])

    max_tr_t = max(ses_time_q[int(s)][0] for s in train_split.session_ids.tolist())
    min_dv_t = min(ses_time_q[int(s)][0] for s in dev_split.session_ids.tolist())
    max_dv_t = max(ses_time_q[int(s)][0] for s in dev_split.session_ids.tolist())
    if not (max_tr_t < TRAIN_CUT <= min_dv_t and max_dv_t < TEST_CUT):
        raise AssertionError(f"Temporal split boundary violation: max_tr={max_tr_t}, min_dv={min_dv_t}, max_dv={max_dv_t}")

    log_fn("[v14-data] 2/3 Scanning history.parquet (type=='query') & user_events.parquet (< T signed clicks/buys)...")
    hist_q_by_sid: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
    for batch in iter_parquet_batches_safe(
        ks_p / "history.parquet",
        columns=["session_id", "type", "time_index", "query"],
        batch_size=2_000_000,
    ):
        for s_r, ty_r, t_r, q_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("type").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("query").to_pylist(),
        ):
            if ty_r == "query" and q_r:
                si = int(s_r)
                if si in target_sids:
                    qs_c = " ".join(str(q_r).split())
                    if qs_c:
                        hist_q_by_sid[si].append((int(t_r), qs_c))

    ue_by_user: dict[str, list[tuple[int, int, int, int]]] = collections.defaultdict(list)
    for batch in iter_parquet_batches_safe(
        ks_p / "user_events.parquet",
        columns=["user_key", "session_id", "time_index", "type", "item_key"],
        batch_size=1_000_000,
    ):
        for u_r, esid_r, t_r, ty_r, ik_r in zip(
            batch.column("user_key").to_pylist(),
            batch.column("session_id").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("type").to_pylist(),
            batch.column("item_key").to_pylist(),
        ):
            u_s = str(u_r)
            if u_s in needed_users and ik_r is not None:
                t_v = int(t_r)
                if t_v >= TEST_CUT:
                    continue
                ue_by_user[u_s].append((t_v, int(esid_r), 2 if ty_r == "purchase" else 1, int(ik_r)))
    for u_s in ue_by_user:
        ue_by_user[u_s].sort(key=lambda x: x[0])

    log_fn("[v14-data] 3/3 Constructing & causal-auditing train (138,261) + dev5000 (5,000) prompt prefixes...")

    def _build_for_split(sp: CleanCSRSplit) -> tuple[list[str], list[str], dict[str, Any]]:
        bare_list: list[str] = []
        signed_list: list[str] = []
        n_q_t = n_q_prev = n_bought = n_cnb = 0
        total_events_audited = 0
        samples: list[dict[str, Any]] = []

        for r_i in range(len(sp)):
            sid = int(sp.session_ids[r_i])
            u_s = sp.user_keys[r_i]
            T, q_parq = ses_time_q[sid]
            q_bid = int(sp.query_bank_idx[r_i])
            q_bank = query_texts[q_bid] if 0 <= q_bid < len(query_texts) else ""
            q_t = " ".join((q_bank or q_parq or "").split())

            hu = ue_by_user.get(u_s, [])
            cut_e = bisect.bisect_left(hu, (T, -1, -1, -1))
            prior_ev = [ev for ev in hu[:cut_e] if ev[1] != sid]
            total_events_audited += len(prior_ev)

            uq = user_ses_queries.get(u_s, [])
            cut_q = bisect.bisect_left(uq, (T, -1, ""))
            prior_q: list[tuple[int, int, str]] = [qev for qev in uq[:cut_q] if qev[1] != sid]
            for qt_h, qs_h in hist_q_by_sid.get(sid, []):
                if qt_h >= T:
                    raise AssertionError(f"HARD CAUSAL VIOLATION in history.parquet (sid={sid}, T={T}): qt_h={qt_h} >= T")
                prior_q.append((qt_h, -1, qs_h))
            prior_q.sort(key=lambda x: x[0])

            bare_q, signed_q, meta = extract_session_causal_signed_context(
                sid=sid,
                T=T,
                q_t=q_t,
                prior_user_events=prior_ev,
                prior_user_queries=prior_q,
                item_to_local=item_to_local,
                item_titles=item_titles,
            )
            bare_list.append(bare_q)
            signed_list.append(signed_q)
            n_q_t += int(meta["has_q_t"])
            n_q_prev += int(meta["has_q_prev"])
            n_bought += int(meta["n_bought_titles"] > 0)
            n_cnb += int(meta["n_click_nobuy_titles"] > 0)
            if len(samples) < 8 and (meta["has_q_prev"] or meta["n_bought_titles"] > 0 or meta["n_click_nobuy_titles"] > 0):
                samples.append({"sid": sid, "T": T, "bare": bare_q, "signed": signed_q})

        n_s = max(1, len(sp))
        stats = {
            "n_sessions": len(sp),
            "has_q_t_rate": round(n_q_t / n_s, 5),
            "has_q_prev_rate": round(n_q_prev / n_s, 5),
            "has_prior_bought_rate": round(n_bought / n_s, 5),
            "has_prior_click_nobuy_rate": round(n_cnb / n_s, 5),
            "prior_item_events_causal_audited": total_events_audited,
            "causal_violations": 0,
            "samples": samples,
        }
        return bare_list, signed_list, stats

    tr_bare, tr_signed, tr_stats = _build_for_split(train_split)
    dv_bare, dv_signed, dv_stats = _build_for_split(dev_split)

    payload = {
        "train_session_ids": train_split.session_ids,
        "dev5000_session_ids": dev_split.session_ids,
        "train_bare_queries": tr_bare,
        "train_signed_queries": tr_signed,
        "dev5000_bare_queries": dv_bare,
        "dev5000_signed_queries": dv_signed,
    }
    pkl_path = out_p / "signed_history_prompts.pkl"
    with open(pkl_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    audit = {
        "created_utc": now_utc_str(),
        "elapsed_sec": round(time.time() - t0, 2),
        "cgroup_mem_gb": cgroup_mem_gb(),
        "hard_locks": {
            "test_19790_touched": False,
            "dev_holdout_15738_touched": False,
            "product_key_used": False,
            "strict_lt_T_and_ev_sid_neq_sid": True,
            "zero_target_or_badge_leakage": True,
            "test_rows_skipped": test_rows_skipped,
        },
        "train_stats": tr_stats,
        "dev5000_stats": dv_stats,
    }
    audit_path = out_p / "signed_history_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    if artifact_out_dir:
        base = artifact_out_dir.rstrip("/")
        publish_artifact(pkl_path, f"{base}/signed_history_prompts.pkl", check=True)
        publish_artifact(audit_path, f"{base}/signed_history_audit.json", check=True)
    log_fn(
        f"[v14-data] Signed-history cache ready in {audit['elapsed_sec']}s: "
        f"dev5000 q_prev={dv_stats['has_q_prev_rate']:.1%}, bought={dv_stats['has_prior_bought_rate']:.1%}, "
        f"click_nobuy={dv_stats['has_prior_click_nobuy_rate']:.1%}, causal_violations=0"
    )
    return audit


def load_signed_history_prompt_cache(
    prompt_cache_dir: str | Path,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
) -> dict[str, list[str]]:
    p = assert_not_banned_file(prompt_cache_dir) / "signed_history_prompts.pkl"
    with open(p, "rb") as fh:
        d = pickle.load(fh)
    if not np.array_equal(np.asarray(d["train_session_ids"], dtype=np.int64), train_split.session_ids):
        raise AssertionError("signed_history_prompts.pkl train_session_ids mismatch")
    if not np.array_equal(np.asarray(d["dev5000_session_ids"], dtype=np.int64), dev_split.session_ids):
        raise AssertionError("signed_history_prompts.pkl dev5000_session_ids mismatch")
    return {
        "train_bare": [str(x) for x in d["train_bare_queries"]],
        "train_signed": [str(x) for x in d["train_signed_queries"]],
        "dev5000_bare": [str(x) for x in d["dev5000_bare_queries"]],
        "dev5000_signed": [str(x) for x in d["dev5000_signed_queries"]],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ks-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    args = ap.parse_args(argv)
    build_signed_history_prompt_cache(
        ks_dir=args.ks_dir,
        cache_dir=args.cache_dir,
        text_cache_dir=args.text_cache_dir,
        dev_split_json_path=args.dev_split_json,
        out_dir=args.out_dir,
        artifact_out_dir=args.artifact_out_dir,
    )


if __name__ == "__main__":
    main()
