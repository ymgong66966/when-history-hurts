"""Zero-leakage Instacart English Benchmark v1 (`english_bench/build/v1`) data loader,
strictly `< N_u` train-only prior & SVD-PPMI Word2Vec builder, and CSR tensor packer for RepeatNet.

Hard protocol guarantees:
  1. Never opens or touches `item_key_map.parquet` or `seller_key_map.parquet`.
  2. Never touches, loads, features, or evaluates `release_split == "dev_holdout"` (`20,503` rows).
  3. Hard-asserts zero pairwise `session_id` overlap AND zero pairwise `user_key` overlap across
     `train`, `dev5000`, `dev_holdout`, and `test`, plus exact parity with `dev5000_session_ids.json`.
  4. Hard-asserts strict `< N_u` temporal causality (`1 <= ev_time < session.time_index` and
     `ev_order_id != session.order_id`) and chronological ordering on 100% of user events and
     assembled history sequences `H = [h_1, ..., h_L]` (`L <= 200`).
  5. Computes ALL vocabularies, 128-dim English SVD-PPMI Word2Vec (`items.title` `product_name` ONLY,
     zero aisle/department tag injection), model BM25 IDF, and behavioral prior tables strictly from
     `release_split == "train"` users with `< N_u` prefix cutoff (`train_prior_pop.parquet` and
     `user_events.parquet` restricted to `user_key in train_users`, `time_index < N_u`).
  6. Supports `--pure-sequence` control (`pure_sequence=True`), packing exact zero arrays for
     `cand_priors`, `cand_base_prior`, and `pool_gate_feats`.
"""
from __future__ import annotations

import bisect
import collections
import gc
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .data import (
    POOL_GATE_DIM,
    PRIOR_DIM,
    PackedSplit,
    SharedCatalogTables,
    _zscore_cols_inplace,
    assert_not_banned_file,
    assert_split_disjointness,
    assert_strict_causal_history,
)
from .instacart_metrics import (
    INSTACART_SEED,
    METRIC_SHORT_KEYS,
    SIX_CLASSES,
    eval_and_materialize_instacart_session,
)

BM25_K1 = 1.2
BM25_B = 0.75
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_en(text: str | None) -> list[str]:
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def assert_user_disjointness(
    train_users: set[str],
    dev5000_users: set[str],
    dev_holdout_users: set[str],
    test_users: set[str],
) -> None:
    """Hard assertion that train, dev5000, dev_holdout, and test have zero shared user_keys."""
    named = [
        ("train", train_users),
        ("dev5000", dev5000_users),
        ("dev_holdout", dev_holdout_users),
        ("test", test_users),
    ]
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            na, ua = named[i]
            nb, ub = named[j]
            inter = ua & ub
            if inter:
                sample = sorted(list(inter))[:5]
                raise AssertionError(
                    f"User overlap leakage detected between {na} and {nb}: "
                    f"{len(inter)} shared user_keys (e.g. {sample})"
                )


def assert_instacart_no_banned_files(data_dir: str | Path) -> None:
    """Verifies permitted Instacart v1 tables do not reference any banned key-map file."""
    allowed = (
        "config.json",
        "DATASHEET.md",
        "dev5000_session_ids.json",
        "items.parquet",
        "train_prior_pop.parquet",
        "sessions.parquet",
        "labels.parquet",
        "user_events.parquet",
        "history.parquet",
    )
    for fname in allowed:
        assert_not_banned_file(Path(data_dir) / fname)


@dataclass
class InstacartSplitMeta:
    """Read-only per-session metadata & Step-0 reference baselines for evaluation and rank export.

    Never passed to `RepeatNetReranker` forward/backward.
    """

    part: list[str]
    release_split: list[str]
    time_index: np.ndarray        # [N] int64
    in_memory: np.ndarray         # [N] bool
    first_pos_raw_key: np.ndarray # [N] int64 (single first_pos per session for first_positive_rank)
    cand_raw_keys: np.ndarray     # [C_tot] int64 aligned with PackedSplit.cand_indptr
    ref_baselines: dict[str, np.ndarray]  # {"mem_pop": [N, 7], "pop": [N, 7], "bm25": [N, 7]}


def _fit_train_svd_ppmi_w2v(
    item_tokens_by_lid: list[list[str]],
    train_seen_lid_mask: np.ndarray,
    item_train_pop_by_lid: np.ndarray,
    train_query_strings: list[str],
    train_baskets_lids: list[np.ndarray],
    all_query_strings: dict[str, int],
    w2v_dim: int = 128,
    min_word_freq: int = 2,
    seed: int = INSTACART_SEED,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fits deterministic Levy-Goldberg SVD-PPMI English token embeddings strictly on `< N_u` train data.

    Corpus sources (100% zero target/dev/test leakage, zero aisle/dept tag injection into titles):
      1. `items.title` (`product_name` ONLY) for items with `< N_u` train prior purchases.
      2. Co-purchased item-title tokens within `< N_u` train-user prior orders (`user_events`).
      3. Distinct query strings observed in `release_split == "train"`.
    """
    word_counts: collections.Counter[str] = collections.Counter()
    n_lids = len(item_tokens_by_lid) - 1
    for lid in range(1, n_lids + 1):
        if bool(train_seen_lid_mask[lid]):
            word_counts.update(item_tokens_by_lid[lid])
    for qs in train_query_strings:
        word_counts.update(tokenize_en(qs))

    vocab_words = sorted(w for w, cnt in word_counts.items() if cnt >= min_word_freq)
    if not vocab_words:
        vocab_words = sorted(word_counts.keys())
    word_to_wid = {w: idx for idx, w in enumerate(vocab_words, start=1)}
    v_size = len(word_to_wid) + 1  # 0 reserved for PAD

    if v_size <= 2:
        return (
            np.zeros((n_lids + 1, w2v_dim), dtype=np.float16),
            np.zeros((len(all_query_strings), w2v_dim), dtype=np.float16),
            v_size,
        )

    cooc = np.zeros((v_size, v_size), dtype=np.float64)

    # 1. Within-title co-occurrences across train-seen items (title = product_name ONLY)
    item_wids_by_lid: list[list[int]] = [[] for _ in range(n_lids + 1)]
    for lid in range(1, n_lids + 1):
        wids = [word_to_wid[w] for w in item_tokens_by_lid[lid] if w in word_to_wid]
        item_wids_by_lid[lid] = wids
        if not bool(train_seen_lid_mask[lid]) or len(wids) < 2:
            continue
        w_mult = 1.0 + math.log1p(max(0.0, float(item_train_pop_by_lid[lid])))
        uniq_w = list(dict.fromkeys(wids))
        m_w = len(uniq_w)
        for a_i in range(m_w):
            wa = uniq_w[a_i]
            for b_i in range(a_i + 1, m_w):
                wb = uniq_w[b_i]
                cooc[wa, wb] += w_mult
                cooc[wb, wa] += w_mult

    # 2. Cross-item title-word co-occurrences across strictly `< N_u` train-user prior baskets
    flat_pairs_a: list[np.ndarray] = []
    flat_pairs_b: list[np.ndarray] = []
    for b_lids in train_baskets_lids:
        if len(b_lids) < 2:
            continue
        # Take up to 10 items and first+last content word per item for balanced basket semantics
        picked_words: list[int] = []
        for lid_v in b_lids[:10]:
            ws = item_wids_by_lid[int(lid_v)]
            if ws:
                picked_words.append(ws[0])
                if len(ws) > 1 and ws[-1] != ws[0]:
                    picked_words.append(ws[-1])
        if len(picked_words) >= 2:
            arr_w = np.array(list(dict.fromkeys(picked_words[:16])), dtype=np.int64)
            if len(arr_w) >= 2:
                ia, ib = np.triu_indices(len(arr_w), k=1)
                flat_pairs_a.append(arr_w[ia])
                flat_pairs_b.append(arr_w[ib])

    if flat_pairs_a:
        all_a = np.concatenate(flat_pairs_a)
        all_b = np.concatenate(flat_pairs_b)
        lin_idx = all_a * v_size + all_b
        bc = np.bincount(lin_idx, minlength=v_size * v_size).reshape(v_size, v_size).astype(np.float64)
        cooc += bc + bc.T
        del all_a, all_b, lin_idx, bc

    # Add tiny diagonal stabilization so every active token has well-conditioned support
    diag_idx = np.arange(1, v_size)
    row_raw = cooc[1:, 1:].sum(axis=1)
    cooc[diag_idx, diag_idx] += np.maximum(0.5, 0.05 * row_raw)

    sub = cooc[1:, 1:]  # [V-1, V-1]
    row_sum = np.maximum(sub.sum(axis=1, keepdims=True), 1e-9)
    col_cds = np.maximum(sub.sum(axis=0, keepdims=True), 1e-9) ** 0.75
    z_tot = float(col_cds.sum())
    k_neg = 5.0 if (v_size > 64) else 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(np.maximum(sub * z_tot, 1e-12) / np.maximum(row_sum * col_cds, 1e-12)) - math.log(k_neg)
    ppmi = np.maximum(0.0, pmi).astype(np.float32)
    del cooc, sub, pmi

    eff_q = min(w2v_dim, v_size - 1)
    svd_dev = "cuda" if (torch.cuda.is_available() and v_size >= 256) else "cpu"
    torch.manual_seed(seed)
    if svd_dev == "cuda":
        torch.cuda.manual_seed_all(seed)
    ppmi_t = torch.from_numpy(ppmi).to(svd_dev)
    u_mat, s_vec, _ = torch.svd_lowrank(ppmi_t, q=eff_q, niter=7)
    emb_active = (u_mat * torch.sqrt(torch.clamp(s_vec, min=1e-8)).unsqueeze(0)).detach().cpu().numpy()
    del ppmi_t, u_mat, s_vec, ppmi

    word_vecs = np.zeros((v_size, w2v_dim), dtype=np.float32)
    word_vecs[1:, :eff_q] = emb_active
    norms = np.linalg.norm(word_vecs[1:], axis=1, keepdims=True)
    nz = norms[:, 0] > 1e-7
    word_vecs[1:][nz] = word_vecs[1:][nz] / norms[nz]

    # Build character 3-gram subword backoff strictly from in-vocab train tokens for rare OOV words
    trigram_sum: dict[str, np.ndarray] = {}
    trigram_cnt: dict[str, int] = {}
    for w, wid in word_to_wid.items():
        if len(w) < 3:
            continue
        vec = word_vecs[wid]
        if not np.any(vec):
            continue
        padded = f"<{w}>"
        seen_g = {padded[k : k + 3] for k in range(len(padded) - 2)}
        for g in seen_g:
            if g not in trigram_sum:
                trigram_sum[g] = vec.copy()
                trigram_cnt[g] = 1
            else:
                trigram_sum[g] += vec
                trigram_cnt[g] += 1

    def encode_tokens(toks: list[str]) -> np.ndarray:
        if not toks:
            return np.zeros(w2v_dim, dtype=np.float16)
        acc = np.zeros(w2v_dim, dtype=np.float32)
        cnt = 0
        for tok in toks:
            wid = word_to_wid.get(tok)
            if wid is not None:
                acc += word_vecs[wid]
                cnt += 1
            elif len(tok) >= 3 and trigram_sum:
                padded = f"<{tok}>"
                g_hits = [
                    trigram_sum[g] / float(trigram_cnt[g])
                    for g in {padded[k : k + 3] for k in range(len(padded) - 2)}
                    if g in trigram_sum
                ]
                if g_hits:
                    sub_v = np.mean(g_hits, axis=0)
                    nrm = float(np.linalg.norm(sub_v))
                    if nrm > 1e-7:
                        acc += sub_v / nrm
                        cnt += 1
        if cnt == 0:
            return np.zeros(w2v_dim, dtype=np.float16)
        mean_v = acc / float(cnt)
        return mean_v.astype(np.float16)

    item_w2v = np.zeros((n_lids + 1, w2v_dim), dtype=np.float16)
    for lid in range(1, n_lids + 1):
        item_w2v[lid] = encode_tokens(item_tokens_by_lid[lid])

    query_w2v_bank = np.zeros((len(all_query_strings), w2v_dim), dtype=np.float16)
    for qs, q_bid in all_query_strings.items():
        if qs:
            query_w2v_bank[q_bid] = encode_tokens(tokenize_en(qs))

    return item_w2v, query_w2v_bank, v_size


def load_and_pack_instacart(
    data_dir: str | Path,
    dev5000_json_path: str | Path | None = None,
    history_limit: int = 200,
    w2v_dim: int = 128,
    strict_v1_counts: bool = True,
    pure_sequence: bool = False,
    mask_aisle_category: bool = False,
    log_fn: Callable[[str], None] = print,
) -> tuple[
    SharedCatalogTables,
    PackedSplit,
    PackedSplit,
    PackedSplit,
    InstacartSplitMeta,
    InstacartSplitMeta,
    dict[str, Any],
]:
    """Loads `english_bench/build/v1` and packs zero-leakage train, dev5000, and test splits."""
    t0 = time.time()
    data_dir = Path(data_dir)
    assert_instacart_no_banned_files(data_dir)

    # 1. Read benchmark config.json & dev5000_session_ids.json
    bench_cfg_path = assert_not_banned_file(data_dir / "config.json")
    bench_cfg: dict[str, Any] = {}
    if bench_cfg_path.exists():
        bench_cfg = json.loads(bench_cfg_path.read_text(encoding="utf-8"))

    dev_json_p = assert_not_banned_file(
        Path(dev5000_json_path) if dev5000_json_path is not None else (data_dir / "dev5000_session_ids.json")
    )
    dev_meta_json = json.loads(dev_json_p.read_text(encoding="utf-8"))
    raw_dev5000_list = dev_meta_json.get("session_ids", dev_meta_json.get("dev5000"))
    if raw_dev5000_list is None:
        raise KeyError(f"Expected 'session_ids' key in {dev_json_p}")
    dev5000_locked_set = {int(x) for x in raw_dev5000_list}
    if strict_v1_counts:
        assert len(dev5000_locked_set) == 5000, f"Expected 5000 dev5000 sids, got {len(dev5000_locked_set)}"

    # 2. Metadata-only split & user disjointness audit (NEVER loading dev_holdout candidates/purchases!)
    log_fn("[instacart-data] 1/6 Auditing release_split & user_key disjointness (dev_holdout firewall)...")
    split_audit_tbl = pq.read_table(
        assert_not_banned_file(data_dir / "sessions.parquet"),
        columns=["session_id", "user_key", "release_split", "part"],
    )
    sids_by_rs: dict[str, set[int]] = {"train": set(), "dev5000": set(), "dev_holdout": set(), "test": set()}
    users_by_rs: dict[str, set[str]] = {"train": set(), "dev5000": set(), "dev_holdout": set(), "test": set()}
    for sid_v, uk_v, rs_v in zip(
        split_audit_tbl["session_id"].to_pylist(),
        split_audit_tbl["user_key"].to_pylist(),
        split_audit_tbl["release_split"].to_pylist(),
    ):
        rs_s = str(rs_v)
        if rs_s not in sids_by_rs:
            raise AssertionError(f"Unexpected release_split={rs_s!r} on session_id={sid_v}")
        sids_by_rs[rs_s].add(int(sid_v))
        users_by_rs[rs_s].add(str(uk_v))
    del split_audit_tbl

    assert sids_by_rs["dev5000"] == dev5000_locked_set, (
        "sessions.parquet release_split=='dev5000' mismatch vs dev5000_session_ids.json"
    )
    assert_split_disjointness(
        sids_by_rs["train"], sids_by_rs["dev5000"], sids_by_rs["dev_holdout"], sids_by_rs["test"]
    )
    assert_user_disjointness(
        users_by_rs["train"], users_by_rs["dev5000"], users_by_rs["dev_holdout"], users_by_rs["test"]
    )
    if strict_v1_counts:
        exp_dev5k = int(bench_cfg.get("dev5000_sessions", 5_000))
        assert len(sids_by_rs["dev5000"]) == exp_dev5k, (
            f"Expected {exp_dev5k} dev5000 rows, got {len(sids_by_rs['dev5000'])}"
        )
        assert len(sids_by_rs["train"]) >= 50_000, f"Unexpectedly small train split: {len(sids_by_rs['train'])}"
        assert len(sids_by_rs["dev_holdout"]) > 0, "Expected non-empty untouched dev_holdout split"
        assert len(sids_by_rs["test"]) >= 10_000, f"Unexpectedly small test split: {len(sids_by_rs['test'])}"

    dev_holdout_sids = frozenset(sids_by_rs["dev_holdout"])
    dev_holdout_users = frozenset(users_by_rs["dev_holdout"])
    train_users = frozenset(users_by_rs["train"])
    permitted_users = frozenset(users_by_rs["train"] | users_by_rs["dev5000"] | users_by_rs["test"])
    assert len(permitted_users & dev_holdout_users) == 0

    log_fn(
        f"[instacart-data] Verified 0 split & 0 user overlap: "
        f"train={len(sids_by_rs['train'])} ({len(train_users)}u), "
        f"dev5000={len(sids_by_rs['dev5000'])} ({len(users_by_rs['dev5000'])}u), "
        f"dev_holdout={len(dev_holdout_sids)} ({len(dev_holdout_users)}u, UNTOUCHED), "
        f"test={len(sids_by_rs['test'])} ({len(users_by_rs['test'])}u)"
    )

    # 3. Load ONLY permitted sessions (train, dev5000, test) using strict benchmark-audit feature whitelist!
    # Never read ground-truth evaluation columns (cls, trap, n_positives_in_memory, n_old_in_candidates)
    # into feature extraction or training; read cls/trap ONLY for dev5000 & test post-hoc slice reporting.
    log_fn("[instacart-data] 2/6 Loading permitted sessions (strict feature whitelist) & purchase labels...")
    sess_schema_names = set(pq.read_schema(assert_not_banned_file(data_dir / "sessions.parquet")).names)
    sess_whitelist_cols = [
        c
        for c in (
            "session_id",
            "user_key",
            "time_index",
            "query",
            "department",
            "candidates",
            "purchased",
            "part",
            "release_split",
        )
        if c in sess_schema_names
    ]
    sess_tbl = pq.read_table(
        assert_not_banned_file(data_dir / "sessions.parquet"),
        columns=sess_whitelist_cols,
        filters=[("release_split", "in", ["train", "dev5000", "test"])],
    )
    eval_slice_tbl = pq.read_table(
        assert_not_banned_file(data_dir / "sessions.parquet"),
        columns=["session_id", "release_split", "cls", "trap"],
        filters=[("release_split", "in", ["dev5000", "test"])],
    )
    eval_only_slice_by_sid: dict[int, tuple[str, bool]] = {}
    for sid_e, rs_e, cls_e, trap_e in zip(
        eval_slice_tbl["session_id"].to_pylist(),
        eval_slice_tbl["release_split"].to_pylist(),
        eval_slice_tbl["cls"].to_pylist(),
        eval_slice_tbl["trap"].to_pylist(),
    ):
        assert str(rs_e) in ("dev5000", "test")
        assert str(cls_e) in SIX_CLASSES, f"Unexpected eval cls={cls_e!r} on session {sid_e}"
        eval_only_slice_by_sid[int(sid_e)] = (str(cls_e), bool(trap_e))
    del eval_slice_tbl

    lab_tbl = pq.read_table(
        assert_not_banned_file(data_dir / "labels.parquet"),
        columns=["session_id", "release_split", "row_type", "purchase_item_key"],
        filters=[("release_split", "in", ["train", "dev5000", "test"]), ("row_type", "=", "purchase")],
    )
    lab_pos_by_sid: dict[int, set[int]] = collections.defaultdict(set)
    lab_first_pos_by_sid: dict[int, int] = {}
    for sid_v, rs_v, pik_v in zip(
        lab_tbl["session_id"].to_pylist(),
        lab_tbl["release_split"].to_pylist(),
        lab_tbl["purchase_item_key"].to_pylist(),
    ):
        sid_i = int(sid_v)
        pik_i = int(pik_v)
        assert sid_i not in dev_holdout_sids and str(rs_v) != "dev_holdout"
        if sid_i not in lab_first_pos_by_sid:
            lab_first_pos_by_sid[sid_i] = pik_i
        lab_pos_by_sid[sid_i].add(pik_i)
    del lab_tbl

    # Store session tuples keyed by sid (zero cls/trap/n_positives_in_memory/n_old_in_candidates fields!)
    ses_by_sid: dict[int, dict[str, Any]] = {}
    user_min_target_ti: dict[str, int] = {}
    unique_q_strings: dict[str, int] = {"": 0}
    train_query_strings: list[str] = []
    train_cand_raw_iks: set[int] = set()

    for sid_v, uk_v, ti_v, q_v, cands_v, purch_v, part_v, rs_v in zip(
        sess_tbl["session_id"].to_pylist(),
        sess_tbl["user_key"].to_pylist(),
        sess_tbl["time_index"].to_pylist(),
        sess_tbl["query"].to_pylist(),
        sess_tbl["candidates"].to_pylist(),
        sess_tbl["purchased"].to_pylist(),
        sess_tbl["part"].to_pylist(),
        sess_tbl["release_split"].to_pylist(),
    ):
        sid_i = int(sid_v)
        uk_s = str(uk_v)
        rs_s = str(rs_v)
        assert sid_i not in dev_holdout_sids and uk_s not in dev_holdout_users and rs_s != "dev_holdout"

        ti_i = int(ti_v)
        q_s = " ".join((q_v or "").split())
        cands_l = [int(x) for x in cands_v]
        purch_l = [int(x) for x in purch_v]
        pos_set = set(purch_l)
        assert pos_set and pos_set == lab_pos_by_sid[sid_i], f"Label mismatch on session {sid_i}"
        first_pos_ik = purch_l[0]
        assert first_pos_ik == lab_first_pos_by_sid[sid_i], (
            f"first_pos mismatch between sessions.purchased[0] ({first_pos_ik}) "
            f"and labels.parquet ({lab_first_pos_by_sid[sid_i]}) on session {sid_i}"
        )
        assert pos_set.issubset(set(cands_l)), f"Positive item missing from candidates in session {sid_i}"
        if strict_v1_counts and "candidate_pool_size" in bench_cfg:
            exp_k = int(bench_cfg["candidate_pool_size"])
            assert len(cands_l) == exp_k and len(set(cands_l)) == exp_k, (
                f"Expected {exp_k} distinct cands on {sid_i}, got {len(cands_l)}"
            )
        else:
            assert len(cands_l) == len(set(cands_l)) and len(cands_l) >= 2, f"Duplicate/empty cands on {sid_i}"

        if q_s and q_s not in unique_q_strings:
            unique_q_strings[q_s] = len(unique_q_strings)
        if rs_s == "train":
            if q_s:
                train_query_strings.append(q_s)
            train_cand_raw_iks.update(cands_l)

        prev_min = user_min_target_ti.get(uk_s)
        if prev_min is None or ti_i < prev_min:
            user_min_target_ti[uk_s] = ti_i

        ses_by_sid[sid_i] = {
            "sid": sid_i,
            "user_key": uk_s,
            "order_id": -1,
            "time_index": ti_i,
            "query": q_s,
            "cands": cands_l,
            "first_pos": first_pos_ik,
            "pos_list": purch_l,
            "pos_set": pos_set,
            "part": str(part_v),
            "release_split": rs_s,
        }
    del sess_tbl, lab_pos_by_sid, lab_first_pos_by_sid

    sel_tr = sorted(sids_by_rs["train"])
    sel_dv = sorted(sids_by_rs["dev5000"])
    sel_te = sorted(sids_by_rs["test"])

    # 4. Load items.parquet (NEVER using product_key clustering; raw stable item_key ONLY!)
    log_fn("[instacart-data] 3/6 Loading items.parquet (raw item_key ONLY, title=product_name ONLY) & train_prior_pop.parquet...")
    item_schema_names = set(pq.read_schema(assert_not_banned_file(data_dir / "items.parquet")).names)
    item_read_cols = [c for c in ("item_key", "title", "category_key", "category_l1", "brand_name") if c in item_schema_names]
    items_tbl = pq.read_table(assert_not_banned_file(data_dir / "items.parquet"), columns=item_read_cols)
    item_cols = set(items_tbl.column_names)
    raw_iks = items_tbl["item_key"].to_pylist()
    raw_titles = items_tbl["title"].to_pylist()
    raw_cats = items_tbl["category_key"].to_pylist()
    raw_depts = (
        items_tbl["category_l1"].to_pylist()
        if "category_l1" in item_cols
        else [""] * len(raw_iks)
    )
    raw_brands = items_tbl["brand_name"].to_pylist() if "brand_name" in item_cols else [""] * len(raw_iks)
    del items_tbl

    sorted_order = np.argsort(np.array(raw_iks, dtype=np.int64))
    n_items = len(sorted_order)
    if strict_v1_counts:
        assert n_items >= 1_000, f"Unexpectedly small catalog items: {n_items}"

    item_to_local: dict[int, int] = {}
    item_raw_key = np.full(n_items + 1, -1, dtype=np.int64)
    item_prod_key = np.full(n_items + 1, -2, dtype=np.int64)
    item_titles_by_lid: list[str] = [""] * (n_items + 1)
    item_tokens_by_lid: list[list[str]] = [[] for _ in range(n_items + 1)]
    item_cat_str_by_lid: list[str] = [""] * (n_items + 1)
    item_dept_str_by_lid: list[str] = [""] * (n_items + 1)
    item_brand_str_by_lid: list[str] = [""] * (n_items + 1)

    for lid, idx_raw in enumerate(sorted_order.tolist(), start=1):
        ik = int(raw_iks[idx_raw])
        ti_s = " ".join((raw_titles[idx_raw] or "").split())
        ck_s = "" if mask_aisle_category else " ".join((raw_cats[idx_raw] or "").split())
        dp_s = " ".join((raw_depts[idx_raw] or "").split())
        br_s = " ".join((raw_brands[idx_raw] or "").split())

        item_to_local[ik] = lid
        item_raw_key[lid] = ik
        # Hard rule (b): NEVER use clustered product_key; strictly 1:1 raw stable item_key!
        item_prod_key[lid] = ik
        item_titles_by_lid[lid] = ti_s
        item_tokens_by_lid[lid] = tokenize_en(ti_s)
        item_cat_str_by_lid[lid] = ck_s
        item_dept_str_by_lid[lid] = dp_s
        item_brand_str_by_lid[lid] = br_s

    assert np.array_equal(item_prod_key[1:], item_raw_key[1:]), "product_key clustering is strictly banned!"

    pop_tbl = pq.read_table(assert_not_banned_file(data_dir / "train_prior_pop.parquet"))
    train_prior_pop_lid = np.zeros(n_items + 1, dtype=np.float64)
    for ik_v, pop_v in zip(pop_tbl["item_key"].to_pylist(), pop_tbl["train_prior_pop"].to_pylist()):
        lid = item_to_local.get(int(ik_v))
        if lid is not None:
            train_prior_pop_lid[lid] = float(pop_v)
    del pop_tbl

    # 5. Load user_events.parquet (strictly < N_u prior purchases; excluding dev_holdout users!)
    log_fn("[instacart-data] 4/6 Loading uncapped user_events.parquet & verifying strict < N_u causality...")
    ue_schema_names = set(pq.read_schema(assert_not_banned_file(data_dir / "user_events.parquet")).names)
    ue_cols = ["user_key", "time_index", "part", "type", "item_key"]
    if "order_id" in ue_schema_names:
        ue_cols.append("order_id")
    elif "session_id" in ue_schema_names:
        ue_cols.append("session_id")
    if "add_to_cart_order" in ue_schema_names:
        ue_cols.append("add_to_cart_order")

    ue_tbl = pq.read_table(
        assert_not_banned_file(data_dir / "user_events.parquet"),
        columns=ue_cols,
        filters=[("part", "in", ["train", "dev", "test"])],
    )
    # Immediately purge dev_holdout users in PyArrow C++ kernel before materializing arrays
    keep_mask_pa = pc.is_in(ue_tbl["user_key"], value_set=pa.array(list(permitted_users), type=pa.string()))
    ue_tbl = ue_tbl.filter(keep_mask_pa)

    ue_uk = ue_tbl["user_key"].to_numpy(zero_copy_only=False)
    ue_ti = ue_tbl["time_index"].to_numpy(zero_copy_only=False).astype(np.int64)
    ue_ik = ue_tbl["item_key"].to_numpy(zero_copy_only=False).astype(np.int64)
    if "order_id" in ue_cols:
        ue_oid = ue_tbl["order_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    elif "session_id" in ue_cols:
        ue_oid = ue_tbl["session_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    else:
        ue_oid = np.full(len(ue_ti), -2, dtype=np.int64)
    if "add_to_cart_order" in ue_cols:
        ue_cart = ue_tbl["add_to_cart_order"].to_numpy(zero_copy_only=False).astype(np.int32)
    else:
        ue_cart = np.ones(len(ue_ti), dtype=np.int32)
    del ue_tbl

    # Group contiguous user slices (or sort by user_key, time_index, add_to_cart_order if unsorted)
    n_ue = len(ue_ti)
    if n_ue > 1:
        # Check if already grouped & sorted by (user_key, time_index, add_to_cart_order)
        is_sorted_ti = bool(np.all((ue_uk[:-1] != ue_uk[1:]) | (ue_ti[:-1] <= ue_ti[1:])))
        if not is_sorted_ti:
            order_ue = np.lexsort((ue_cart, ue_ti, ue_uk.astype(str)))
            ue_uk = ue_uk[order_ue]
            ue_ti = ue_ti[order_ue]
            ue_ik = ue_ik[order_ue]
            ue_oid = ue_oid[order_ue]
            ue_cart = ue_cart[order_ue]

    # Map raw item_keys to local 1..n_items densely via lookup array when max_ik is compact
    max_raw_ik = int(item_raw_key[1:].max()) if n_items > 0 else 0
    min_raw_ik = int(item_raw_key[1:].min()) if n_items > 0 else 0
    if min_raw_ik >= 0 and max_raw_ik <= max(200_000, 4 * n_items):
        raw_to_lid_arr = np.zeros(max_raw_ik + 1, dtype=np.int32)
        for lid in range(1, n_items + 1):
            raw_to_lid_arr[int(item_raw_key[lid])] = lid
        ue_lid = raw_to_lid_arr[ue_ik]
    else:
        ue_lid = np.array([item_to_local[int(x)] for x in ue_ik], dtype=np.int32)
    assert bool(np.all(ue_lid > 0)), "Unknown item_key encountered in user_events.parquet"

    # Build per-user slice boundaries `(start, end)` into `ue_*` arrays & enforce strict `< N_u` causality!
    user_ue_bounds: dict[str, tuple[int, int]] = {}
    if n_ue > 0:
        change_idx = np.flatnonzero(ue_uk[:-1] != ue_uk[1:]) + 1
        starts = np.concatenate(([0], change_idx))
        ends = np.concatenate((change_idx, [n_ue]))
        for s_i, e_i in zip(starts.tolist(), ends.tolist()):
            uk_s = str(ue_uk[s_i])
            assert uk_s not in dev_holdout_users, f"dev_holdout user {uk_s} leaked into user_events!"
            if uk_s in user_ue_bounds:
                # Non-contiguous user blocks in synthetic test fixture -> sort once globally
                order_ue = np.lexsort((ue_cart, ue_ti, ue_uk.astype(str)))
                ue_uk = ue_uk[order_ue]
                ue_ti = ue_ti[order_ue]
                ue_ik = ue_ik[order_ue]
                ue_lid = ue_lid[order_ue]
                ue_oid = ue_oid[order_ue]
                ue_cart = ue_cart[order_ue]
                user_ue_bounds.clear()
                change_idx2 = np.flatnonzero(ue_uk[:-1] != ue_uk[1:]) + 1
                starts2 = np.concatenate(([0], change_idx2))
                ends2 = np.concatenate((change_idx2, [n_ue]))
                for s2, e2 in zip(starts2.tolist(), ends2.tolist()):
                    user_ue_bounds[str(ue_uk[s2])] = (s2, e2)
                break
            user_ue_bounds[uk_s] = (s_i, e_i)

    # Hard causal assertion across ALL permitted users: every prior event has time_index < target N_u
    for uk_s, (s_i, e_i) in user_ue_bounds.items():
        min_target_t = user_min_target_ti[uk_s]
        max_ev_t = int(ue_ti[e_i - 1])
        if max_ev_t >= min_target_t:
            raise AssertionError(
                f"Causal violation for user {uk_s}: max prior event time_index={max_ev_t} >= target N_u={min_target_t}"
            )

    # 6. Fit strictly `< N_u` train-only vocabularies, priors, BM25 IDF, and SVD-PPMI 128-dim Word2Vec
    log_fn("[instacart-data] 5/6 Fitting strictly < N_u train-only vocabularies, SVD-PPMI w2v, & priors...")
    tr_slice_masks = np.zeros(n_ue, dtype=np.bool_)
    tr_user_idx_arr = np.full(n_ue, -1, dtype=np.int32)
    n_train_users_with_ue = 0
    tr_user_order_counts: list[int] = []
    train_baskets_lids: list[np.ndarray] = []

    # Sample up to ~200k evenly-strided train prior baskets for SVD-PPMI basket word co-occurrence
    tr_users_sorted = sorted(u for u in train_users if u in user_ue_bounds)
    basket_user_stride = max(1, len(tr_users_sorted) // 25_000)

    for u_seq_i, uk_s in enumerate(tr_users_sorted):
        s_i, e_i = user_ue_bounds[uk_s]
        tr_slice_masks[s_i:e_i] = True
        tr_user_idx_arr[s_i:e_i] = n_train_users_with_ue
        u_tis = ue_ti[s_i:e_i]
        # Number of distinct prior orders for this train user (< N_u)
        n_u_ord = 1 + int(np.count_nonzero(u_tis[1:] != u_tis[:-1])) if (e_i > s_i) else 0
        tr_user_order_counts.append(n_u_ord)
        n_train_users_with_ue += 1

        if (u_seq_i % basket_user_stride == 0) and (e_i > s_i):
            u_lids = ue_lid[s_i:e_i]
            ord_breaks = np.flatnonzero(u_tis[1:] != u_tis[:-1]) + 1
            b_starts = np.concatenate(([0], ord_breaks))
            b_ends = np.concatenate((ord_breaks, [len(u_tis)]))
            for bs, be in zip(b_starts.tolist(), b_ends.tolist()):
                if be - bs >= 2:
                    train_baskets_lids.append(u_lids[bs:be])

    tr_lids = ue_lid[tr_slice_masks]
    tr_uids = tr_user_idx_arr[tr_slice_masks]
    tr_tis = ue_ti[tr_slice_masks]
    tr_carts = ue_cart[tr_slice_masks]
    tr_u_n_orders = np.array(tr_user_order_counts, dtype=np.float64)

    i_pur_ue = np.bincount(tr_lids, minlength=n_items + 1).astype(np.float64)
    # Train-seen item mask strictly from `< N_u` train-user prior purchases
    train_seen_lid_mask = (train_prior_pop_lid > 0) | (i_pur_ue > 0)

    # Fit category (aisle), brand, and department (mapped into seller_emb slot) vocabs ONLY on `< N_u` train-seen items
    cat_set_tr = sorted({item_cat_str_by_lid[lid] for lid in range(1, n_items + 1) if train_seen_lid_mask[lid] and item_cat_str_by_lid[lid]})
    dept_set_tr = sorted({item_dept_str_by_lid[lid] for lid in range(1, n_items + 1) if train_seen_lid_mask[lid] and item_dept_str_by_lid[lid]})
    brand_set_tr = sorted({item_brand_str_by_lid[lid] for lid in range(1, n_items + 1) if train_seen_lid_mask[lid] and item_brand_str_by_lid[lid]})

    cat_to_id = {c: idx for idx, c in enumerate(cat_set_tr, start=2)}      # 0=PAD, 1=UNK
    dept_to_id = {d: idx for idx, d in enumerate(dept_set_tr, start=2)}    # 0=PAD, 1=UNK (stored in seller_id slot)
    brand_to_id = {b: idx for idx, b in enumerate(brand_set_tr, start=3)}  # 0=PAD, 1=UNK, 2=NULL

    item_cat_id = np.zeros(n_items + 1, dtype=np.int32)
    item_brand_id = np.zeros(n_items + 1, dtype=np.int32)
    item_seller_id = np.zeros(n_items + 1, dtype=np.int32)  # encodes department (category_l1) on Instacart
    for lid in range(1, n_items + 1):
        ck_s = item_cat_str_by_lid[lid]
        dp_s = item_dept_str_by_lid[lid]
        br_s = item_brand_str_by_lid[lid]
        item_cat_id[lid] = cat_to_id.get(ck_s, 1) if ck_s else 1
        item_seller_id[lid] = dept_to_id.get(dp_s, 1) if dp_s else 1
        item_brand_id[lid] = brand_to_id.get(br_s, 1) if br_s else 2

    # Fit 128-dim SVD-PPMI Word2Vec strictly on `< N_u` train data (`title = product_name` ONLY)
    min_wf = 2 if strict_v1_counts else 1
    item_w2v, query_w2v_bank, w2v_vocab_size = _fit_train_svd_ppmi_w2v(
        item_tokens_by_lid=item_tokens_by_lid,
        train_seen_lid_mask=train_seen_lid_mask,
        item_train_pop_by_lid=train_prior_pop_lid,
        train_query_strings=train_query_strings,
        train_baskets_lids=train_baskets_lids,
        all_query_strings=unique_q_strings,
        w2v_dim=w2v_dim,
        min_word_freq=min_wf,
        seed=INSTACART_SEED,
    )
    del train_baskets_lids, train_query_strings

    # Precompute unit-norm float32 views & [N_queries, N_items+1] w2v similarity tables
    item_w2v_f32 = item_w2v.astype(np.float32)
    item_w2v_unit = item_w2v_f32 / np.maximum(np.linalg.norm(item_w2v_f32, axis=1, keepdims=True), 1e-6)
    q_w2v_f32 = query_w2v_bank.astype(np.float32)
    q_w2v_unit = q_w2v_f32 / np.maximum(np.linalg.norm(q_w2v_f32, axis=1, keepdims=True), 1e-6)

    cos_qc_table = q_w2v_unit @ item_w2v_unit.T            # [N_q, N_items+1] float32
    dot_qc_table = (q_w2v_f32 @ item_w2v_f32.T) / 10.0     # [N_q, N_items+1] float32
    del item_w2v_f32, q_w2v_f32, q_w2v_unit

    # Hard rule (c): Fit BM25 DF/IDF/avgdl STRICTLY on `< N_u` train-seen items ONLY
    # (zero corpus scanning over dev5000, dev_holdout, test, or unseen-in-train items!).
    cat_tf: list[dict[str, int]] = [{} for _ in range(n_items + 1)]
    cat_dl = np.zeros(n_items + 1, dtype=np.float64)
    tr_df: dict[str, int] = {}
    n_tr_docs = 0
    tr_dl_sum = 0.0

    for lid in range(1, n_items + 1):
        toks = item_tokens_by_lid[lid]
        cat_dl[lid] = float(len(toks))
        tf: dict[str, int] = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        cat_tf[lid] = tf
        if bool(train_seen_lid_mask[lid]):
            n_tr_docs += 1
            tr_dl_sum += float(len(toks))
            for w in tf:
                tr_df[w] = tr_df.get(w, 0) + 1

    tr_avgdl = max(1e-6, tr_dl_sum / float(max(1, n_tr_docs)))
    n_tr_safe = max(1, n_tr_docs)
    tr_idf = {w: math.log(1.0 + (n_tr_safe - df + 0.5) / (df + 0.5)) for w, df in tr_df.items()}

    # Build inverted index word -> (lids_np, tfs_np) ONLY for words in train-only `tr_idf`
    inv_lids: dict[str, list[int]] = collections.defaultdict(list)
    inv_tfs: dict[str, list[float]] = collections.defaultdict(list)
    for lid in range(1, n_items + 1):
        for w, f_val in cat_tf[lid].items():
            if w in tr_idf:
                inv_lids[w].append(lid)
                inv_tfs[w].append(float(f_val))
    inv_np = {
        w: (np.array(inv_lids[w], dtype=np.int32), np.array(inv_tfs[w], dtype=np.float32))
        for w in inv_lids
    }
    del inv_lids, inv_tfs, cat_tf

    n_q_bank = len(unique_q_strings)
    tr_bm25_table = np.zeros((n_q_bank, n_items + 1), dtype=np.float32)
    cat_dl_f32 = cat_dl.astype(np.float32)

    for qs, q_bid in unique_q_strings.items():
        if not qs:
            continue
        for qt in tokenize_en(qs):
            pair = inv_np.get(qt)
            if pair is None:
                continue
            lids_w, f_w = pair
            dl_w = cat_dl_f32[lids_w]
            denom_tr = f_w + BM25_K1 * (1.0 - BM25_B + BM25_B * dl_w / float(tr_avgdl))
            tr_bm25_table[q_bid, lids_w] += float(tr_idf.get(qt, 0.0)) * (f_w * (BM25_K1 + 1.0)) / denom_tr
    del inv_np

    # Precompute static `< N_u` train-only item & query-item prior tables (skipped when pure_sequence=True)
    item_static_priors = np.zeros((n_items + 1, 10), dtype=np.float32)  # maps to priors[:, 4..13]
    qi_static_priors = np.zeros((n_q_bank, n_items + 1, 5), dtype=np.float32)  # maps to priors[:, 14..18]

    if not pure_sequence and len(tr_lids) > 0:
        # Distinct `< N_u` train buyers & buyer order-opportunity counts per item
        packed_ui = (tr_uids.astype(np.int64) << 20) | tr_lids.astype(np.int64)
        uniq_ui = np.unique(packed_ui)
        uniq_u = (uniq_ui >> 20).astype(np.int32)
        uniq_l = (uniq_ui & ((1 << 20) - 1)).astype(np.int32)
        del packed_ui, uniq_ui

        i_buyers = np.bincount(uniq_l, minlength=n_items + 1).astype(np.float64)
        i_user_opp = np.bincount(uniq_l, weights=tr_u_n_orders[uniq_u], minlength=n_items + 1).astype(np.float64)
        del uniq_u, uniq_l

        i_rep_pur = np.maximum(0.0, i_pur_ue - i_buyers)
        i_cart_sum = np.bincount(tr_lids, weights=tr_carts.astype(np.float64), minlength=n_items + 1)
        mean_cart_pos = (i_cart_sum + 8.0) / (i_pur_ue + 1.0)

        c_pur = np.bincount(item_cat_id[1:], weights=train_prior_pop_lid[1:], minlength=len(cat_to_id) + 3)
        d_pur = np.bincount(item_seller_id[1:], weights=train_prior_pop_lid[1:], minlength=len(dept_to_id) + 3)

        c_pur_per_item = c_pur[item_cat_id]
        d_pur_per_item = d_pur[item_seller_id]
        n_tr_u_f = float(max(1, n_train_users_with_ue))

        item_static_priors[:, 0] = np.log1p(train_prior_pop_lid) / 10.0
        item_static_priors[:, 1] = np.log1p(i_buyers) / 10.0
        item_static_priors[:, 2] = np.log1p(i_rep_pur) / 10.0
        item_static_priors[:, 3] = ((i_buyers + 1.0) / (n_tr_u_f + 20.0)) * 10.0
        item_static_priors[:, 4] = (i_rep_pur + 1.0) / (i_pur_ue + 10.0)
        item_static_priors[:, 5] = ((i_pur_ue + 1.0) / (i_user_opp + 20.0)) * 5.0
        item_static_priors[:, 6] = 1.0 / (1.0 + mean_cart_pos / 10.0)
        item_static_priors[:, 7] = np.log1p(c_pur_per_item) / 13.0
        item_static_priors[:, 8] = ((train_prior_pop_lid + 0.5) / (c_pur_per_item + 50.0)) * 25.0
        item_static_priors[:, 9] = ((train_prior_pop_lid + 0.5) / (d_pur_per_item + 100.0)) * 50.0
        item_static_priors[0] = 0.0

        # Strictly `< N_u` train-user basket `(query_lexical_anchor, item)` co-occurrence
        # Uses ONLY `items.title` (`product_name` ONLY) lexical matches (`tr_bm25_table[q_bid] > 0`)
        # across `< N_u` train prior orders (`user_events`, `part == "train"`): zero hidden aisle labels!
        ord_change = np.empty(len(tr_lids), dtype=np.bool_)
        ord_change[0] = True
        if len(tr_lids) > 1:
            ord_change[1:] = (tr_uids[1:] != tr_uids[:-1]) | (tr_tis[1:] != tr_tis[:-1])
        tr_ord_idx = np.cumsum(ord_change) - 1
        n_tr_orders = int(tr_ord_idx[-1]) + 1

        inv_pur_denom = 1.0 / (i_pur_ue + 10.0)
        for q_bid in range(1, n_q_bank):
            lex_match_mask = tr_bm25_table[q_bid] > 0.0
            if not bool(np.any(lex_match_mask)):
                continue
            ev_is_lex = lex_match_mask[tr_lids]
            if not bool(np.any(ev_is_lex)):
                continue
            ord_q_cnt = np.bincount(tr_ord_idx[ev_is_lex], minlength=n_tr_orders)
            n_q_ord = float(np.count_nonzero(ord_q_cnt))

            q_cnt_on_ev = ord_q_cnt[tr_ord_idx]
            m_ge1 = q_cnt_on_ev >= 1
            cooc_ge1 = np.bincount(tr_lids[m_ge1], minlength=n_items + 1).astype(np.float64)
            m_ge2 = q_cnt_on_ev >= 2
            cooc_ge2 = np.bincount(tr_lids[m_ge2], minlength=n_items + 1).astype(np.float64)

            other_cooc = np.where(lex_match_mask, cooc_ge2, cooc_ge1)

            qi_static_priors[q_bid, :, 0] = (np.log1p(cooc_ge1) / 10.0).astype(np.float32)
            qi_static_priors[q_bid, :, 1] = (np.log1p(other_cooc) / 10.0).astype(np.float32)
            qi_static_priors[q_bid, :, 2] = (((cooc_ge1 + 0.5) / (n_q_ord + 20.0)) * 10.0).astype(np.float32)
            qi_static_priors[q_bid, :, 3] = ((cooc_ge1 + 0.5) * inv_pur_denom).astype(np.float32)
            qi_static_priors[q_bid, :, 4] = ((other_cooc + 0.5) * inv_pur_denom).astype(np.float32)
            qi_static_priors[q_bid, 0, :] = 0.0

    del tr_lids, tr_uids, tr_tis, tr_carts, tr_slice_masks, tr_user_idx_arr
    gc.collect()

    # 7. Pack CSR feature splits for train, dev5000, and test (with cached per-user < T summary)
    log_fn("[instacart-data] 6/6 Packing CSR tensors & verifying Step-0 baseline anchors...")
    want_priors = not pure_sequence

    # Cache uncapped `< T` user summary keyed by `(user_key, T)` since each user has `<= 2` sessions at `T = N_u`
    user_prefix_cache: dict[tuple[str, int], dict[str, Any]] = {}

    def _get_user_prefix_stats(uk_s: str, target_ti: int, target_oid: int, sid_i: int) -> dict[str, Any]:
        key = (uk_s, target_ti)
        cached = user_prefix_cache.get(key)
        if cached is not None:
            # Re-verify strict causal invariant on this session_id & order_id
            for ev_t, ev_oid, _, _, _, _ in cached["recent_events"]:
                if ev_t >= target_ti or (target_oid >= 0 and ev_oid == target_oid):
                    raise AssertionError(f"Causal violation on session {sid_i}: ev_t={ev_t}, T={target_ti}")
            return cached

        bounds = user_ue_bounds.get(uk_s)
        if bounds is None:
            empty_res = {
                "m_u_raw": set(),
                "u_item_cnt": {},
                "u_item_last_ti": {},
                "u_cat_cnt": {},
                "u_dept_cnt": {},
                "n_u_orders": 0,
                "n_u_items": 0,
                "recent_events": [],
                "h_lids": np.zeros(0, dtype=np.int32),
                "h_types": np.zeros(0, dtype=np.uint8),
                "h_recs": np.zeros(0, dtype=np.float16),
                "h_cat_set": set(),
                "h_item_raw_set": set(),
                "h_prod_set": set(),
                "prod_min_rec": {},
                "prod_cnt_in_H": {},
                "bought_recent_lids": np.zeros(0, dtype=np.int32),
            }
            user_prefix_cache[key] = empty_res
            return empty_res

        s_i, e_i = bounds
        u_tis = ue_ti[s_i:e_i]
        # Strict `< target_ti` cutoff via binary search
        cut_rel = int(np.searchsorted(u_tis, target_ti, side="left"))
        cut_abs = s_i + cut_rel

        p_tis = ue_ti[s_i:cut_abs]
        p_oids = ue_oid[s_i:cut_abs]
        p_iks = ue_ik[s_i:cut_abs]
        p_lids = ue_lid[s_i:cut_abs]

        if len(p_tis) > 0:
            assert int(p_tis[-1]) < target_ti
            if target_oid >= 0:
                assert not bool(np.any(p_oids == target_oid))

        u_item_cnt: dict[int, int] = {}
        u_item_last_ti: dict[int, int] = {}
        u_cat_cnt: dict[int, int] = {}
        u_dept_cnt: dict[int, int] = {}
        for ik_v, lid_v, ti_v in zip(p_iks.tolist(), p_lids.tolist(), p_tis.tolist()):
            u_item_cnt[ik_v] = u_item_cnt.get(ik_v, 0) + 1
            u_item_last_ti[ik_v] = ti_v
            cid_v = int(item_cat_id[lid_v])
            did_v = int(item_seller_id[lid_v])
            if cid_v > 1:
                u_cat_cnt[cid_v] = u_cat_cnt.get(cid_v, 0) + 1
            if did_v > 1:
                u_dept_cnt[did_v] = u_dept_cnt.get(did_v, 0) + 1

        n_u_items = len(p_tis)
        n_u_orders = (1 + int(np.count_nonzero(p_tis[1:] != p_tis[:-1]))) if n_u_items > 0 else 0

        # Chronological last L = history_limit prior purchases
        h_start = max(s_i, cut_abs - history_limit)
        r_tis = ue_ti[h_start:cut_abs]
        r_oids = ue_oid[h_start:cut_abs]
        r_iks = ue_ik[h_start:cut_abs]
        r_lids = ue_lid[h_start:cut_abs]
        n_h = len(r_tis)

        # Build event tuples & run shared hard causal guard (ev_time < T, chronological order)
        # Note: pass synthetic distinct sid_ev (-10 - order_id) so order_id never collides with integer session_id
        recent_events = [
            (int(et), -10 - int(eoid), 2, int(eik), int(item_prod_key[elid]), "")
            for et, eoid, eik, elid in zip(r_tis.tolist(), r_oids.tolist(), r_iks.tolist(), r_lids.tolist())
        ]
        assert_strict_causal_history(sid_i, target_ti, recent_events)

        h_lids = r_lids.astype(np.int32, copy=True)
        h_types = np.full(n_h, 2, dtype=np.uint8)  # 2 = purchase
        rec_f32 = np.log1p(np.maximum(0, target_ti - r_tis).astype(np.float32)) / 5.0
        h_recs = rec_f32.astype(np.float16)

        h_cat_set: set[int] = set()
        h_item_raw_set: set[int] = set()
        h_prod_set: set[int] = set()
        prod_min_rec: dict[int, float] = {}
        prod_cnt_in_H: dict[int, int] = {}

        for elid, eik, r_val in zip(h_lids.tolist(), r_iks.tolist(), rec_f32.tolist()):
            pk_v = int(item_prod_key[elid])
            h_item_raw_set.add(int(eik))
            h_prod_set.add(pk_v)
            prod_cnt_in_H[pk_v] = prod_cnt_in_H.get(pk_v, 0) + 1
            prev_mr = prod_min_rec.get(pk_v)
            if prev_mr is None or r_val < prev_mr:
                prod_min_rec[pk_v] = r_val
            cid_v = int(item_cat_id[elid])
            if cid_v > 1:
                h_cat_set.add(cid_v)

        bought_recent_lids = h_lids[-25:].copy() if n_h > 0 else np.zeros(0, dtype=np.int32)

        res = {
            "m_u_raw": set(u_item_cnt.keys()),
            "u_item_cnt": u_item_cnt,
            "u_item_last_ti": u_item_last_ti,
            "u_cat_cnt": u_cat_cnt,
            "u_dept_cnt": u_dept_cnt,
            "n_u_orders": n_u_orders,
            "n_u_items": n_u_items,
            "recent_events": recent_events,
            "h_lids": h_lids,
            "h_types": h_types,
            "h_recs": h_recs,
            "h_cat_set": h_cat_set,
            "h_item_raw_set": h_item_raw_set,
            "h_prod_set": h_prod_set,
            "prod_min_rec": prod_min_rec,
            "prod_cnt_in_H": prod_cnt_in_H,
            "bought_recent_lids": bought_recent_lids,
        }
        user_prefix_cache[key] = res
        return res

    def _pack_instacart_split(
        split_name: str,
        ordered_sids: list[int],
        compute_ref_baselines: bool,
    ) -> tuple[PackedSplit, InstacartSplitMeta]:
        n_s = len(ordered_sids)
        sids_arr = np.empty(n_s, dtype=np.int64)
        users_out: list[str] = []
        cls_out: list[str] = []
        trap_arr = np.empty(n_s, dtype=np.bool_)
        mp_rk_arr = np.ones(n_s, dtype=np.int32)
        mp_rr_arr = np.ones(n_s, dtype=np.float64)
        q_bidx_arr = np.empty(n_s, dtype=np.int32)
        pool_gate_mat = np.zeros((n_s, POOL_GATE_DIM), dtype=np.float32)

        parts_out: list[str] = []
        rsplits_out: list[str] = []
        ti_arr = np.empty(n_s, dtype=np.int64)
        in_mem_arr = np.empty(n_s, dtype=np.bool_)
        first_pos_arr = np.empty(n_s, dtype=np.int64)

        h_indptr = np.zeros(n_s + 1, dtype=np.int64)
        c_indptr = np.zeros(n_s + 1, dtype=np.int64)

        h_lids_chunks: list[np.ndarray] = []
        h_types_chunks: list[np.ndarray] = []
        h_recs_chunks: list[np.ndarray] = []

        # Pre-size candidate flat buffers directly (exact K=50 on v1, dynamic fallback on synthetic tests)
        tot_cands = sum(len(ses_by_sid[sid]["cands"]) for sid in ordered_sids)
        cand_local_flat = np.empty(tot_cands, dtype=np.int32)
        cand_raw_flat = np.empty(tot_cands, dtype=np.int64)
        cand_priors_flat = np.zeros((tot_cands, PRIOR_DIM), dtype=np.float16)
        cand_base_flat = np.zeros(tot_cands, dtype=np.float16)
        cand_pos_flat = np.empty(tot_cands, dtype=np.bool_)

        ref_mats: dict[str, np.ndarray] = {}
        if compute_ref_baselines:
            ref_mats = {
                "mem_cnt_pop": np.zeros((n_s, len(METRIC_SHORT_KEYS)), dtype=np.float64),
                "mem_pop": np.zeros((n_s, len(METRIC_SHORT_KEYS)), dtype=np.float64),
                "pop": np.zeros((n_s, len(METRIC_SHORT_KEYS)), dtype=np.float64),
                "bm25": np.zeros((n_s, len(METRIC_SHORT_KEYS)), dtype=np.float64),
            }

        c_cursor = 0
        h_cursor = 0

        for idx_s, sid in enumerate(ordered_sids):
            meta = ses_by_sid[sid]
            uk_s = meta["user_key"]
            ti_i = meta["time_index"]
            oid_i = meta["order_id"]
            q_s = meta["query"]
            cands = meta["cands"]  # Deterministically SHA-256 shuffled in english_bench/build/v2
            first_pos_ik = int(meta["first_pos"])
            pos_set = meta["pos_set"]
            first_pos_singleton = {first_pos_ik}
            n_c = len(cands)
            q_bid = unique_q_strings.get(q_s, 0)

            ust = _get_user_prefix_stats(uk_s, ti_i, oid_i, sid)
            m_u_raw = ust["m_u_raw"]
            u_icnt_ref = ust["u_item_cnt"]

            # Post-hoc evaluation slice tags populated ONLY on dev5000 & test (never on train!)
            if compute_ref_baselines:
                ev_cls, ev_trap = eval_only_slice_by_sid[sid]
                n_pos_in_m = sum(1 for g in pos_set if g in m_u_raw)
                n_old_in_c = sum(1 for c in cands if c in m_u_raw)
                expected_trap = bool(len(m_u_raw) > 0 and (n_pos_in_m == 0) and (n_old_in_c > 0))
                assert ev_trap == expected_trap, (
                    f"TRAP mismatch on session {sid}: parquet={ev_trap} vs <N_u M_u={expected_trap}"
                )
            else:
                ev_cls = ""
                ev_trap = False

            c_lids = np.array([item_to_local[c] for c in cands], dtype=np.int32)
            pos_mask = np.array([c in pos_set for c in cands], dtype=np.bool_)

            sids_arr[idx_s] = sid
            users_out.append(uk_s)
            cls_out.append(ev_cls)
            trap_arr[idx_s] = ev_trap
            q_bidx_arr[idx_s] = q_bid
            parts_out.append(meta["part"])
            rsplits_out.append(meta["release_split"])
            ti_arr[idx_s] = ti_i
            in_mem_arr[idx_s] = bool(len(m_u_raw) > 0)
            first_pos_arr[idx_s] = first_pos_ik

            h_l = ust["h_lids"]
            n_h = len(h_l)
            if n_h > 0:
                h_lids_chunks.append(h_l)
                h_types_chunks.append(ust["h_types"])
                h_recs_chunks.append(ust["h_recs"])
            h_cursor += n_h
            h_indptr[idx_s + 1] = h_cursor

            c_next = c_cursor + n_c
            cand_local_flat[c_cursor:c_next] = c_lids
            cand_raw_flat[c_cursor:c_next] = np.array(cands, dtype=np.int64)
            cand_pos_flat[c_cursor:c_next] = pos_mask
            c_indptr[idx_s + 1] = c_next

            if compute_ref_baselines:
                pop_sc = train_prior_pop_lid[c_lids].tolist()
                bm25_tr_sc = tr_bm25_table[q_bid, c_lids].astype(np.float64).tolist()
                mp_sc = [(1e9 if c in m_u_raw else 0.0) + p_v for c, p_v in zip(cands, pop_sc)]
                mcp_sc = [
                    (1e9 * float(u_icnt_ref[c]) if c in m_u_raw else 0.0) + p_v
                    for c, p_v in zip(cands, pop_sc)
                ]

                # Hard rule (a): evaluate reference baselines strictly with single {first_pos_ik} (first_positive_rank)!
                ev_mcp = eval_and_materialize_instacart_session(
                    sid, cands, mcp_sc, first_pos_singleton, materialize=False
                )
                ev_mp = eval_and_materialize_instacart_session(
                    sid, cands, mp_sc, first_pos_singleton, materialize=True
                )
                ev_pop = eval_and_materialize_instacart_session(
                    sid, cands, pop_sc, first_pos_singleton, materialize=False
                )
                ev_bm = eval_and_materialize_instacart_session(
                    sid, cands, bm25_tr_sc, first_pos_singleton, materialize=False
                )

                ref_mats["mem_cnt_pop"][idx_s] = [ev_mcp[mk] for mk in METRIC_SHORT_KEYS]
                ref_mats["mem_pop"][idx_s] = [ev_mp[mk] for mk in METRIC_SHORT_KEYS]
                ref_mats["pop"][idx_s] = [ev_pop[mk] for mk in METRIC_SHORT_KEYS]
                ref_mats["bm25"][idx_s] = [ev_bm[mk] for mk in METRIC_SHORT_KEYS]
                mp_rk_arr[idx_s] = int(ev_mp["first_positive_rank"])
                mp_rr_arr[idx_s] = float(ev_mp["mrr"])

            if want_priors:
                priors = np.zeros((n_c, PRIOR_DIM), dtype=np.float32)
                cos_qc = cos_qc_table[q_bid, c_lids]
                dot_qc = dot_qc_table[q_bid, c_lids]
                bm = tr_bm25_table[q_bid, c_lids]
                bm_z = (bm - float(bm.mean())) / (float(bm.std()) + 1e-6)

                # Deterministic tie-free BM25 rank order within candidate pool
                bm_order = np.argsort(-bm, kind="mergesort")
                bm_rk = np.empty(n_c, dtype=np.float32)
                bm_rk[bm_order] = np.arange(1, n_c + 1, dtype=np.float32)

                sc_base = np.log1p(train_prior_pop_lid[c_lids].astype(np.float32)) - 0.5 * np.log(bm_rk)
                base_prior = sc_base - float(sc_base.mean())
                cand_base_flat[c_cursor:c_next] = base_prior.astype(np.float16)

                priors[:, 0] = cos_qc
                priors[:, 1] = dot_qc
                priors[:, 2] = bm_z
                priors[:, 3] = -np.log(bm_rk) / 3.0
                priors[:, 4:14] = item_static_priors[c_lids]
                priors[:, 14:19] = qi_static_priors[q_bid, c_lids]

                u_icnt = ust["u_item_cnt"]
                u_ilast = ust["u_item_last_ti"]
                u_ccnt = ust["u_cat_cnt"]
                u_dcnt = ust["u_dept_cnt"]
                n_u_ord_f = float(max(1, ust["n_u_orders"]))
                n_u_itm_f = float(max(1, ust["n_u_items"]))
                h_cat_set = ust["h_cat_set"]
                h_item_raw_set = ust["h_item_raw_set"]
                h_prod_set = ust["h_prod_set"]

                b_lids = ust["bought_recent_lids"]
                if len(b_lids) > 0:
                    sim_mat = item_w2v_unit[c_lids] @ item_w2v_unit[b_lids].T
                    max_cos_b = sim_mat.max(axis=1)
                    mean_cos_b = sim_mat.mean(axis=1)
                else:
                    max_cos_b = np.zeros(n_c, dtype=np.float32)
                    mean_cos_b = np.zeros(n_c, dtype=np.float32)

                c_prods = item_prod_key[c_lids]
                c_cats = item_cat_id[c_lids]
                c_depts = item_seller_id[c_lids]
                is_rep_c = np.zeros(n_c, dtype=np.bool_)
                is_exact_c = np.zeros(n_c, dtype=np.bool_)

                for i_c, c_raw in enumerate(cands):
                    pk_v = int(c_prods[i_c])
                    cid_v = int(c_cats[i_c])
                    did_v = int(c_depts[i_c])
                    if c_raw in h_item_raw_set:
                        is_exact_c[i_c] = True
                        is_rep_c[i_c] = True
                    elif pk_v in h_prod_set:
                        is_rep_c[i_c] = True

                    cnt_c = u_icnt.get(c_raw, 0)
                    last_t = u_ilast.get(c_raw)
                    cc_v = u_ccnt.get(cid_v, 0)
                    dc_v = u_dcnt.get(did_v, 0)

                    priors[i_c, 19] = math.log1p(cnt_c) / 4.0 if cnt_c > 0 else 0.0
                    priors[i_c, 20] = float(cnt_c) / n_u_ord_f if cnt_c > 0 else 0.0
                    priors[i_c, 21] = (1.0 / (1.0 + float(ti_i - last_t))) if last_t is not None else 0.0
                    priors[i_c, 22] = math.log1p(cc_v) / 5.0 if cc_v > 0 else 0.0
                    priors[i_c, 23] = float(cc_v) / n_u_itm_f if cc_v > 0 else 0.0
                    priors[i_c, 24] = 1.0 if cc_v > 0 else 0.0
                    priors[i_c, 25] = 1.0 if cid_v in h_cat_set else 0.0
                    priors[i_c, 26] = 1.0 if dc_v > 0 else 0.0
                    priors[i_c, 27] = float(dc_v) / n_u_itm_f if dc_v > 0 else 0.0

                priors[:, 28] = max_cos_b
                priors[:, 29] = mean_cos_b
                _zscore_cols_inplace(priors, (0, 2, 4, 8, 12, 16), 30)
                cand_priors_flat[c_cursor:c_next] = priors.astype(np.float16)

                # 16-dim pool_gate_feats matching KuaiSearch RepeatNet design
                n_rep_c = int(is_rep_c.sum())
                n_ex_c = int(is_exact_c.sum())
                n_nonrep_c = n_c - n_rep_c
                rep_ratio_H = (1.0 - (len(h_prod_set) / float(n_h))) if n_h > 0 else 0.0
                purch_ratio_H = 1.0 if n_h > 0 else 0.0

                if n_rep_c > 0:
                    pmr = ust["prod_min_rec"]
                    pcnt_h = ust["prod_cnt_in_H"]
                    rep_prods = [int(c_prods[i_c]) for i_c in range(n_c) if is_rep_c[i_c]]
                    min_rec_rep = min(pmr.get(pk_v, 1.0) for pk_v in rep_prods)
                    max_cnt_rep = math.log1p(max(pcnt_h.get(pk_v, 1) for pk_v in rep_prods)) / 3.0
                    max_cos_rep = float(cos_qc[is_rep_c].max())
                    max_bm_rep = float(bm_z[is_rep_c].max())
                    has_p_item = 1.0 if n_ex_c > 0 else 0.0
                    has_p_prod = 1.0
                else:
                    min_rec_rep = 1.0
                    max_cnt_rep = 0.0
                    max_cos_rep = 0.0
                    max_bm_rep = 0.0
                    has_p_item = 0.0
                    has_p_prod = 0.0

                max_cos_nonrep = float(cos_qc[~is_rep_c].max()) if n_nonrep_c > 0 else max_cos_rep
                max_bm_nonrep = float(bm_z[~is_rep_c].max()) if n_nonrep_c > 0 else max_bm_rep

                pool_gate_mat[idx_s] = [
                    math.log1p(n_c) / 5.0,
                    math.log1p(n_rep_c) / 3.0,
                    n_rep_c / float(max(1, n_c)),
                    math.log1p(n_ex_c) / 3.0,
                    n_ex_c / float(max(1, n_c)),
                    has_p_item,
                    has_p_prod,
                    math.log1p(n_h) / 4.0,
                    rep_ratio_H,
                    purch_ratio_H,
                    min_rec_rep,
                    max_cnt_rep,
                    max_cos_rep,
                    max_cos_nonrep - max_cos_rep,
                    max_bm_nonrep - max_bm_rep,
                    math.log((n_nonrep_c + 1.0) / (n_rep_c + 1.0)) / 5.0,
                ]

            c_cursor = c_next
            if (idx_s + 1) % 50_000 == 0:
                log_fn(f"[instacart-data]   packed {split_name}: {idx_s + 1:,}/{n_s:,} sessions")

        if h_cursor > 0:
            h_local_item = np.concatenate(h_lids_chunks)
            h_type_id = np.concatenate(h_types_chunks)
            h_recency = np.concatenate(h_recs_chunks)
            h_query_idx = np.zeros(h_cursor, dtype=np.int32)
        else:
            h_local_item = np.zeros(0, dtype=np.int32)
            h_type_id = np.zeros(0, dtype=np.uint8)
            h_recency = np.zeros(0, dtype=np.float16)
            h_query_idx = np.zeros(0, dtype=np.int32)

        packed = PackedSplit(
            name=split_name,
            session_ids=sids_arr,
            user_keys=users_out,
            cls_list=cls_out,
            trap=trap_arr,
            mp_rk=mp_rk_arr,
            mp_rr=mp_rr_arr,
            v7_rr=None,
            query_bank_idx=q_bidx_arr,
            pool_gate_feats=pool_gate_mat,
            hist_indptr=h_indptr,
            hist_local_item=h_local_item,
            hist_query_idx=h_query_idx,
            hist_type_id=h_type_id,
            hist_recency=h_recency,
            cand_indptr=c_indptr,
            cand_local_item=cand_local_flat,
            cand_priors=cand_priors_flat,
            cand_base_prior=cand_base_flat,
            cand_is_pos=cand_pos_flat,
        )
        split_meta = InstacartSplitMeta(
            part=parts_out,
            release_split=rsplits_out,
            time_index=ti_arr,
            in_memory=in_mem_arr,
            first_pos_raw_key=first_pos_arr,
            cand_raw_keys=cand_raw_flat,
            ref_baselines=ref_mats,
        )
        return packed, split_meta

    train_split, _ = _pack_instacart_split("train", sel_tr, compute_ref_baselines=False)
    user_prefix_cache.clear()
    dev_split, dev_meta = _pack_instacart_split("dev5000", sel_dv, compute_ref_baselines=True)
    user_prefix_cache.clear()
    test_split, test_meta = _pack_instacart_split("test", sel_te, compute_ref_baselines=True)
    user_prefix_cache.clear()

    if pure_sequence:
        for sp in (train_split, dev_split, test_split):
            assert float(np.abs(sp.cand_priors).max()) == 0.0
            assert float(np.abs(sp.cand_base_prior).max()) == 0.0
            assert float(np.abs(sp.pool_gate_feats).max()) == 0.0

    # Step-0 baseline anchors under strict `first_positive_rank` + train-only BM25 IDF
    dv_mcp_mrr = round(float(dev_meta.ref_baselines["mem_cnt_pop"][:, 0].mean()), 4)
    dv_mp_mrr = round(float(dev_meta.ref_baselines["mem_pop"][:, 0].mean()), 4)
    dv_pop_mrr = round(float(dev_meta.ref_baselines["pop"][:, 0].mean()), 4)
    dv_bm25_mrr = round(float(dev_meta.ref_baselines["bm25"][:, 0].mean()), 4)
    te_mcp_mrr = round(float(test_meta.ref_baselines["mem_cnt_pop"][:, 0].mean()), 4)
    te_mp_mrr = round(float(test_meta.ref_baselines["mem_pop"][:, 0].mean()), 4)
    te_pop_mrr = round(float(test_meta.ref_baselines["pop"][:, 0].mean()), 4)
    te_bm25_mrr = round(float(test_meta.ref_baselines["bm25"][:, 0].mean()), 4)

    del ses_by_sid, eval_only_slice_by_sid, ue_uk, ue_ti, ue_ik, ue_lid, ue_oid, ue_cart, user_ue_bounds
    del cos_qc_table, dot_qc_table, tr_bm25_table, item_static_priors, qi_static_priors, train_cand_raw_iks
    gc.collect()

    catalog = SharedCatalogTables(
        item_w2v=item_w2v,
        item_cat_id=item_cat_id,
        item_brand_id=item_brand_id,
        item_seller_id=item_seller_id,
        item_raw_key=item_raw_key,
        item_prod_key=item_prod_key,
        query_w2v_bank=query_w2v_bank,
        num_categories=len(cat_to_id) + 2,
        num_brands=len(brand_to_id) + 3,
        num_sellers=len(dept_to_id) + 2,
    )

    data_stats: dict[str, Any] = {
        "benchmark": bench_cfg.get("benchmark_name", "english_bench_instacart_v1"),
        "protocol": bench_cfg.get("protocol", "A_hybrid_25same_aisle_25sibling_dept_k50"),
        "positive_rank_rule": "first_positive_rank_exclusively (single first_pos; best_positive_rank banned)",
        "item_grouping_rule": "raw_stable_item_key_only (product_key clustering banned; 1:1 item_key)",
        "corpus_fit_scope": "release_split==train_lt_Nu_only (0 dev5000/dev_holdout/test or unseen item scanning)",
        "pure_sequence": pure_sequence,
        "handcrafted_priors_enabled": not pure_sequence,
        "prior_causality_rule": "train_users_only_strict_lt_Nu_prior_orders (0 target Nu, 0 dev/test overlap)",
        "w2v_method": f"train_only_svd_ppmi_dim{w2v_dim}_vocab{w2v_vocab_size}_product_name_only",
        "history_limit": history_limit,
        "train_n": len(train_split),
        "train_users": len(train_users),
        "dev5000_n": len(dev_split),
        "dev5000_users": len(users_by_rs["dev5000"]),
        "dev_holdout_n_untouched": len(dev_holdout_sids),
        "dev_holdout_users_untouched": len(dev_holdout_users),
        "dev_holdout_touched": False,
        "test_n": len(test_split),
        "test_users": len(users_by_rs["test"]),
        "catalog_items": n_items,
        "train_seen_items_lt_Nu": int(train_seen_lid_mask.sum()),
        "num_categories_aisle": catalog.num_categories,
        "num_departments": catalog.num_sellers,
        "num_brands": catalog.num_brands,
        "unique_queries": len(unique_q_strings) - 1,
        "step0_anchors_dev5000": {
            "mem_cnt_pop_mrr": dv_mcp_mrr,
            "mem_pop_mrr": dv_mp_mrr,
            "pop_mrr": dv_pop_mrr,
            "bm25_mrr": dv_bm25_mrr,
            "trap_n": int(dev_split.trap.sum()),
        },
        "step0_anchors_test": {
            "mem_cnt_pop_mrr": te_mcp_mrr,
            "mem_pop_mrr": te_mp_mrr,
            "pop_mrr": te_pop_mrr,
            "bm25_mrr": te_bm25_mrr,
            "trap_n": int(test_split.trap.sum()),
        },
        "precompute_sec": round(time.time() - t0, 2),
    }
    log_fn(f"[instacart-data] Precompute complete in {data_stats['precompute_sec']}s: {json.dumps(data_stats)}")
    return catalog, train_split, dev_split, test_split, dev_meta, test_meta, data_stats
