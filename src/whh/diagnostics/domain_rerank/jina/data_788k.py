"""Pure-text zero-leakage `< 1,546,477` KuaiSearch v1.1 (~788k–854k) + locked `dev5000` mmap dataset builder."""
from __future__ import annotations

import argparse
import datetime
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    CLICK_LOSS_WEIGHT,
    N_BUCKETS,
    PURCHASE_LOSS_WEIGHT,
    TRAIN_CUT,
    WARMUP_BUCKETS,
    WARMUP_CUT,
    cgroup_mem_gb,
    iter_parquet_batches_safe,
    read_parquet_safe,
)
from .metrics_oof import assign_user_key_folds, summarize_dev5000_records

BAD_STR = frozenset(
    {"null", "none", "其他", "无", "无品牌", "others", "other", "品牌", "暂无", "不详", "-", "unknown", ""}
)
SPECIAL_TOKENS_TO_STRIP: tuple[str, ...] = (
    "<|embed_token|>",
    "<|rerank_token|>",
    "<|im_start|>",
    "<|im_end|>",
)


def _strip_special(s: str) -> str:
    out = s
    for tok in SPECIAL_TOKENS_TO_STRIP:
        if tok in out:
            out = out.replace(tok, " ")
    return " ".join(out.split())


def format_query_pure_text(query: str | None, max_chars: int = 120) -> str:
    """Formats raw query string as plain sanitized text (empty fallback `'商品推荐'`)."""
    q = _strip_special(str(query or ""))[:max_chars].strip()
    return q if q else "商品推荐"


def format_item_pure_text(
    title: str | None,
    brand_name: str | None,
    category_key: str | None,
    max_title_chars: int = 120,
    max_meta_chars: int = 32,
) -> str:
    """Formats candidate `(title + brand + category)` as plain text with ZERO tabular/history/product_key signal."""
    ti = _strip_special(str(title or ""))[:max_title_chars].strip()
    br_raw = _strip_special(str(brand_name or ""))[:max_meta_chars].strip()
    ck_raw = _strip_special(str(category_key or ""))[:max_meta_chars].strip()

    br = "" if br_raw.lower() in BAD_STR else br_raw
    ck = "" if ck_raw.lower() in BAD_STR else ck_raw

    parts: list[str] = []
    if ti:
        parts.append(ti)
    if br:
        parts.append(f"品牌:{br}")
    if ck:
        parts.append(f"类目:{ck}")
    return " | ".join(parts) if parts else "商品"


class _CompatBag:
    pass


class _SafeCoreUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats"):
            return _CompatBag
        if module.startswith("numpy._core") and int(np.__version__.split(".")[0]) < 2:
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


def _encode_strings_to_utf8_buffers(strings: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Packs `list[str]` into `(uint8_bytes, int64_offsets)` for zero-copy OS page-cache `mmap` across 8 DDP ranks."""
    offsets = np.zeros(len(strings) + 1, dtype=np.int64)
    encoded = [s.encode("utf-8") for s in strings]
    lengths = np.fromiter((len(b) for b in encoded), dtype=np.int64, count=len(encoded))
    np.cumsum(lengths, out=offsets[1:])
    blob = b"".join(encoded)
    byte_arr = np.frombuffer(blob, dtype=np.uint8).copy()
    return byte_arr, offsets


@dataclass
class Dev5000EvalMeta:
    session_ids: np.ndarray
    user_keys: list[str]
    cls_list: list[str]
    trap: np.ndarray
    gold_idx: np.ndarray
    mp_rk: np.ndarray
    pb_rk: np.ndarray
    query_idx: np.ndarray
    cand_indptr: np.ndarray
    cand_local_item: np.ndarray

    def __len__(self) -> int:
        return int(len(self.session_ids))


class MmapPureTextCache:
    """Memory-mapped zero-copy pure-text cache shared cleanly across all 8 DDP processes & DataLoader workers."""

    def __init__(self, cache_dir: str | Path) -> None:
        cp = Path(cache_dir)
        self.cache_dir = cp
        self.audit = json.loads((cp / "data_audit.json").read_text(encoding="utf-8"))

        self.item_bytes = np.load(cp / "item_text_bytes.npy", mmap_mode="r")
        self.item_offsets = np.load(cp / "item_text_offsets.npy", mmap_mode="r")
        self.query_bytes = np.load(cp / "query_text_bytes.npy", mmap_mode="r")
        self.query_offsets = np.load(cp / "query_text_offsets.npy", mmap_mode="r")

        self.train_session_ids = np.load(cp / "train_session_ids.npy", mmap_mode="r")
        self.train_time_index = np.load(cp / "train_time_index.npy", mmap_mode="r")
        self.train_query_idx = np.load(cp / "train_query_idx.npy", mmap_mode="r")
        self.train_is_purchase = np.load(cp / "train_is_purchase.npy", mmap_mode="r")
        self.train_user_fold = np.load(cp / "train_user_fold.npy", mmap_mode="r")
        self.train_cand_indptr = np.load(cp / "train_cand_indptr.npy", mmap_mode="r")
        self.train_cand_local_item = np.load(cp / "train_cand_local_item.npy", mmap_mode="r")
        self.train_pos_indptr = np.load(cp / "train_pos_indptr.npy", mmap_mode="r")
        self.train_pos_cand_idx = np.load(cp / "train_pos_cand_idx.npy", mmap_mode="r")

        with np.load(cp / "dev5000_meta.npz", allow_pickle=False) as zd:
            self.dev5000 = Dev5000EvalMeta(
                session_ids=zd["session_ids"],
                user_keys=[str(x) for x in zd["user_keys"].tolist()],
                cls_list=[str(x) for x in zd["cls_list"].tolist()],
                trap=zd["trap"],
                gold_idx=zd["gold_idx"],
                mp_rk=zd["mp_rk"],
                pb_rk=zd["pb_rk"],
                query_idx=zd["query_idx"],
                cand_indptr=zd["cand_indptr"],
                cand_local_item=zd["cand_local_item"],
            )

    def get_query_text(self, q_idx: int) -> str:
        s = int(self.query_offsets[q_idx])
        e = int(self.query_offsets[q_idx + 1])
        return bytes(self.query_bytes[s:e]).decode("utf-8")

    def get_item_text(self, lid: int) -> str:
        s = int(self.item_offsets[lid])
        e = int(self.item_offsets[lid + 1])
        return bytes(self.item_bytes[s:e]).decode("utf-8")

    def get_train_session_texts_and_labels(self, row_i: int) -> tuple[int, str, list[str], np.ndarray, float]:
        sid = int(self.train_session_ids[row_i])
        q_str = self.get_query_text(int(self.train_query_idx[row_i]))
        cs = int(self.train_cand_indptr[row_i])
        ce = int(self.train_cand_indptr[row_i + 1])
        lids = self.train_cand_local_item[cs:ce]
        docs = [self.get_item_text(int(lid)) for lid in lids.tolist()]
        ps = int(self.train_pos_indptr[row_i])
        pe = int(self.train_pos_indptr[row_i + 1])
        pos_idx = np.asarray(self.train_pos_cand_idx[ps:pe], dtype=np.int64)
        weight = PURCHASE_LOSS_WEIGHT if bool(self.train_is_purchase[row_i]) else CLICK_LOSS_WEIGHT
        return sid, q_str, docs, pos_idx, weight

    def get_dev5000_session_texts(self, row_i: int) -> tuple[int, str, list[str]]:
        dv = self.dev5000
        sid = int(dv.session_ids[row_i])
        q_str = self.get_query_text(int(dv.query_idx[row_i]))
        cs = int(dv.cand_indptr[row_i])
        ce = int(dv.cand_indptr[row_i + 1])
        lids = dv.cand_local_item[cs:ce]
        docs = [self.get_item_text(int(lid)) for lid in lids.tolist()]
        return sid, q_str, docs


def build_pure_text_788k_cache(
    ks_dir: str | Path,
    dev_split_json_path: str | Path,
    splits_core_pkl_path: str | Path,
    click_cache_dir: str | Path,
    out_dir: str | Path,
    log_fn=print,
) -> dict[str, Any]:
    """Builds strictly causal `< 1,546,477` pure-text cache (clicks + purchases) + locked `dev5000` with full leakage audit."""
    t0 = time.time()
    ks_p = Path(ks_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Load locked dev5000 split & hard-block dev_holdout_15738
    dev_splits = json.loads(Path(dev_split_json_path).read_text(encoding="utf-8"))
    locked_dev5000_list = [int(x) for x in dev_splits["dev5000"]]
    locked_dev5000_set = set(locked_dev5000_list)
    dev_holdout_set = {int(x) for x in dev_splits["dev_holdout"]}
    assert len(locked_dev5000_list) == 5000 and len(dev_holdout_set) == 15738
    assert locked_dev5000_set.isdisjoint(dev_holdout_set)

    # 2. Load canonical slice & export-alignment metadata from splits_core.pkl & shared_click_cache (ZERO tabular features!)
    log_fn(f"[data-788k] 1/5 Reading canonical dev5000 anchors & 138k+650k=788k index maps (mem={cgroup_mem_gb()}GB)...")
    with open(splits_core_pkl_path, "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    core_item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)

    tr_core_d = raw_core["train"].__dict__ if hasattr(raw_core["train"], "__dict__") else dict(raw_core["train"])
    dv_core_d = raw_core["dev5000"].__dict__ if hasattr(raw_core["dev5000"], "__dict__") else dict(raw_core["dev5000"])

    pur138k_sids = np.asarray(tr_core_d["session_ids"], dtype=np.int64)
    pur138k_indptr = np.asarray(tr_core_d["cand_indptr"], dtype=np.int64)
    pur138k_gold_idx = np.asarray(tr_core_d["gold_idx"], dtype=np.int32)
    pur138k_cand_raw_items_ref = core_item_raw_key[np.asarray(tr_core_d["cand_local_item"], dtype=np.int64)]
    pur138k_sid_to_idx = {int(s): idx for idx, s in enumerate(pur138k_sids.tolist())}

    dv_sids = np.asarray(dv_core_d["session_ids"], dtype=np.int64)
    assert dv_sids.tolist() == locked_dev5000_list, "splits_core dev5000 session_ids mismatch vs dev_split_sids.json!"
    dv_user_keys = [str(u) for u in dv_core_d["user_keys"]]
    dv_cls_list = [str(c) for c in dv_core_d["cls_list"]]
    dv_trap = np.asarray(dv_core_d["trap"], dtype=np.bool_)
    dv_gold_idx = np.asarray(dv_core_d["gold_idx"], dtype=np.int32)
    dv_mp_rk = np.asarray(dv_core_d["mp_rk"], dtype=np.int32)
    dv_pb_rk = np.asarray(dv_core_d["pb_rk"], dtype=np.int32)
    dv_cand_indptr_ref = np.asarray(dv_core_d["cand_indptr"], dtype=np.int64)
    dv_cand_raw_items_ref = core_item_raw_key[np.asarray(dv_core_d["cand_local_item"], dtype=np.int64)]
    del raw_core, tr_core_d, dv_core_d, core_item_raw_key

    # Verify canonical dev5000 anchors (0.3424 mem+pop, 0.3197 pop+bm25) immediately
    mp_check_recs = [
        {
            "session_id": int(dv_sids[i]),
            "user_key": dv_user_keys[i],
            "cls": dv_cls_list[i],
            "trap": bool(dv_trap[i]),
            "rk": int(dv_mp_rk[i]),
            "rr": 1.0 / float(dv_mp_rk[i]),
            "mp_rk": int(dv_mp_rk[i]),
            "mp_rr": 1.0 / float(dv_mp_rk[i]),
            "pb_rk": int(dv_pb_rk[i]),
            "pb_rr": 1.0 / float(dv_pb_rk[i]),
        }
        for i in range(5000)
    ]
    summarize_dev5000_records(mp_check_recs, compute_ci=False, verify_anchors=True)
    del mp_check_recs

    click650k_sids = np.load(Path(click_cache_dir) / "session_ids.npy")
    click650k_indptr = np.load(Path(click_cache_dir) / "cand_indptr.npy")
    assert len(pur138k_sids) == 138_261 and len(click650k_sids) == 650_000

    # 3. Read labels.parquet strictly for train & dev purchase verification (NEVER read test, NEVER read product_key!)
    log_fn("[data-788k] 2/5 Reading labels.parquet (part in ['train', 'dev'], NO test, NO product_key)...")
    lab_tbl = read_parquet_safe(
        ks_p / "labels.parquet",
        columns=["session_id", "part", "row_type", "purchase_item_key", "target_class_item"],
        filters=[("part", "in", ["train", "dev"]), ("row_type", "=", "purchase")],
    )
    first_tr_purch: dict[int, int] = {}
    first_dv_purch: dict[int, int] = {}
    for sid_r, part_r, pik_r in zip(
        lab_tbl.column("session_id").to_pylist(),
        lab_tbl.column("part").to_pylist(),
        lab_tbl.column("purchase_item_key").to_pylist(),
    ):
        sid_i = int(sid_r)
        if part_r == "train":
            first_tr_purch.setdefault(sid_i, int(pik_r))
        elif part_r == "dev":
            first_dv_purch.setdefault(sid_i, int(pik_r))
    del lab_tbl

    # 4. Stream sessions.parquet strictly for train (< 1,546,477) and locked dev5000 (purge dev_holdout & test!)
    log_fn("[data-788k] 3/5 Streaming sessions.parquet (< 1,546,477 train clicks + purchases & locked dev5000)...")
    raw_train_purch_times: dict[int, int] = {}
    min_all_dev_time = 10**12
    train_records: list[tuple[int, str, int, str, list[int], list[int], bool]] = []
    dev5000_map: dict[int, tuple[str, int, str, list[int]]] = {}

    pop_counts = {
        "total_train_lt_cut": 0,
        "train_purch_all_lt_cut": 0,
        "train_click_only_all_lt_cut": 0,
        "train_impression_only_lt_cut": 0,
        "train_purch_post_warmup": 0,
        "train_click_post_warmup": 0,
    }

    query_to_idx: dict[str, int] = {"商品推荐": 0}
    query_strings: list[str] = ["商品推荐"]
    needed_raw_items: set[int] = set()

    def _intern_query(raw_q: str | None) -> int:
        qf = format_query_pure_text(raw_q)
        idx = query_to_idx.get(qf)
        if idx is None:
            idx = len(query_strings)
            query_to_idx[qf] = idx
            query_strings.append(qf)
        return idx

    for batch in iter_parquet_batches_safe(
        ks_p / "sessions.parquet",
        columns=["session_id", "user_key", "time_index", "part", "query", "candidates", "clicked", "purchased"],
        batch_size=500_000,
    ):
        for sid_r, u_r, t_r, part_r, q_r, c_r, clk_r, pur_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("user_key").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("part").to_pylist(),
            batch.column("query").to_pylist(),
            batch.column("candidates").to_pylist(),
            batch.column("clicked").to_pylist(),
            batch.column("purchased").to_pylist(),
        ):
            if part_r == "test":
                continue
            sid = int(sid_r)
            t = int(t_r)
            if part_r == "dev":
                if sid in first_dv_purch and c_r and first_dv_purch[sid] in c_r:
                    if t < min_all_dev_time:
                        min_all_dev_time = t
                if sid in locked_dev5000_set:
                    cands = [int(x) for x in (c_r or [])]
                    dev5000_map[sid] = (str(u_r), t, str(q_r or ""), cands)
                    needed_raw_items.update(cands)
                # Immediately drop all dev_holdout_15738 sessions without retaining a single row
                continue

            if part_r != "train":
                continue
            if t >= TRAIN_CUT:
                raise AssertionError(f"Train session {sid} has time_index={t} >= TRAIN_CUT={TRAIN_CUT}")
            if sid in locked_dev5000_set or sid in dev_holdout_set:
                raise AssertionError(f"Leakage: dev sid={sid} appeared in part=='train'")

            pop_counts["total_train_lt_cut"] += 1
            cands = [int(x) for x in (c_r or [])]
            if sid in first_tr_purch and first_tr_purch[sid] in cands:
                raw_train_purch_times[sid] = t

            has_pur = bool(pur_r and len(pur_r) > 0)
            has_clk = bool(clk_r and len(clk_r) > 0)
            if has_pur:
                pop_counts["train_purch_all_lt_cut"] += 1
                if t >= WARMUP_CUT and sid in first_tr_purch and first_tr_purch[sid] in cands:
                    p_ref_i = pur138k_sid_to_idx.get(sid)
                    if p_ref_i is not None:
                        pcs, pce = int(pur138k_indptr[p_ref_i]), int(pur138k_indptr[p_ref_i + 1])
                        ref_cands = pur138k_cand_raw_items_ref[pcs:pce].tolist()
                        if len(cands) != len(ref_cands) or set(cands) != set(ref_cands):
                            raise AssertionError(f"pur138k candidate set mismatch on sid={sid}")
                        cands = ref_cands
                    cand_pos_map = {ik: ci for ci, ik in enumerate(cands)}
                    pos_indices: list[int] = []
                    for pik in pur_r:
                        ci = cand_pos_map.get(int(pik))
                        if ci is not None and ci not in pos_indices:
                            pos_indices.append(ci)
                    if not pos_indices:
                        pos_indices = [cand_pos_map[first_tr_purch[sid]]]
                    if p_ref_i is not None and int(pur138k_gold_idx[p_ref_i]) not in pos_indices:
                        raise AssertionError(f"pur138k gold_idx mismatch on sid={sid}")
                    pop_counts["train_purch_post_warmup"] += 1
                    train_records.append((sid, str(u_r), t, str(q_r or ""), cands, pos_indices, True))
                    needed_raw_items.update(cands)
            elif has_clk:
                pop_counts["train_click_only_all_lt_cut"] += 1
                if t >= WARMUP_CUT and len(cands) >= 2:
                    cand_pos_map = {ik: ci for ci, ik in enumerate(cands)}
                    pos_indices = []
                    for cik in clk_r:
                        ci = cand_pos_map.get(int(cik))
                        if ci is not None and ci not in pos_indices:
                            pos_indices.append(ci)
                    if pos_indices:
                        pop_counts["train_click_post_warmup"] += 1
                        train_records.append((sid, str(u_r), t, str(q_r or ""), cands, pos_indices, False))
                        needed_raw_items.update(cands)
            else:
                pop_counts["train_impression_only_lt_cut"] += 1

    # Verify strict causal separation: max_train < TRAIN_CUT (1,546,477) <= min_dev & WARMUP_CUT == 296,285
    assert min_all_dev_time >= TRAIN_CUT, f"DEV_CUT violation: expected >= {TRAIN_CUT}, got {min_all_dev_time}"
    sorted_all_tr_purch = sorted(raw_train_purch_times.keys(), key=lambda s: (raw_train_purch_times[s], s))
    bucket_edges = [
        raw_train_purch_times[sorted_all_tr_purch[int(i * len(sorted_all_tr_purch) / N_BUCKETS)]]
        for i in range(N_BUCKETS)
    ]
    assert bucket_edges[WARMUP_BUCKETS] == WARMUP_CUT, f"WARMUP_CUT drift: {bucket_edges[WARMUP_BUCKETS]}"
    del raw_train_purch_times, sorted_all_tr_purch, first_tr_purch, first_dv_purch

    assert len(dev5000_map) == 5000, f"Expected 5000 dev5000 sessions, got {len(dev5000_map)}"
    train_records.sort(key=lambda r: (r[2], r[0]))
    n_train = len(train_records)
    log_fn(
        f"[data-788k] Retained {n_train:,} post-warmup <{TRAIN_CUT} train sessions "
        f"(purchases={pop_counts['train_purch_post_warmup']:,}, clicks={pop_counts['train_click_post_warmup']:,}) "
        f"& {len(dev5000_map):,} locked dev5000 sessions; unique items={len(needed_raw_items):,}."
    )

    # 5. Stream items.parquet strictly for (item_key, title, brand_name, category_key) — ZERO product_key!
    log_fn(f"[data-788k] 4/5 Streaming items.parquet (NO product_key!) for {len(needed_raw_items):,} active items...")
    sorted_raw_items = sorted(needed_raw_items)
    del needed_raw_items
    raw_to_local = {ik: idx for idx, ik in enumerate(sorted_raw_items, start=1)}
    item_texts = ["商品"] * (len(sorted_raw_items) + 1)
    found_items = 0
    with_brand = 0
    with_cat = 0

    for batch in iter_parquet_batches_safe(
        ks_p / "items.parquet",
        columns=["item_key", "title", "brand_name", "category_key"],
        batch_size=1_000_000,
    ):
        for ik_r, ti_r, br_r, ck_r in zip(
            batch.column("item_key").to_pylist(),
            batch.column("title").to_pylist(),
            batch.column("brand_name").to_pylist(),
            batch.column("category_key").to_pylist(),
        ):
            lid = raw_to_local.get(int(ik_r))
            if lid is not None:
                txt = format_item_pure_text(ti_r, br_r, ck_r)
                item_texts[lid] = txt
                found_items += 1
                if "品牌:" in txt:
                    with_brand += 1
                if "类目:" in txt:
                    with_cat += 1

    log_fn(
        f"[data-788k] Formatted {found_items:,}/{len(sorted_raw_items):,} item texts "
        f"(brand_cov={with_brand/max(1,found_items):.3f}, cat_cov={with_cat/max(1,found_items):.3f})."
    )

    # 6. Pack compact CSR arrays & verify 100% alignment with pur138k, click650k, and dev5000!
    log_fn("[data-788k] 5/5 Packing mmap CSR arrays, 2-fold user-disjoint split, & alignment verification...")
    train_sids = np.empty(n_train, dtype=np.int64)
    train_times = np.empty(n_train, dtype=np.int64)
    train_q_idx = np.empty(n_train, dtype=np.int32)
    train_is_pur = np.empty(n_train, dtype=np.bool_)
    train_users: list[str] = []
    train_cand_indptr = np.zeros(n_train + 1, dtype=np.int64)
    train_pos_indptr = np.zeros(n_train + 1, dtype=np.int64)

    tot_tr_cands = sum(len(r[4]) for r in train_records)
    tot_tr_pos = sum(len(r[5]) for r in train_records)
    train_cand_lids = np.empty(tot_tr_cands, dtype=np.int32)
    train_pos_cidx = np.empty(tot_tr_pos, dtype=np.int32)

    sid_to_train_row: dict[int, int] = {}
    c_cur = 0
    p_cur = 0
    for i, (sid, u, t, q, cands, pos_idx, is_pur) in enumerate(train_records):
        train_sids[i] = sid
        train_times[i] = t
        train_q_idx[i] = _intern_query(q)
        train_is_pur[i] = is_pur
        train_users.append(u)
        sid_to_train_row[sid] = i

        nc = len(cands)
        train_cand_lids[c_cur : c_cur + nc] = [raw_to_local[ik] for ik in cands]
        c_cur += nc
        train_cand_indptr[i + 1] = c_cur

        np_i = len(pos_idx)
        train_pos_cidx[p_cur : p_cur + np_i] = pos_idx
        p_cur += np_i
        train_pos_indptr[i + 1] = p_cur

    del train_records

    # Verify exact 100% alignment with splits_core.pkl["train"] (138,261) and shared_click_cache (650,000) = 788,261
    pur138k_to_row = np.empty(len(pur138k_sids), dtype=np.int64)
    for i, sid_v in enumerate(pur138k_sids.tolist()):
        r_i = sid_to_train_row.get(int(sid_v), -1)
        if r_i < 0 or not bool(train_is_pur[r_i]):
            raise AssertionError(f"Purchase 138k sid={sid_v} missing or mislabeled in train_records!")
        exp_nc = int(pur138k_indptr[i + 1] - pur138k_indptr[i])
        got_nc = int(train_cand_indptr[r_i + 1] - train_cand_indptr[r_i])
        if exp_nc != got_nc:
            raise AssertionError(f"Candidate count mismatch on pur138k sid={sid_v}: {exp_nc} vs {got_nc}")
        pur138k_to_row[i] = r_i

    click650k_to_row = np.empty(len(click650k_sids), dtype=np.int64)
    for i, sid_v in enumerate(click650k_sids.tolist()):
        r_i = sid_to_train_row.get(int(sid_v), -1)
        if r_i < 0 or bool(train_is_pur[r_i]):
            raise AssertionError(f"Click 650k sid={sid_v} missing or mislabeled in train_records!")
        exp_nc = int(click650k_indptr[i + 1] - click650k_indptr[i])
        got_nc = int(train_cand_indptr[r_i + 1] - train_cand_indptr[r_i])
        if exp_nc != got_nc:
            raise AssertionError(f"Candidate count mismatch on click650k sid={sid_v}: {exp_nc} vs {got_nc}")
        click650k_to_row[i] = r_i

    # Pack dev5000 in exact locked_dev5000_list order & verify 100% raw item parity vs splits_core.pkl
    dv_q_idx = np.empty(5000, dtype=np.int32)
    dv_cand_indptr = np.zeros(5001, dtype=np.int64)
    tot_dv_cands = int(dv_cand_indptr_ref[-1])
    dv_cand_lids = np.empty(tot_dv_cands, dtype=np.int32)
    dv_times = np.empty(5000, dtype=np.int64)

    dc_cur = 0
    for i, sid_v in enumerate(locked_dev5000_list):
        u_s, t_s, q_s, cands_pq = dev5000_map[sid_v]
        assert u_s == dv_user_keys[i], f"dev5000 user_key mismatch on sid={sid_v}"
        dv_times[i] = t_s
        dv_q_idx[i] = _intern_query(q_s)
        cs_ref, ce_ref = int(dv_cand_indptr_ref[i]), int(dv_cand_indptr_ref[i + 1])
        ref_cands = dv_cand_raw_items_ref[cs_ref:ce_ref].tolist()
        if len(cands_pq) != len(ref_cands) or set(cands_pq) != set(ref_cands):
            raise AssertionError(f"dev5000 candidate set mismatch on sid={sid_v}")
        nc = len(ref_cands)
        dv_cand_lids[dc_cur : dc_cur + nc] = [raw_to_local[ik] for ik in ref_cands]
        dc_cur += nc
        dv_cand_indptr[i + 1] = dc_cur

    assert int(train_times.max()) < TRAIN_CUT <= int(dv_times.min())

    # 2-fold user-disjoint split for non-overfit out-of-fold train score export
    user_fold = assign_user_key_folds(train_users, n_folds=2, seed=20261223)

    item_bytes, item_offsets = _encode_strings_to_utf8_buffers(item_texts)
    query_bytes, query_offsets = _encode_strings_to_utf8_buffers(query_strings)
    del item_texts

    np.save(out_p / "item_text_bytes.npy", item_bytes)
    np.save(out_p / "item_text_offsets.npy", item_offsets)
    np.save(out_p / "query_text_bytes.npy", query_bytes)
    np.save(out_p / "query_text_offsets.npy", query_offsets)

    np.save(out_p / "train_session_ids.npy", train_sids)
    np.save(out_p / "train_time_index.npy", train_times)
    np.save(out_p / "train_query_idx.npy", train_q_idx)
    np.save(out_p / "train_is_purchase.npy", train_is_pur)
    np.save(out_p / "train_user_fold.npy", user_fold)
    np.save(out_p / "train_cand_indptr.npy", train_cand_indptr)
    np.save(out_p / "train_cand_local_item.npy", train_cand_lids)
    np.save(out_p / "train_pos_indptr.npy", train_pos_indptr)
    np.save(out_p / "train_pos_cand_idx.npy", train_pos_cidx)

    np.save(out_p / "pur138k_to_train_row.npy", pur138k_to_row)
    np.save(out_p / "click650k_to_train_row.npy", click650k_to_row)

    np.savez_compressed(
        out_p / "dev5000_meta.npz",
        session_ids=dv_sids,
        user_keys=np.array(dv_user_keys, dtype=str),
        cls_list=np.array(dv_cls_list, dtype=str),
        trap=dv_trap,
        gold_idx=dv_gold_idx,
        mp_rk=dv_mp_rk,
        pb_rk=dv_pb_rk,
        query_idx=dv_q_idx,
        cand_indptr=dv_cand_indptr,
        cand_local_item=dv_cand_lids,
    )

    f0_mask = user_fold == 0
    f1_mask = user_fold == 1
    audit = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "cgroup_mem_gb": cgroup_mem_gb(),
        "population_lt_1546477": pop_counts,
        "train_dataset": {
            "n_sessions_total": int(n_train),
            "n_purchase_sessions": int(train_is_pur.sum()),
            "n_click_sessions": int((~train_is_pur).sum()),
            "n_total_candidates": int(tot_tr_cands),
            "mean_candidates_per_session": round(float(tot_tr_cands) / max(1, n_train), 2),
            "purchase_loss_weight": PURCHASE_LOSS_WEIGHT,
            "click_loss_weight": CLICK_LOSS_WEIGHT,
            "fold0_sessions": int(f0_mask.sum()),
            "fold0_purchases": int((f0_mask & train_is_pur).sum()),
            "fold1_sessions": int(f1_mask.sum()),
            "fold1_purchases": int((f1_mask & train_is_pur).sum()),
            "exact_pur138k_aligned_sessions": int(len(pur138k_to_row)),
            "exact_click650k_aligned_sessions": int(len(click650k_to_row)),
            "exact_788k_union_sessions": int(len(pur138k_to_row) + len(click650k_to_row)),
        },
        "dev5000_dataset": {
            "n_sessions": 5000,
            "n_total_candidates": int(tot_dv_cands),
            "canonical_mem_pop_mrr": 0.3424,
            "canonical_pop_bm25_mrr": 0.3197,
        },
        "text_catalog": {
            "n_unique_active_items": int(len(sorted_raw_items)),
            "n_unique_queries": int(len(query_strings)),
            "item_brand_coverage": round(with_brand / max(1, found_items), 4),
            "item_category_coverage": round(with_cat / max(1, found_items), 4),
            "item_utf8_mb": round(float(item_bytes.nbytes) / (1024**2), 2),
            "query_utf8_mb": round(float(query_bytes.nbytes) / (1024**2), 2),
        },
        "hard_guardrails_verified": {
            "eval_split_locked_dev5000_only": True,
            "test_19790_touched": False,
            "dev_holdout_15738_touched": False,
            "product_key_used": False,
            "banned_key_maps_touched": False,
            "tabular_or_history_features_used": False,
            "label_blind_candidate_pools": True,
            "min_train_time_index": int(train_times.min()),
            "max_train_time_index": int(train_times.max()),
            "train_cut": TRAIN_CUT,
            "min_dev5000_time_index": int(dv_times.min()),
            "max_dev5000_time_index": int(dv_times.max()),
            "user_disjoint_2fold_verified": True,
        },
    }
    (out_p / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    log_fn(f"[data-788k] Cache build complete in {audit['elapsed_sec']}s (mem={cgroup_mem_gb()}GB).")
    return audit


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ks-dir", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--splits-core-pkl", required=True)
    ap.add_argument("--click-cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    build_pure_text_788k_cache(
        ks_dir=args.ks_dir,
        dev_split_json_path=args.dev_split_json,
        splits_core_pkl_path=args.splits_core_pkl,
        click_cache_dir=args.click_cache_dir,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
