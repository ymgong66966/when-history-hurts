"""Pure-text (< 1,546,477) ~788k KuaiSearch v1.1 session dataset builder & OS-mmap UTF-8 text banks.

Compliance & Leak-Free Design:
  1. Reads ONLY `kuaisearch/build/v1.1/{sessions.parquet, labels.parquet, items.parquet}` + locked `dev_split_sids.json`
     + `splits_core.pkl` (stripping `item_prod_key` immediately on load).
  2. `items.parquet` is read STRICTLY for `["item_key", "title", "brand_name", "category_key", "seller_key"]`
     (enforced by `compliance.iter_parquet_batches_safe`; `product_key` is hard-banned).
  3. Training pool: strictly `part == 'train'` AND `time_index < 1,546,477` AND disjoint from `dev5000` and
     `dev_holdout_15738`.
  4. Same-session hard negatives (training loss ONLY): within a training session's untruncated `candidates` pool,
     positives are `purchased` (for purchase sessions) or `clicked` (for click-only sessions), and hard negatives
     are strictly other candidates in that SAME session that were NEITHER clicked NOR purchased.
  5. Eval / offline export candidate pools (`dev5000` and `train_138k` blind Top-24) NEVER reference `gold_idx`,
     `trap`, `purchased`, or `clicked` during candidate pool selection (`select_blind_top24`).
"""
from __future__ import annotations

import array
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from . import TEST_CUT, TOP_K_PREFILTER, TRAIN_CUT
from .blind_top24 import (
    assert_select_blind_top24_signature_clean,
    select_blind_top24,
    select_deterministic_train_user_subset,
)
from .compliance import (
    assert_clean_cache_manifest,
    cgroup_mem_gb,
    iter_parquet_batches_safe,
    now_utc_str,
    read_parquet_safe,
)

NULL_BRAND_STRINGS = frozenset(
    {
        "",
        "nan",
        "none",
        "null",
        "unknown",
        "unk",
        "n/a",
        "-",
        "无",
        "无品牌",
        "其他",
        "其它",
        "other",
        "others",
        "other/其他",
    }
)
NULL_CAT_STRINGS = frozenset(
    {
        "",
        "nan",
        "none",
        "null",
        "unknown",
        "unk",
        "n/a",
        "-",
    }
)


def clean_ws(val: Any) -> str:
    if val is None:
        return ""
    return " ".join(str(val).split())


def format_item_document(
    title: str | None,
    brand_name: str | None,
    category_key: str | None,
    max_title_chars: int = 180,
    max_meta_chars: int = 32,
) -> str:
    """Formats pure-text candidate document from `(title, brand_name, category_key)` ONLY (ZERO tabular/product_key)."""
    t = clean_ws(title)[:max_title_chars]
    b = clean_ws(brand_name)[:max_meta_chars]
    c = clean_ws(category_key)[:max_meta_chars]

    parts: list[str] = []
    if t:
        parts.append(t)
    if b and b.lower() not in NULL_BRAND_STRINGS:
        parts.append(f"品牌: {b}")
    if c and c.lower() not in NULL_CAT_STRINGS:
        parts.append(f"类目: {c}")
    return " | ".join(parts) if parts else "商品"


def write_utf8_bank(strings: list[str], data_path: str | Path, offsets_path: str | Path) -> tuple[int, int]:
    """Serializes `list[str]` into flat UTF-8 `uint8` bytes + `int64` offsets for zero-copy `mmap` sharing across 8 GPUs."""
    offsets = np.empty(len(strings) + 1, dtype=np.int64)
    offsets[0] = 0
    encoded_chunks = [s.encode("utf-8") for s in strings]
    for i, b in enumerate(encoded_chunks):
        offsets[i + 1] = offsets[i] + len(b)
    total_bytes = int(offsets[-1])
    buf = np.frombuffer(b"".join(encoded_chunks), dtype=np.uint8) if total_bytes > 0 else np.empty(0, dtype=np.uint8)
    np.save(data_path, buf)
    np.save(offsets_path, offsets)
    return len(strings), total_bytes


class MmapUTF8Bank:
    """Read-only OS-page-cache-shared UTF-8 string bank (`mmap_mode='r'`)."""

    def __init__(self, data_path: str | Path, offsets_path: str | Path) -> None:
        self.data = np.load(data_path, mmap_mode="r")
        self.offsets = np.load(offsets_path, mmap_mode="r")

    def __len__(self) -> int:
        return int(len(self.offsets) - 1)

    def __getitem__(self, idx: int) -> str:
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        if e <= s:
            return ""
        return bytes(self.data[s:e]).decode("utf-8")


class _CompatBag:
    pass


class _SafeCoreUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats"):
            return _CompatBag
        return super().find_class(module, name)


def _extract_split_dict(raw_sp: Any) -> dict[str, Any]:
    d = raw_sp.__dict__ if hasattr(raw_sp, "__dict__") else dict(raw_sp)
    return {
        "name": str(d["name"]),
        "session_ids": np.asarray(d["session_ids"], dtype=np.int64),
        "user_keys": [str(u) for u in d["user_keys"]],
        "cls_list": [str(c) for c in d["cls_list"]],
        "trap": np.asarray(d["trap"], dtype=np.bool_),
        "gold_idx": np.asarray(d["gold_idx"], dtype=np.int32),
        "mp_rk": np.asarray(d["mp_rk"], dtype=np.int32),
        "pb_rk": np.asarray(d["pb_rk"], dtype=np.int32),
        "cand_indptr": np.asarray(d["cand_indptr"], dtype=np.int64),
        "cand_local_item": np.asarray(d["cand_local_item"], dtype=np.int32),
        "cand_x37": np.asarray(d["cand_x37"], dtype=np.float16),
    }


def build_domain_pure_text_cache(
    ks_dir: str | Path,
    step1_cache_dir: str | Path,
    dev_split_json_path: str | Path,
    oof_stage1_dir: str | Path,
    out_dir: str | Path,
    probe_train_sessions: int = 5000,
    include_empty_query_train: bool = False,
    log_fn=print,
) -> dict[str, Any]:
    """Builds mmap-ready `< 1,546,477` ~788k session training CSR + `dev5000` & `train_138k` blind Top-24 eval indices."""
    assert_select_blind_top24_signature_clean()
    t0 = time.time()
    ks_p = Path(ks_dir)
    cache_p = Path(step1_cache_dir)
    oof_p = Path(oof_stage1_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    dev_splits = json.loads(Path(dev_split_json_path).read_text(encoding="utf-8"))
    locked_dev5000 = [int(x) for x in dev_splits["dev5000"]]
    dev_holdout_set = {int(x) for x in dev_splits["dev_holdout"]}
    locked_dev5000_set = set(locked_dev5000)
    if len(locked_dev5000) != 5000 or len(dev_holdout_set) != 15738:
        raise AssertionError(f"Unexpected dev_split_sids lengths: {len(locked_dev5000)}, {len(dev_holdout_set)}")

    manifest = json.loads((cache_p / "cache_manifest.json").read_text(encoding="utf-8"))
    assert_clean_cache_manifest(manifest)
    with open(cache_p / "splits_core.pkl", "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    # HARD COMPLIANCE: drop item_prod_key immediately on unpickling
    raw_core.pop("item_prod_key", None)
    tr138_sp = _extract_split_dict(raw_core["train"])
    dev_sp = _extract_split_dict(raw_core["dev5000"])
    item_raw_key = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    del raw_core

    if dev_sp["session_ids"].tolist() != locked_dev5000:
        raise AssertionError("dev5000 session_ids mismatch against canonical dev_split_sids.json!")
    if not set(tr138_sp["session_ids"].tolist()).isdisjoint(dev_holdout_set | locked_dev5000_set):
        raise AssertionError("train_138k overlaps dev5000 or dev_holdout_15738!")

    dev_s1_logits = np.load(oof_p / "dev5000_oof_logits.npy").astype(np.float32)
    tr138_s1_logits = np.load(oof_p / "train_oof_logits.npy").astype(np.float32)
    dev_sel_ptr, dev_sel_glob = select_blind_top24(dev_sp["cand_indptr"], dev_s1_logits, top_k=TOP_K_PREFILTER)
    tr138_sel_ptr, tr138_sel_glob = select_blind_top24(tr138_sp["cand_indptr"], tr138_s1_logits, top_k=TOP_K_PREFILTER)
    probe_rows = select_deterministic_train_user_subset(tr138_sp["user_keys"], target_sessions=probe_train_sessions)

    log_fn(
        f"[dataset] Loaded locked dev5000 ({len(dev_sp['session_ids']):,} sess, {int(dev_sp['cand_indptr'][-1]):,} cands, "
        f"blind Top-24={len(dev_sel_glob):,}) & train_138k ({len(tr138_sp['session_ids']):,} sess, "
        f"blind Top-24={len(tr138_sel_glob):,}; probe={len(probe_rows):,})."
    )

    # Read train labels.parquet (strictly part == 'train', NO product_key columns!)
    log_fn("[dataset] 1/4 Scanning labels.parquet (part=='train', zero product_key)...")
    lab_tbl = read_parquet_safe(
        ks_p / "labels.parquet",
        columns=["session_id", "part", "row_type", "purchase_item_key", "clicked_item_keys"],
        filters=[("part", "=", "train")],
    )
    lab_pur_by_sid: dict[int, list[int]] = {}
    lab_clk_by_sid: dict[int, list[int]] = {}
    for sid_v, rt_v, pik_v, ciks_v in zip(
        lab_tbl.column("session_id").to_pylist(),
        lab_tbl.column("row_type").to_pylist(),
        lab_tbl.column("purchase_item_key").to_pylist(),
        lab_tbl.column("clicked_item_keys").to_pylist(),
    ):
        si = int(sid_v)
        if rt_v == "purchase" and pik_v is not None:
            lab_pur_by_sid.setdefault(si, []).append(int(pik_v))
        if ciks_v:
            lst = lab_clk_by_sid.setdefault(si, [])
            for ck in ciks_v:
                if ck is not None:
                    lst.append(int(ck))
    del lab_tbl

    eval_sids_needed = set(tr138_sp["session_ids"].tolist()) | locked_dev5000_set
    eval_query_by_sid: dict[int, str] = {}

    query_to_id: dict[str, int] = {"": 0}
    query_list: list[str] = [""]

    def intern_query(q_clean: str) -> int:
        qid = query_to_id.get(q_clean)
        if qid is None:
            qid = len(query_list)
            query_to_id[q_clean] = qid
            query_list.append(q_clean)
        return qid

    train_sids = array.array("q")
    train_times = array.array("i")
    train_is_pur = array.array("B")
    train_qids = array.array("i")
    pos_indptr = array.array("q", [0])
    neg_indptr = array.array("q", [0])
    pos_raw_iks = array.array("q")
    neg_raw_iks = array.array("q")

    pop_counts = {
        "total_train_part_lt_1546477": 0,
        "engaged_purchase_all_lt_1546477": 0,
        "engaged_click_only_all_lt_1546477": 0,
        "impression_only_no_engagement_lt_1546477": 0,
        "skipped_empty_query_engaged_lt_1546477": 0,
        "skipped_no_inpool_pos_or_neg_lt_1546477": 0,
        "retained_train_purchase_sessions": 0,
        "retained_train_click_only_sessions": 0,
        "retained_train_total_sessions": 0,
    }

    log_fn("[dataset] 2/4 Streaming sessions.parquet (strictly time_index < 1,546,477 for training)...")
    for batch in iter_parquet_batches_safe(
        ks_p / "sessions.parquet",
        columns=["session_id", "user_key", "time_index", "part", "query", "candidates", "clicked", "purchased"],
        batch_size=500_000,
    ):
        for sid_r, t_r, p_r, q_r, c_r, clk_r, pur_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("part").to_pylist(),
            batch.column("query").to_pylist(),
            batch.column("candidates").to_pylist(),
            batch.column("clicked").to_pylist(),
            batch.column("purchased").to_pylist(),
        ):
            sid = int(sid_r)
            t = int(t_r)
            q_clean = clean_ws(q_r)

            if sid in eval_sids_needed:
                if sid in dev_holdout_set or t >= TEST_CUT:
                    raise AssertionError(f"HARD EVAL LOCK VIOLATION on sid={sid}, t={t}")
                eval_query_by_sid[sid] = q_clean

            if p_r != "train" or t >= TRAIN_CUT:
                continue
            if sid in locked_dev5000_set or sid in dev_holdout_set:
                raise AssertionError(f"FATAL SPLIT LEAK: sid={sid} in dev split had part=='train' & t={t} < {TRAIN_CUT}")

            pop_counts["total_train_part_lt_1546477"] += 1
            cands_raw = c_r or []
            if len(cands_raw) < 2:
                continue

            # Deduplicate session candidates preserving order
            seen_c: set[int] = set()
            cands: list[int] = []
            for x in cands_raw:
                xi = int(x)
                if xi not in seen_c:
                    seen_c.add(xi)
                    cands.append(xi)

            pur_set: set[int] = {int(x) for x in (pur_r or [])}
            if sid in lab_pur_by_sid:
                pur_set.update(lab_pur_by_sid[sid])
            clk_set: set[int] = {int(x) for x in (clk_r or [])}
            if sid in lab_clk_by_sid:
                clk_set.update(lab_clk_by_sid[sid])

            has_any_pur = len(pur_set) > 0
            has_any_clk = len(clk_set) > 0
            if has_any_pur:
                pop_counts["engaged_purchase_all_lt_1546477"] += 1
            elif has_any_clk:
                pop_counts["engaged_click_only_all_lt_1546477"] += 1
            else:
                pop_counts["impression_only_no_engagement_lt_1546477"] += 1
                continue

            if not q_clean and not include_empty_query_train:
                pop_counts["skipped_empty_query_engaged_lt_1546477"] += 1
                continue

            pur_in_pool = [c for c in cands if c in pur_set]
            clk_in_pool = [c for c in cands if c in clk_set]
            # Same-session hard negatives: candidates in the SAME session that were NEITHER clicked NOR purchased
            unengaged_negs = [c for c in cands if (c not in pur_set and c not in clk_set)]

            if pur_in_pool and unengaged_negs:
                is_pur_flag = 1
                positives = pur_in_pool
                pop_counts["retained_train_purchase_sessions"] += 1
            elif (not has_any_pur) and clk_in_pool and unengaged_negs:
                is_pur_flag = 0
                positives = clk_in_pool
                pop_counts["retained_train_click_only_sessions"] += 1
            else:
                pop_counts["skipped_no_inpool_pos_or_neg_lt_1546477"] += 1
                continue

            qid = intern_query(q_clean)
            train_sids.append(sid)
            train_times.append(t)
            train_is_pur.append(is_pur_flag)
            train_qids.append(qid)
            pos_raw_iks.extend(positives)
            pos_indptr.append(len(pos_raw_iks))
            neg_raw_iks.extend(unengaged_negs)
            neg_indptr.append(len(neg_raw_iks))

    del lab_pur_by_sid, lab_clk_by_sid
    pop_counts["retained_train_total_sessions"] = len(train_sids)
    if len(eval_query_by_sid) != len(eval_sids_needed):
        missing_n = len(eval_sids_needed) - len(eval_sids_needed.intersection(eval_query_by_sid.keys()))
        raise AssertionError(f"Missing {missing_n} eval session_ids when scanning sessions.parquet")

    dev_qids = np.array([intern_query(eval_query_by_sid[int(s)]) for s in dev_sp["session_ids"].tolist()], dtype=np.int32)
    tr138_qids = np.array(
        [intern_query(eval_query_by_sid[int(s)]) for s in tr138_sp["session_ids"].tolist()], dtype=np.int32
    )
    del eval_query_by_sid

    pos_raw_np = np.frombuffer(pos_raw_iks, dtype=np.int64).copy()
    neg_raw_np = np.frombuffer(neg_raw_iks, dtype=np.int64).copy()
    del pos_raw_iks, neg_raw_iks

    dev_cand_raw_ik = item_raw_key[dev_sp["cand_local_item"]]
    tr138_cand_raw_ik = item_raw_key[tr138_sp["cand_local_item"]]

    max_ik = int(
        max(
            int(pos_raw_np.max()) if len(pos_raw_np) > 0 else 0,
            int(neg_raw_np.max()) if len(neg_raw_np) > 0 else 0,
            int(dev_cand_raw_ik.max()) if len(dev_cand_raw_ik) > 0 else 0,
            int(tr138_cand_raw_ik.max()) if len(tr138_cand_raw_ik) > 0 else 0,
        )
    )
    needed_bmp = np.zeros(max_ik + 1, dtype=np.bool_)
    for arr_ik in (pos_raw_np, neg_raw_np, dev_cand_raw_ik, tr138_cand_raw_ik):
        if len(arr_ik) > 0:
            needed_bmp[arr_ik] = True

    needed_iks = np.flatnonzero(needed_bmp)
    n_docs = len(needed_iks) + 1  # doc_id 0 reserved for fallback "商品"
    ik_to_doc_id = np.zeros(max_ik + 1, dtype=np.int32)
    ik_to_doc_id[needed_iks] = np.arange(1, n_docs, dtype=np.int32)

    log_fn(
        f"[dataset] 3/4 Streaming items.parquet (STRICT 5-col allowlist, ZERO product_key) for {len(needed_iks):,} "
        f"referenced items (cgroup={cgroup_mem_gb()}GB)..."
    )
    doc_strings: list[str] = ["商品"] * n_docs
    matched_items = 0
    with_brand = 0
    with_cat = 0
    for batch in iter_parquet_batches_safe(
        ks_p / "items.parquet",
        columns=["item_key", "title", "brand_name", "category_key", "seller_key"],
        batch_size=1_000_000,
    ):
        iks_np = batch.column("item_key").to_numpy()
        in_range = (iks_np >= 0) & (iks_np <= max_ik)
        mask = np.zeros(len(iks_np), dtype=np.bool_)
        mask[in_range] = needed_bmp[iks_np[in_range]]
        if not np.any(mask):
            continue
        sub = batch.filter(pa.array(mask))
        for ik_r, ti_r, br_r, ck_r in zip(
            sub.column("item_key").to_pylist(),
            sub.column("title").to_pylist(),
            sub.column("brand_name").to_pylist(),
            sub.column("category_key").to_pylist(),
        ):
            did = int(ik_to_doc_id[int(ik_r)])
            if did > 0:
                b_clean = clean_ws(br_r)
                c_clean = clean_ws(ck_r)
                if b_clean and b_clean.lower() not in NULL_BRAND_STRINGS:
                    with_brand += 1
                if c_clean and c_clean.lower() not in NULL_CAT_STRINGS:
                    with_cat += 1
                doc_strings[did] = format_item_document(ti_r, br_r, ck_r)
                matched_items += 1

    del needed_bmp
    pos_doc_ids = ik_to_doc_id[pos_raw_np]
    neg_doc_ids = ik_to_doc_id[neg_raw_np]
    dev_cand_doc_ids = ik_to_doc_id[dev_cand_raw_ik]
    tr138_cand_doc_ids = ik_to_doc_id[tr138_cand_raw_ik]
    del pos_raw_np, neg_raw_np, ik_to_doc_id

    train_time_np = np.frombuffer(train_times, dtype=np.int32).copy()
    if len(train_time_np) > 0 and int(train_time_np.max()) >= TRAIN_CUT:
        raise AssertionError(f"FATAL TRAIN CUTOFF VIOLATION: max_time={int(train_time_np.max())} >= {TRAIN_CUT}")

    log_fn("[dataset] 4/4 Writing mmap UTF-8 banks and CSR arrays...")
    n_q, q_bytes = write_utf8_bank(query_list, out_p / "query_utf8.npy", out_p / "query_offsets.npy")
    n_d, d_bytes = write_utf8_bank(doc_strings, out_p / "doc_utf8.npy", out_p / "doc_offsets.npy")
    del query_list, doc_strings

    np.save(out_p / "train_session_ids.npy", np.frombuffer(train_sids, dtype=np.int64))
    np.save(out_p / "train_time_index.npy", train_time_np)
    np.save(out_p / "train_is_purchase.npy", np.frombuffer(train_is_pur, dtype=np.uint8))
    np.save(out_p / "train_query_id.npy", np.frombuffer(train_qids, dtype=np.int32))
    np.save(out_p / "train_pos_indptr.npy", np.frombuffer(pos_indptr, dtype=np.int64))
    np.save(out_p / "train_pos_doc_id.npy", pos_doc_ids)
    np.save(out_p / "train_neg_indptr.npy", np.frombuffer(neg_indptr, dtype=np.int64))
    np.save(out_p / "train_neg_doc_id.npy", neg_doc_ids)

    np.savez_compressed(
        out_p / "eval_dev5000.npz",
        session_ids=dev_sp["session_ids"],
        user_keys=np.array(dev_sp["user_keys"], dtype=object),
        cls_list=np.array(dev_sp["cls_list"], dtype=object),
        trap=dev_sp["trap"],
        gold_idx=dev_sp["gold_idx"],
        mp_rk=dev_sp["mp_rk"],
        pb_rk=dev_sp["pb_rk"],
        query_id=dev_qids,
        cand_indptr=dev_sp["cand_indptr"],
        cand_doc_id=dev_cand_doc_ids,
        cand_x37=dev_sp["cand_x37"],
        stage1_oof_logits=dev_s1_logits,
        sel_top24_indptr=dev_sel_ptr,
        sel_top24_global=dev_sel_glob,
    )
    np.savez_compressed(
        out_p / "eval_train138k.npz",
        session_ids=tr138_sp["session_ids"],
        user_keys=np.array(tr138_sp["user_keys"], dtype=object),
        cls_list=np.array(tr138_sp["cls_list"], dtype=object),
        trap=tr138_sp["trap"],
        gold_idx=tr138_sp["gold_idx"],
        mp_rk=tr138_sp["mp_rk"],
        pb_rk=tr138_sp["pb_rk"],
        query_id=tr138_qids,
        cand_indptr=tr138_sp["cand_indptr"],
        cand_doc_id=tr138_cand_doc_ids,
        cand_x37=tr138_sp["cand_x37"],
        stage1_oof_logits=tr138_s1_logits,
        sel_top24_indptr=tr138_sel_ptr,
        sel_top24_global=tr138_sel_glob,
        probe_rows=probe_rows,
    )

    meta = {
        "created_utc": now_utc_str(),
        "elapsed_sec": round(time.time() - t0, 2),
        "population_lt_1546477": pop_counts,
        "max_train_time_index": int(train_time_np.max()) if len(train_time_np) > 0 else -1,
        "min_train_time_index": int(train_time_np.min()) if len(train_time_np) > 0 else -1,
        "n_unique_queries": n_q,
        "query_utf8_mb": round(q_bytes / (1024**2), 2),
        "n_referenced_items": len(needed_iks),
        "matched_items_in_parquet": matched_items,
        "item_match_rate": round(matched_items / max(1, len(needed_iks)), 6),
        "item_nonnull_brand_rate": round(with_brand / max(1, matched_items), 5),
        "item_nonnull_category_rate": round(with_cat / max(1, matched_items), 5),
        "doc_utf8_mb": round(d_bytes / (1024**2), 2),
        "dev5000_total_candidates": int(dev_sp["cand_indptr"][-1]),
        "dev5000_blind_top24_pairs": int(len(dev_sel_glob)),
        "train138k_sessions": int(len(tr138_sp["session_ids"])),
        "train138k_blind_top24_pairs": int(len(tr138_sel_glob)),
        "train138k_probe_sessions": int(len(probe_rows)),
        "hard_locks": {
            "train_cutoff_strict_lt": TRAIN_CUT,
            "eval_split": "locked_dev5000_only",
            "test_19790_touched": False,
            "dev_holdout_15738_touched": False,
            "product_key_used": False,
            "items_parquet_columns": ["item_key", "title", "brand_name", "category_key", "seller_key"],
            "tabular_features_in_reranker": False,
            "label_blind_top24_selection": True,
        },
        "cgroup_mem_gb": cgroup_mem_gb(),
    }
    (out_p / "dataset_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_p / "_READY").write_text(now_utc_str() + "\n", encoding="utf-8")
    log_fn(
        f"[dataset] Cache READY in {meta['elapsed_sec']}s: "
        f"train_total={pop_counts['retained_train_total_sessions']:,} "
        f"(purchases={pop_counts['retained_train_purchase_sessions']:,}, "
        f"clicks={pop_counts['retained_train_click_only_sessions']:,}), "
        f"items={matched_items:,}/{len(needed_iks):,} (doc_mb={meta['doc_utf8_mb']}MB, mem={cgroup_mem_gb()}GB)."
    )
    return meta


class MmapDomainTrainSampler:
    """Stratified DDP pure-text sampler over `< 1,546,477` purchase + click sessions with same-session hard negatives."""

    def __init__(self, cache_dir: str | Path, num_negs: int = 3, lex_pool_cap: int = 16) -> None:
        cp = Path(cache_dir)
        self.query_bank = MmapUTF8Bank(cp / "query_utf8.npy", cp / "query_offsets.npy")
        self.doc_bank = MmapUTF8Bank(cp / "doc_utf8.npy", cp / "doc_offsets.npy")
        self.session_ids = np.load(cp / "train_session_ids.npy", mmap_mode="r")
        self.time_index = np.load(cp / "train_time_index.npy", mmap_mode="r")
        self.is_purchase = np.load(cp / "train_is_purchase.npy", mmap_mode="r")
        self.query_id = np.load(cp / "train_query_id.npy", mmap_mode="r")
        self.pos_indptr = np.load(cp / "train_pos_indptr.npy", mmap_mode="r")
        self.pos_doc_id = np.load(cp / "train_pos_doc_id.npy", mmap_mode="r")
        self.neg_indptr = np.load(cp / "train_neg_indptr.npy", mmap_mode="r")
        self.neg_doc_id = np.load(cp / "train_neg_doc_id.npy", mmap_mode="r")

        is_pur_mem = np.asarray(self.is_purchase)
        self.pur_indices = np.flatnonzero(is_pur_mem > 0)
        self.clk_indices = np.flatnonzero(is_pur_mem == 0)
        self.num_negs = int(num_negs)
        self.lex_pool_cap = int(lex_pool_cap)

    def __len__(self) -> int:
        return int(len(self.session_ids))

    def build_rank_session_schedule(
        self,
        total_steps: int,
        sessions_per_gpu_step: int,
        rank: int,
        world_size: int,
        purchase_frac: float = 0.50,
        seed: int = 20261223,
    ) -> np.ndarray:
        """Creates deterministic per-rank session index stream `[total_steps, sessions_per_gpu_step]` with zero rank overlap."""
        n_pur_per = max(1, min(sessions_per_gpu_step - 1, int(round(sessions_per_gpu_step * purchase_frac))))
        if len(self.clk_indices) == 0:
            n_pur_per = sessions_per_gpu_step
        elif len(self.pur_indices) == 0:
            n_pur_per = 0
        n_clk_per = sessions_per_gpu_step - n_pur_per

        def _stream_indices(pool: np.ndarray, count_per_step: int, salt: int) -> np.ndarray:
            if count_per_step <= 0:
                return np.empty((total_steps, 0), dtype=np.int64)
            need_global = total_steps * world_size * count_per_step
            chunks: list[np.ndarray] = []
            ep = 0
            collected = 0
            while collected < need_global:
                rng = np.random.default_rng(seed + salt * 10007 + ep * 97)
                perm = pool[rng.permutation(len(pool))]
                chunks.append(perm)
                collected += len(perm)
                ep += 1
            flat = np.concatenate(chunks, axis=0)[:need_global]
            grid = flat.reshape(total_steps, world_size, count_per_step)
            return grid[:, rank, :]

        pur_sched = _stream_indices(self.pur_indices, n_pur_per, salt=1)
        clk_sched = _stream_indices(self.clk_indices, n_clk_per, salt=2)
        return np.concatenate([pur_sched, clk_sched], axis=1).astype(np.int64)

    def sample_session_pairs(
        self,
        sess_idx: int,
        rng: np.random.Generator,
    ) -> tuple[list[tuple[str, str]], int]:
        """Returns `[(q, pos_doc), (q, neg_doc_1), ..., (q, neg_doc_K)]` and `is_purchase` (`0` or `1`).

        Hard negatives are sampled STRICTLY from `neg_doc_id[ns:ne]` (other candidates in the SAME session
        that were neither clicked nor purchased), prioritizing query-lexical-overlap same-session negatives
        plus 1 uniform same-session negative.
        """
        s = int(sess_idx)
        q_str = self.query_bank[int(self.query_id[s])] or "商品"
        is_pur = int(self.is_purchase[s])

        ps, pe = int(self.pos_indptr[s]), int(self.pos_indptr[s + 1])
        pos_pool = self.pos_doc_id[ps:pe]
        pos_did = int(pos_pool[int(rng.integers(0, len(pos_pool)))])

        ns, ne = int(self.neg_indptr[s]), int(self.neg_indptr[s + 1])
        neg_pool = np.asarray(self.neg_doc_id[ns:ne], dtype=np.int32)
        k = self.num_negs

        if len(neg_pool) <= k:
            if len(neg_pool) == k:
                chosen_negs = neg_pool[rng.permutation(k)].tolist()
            else:
                extra = neg_pool[rng.integers(0, len(neg_pool), size=(k - len(neg_pool)))]
                chosen_negs = np.concatenate([neg_pool, extra]).tolist()
        else:
            perm = neg_pool[rng.permutation(len(neg_pool))]
            probe = perm[: min(len(perm), self.lex_pool_cap)]
            q_chars = set(q_str)
            n_hard = max(1, k - 1)
            if q_chars and len(probe) > n_hard:
                overlaps = [len(q_chars.intersection(self.doc_bank[int(d)][:64])) for d in probe.tolist()]
                # Stable argsort on already-shuffled probe breaks ties uniformly at random
                hard_ord = np.argsort(-np.asarray(overlaps, dtype=np.int32), kind="mergesort")
                hard_picks = [int(probe[int(i)]) for i in hard_ord[:n_hard].tolist()]
                rem = [int(d) for d in perm.tolist() if int(d) not in set(hard_picks)]
                rand_picks = rem[: (k - len(hard_picks))]
                chosen_negs = hard_picks + rand_picks
            else:
                chosen_negs = [int(x) for x in perm[:k].tolist()]

        pairs: list[tuple[str, str]] = [(q_str, self.doc_bank[pos_did])]
        for nd in chosen_negs:
            pairs.append((q_str, self.doc_bank[int(nd)]))
        return pairs, is_pur
