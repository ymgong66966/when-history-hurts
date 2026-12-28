#!/usr/bin/env python3
"""Pass-4 Gate-1: Strictly Causal (< TRAIN_CUT = 1,546,477) 30d Block E (`user_demo`) Builder.

Builds `holdout_15738_block_e.npz` and `test_19790_block_e.npz` (18d candidate demographic priors +
12d session demographic indicators) using the exact Track-2 `DemographicPriorAccumulator` and
`users_train.jsonl` (`ks-v1:` SHA256[:16] user_key hash; zero raw user_id, zero product_key).
Hard-asserts full `dev5000` (n=5,000) parity `max_abs_err < 1e-4` against archived
`rl_v12_signals/track2/user_demo.npz` and forbids any model checkpoint loading.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import datetime
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import torch


def _forbid_torch_load(*_a: Any, **_kw: Any) -> Any:
    raise PermissionError("GATE-1 REDLINE: torch.load / model checkpoint loading is strictly prohibited!")


torch.load = _forbid_torch_load

from whh.models.components.listwise_core import TEST_CUT, TRAIN_CUT, publish_artifact, verify_artifact_nonempty  # noqa: E402
from whh.data.kuaisearch.blocks.entity_def import N_BUCKETS, WARMUP_BUCKETS, WARMUP_CUT  # noqa: E402
from whh.data.kuaisearch.blocks.entity_def.block_e_user_demo import (  # noqa: E402
    BLOCK_E_CAND_DIM,
    BLOCK_E_FEATURE_NAMES,
    DemographicPriorAccumulator,
    build_sess_demo12_array,
    load_users_demographics_jsonl,
)
from whh.data.kuaisearch.blocks.entity_def.paths import (  # noqa: E402
    assert_strict_train_cut_w2v_manifest,
    iter_parquet_batches_safe,
    read_parquet_safe,
)
from whh import config as whh_config

BAD_BRAND_STR = frozenset(
    {"null", "none", "其他", "其他/other", "无", "无品牌", "others", "other", "品牌", "暂无", "不详", "-", "unknown", ""}
)


class _SplitNS(SimpleNamespace):
    def __len__(self) -> int:
        return int(len(self.session_ids))


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("EvalCSRSplit", "CausalHistoryCSR", "PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats"):
            return _SplitNS
        if module.startswith("numpy._core") and int(np.__version__.split(".")[0]) < 2:
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


def _clean_meta_str(val: Any, is_null_flag: Any = None) -> str:
    if is_null_flag and str(is_null_flag).strip().lower() not in ("", "false", "0", "none"):
        return ""
    s = " ".join(str(val or "").strip().split())
    return "" if s.lower() in BAD_BRAND_STR else s


def _sha256_bytes(path: Path) -> tuple[str, int]:
    b = path.read_bytes()
    return hashlib.sha256(b).hexdigest(), len(b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-root", default="/tmp/p4_cache")
    ap.add_argument("--out-dir", default="/tmp/p4_block_e_out")
    ap.add_argument(
        "--artifact-out-dir",
        default=str(whh_config.output_path("runs", "pass4_blind_eval", "feature_caches")),
    )
    args = ap.parse_args()
    t0 = time.time()

    cr = Path(args.cache_root)
    ks_p = cr / "kuaisearch"
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    assert not list(cr.rglob("*.pt")) and not list(cr.rglob("*.cbm")), "Gate-1 cache-root must contain zero model checkpoints!"
    assert not (ks_p / "item_key_map.parquet").exists() and not (ks_p / "seller_key_map.parquet").exists()

    manifest = json.loads((cr / "core/cache_manifest.json").read_text(encoding="utf-8"))
    assert_strict_train_cut_w2v_manifest(manifest)

    with open(cr / "core/splits_core.pkl", "rb") as fh:
        raw_core = _SafeUnpickler(fh).load()
    raw_core.pop("item_prod_key", None)
    tr_sp, dv_sp = raw_core["train"], raw_core["dev5000"]
    base_rk = np.asarray(raw_core["item_raw_key"], dtype=np.int64)
    del raw_core

    with open(cr / "prep/eval_splits_prep.pkl", "rb") as fh:
        ep = _SafeUnpickler(fh).load()
    ep.pop("item_prod_key", None)
    ho_sp, te_sp = ep["holdout_15738"], ep["test_19790"]
    eval_rk = np.asarray(ep["ext_item_raw_key"], dtype=np.int64)
    del ep

    for sp in (tr_sp, dv_sp, ho_sp, te_sp):
        for k_drop in ("cand_feat_id", "cand_feat_id13", "cand_feat_id12", "cand_feat_id18", "item_prod_key"):
            sp.__dict__.pop(k_drop, None)

    n_orig_items = len(base_rk) - 1
    n_ext_items = len(eval_rk) - 1
    assert len(dv_sp) == 5_000 and len(ho_sp) == 15_738 and len(te_sp) == 19_790
    assert np.array_equal(eval_rk[: n_orig_items + 1], base_rk)

    dev_split_obj = json.loads((ks_p / "dev_split_sids.json").read_text(encoding="utf-8"))
    locked_dev5000_set = {int(x) for x in dev_split_obj["dev5000"]}
    dev_holdout_set = {int(x) for x in dev_split_obj["dev_holdout"]}
    assert dv_sp.session_ids.tolist() == [int(x) for x in dev_split_obj["dev5000"]]
    assert set(ho_sp.session_ids.tolist()) == dev_holdout_set
    assert set(te_sp.session_ids.tolist()).isdisjoint(locked_dev5000_set | dev_holdout_set | set(tr_sp.session_ids.tolist()))

    print("[Gate1-BlockE 1/5] Loading users_train.jsonl via ks-v1: SHA256[:16] user_key...", flush=True)
    user_map, user_meta = load_users_demographics_jsonl(ks_p / "users_train.jsonl")
    dv_sess_demo, dv_sess_g, dv_sess_a, dv_sess_p = build_sess_demo12_array(list(dv_sp.user_keys), user_map)
    ho_sess_demo, ho_sess_g, ho_sess_a, ho_sess_p = build_sess_demo12_array(list(ho_sp.user_keys), user_map)
    te_sess_demo, te_sess_g, te_sess_a, te_sess_p = build_sess_demo12_array(list(te_sp.user_keys), user_map)

    print("[Gate1-BlockE 2/5] Reconstructing exact < TRAIN_CUT (1,546,477) buckets & active items...", flush=True)
    orig_item_to_local = {int(ik): lid for lid, ik in enumerate(base_rk[1:].tolist(), start=1)}
    tr_lab = read_parquet_safe(
        ks_p / "labels.parquet",
        columns=["session_id", "part", "row_type", "purchase_item_key"],
        filters=[("part", "=", "train"), ("row_type", "=", "purchase")],
    ).to_pylist()
    first_tr_pik: dict[int, int] = {}
    for r in tr_lab:
        first_tr_pik.setdefault(int(r["session_id"]), int(r["purchase_item_key"]))
    del tr_lab

    pur_tr_time: dict[int, int] = {}
    interacted_item_cnt: collections.Counter[int] = collections.Counter()
    lt_train_sessions: list[tuple[int, int, str, list[int], list[int], list[int]]] = []
    ho_sids_set = set(int(x) for x in ho_sp.session_ids.tolist())
    te_sids_set = set(int(x) for x in te_sp.session_ids.tolist())
    min_ho_t = 10**12
    min_te_t = 10**12

    for batch in iter_parquet_batches_safe(
        ks_p / "sessions.parquet",
        columns=["session_id", "user_key", "time_index", "part", "candidates", "clicked", "purchased"],
        batch_size=500_000,
    ):
        for sid_r, u_r, t_r, p_r, c_r, clk_r, pur_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("user_key").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("part").to_pylist(),
            batch.column("candidates").to_pylist(),
            batch.column("clicked").to_pylist(),
            batch.column("purchased").to_pylist(),
        ):
            sid = int(sid_r)
            t = int(t_r)
            if sid in ho_sids_set:
                min_ho_t = min(min_ho_t, t)
            elif sid in te_sids_set:
                min_te_t = min(min_te_t, t)
            if p_r != "train" or t >= TRAIN_CUT:
                continue
            assert sid not in locked_dev5000_set and sid not in dev_holdout_set and sid not in te_sids_set
            cands = [int(x) for x in (c_r or [])]
            clks = [int(x) for x in (clk_r or [])]
            purs = [int(x) for x in (pur_r or [])]
            if sid in first_tr_pik and first_tr_pik[sid] in cands:
                pur_tr_time[sid] = t
            for x in clks:
                interacted_item_cnt[x] += 1
            for x in purs:
                interacted_item_cnt[x] += 2
            lt_train_sessions.append((t, sid, str(u_r), cands, clks, purs))

    assert min_ho_t >= TRAIN_CUT and min_te_t >= TEST_CUT, f"Eval split time boundary violation: ho={min_ho_t}, te={min_te_t}"
    valid_tr_sids = sorted(pur_tr_time.keys(), key=lambda s: (pur_tr_time[s], s))
    bucket_edges = [pur_tr_time[valid_tr_sids[int(i * len(valid_tr_sids) / N_BUCKETS)]] for i in range(N_BUCKETS)]
    bucket_edges.append(TRAIN_CUT)
    assert bucket_edges[WARMUP_BUCKETS] == WARMUP_CUT
    assert [s for s in valid_tr_sids if pur_tr_time[s] >= WARMUP_CUT] == tr_sp.session_ids.tolist()
    inner_cuts = bucket_edges[1:N_BUCKETS]
    del first_tr_pik, pur_tr_time, valid_tr_sids

    for batch in iter_parquet_batches_safe(
        ks_p / "user_events.parquet",
        columns=["session_id", "time_index", "type", "item_key"],
        batch_size=1_000_000,
    ):
        for esid_r, t_r, ty_r, ik_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("type").to_pylist(),
            batch.column("item_key").to_pylist(),
        ):
            te = int(t_r)
            if te >= TRAIN_CUT or ik_r is None:
                continue
            esid = int(esid_r)
            assert esid not in locked_dev5000_set and esid not in dev_holdout_set and esid not in te_sids_set
            interacted_item_cnt[int(ik_r)] += 2 if ty_r == "purchase" else 1

    extra_graph_items = sorted(ik for ik, cnt in interacted_item_cnt.items() if (ik not in orig_item_to_local and cnt >= 2))
    n_graph_items = 1 + n_orig_items + len(extra_graph_items)
    item_key_to_gid: dict[int, int] = dict(orig_item_to_local)
    for off, ik in enumerate(extra_graph_items, start=1):
        item_key_to_gid[ik] = n_orig_items + off
    del interacted_item_cnt

    # Map extended eval local items [0..n_ext_items]:
    # - base items [1..n_orig_items] -> 1..n_orig_items
    # - delta items seen >=2 weighted times <TRAIN_CUT -> exact graph gid in item_key_to_gid
    # - pure cold delta items -> appended gids >= n_graph_items (zero item counts, exact cat/seller/brand priors)
    orig_local_to_gid = np.arange(n_orig_items + 1, dtype=np.int64)
    eval_local_to_gid = np.zeros(n_ext_items + 1, dtype=np.int64)
    eval_local_to_gid[: n_orig_items + 1] = orig_local_to_gid
    cold_eval_ik_to_gid: dict[int, int] = {}
    for lid in range(n_orig_items + 1, n_ext_items + 1):
        ik = int(eval_rk[lid])
        gid = item_key_to_gid.get(ik)
        if gid is None:
            gid = cold_eval_ik_to_gid.setdefault(ik, n_graph_items + len(cold_eval_ik_to_gid))
        eval_local_to_gid[lid] = gid
    n_total_items = n_graph_items + len(cold_eval_ik_to_gid)

    print(
        f"[Gate1-BlockE 3/5] Streaming permitted items.parquet metadata (graph_items={n_graph_items:,}, cold_eval_delta={len(cold_eval_ik_to_gid):,})...",
        flush=True,
    )
    max_needed_ik = max(max(item_key_to_gid.keys()), int(eval_rk.max()))
    needed_bmp = np.zeros(max_needed_ik + 1, dtype=np.bool_)
    for ik in item_key_to_gid:
        if ik >= 0:
            needed_bmp[ik] = True
    for ik in cold_eval_ik_to_gid:
        if ik >= 0:
            needed_bmp[ik] = True

    item_to_cat = np.zeros(n_total_items, dtype=np.int32)
    item_to_sel = np.zeros(n_total_items, dtype=np.int32)
    item_to_brand = np.zeros(n_total_items, dtype=np.int32)
    cat_vocab: dict[str, int] = {}
    sel_vocab: dict[int, int] = {}
    brand_vocab: dict[str, int] = {}
    deferred_cold_meta: list[tuple[int, str, int | None, str]] = []

    for batch in iter_parquet_batches_safe(
        ks_p / "items.parquet",
        columns=["item_key", "category_l2", "category_l3", "category_key", "brand_name", "brand_is_null", "seller_key"],
        batch_size=500_000,
    ):
        iks_np = batch.column("item_key").to_numpy()
        in_b = (iks_np >= 0) & (iks_np <= max_needed_ik)
        keep_m = np.zeros(len(iks_np), dtype=np.bool_)
        keep_m[in_b] = needed_bmp[iks_np[in_b]]
        if not np.any(keep_m):
            continue
        sub = batch.filter(pa.array(keep_m))
        for ik_r, l2_r, l3_r, ck_r, br_r, bn_r, sk_r in zip(
            sub.column("item_key").to_pylist(),
            sub.column("category_l2").to_pylist(),
            sub.column("category_l3").to_pylist(),
            sub.column("category_key").to_pylist(),
            sub.column("brand_name").to_pylist(),
            sub.column("brand_is_null").to_pylist(),
            sub.column("seller_key").to_pylist(),
        ):
            ik = int(ik_r)
            ck_c = _clean_meta_str(ck_r) or _clean_meta_str(l3_r) or _clean_meta_str(l2_r)
            br_c = _clean_meta_str(br_r, bn_r)
            ski = int(sk_r) if sk_r is not None else None
            gid_tr = item_key_to_gid.get(ik)
            if gid_tr is not None:
                if ck_c:
                    item_to_cat[gid_tr] = cat_vocab.setdefault(ck_c, len(cat_vocab) + 1)
                if ski is not None:
                    item_to_sel[gid_tr] = sel_vocab.setdefault(ski, len(sel_vocab) + 1)
                if br_c:
                    item_to_brand[gid_tr] = brand_vocab.setdefault(br_c, len(brand_vocab) + 1)
            else:
                deferred_cold_meta.append((cold_eval_ik_to_gid[ik], ck_c, ski, br_c))

    for gid_c, ck_c, ski, br_c in deferred_cold_meta:
        if ck_c:
            item_to_cat[gid_c] = cat_vocab.setdefault(ck_c, len(cat_vocab) + 1)
        if ski is not None:
            item_to_sel[gid_c] = sel_vocab.setdefault(ski, len(sel_vocab) + 1)
        if br_c:
            item_to_brand[gid_c] = brand_vocab.setdefault(br_c, len(brand_vocab) + 1)
    del needed_bmp, deferred_cold_meta

    print(f"[Gate1-BlockE 4/5] Accumulating {len(lt_train_sessions):,} < TRAIN_CUT sessions into DemographicPriorAccumulator...", flush=True)
    lt_train_sessions.sort(key=lambda x: (x[0], x[1]))
    demo_imp_b: list[tuple[list[int], list[int], list[int], list[int]]] = [([], [], [], []) for _ in range(N_BUCKETS)]
    demo_clk_b: list[tuple[list[int], list[int], list[int], list[int]]] = [([], [], [], []) for _ in range(N_BUCKETS)]
    demo_pur_b: list[tuple[list[int], list[int], list[int], list[int]]] = [([], [], [], []) for _ in range(N_BUCKETS)]

    for t, _, uk, cands, clks, purs in lt_train_sessions:
        b = bisect.bisect_right(inner_cuts, t)
        u_rec = user_map.get(uk)
        gi, ai, pi = (u_rec[0], u_rec[1], u_rec[2]) if u_rec is not None else (0, 0, 0)
        imp_l, clk_l, pur_l = demo_imp_b[b], demo_clk_b[b], demo_pur_b[b]
        for ci in cands:
            gid = item_key_to_gid.get(ci, 0)
            if gid > 0:
                imp_l[0].append(gid); imp_l[1].append(gi); imp_l[2].append(ai); imp_l[3].append(pi)
        for ci in clks:
            gid = item_key_to_gid.get(ci, 0)
            if gid > 0:
                clk_l[0].append(gid); clk_l[1].append(gi); clk_l[2].append(ai); clk_l[3].append(pi)
        for pi_ik in purs:
            gid = item_key_to_gid.get(pi_ik, 0)
            if gid > 0:
                pur_l[0].append(gid); pur_l[1].append(gi); pur_l[2].append(ai); pur_l[3].append(pi)
    n_lt_train = len(lt_train_sessions)
    del lt_train_sessions

    demo_acc = DemographicPriorAccumulator(
        n_items=n_total_items,
        n_cats=len(cat_vocab) + 1,
        n_sellers=len(sel_vocab) + 1,
        n_brands=len(brand_vocab) + 1,
    )
    for b_idx in range(N_BUCKETS):
        im_t, cl_t, pu_t = demo_imp_b[b_idx], demo_clk_b[b_idx], demo_pur_b[b_idx]
        demo_acc.add_bucket_events(
            np.array(im_t[0], dtype=np.int32), np.array(im_t[1], dtype=np.int32), np.array(im_t[2], dtype=np.int32), np.array(im_t[3], dtype=np.int32),
            np.array(cl_t[0], dtype=np.int32), np.array(cl_t[1], dtype=np.int32), np.array(cl_t[2], dtype=np.int32), np.array(cl_t[3], dtype=np.int32),
            np.array(pu_t[0], dtype=np.int32), np.array(pu_t[1], dtype=np.int32), np.array(pu_t[2], dtype=np.int32), np.array(pu_t[3], dtype=np.int32),
            item_to_cat=item_to_cat, item_to_sel=item_to_sel, item_to_brand=item_to_brand,
        )
    del demo_imp_b, demo_clk_b, demo_pur_b

    print("[Gate1-BlockE 5/5] Scoring dev5000 (parity gate) + holdout_15738 + test_19790...", flush=True)
    dv_demo = np.zeros((int(dv_sp.cand_indptr[-1]), BLOCK_E_CAND_DIM), dtype=np.float16)
    ho_demo = np.zeros((int(ho_sp.cand_indptr[-1]), BLOCK_E_CAND_DIM), dtype=np.float16)
    te_demo = np.zeros((int(te_sp.cand_indptr[-1]), BLOCK_E_CAND_DIM), dtype=np.float16)

    demo_acc.score_split_rows(
        dv_sp, np.arange(len(dv_sp), dtype=np.int64), dv_sess_g, dv_sess_a, dv_sess_p,
        orig_local_to_gid, item_to_cat, item_to_sel, item_to_brand, dv_demo,
    )
    demo_acc.score_split_rows(
        ho_sp, np.arange(len(ho_sp), dtype=np.int64), ho_sess_g, ho_sess_a, ho_sess_p,
        eval_local_to_gid, item_to_cat, item_to_sel, item_to_brand, ho_demo,
    )
    demo_acc.score_split_rows(
        te_sp, np.arange(len(te_sp), dtype=np.int64), te_sess_g, te_sess_a, te_sess_p,
        eval_local_to_gid, item_to_cat, item_to_sel, item_to_brand, te_demo,
    )

    with np.load(cr / "track2/user_demo.npz", allow_pickle=False) as z_ref:
        assert np.array_equal(z_ref["dev_session_ids"], dv_sp.session_ids)
        ref_dv_demo = z_ref["dev_demo"]
        ref_dv_sess = z_ref["dev_sess_demo"]
        mu_e = z_ref["mean"].astype(np.float32)
        sd_e = z_ref["std"].astype(np.float32)
        fnames = np.array(BLOCK_E_FEATURE_NAMES)

    cand_max_err = float(np.max(np.abs(dv_demo.astype(np.float32) - ref_dv_demo.astype(np.float32))))
    sess_max_err = float(np.max(np.abs(dv_sess_demo.astype(np.float16).astype(np.float32) - ref_dv_sess.astype(np.float32))))
    print(f"[Gate1-BlockE] dev5000 full 5,000-session parity: cand_max_abs_err={cand_max_err:.8f}, sess_max_abs_err={sess_max_err:.8f}", flush=True)
    assert cand_max_err < 1e-4 and sess_max_err < 1e-4, (
        f"GATE 1 FAILED: dev5000 Block E parity drift cand={cand_max_err}, sess={sess_max_err} >= 1e-4!"
    )
    assert all(np.all(np.isfinite(x)) for x in (ho_demo, ho_sess_demo, te_demo, te_sess_demo))

    out_files = ("holdout_15738_block_e.npz", "test_19790_block_e.npz")
    for fn, sp, c_arr, s_arr, pref in (
        ("holdout_15738_block_e.npz", ho_sp, ho_demo, ho_sess_demo.astype(np.float16), "holdout_15738"),
        ("test_19790_block_e.npz", te_sp, te_demo, te_sess_demo.astype(np.float16), "test_19790"),
    ):
        short = "holdout" if "holdout" in pref else "test"
        payload = {
            "session_ids": sp.session_ids,
            f"{pref}_session_ids": sp.session_ids,
            f"{short}_session_ids": sp.session_ids,
            "cand_indptr": sp.cand_indptr,
            "cand_demo": c_arr,
            f"{pref}_demo": c_arr,
            f"{short}_demo": c_arr,
            "sess_demo": s_arr,
            f"{pref}_sess_demo": s_arr,
            f"{short}_sess_demo": s_arr,
            "mean": mu_e,
            "std": sd_e,
            "feature_names": fnames,
        }
        np.savez_compressed(out_p / fn, **payload)

    inv: dict[str, Any] = {}
    for fn in out_files:
        sha, sz = _sha256_bytes(out_p / fn)
        inv[fn] = {"sha256": sha, "bytes": sz, "artifact_uri": f"{args.artifact_out_dir.rstrip('/')}/{fn}"}

    audit = {
        "gate": "Gate 1 — Exact Causal (< TRAIN_CUT = 1,546,477) 30d Block E (user_demo)",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "elapsed_sec": round(time.time() - t0, 2),
        "train_cut": TRAIN_CUT,
        "test_cut": TEST_CUT,
        "lt_train_sessions_accumulated": n_lt_train,
        "min_holdout_time_index": int(min_ho_t),
        "min_test_time_index": int(min_te_t),
        "zero_future_leakage": True,
        "product_key_used": False,
        "banned_key_maps_touched": False,
        "zero_model_checkpoints_loaded": True,
        "user_demographics_meta": user_meta,
        "dev5000_full_5000sess_parity": {
            "n_sessions": 5000,
            "n_candidates": int(dv_sp.cand_indptr[-1]),
            "cand_demo18_max_abs_err": cand_max_err,
            "sess_demo12_max_abs_err": sess_max_err,
            "tol": 1e-4,
            "passed": True,
        },
        "files": inv,
    }
    audit_p = out_p / "block_e_cache_audit.json"
    audit_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for fn in (*out_files, "block_e_cache_audit.json"):
        artifact_uri = f"{args.artifact_out_dir.rstrip('/')}/{fn}"
        publish_artifact(out_p / fn, artifact_uri, check=True)
        verify_artifact_nonempty(artifact_uri)
    publish_artifact(Path(__file__).resolve(), f"{args.artifact_out_dir.rstrip('/')}/code/build_pass4_block_e.py", check=True)
    print(f"[GATE1-BLOCKE-DONE] cand_max_abs_err={cand_max_err:.8f} files={json.dumps(inv)}", flush=True)


if __name__ == "__main__":
    main()
