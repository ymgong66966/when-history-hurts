"""Exact 37-dimensional strictly causal feature pipeline ported 1:1 from run_v7_rich.py + v8 aug37.

Safety invariants enforced at runtime:
1. NEVER loads or touches item_key_map.parquet or seller_key_map.parquet.
2. NEVER builds, touches, or evaluates dev_holdout (15,738 sessions in dev_split_sids.json["dev_holdout"]).
3. Strictly causal temporal cutoffs: user history < T, train/dev5000 funnel stats < DEV_CUT,
   test_19790 funnel stats < TEST_CUT, z-score standardization fitted strictly on TRAIN_ROWS only.
4. Verifies exact mem_pop baseline MRR parity to 4 decimal places on dev5000 (0.3424) and test_19790 (0.3577),
   plus exact 19,790-row session_id and baseline rank parity against v7_alwayson_test_ranks.jsonl.
"""
from __future__ import annotations

import bisect
import collections
import gc
import json
import math
import os
import random
from typing import Any, Callable

import numpy as np
import pyarrow.parquet as pq

BANNED_MAP_FILES = ("item_key_map.parquet", "seller_key_map.parquet")
ALLOWED_PARQUET_FILES = (
    "labels.parquet",
    "sessions.parquet",
    "user_events.parquet",
    "items.parquet",
)

BAD_STR = {
    "null", "none", "其他", "无", "无品牌", "others", "other",
    "品牌", "暂无", "不详", "-", "unknown", "",
}
N_BUCKETS = 10
WARMUP_BUCKETS = 2

FEATURE_NAMES_37: tuple[str, ...] = (
    # [0..12]: 13 user history & transfer features (strictly < T)
    "exact_buy",
    "exact_clk",
    "recency_inv_rank",
    "log_hist_item_cnt",
    "log_age_gap",
    "same_brand",
    "same_l3_buy",
    "same_l3_clk",
    "same_seller",
    "max_jaccard_buy",
    "max_jaccard_clk",
    "cross_jaccard_buy_non_hb",
    "cross_jaccard_clk_non_hk",
    # [13..15]: 3 basic popularity & BM25 features
    "log_item_pur_prior",
    "neg_log_bm25_rk",
    "bm25_within_sess_z",
    # [16..20]: 5 user/session behavior context features
    "user_repeat_rate",
    "user_buy_rate",
    "user_l3_concentration",
    "log_user_prior_len",
    "session_has_hist_cand",
    # [21..33]: 13 rich strictly causal funnel features
    "log_item_imp",
    "log_item_clk",
    "smoothed_item_ctr",
    "smoothed_item_cvr",
    "smoothed_item_purch_rate_x10",
    "log_qi_imp",
    "log_qi_clk",
    "log_qi_pur",
    "smoothed_qi_ctr",
    "smoothed_qi_purch_rate_x10",
    "log_seller_pur",
    "smoothed_seller_ctr",
    "smoothed_seller_cvr",
    # [34..36]: 3 within-session relative base_prior features (aug37)
    "bp_centered",
    "bp_vs_session_max",
    "bp_vs_old_max",
)
assert len(FEATURE_NAMES_37) == 37


def char_bigrams(s: str) -> list[str]:
    s_clean = "".join(ch for ch in s.lower() if not ch.isspace())
    return [s_clean[k : k + 2] for k in range(len(s_clean) - 1)] or ([s_clean] if s_clean else [])


def augment_row_37(feats_34: np.ndarray, base_prior: np.ndarray) -> np.ndarray:
    """Exact 37-dim feature augmentation matching run_v8_single_arm.py / run_v8_attribution.py."""
    if feats_34.ndim != 2 or feats_34.shape[1] != 34:
        raise ValueError(f"Expected feats_34 shape (N, 34), got {feats_34.shape}")
    if base_prior.ndim != 1 or base_prior.shape[0] != feats_34.shape[0]:
        raise ValueError(f"Mismatched base_prior shape {base_prior.shape} vs {feats_34.shape}")
    f = np.asarray(feats_34, dtype=np.float32)
    bp = np.asarray(base_prior, dtype=np.float32)
    iso = (f[:, 0] > 0.5) | (f[:, 1] > 0.5)
    bpc = bp - np.float32(bp.mean())
    bpm = bp - np.float32(bp.max())
    bpo = (bp - np.float32(bp[iso].max())) if bool(iso.any()) else np.zeros_like(bp, dtype=np.float32)
    out = np.column_stack([f, bpc, bpm, bpo]).astype(np.float32, copy=False)
    return out


def get_row_x37(row: dict[str, Any]) -> np.ndarray:
    if "x37" in row:
        return row["x37"]
    return augment_row_37(row["feats"], row["base_prior"])


def compute_train_zscore_stats(
    train_rows: list[dict[str, Any]],
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute column-wise mean and std strictly on TRAIN_ROWS candidate vectors (float64 accumulation)."""
    if not train_rows:
        raise ValueError("train_rows must be non-empty")
    n_total = 0
    sum_x = np.zeros(37, dtype=np.float64)
    for r in train_rows:
        x = get_row_x37(r).astype(np.float64, copy=False)
        sum_x += x.sum(axis=0)
        n_total += x.shape[0]
    if n_total == 0:
        raise ValueError("No candidates in train_rows")
    mean = sum_x / float(n_total)

    sum_sq = np.zeros(37, dtype=np.float64)
    for r in train_rows:
        x = get_row_x37(r).astype(np.float64, copy=False)
        diff = x - mean
        sum_sq += (diff * diff).sum(axis=0)
    var = np.maximum(sum_sq / float(n_total), 0.0)
    std = np.maximum(np.sqrt(var), eps)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize_37(
    x37: np.ndarray,
    mean_37: np.ndarray,
    std_37: np.ndarray,
) -> np.ndarray:
    return ((np.asarray(x37, dtype=np.float32) - mean_37) / std_37).astype(np.float32, copy=False)


def verify_split_disjointness(
    train_sids: list[int],
    dev5000_sids: list[int],
    dev_holdout_sids: list[int],
    test_sids: list[int],
) -> None:
    sets = {
        "train": set(train_sids),
        "dev5000": set(dev5000_sids),
        "dev_holdout": set(dev_holdout_sids),
        "test_19790": set(test_sids),
    }
    for name, sids in [
        ("train", train_sids),
        ("dev5000", dev5000_sids),
        ("dev_holdout", dev_holdout_sids),
        ("test_19790", test_sids),
    ]:
        if len(sets[name]) != len(sids):
            raise AssertionError(f"Duplicate session_ids detected inside split {name}")
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            if overlap:
                raise AssertionError(
                    f"Split leakage between {names[i]} and {names[j]}: {len(overlap)} overlapping sids"
                )


def _safe_parquet_path(ks_dir: str, filename: str) -> str:
    base = os.path.basename(filename)
    if base in BANNED_MAP_FILES:
        raise PermissionError(f"Access to banned raw key-map file {base!r} is strictly prohibited!")
    if base not in ALLOWED_PARQUET_FILES:
        raise ValueError(f"Unexpected parquet file requested: {base!r}")
    return os.path.join(ks_dir, base)


def build_v7_causal_datasets(
    ks_dir: str,
    dev_split_sids_path: str,
    v7_test_ranks_jsonl_path: str | None = None,
    log_fn: Callable[[str], None] = print,
    expected_dev5000_mem_pop_mrr: float | None = 0.3424,
    expected_test_mem_pop_mrr: float | None = 0.3577,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build exact 37-dim causal TRAIN_ROWS (138,261), DEV_ROWS (5,000), and TEST_ROWS (19,790).

    Reproduces run_v7_rich.py lines 37..343 + v8 aug37 bit-for-bit while strictly
    excluding dev_holdout (15,738 sessions) and banned key-map files.
    """
    with open(dev_split_sids_path, "r", encoding="utf-8") as fh:
        dev_split_obj = json.load(fh)
    locked_dev5000_sids: list[int] = [int(x) for x in dev_split_obj["dev5000"]]
    locked_dev_holdout_sids: list[int] = [int(x) for x in dev_split_obj["dev_holdout"]]
    locked_dev_holdout_set = set(locked_dev_holdout_sids)

    log_fn("1. Loading purchase labels (train/dev/test)...")
    lab_all = pq.read_table(
        _safe_parquet_path(ks_dir, "labels.parquet"),
        columns=["session_id", "part", "row_type", "purchase_item_key", "target_class_item"],
        filters=[("row_type", "=", "purchase")],
    ).to_pylist()
    first_by: dict[str, dict[int, dict[str, Any]]] = {"train": {}, "dev": {}, "test": {}}
    for r in lab_all:
        p = r["part"]
        if p in first_by:
            first_by[p].setdefault(r["session_id"], r)
    del lab_all
    all_purch_sids = set(first_by["train"]) | set(first_by["dev"]) | set(first_by["test"])
    log_fn(
        f'Purchase labels: train={len(first_by["train"])}, '
        f'dev={len(first_by["dev"])}, test={len(first_by["test"])}'
    )

    log_fn("2. Scanning sessions.parquet to establish strict temporal cutoffs...")
    ses_purch: dict[int, tuple[str, int, str, list[int]]] = {}
    for b in pq.ParquetFile(_safe_parquet_path(ks_dir, "sessions.parquet")).iter_batches(
        columns=["session_id", "user_key", "time_index", "query", "candidates"],
        batch_size=500000,
    ):
        for sid, u, t, q, c in zip(
            b.column("session_id").to_pylist(),
            b.column("user_key").to_pylist(),
            b.column("time_index").to_pylist(),
            b.column("query").to_pylist(),
            b.column("candidates").to_pylist(),
        ):
            if sid in all_purch_sids:
                ses_purch[sid] = (u, t, q or "", list(c))

    valid_by: dict[str, list[int]] = {}
    for p in ("train", "dev", "test"):
        v = [
            sid
            for sid, lr in first_by[p].items()
            if sid in ses_purch and lr["purchase_item_key"] in ses_purch[sid][3]
        ]
        v.sort(key=lambda sid: (ses_purch[sid][1], sid))
        valid_by[p] = v

    dev_cut = ses_purch[valid_by["dev"][0]][1]
    test_cut = ses_purch[valid_by["test"][0]][1]
    last_train_t = ses_purch[valid_by["train"][-1]][1]
    assert last_train_t < dev_cut < test_cut, f"Temporal order violated: {last_train_t}, {dev_cut}, {test_cut}"

    bucket_edges = [
        ses_purch[valid_by["train"][int(i * len(valid_by["train"]) / N_BUCKETS)]][1]
        for i in range(N_BUCKETS)
    ]
    bucket_edges.append(dev_cut)
    warmup_cut = bucket_edges[WARMUP_BUCKETS]
    sel_tr = [sid for sid in valid_by["train"] if ses_purch[sid][1] >= warmup_cut]
    sel_dv = sorted(
        random.Random(42).sample(valid_by["dev"], min(5000, len(valid_by["dev"]))),
        key=lambda sid: (ses_purch[sid][1], sid),
    )
    sel_te = valid_by["test"]

    assert sel_dv == locked_dev5000_sids, "sel_dv does not match locked dev_split_sids.json['dev5000']!"
    verify_split_disjointness(sel_tr, sel_dv, locked_dev_holdout_sids, sel_te)
    log_fn(
        f"Splits verified: train={len(sel_tr)} (t>={warmup_cut}, max_train_t={last_train_t}), "
        f"dev5000={len(sel_dv)} (DEV_CUT={dev_cut}), test={len(sel_te)} (TEST_CUT={test_cut}), "
        f"dev_holdout_excluded={len(locked_dev_holdout_sids)}"
    )

    def get_bucket(t: int) -> int:
        if t < warmup_cut:
            return 0
        if t < dev_cut:
            for k in range(WARMUP_BUCKETS, N_BUCKETS):
                if t < bucket_edges[k + 1]:
                    return k
            return N_BUCKETS - 1
        if t < test_cut:
            return N_BUCKETS  # dev window (< TEST_CUT)
        return N_BUCKETS + 1  # test window

    log_fn("3. Loading user_events.parquet & items.parquet (excluding dev_holdout & banned maps)...")
    sel_all = set(sel_tr) | set(sel_dv) | set(sel_te)
    assert sel_all.isdisjoint(locked_dev_holdout_set), "dev_holdout leaked into sel_all!"
    needed_users = {ses_purch[sid][0] for sid in sel_all}
    hist: dict[str, list[tuple[int, int, int]]] = collections.defaultdict(list)
    for b in pq.ParquetFile(_safe_parquet_path(ks_dir, "user_events.parquet")).iter_batches(
        columns=["user_key", "time_index", "type", "item_key"],
        batch_size=1000000,
    ):
        for u, t, ty, k in zip(
            b.column("user_key").to_pylist(),
            b.column("time_index").to_pylist(),
            b.column("type").to_pylist(),
            b.column("item_key").to_pylist(),
        ):
            if u in needed_users:
                hist[u].append((t, 1 if ty == "purchase" else 0, k))
    for u in hist:
        hist[u].sort(key=lambda x: x[0])

    need_items: set[int] = set()
    for sid in sel_all:
        u, T, _, cands = ses_purch[sid]
        need_items.update(cands)
        hu = hist.get(u)
        if hu:
            idx = bisect.bisect_left(hu, (T, -1, -1))
            for j in range(max(0, idx - 30), idx):
                need_items.add(hu[j][2])

    items_meta: dict[int, tuple[str, str, str, Any]] = {}
    for b in pq.ParquetFile(_safe_parquet_path(ks_dir, "items.parquet")).iter_batches(
        columns=["item_key", "title", "brand_name", "category_l3", "seller_key"],
        batch_size=500000,
    ):
        for k, ti, br, l3, sk in zip(
            b.column("item_key").to_pylist(),
            b.column("title").to_pylist(),
            b.column("brand_name").to_pylist(),
            b.column("category_l3").to_pylist(),
            b.column("seller_key").to_pylist(),
        ):
            if k in need_items:
                br_c = " ".join((br or "").split())
                l3_c = " ".join((l3 or "").split())
                items_meta[k] = (
                    " ".join((ti or "").split()),
                    "" if br_c.lower() in BAD_STR else br_c,
                    "" if l3_c.lower() in BAD_STR else l3_c,
                    sk,
                )
    del need_items
    log_fn(f"Loaded {len(items_meta)} items for {len(sel_all)} sessions")

    log_fn("4. Accumulating strictly causal rich behavioral funnels across <TEST_CUT sessions...")
    needed_qi: set[tuple[str, int]] = set()
    for sid in sel_all:
        _, _, q, cands = ses_purch[sid]
        if q:
            for c in cands:
                needed_qi.add((q, c))
    n_sellers = len({m[3] for m in items_meta.values() if m[3] is not None})
    log_fn(f"Tracking {len(needed_qi)} (query,item) pairs and {n_sellers} sellers")

    n_stat_b = N_BUCKETS + 1
    b_i_imp = [collections.Counter() for _ in range(n_stat_b)]
    b_i_clk = [collections.Counter() for _ in range(n_stat_b)]
    b_i_pur = [collections.Counter() for _ in range(n_stat_b)]
    b_qi_imp = [collections.Counter() for _ in range(n_stat_b)]
    b_qi_clk = [collections.Counter() for _ in range(n_stat_b)]
    b_qi_pur = [collections.Counter() for _ in range(n_stat_b)]
    b_s_imp = [collections.Counter() for _ in range(n_stat_b)]
    b_s_clk = [collections.Counter() for _ in range(n_stat_b)]
    b_s_pur = [collections.Counter() for _ in range(n_stat_b)]

    for batch in pq.ParquetFile(_safe_parquet_path(ks_dir, "sessions.parquet")).iter_batches(
        columns=["time_index", "query", "candidates", "clicked", "purchased"],
        batch_size=500000,
    ):
        for t, q, cands, clks, purs in zip(
            batch.column("time_index").to_pylist(),
            batch.column("query").to_pylist(),
            batch.column("candidates").to_pylist(),
            batch.column("clicked").to_pylist(),
            batch.column("purchased").to_pylist(),
        ):
            if t >= test_cut:
                continue
            bk = get_bucket(t)
            if bk >= n_stat_b:
                continue
            q_s = q or ""
            if cands:
                for c in cands:
                    if c in items_meta:
                        b_i_imp[bk][c] += 1
                        sk = items_meta[c][3]
                        if sk is not None:
                            b_s_imp[bk][sk] += 1
                        if q_s and (q_s, c) in needed_qi:
                            b_qi_imp[bk][(q_s, c)] += 1
            if clks:
                for c in clks:
                    if c in items_meta:
                        b_i_clk[bk][c] += 1
                        sk = items_meta[c][3]
                        if sk is not None:
                            b_s_clk[bk][sk] += 1
                        if q_s and (q_s, c) in needed_qi:
                            b_qi_clk[bk][(q_s, c)] += 1
            if purs:
                for c in purs:
                    if c in items_meta:
                        b_i_pur[bk][c] += 1
                        sk = items_meta[c][3]
                        if sk is not None:
                            b_s_pur[bk][sk] += 1
                        if q_s and (q_s, c) in needed_qi:
                            b_qi_pur[bk][(q_s, c)] += 1
    del needed_qi
    log_fn("Finished strictly causal funnel accumulation across all <TEST_CUT sessions!")

    # 5. BM25 char-bigram IDF
    df: collections.Counter[str] = collections.Counter()
    tot = 0
    for ti, _, _, _ in items_meta.values():
        g = char_bigrams(ti)
        tot += len(g)
        df.update(set(g))
    n_d = max(1, len(items_meta))
    avg_dl = tot / n_d
    idf = {g: math.log(1.0 + (n_d - c + 0.5) / (c + 0.5)) for g, c in df.items()}
    del df

    def build_rich_row_37(
        sid: int,
        lr: dict[str, Any],
        st: list[collections.Counter[Any]],
        is_eval: bool = False,
    ) -> dict[str, Any]:
        i_imp, i_clk, i_pur, qi_imp, qi_clk, qi_pur, s_imp, s_clk, s_pur = st
        u, T, q, cands = ses_purch[sid]
        g = lr["purchase_item_key"]
        rng = random.Random(f"v7-{sid}")

        hu = hist.get(u, [])
        end_i = bisect.bisect_left(hu, (T, -1, -1))
        prior = hu[:end_i]
        n_p = len(prior)
        if n_p > 0:
            assert prior[-1][0] < T

        seen: set[int] = set()
        n_rep = 0
        n_buy = 0
        l3c: collections.Counter[str] = collections.Counter()
        hb, hc = set(), set()
        hcnt: collections.Counter[int] = collections.Counter()
        hlast: dict[int, int] = {}
        hmin: dict[int, int] = {}
        hbr, hl3b, hl3c, hsel = set(), set(), set(), set()
        for pc, (tev, ib, k) in enumerate(prior):
            if k in seen:
                n_rep += 1
            seen.add(k)
            if ib:
                n_buy += 1
                hb.add(k)
            else:
                hc.add(k)
            hcnt[k] += 1
            hlast[k] = tev
            hmin[k] = n_p - 1 - pc
            m = items_meta.get(k)
            if m:
                if m[1]:
                    hbr.add(m[1])
                if m[2]:
                    l3c[m[2]] += 1
                    (hl3b if ib else hl3c).add(m[2])
                if m[3] is not None:
                    hsel.add(m[3])

        u_rep = n_rep / n_p if n_p else 0.0
        u_buy = n_buy / n_p if n_p else 0.0
        u_l3 = (l3c.most_common(1)[0][1] / sum(l3c.values())) if l3c else 0.0

        hbt: list[str] = []
        hct: list[str] = []
        sht: set[int] = set()
        for tev, ib, k in reversed(prior):
            if k in sht:
                continue
            sht.add(k)
            ti = items_meta.get(k, ("", "", "", None))[0]
            if not ti:
                continue
            if ib and len(hbt) < 6:
                hbt.append(ti[:40])
            elif (not ib) and len(hct) < 6:
                hct.append(ti[:40])
            if len(hbt) >= 6 and len(hct) >= 6:
                break

        hk = hb | hc
        trap = any(c in hk for c in cands) and (g not in hk)

        cands_s = cands[:]
        rng.shuffle(cands_s)
        gold_idx = cands_s.index(g)
        has_h = 1.0 if any(c in hk for c in cands_s) else 0.0

        qg = set(char_bigrams(q))
        bm: list[float] = []
        cbg: list[set[str]] = []
        for c in cands_s:
            ti = items_meta.get(c, ("", "", "", None))[0]
            gr = char_bigrams(ti)
            cs = set(gr)
            cbg.append(cs)
            if not qg or not gr:
                bm.append(0.0)
            else:
                db = 1.2 * (0.25 + 0.75 * len(gr) / avg_dl)
                hit = qg & cs
                s = 0.0
                if hit:
                    tf = collections.Counter(gr)
                    for gt in hit:
                        s += idf.get(gt, 0.0) * tf[gt] * 2.2 / (tf[gt] + db)
                bm.append(s)
        bmv = np.array(bm, dtype=np.float32)
        bmm, bms = float(bmv.mean()), float(bmv.std()) + 1e-6
        bm_order = sorted(range(len(cands_s)), key=lambda i: -bm[i] - 1e-9 * rng.random())
        bm_rk = [0] * len(cands_s)
        for rk_i, ci in enumerate(bm_order, 1):
            bm_rk[ci] = rk_i

        sc_base = np.array(
            [math.log1p(i_pur[c]) - 0.5 * math.log(bm_rk[i]) for i, c in enumerate(cands_s)],
            dtype=np.float32,
        )
        bp = sc_base - float(sc_base.mean())
        rk_mp_full = rk_pb_full = None
        if is_eval:
            conf_arr = np.array(
                [min(1.0, (3.0 * (c in hb) + 2.0 * (c in hc)) / 3.0) for c in cands_s],
                dtype=np.float32,
            )
            sc_mp = 10.0 * conf_arr + sc_base
            rk_pb_full = int(1 + np.sum(sc_base > sc_base[gold_idx]))
            rk_mp_full = int(1 + np.sum(sc_mp > sc_mp[gold_idx]))

        hbs = [set(char_bigrams(ht)) for ht in hbt if ht]
        hcs = [set(char_bigrams(ht)) for ht in hct if ht]
        feats = np.zeros((len(cands_s), 34), dtype=np.float32)
        for i, c in enumerate(cands_s):
            ti, br, l3, sk = items_meta.get(c, ("", "", "", None))
            cs = cbg[i]
            mjb = max((len(cs & hs) / len(cs | hs) for hs in hbs if hs), default=0.0) if (cs and hbs) else 0.0
            mjc = max((len(cs & hs) / len(cs | hs) for hs in hcs if hs), default=0.0) if (cs and hcs) else 0.0
            ag = math.log1p(max(0, T - hlast[c])) / 14.0 if c in hlast else 1.0

            ii = i_imp[c]
            ic = i_clk[c]
            ip = i_pur[c]
            qii = qi_imp[(q, c)] if q else 0
            qic = qi_clk[(q, c)] if q else 0
            qip = qi_pur[(q, c)] if q else 0
            si = s_imp[sk] if sk is not None else 0
            sc_s = s_clk[sk] if sk is not None else 0
            sp = s_pur[sk] if sk is not None else 0

            feats[i] = [
                1.0 if c in hb else 0.0,
                1.0 if c in hc else 0.0,
                (1.0 / (1.0 + hmin[c])) if c in hmin else 0.0,
                math.log1p(hcnt[c]) / 3.0,
                ag,
                1.0 if (br and br in hbr) else 0.0,
                1.0 if (l3 and l3 in hl3b) else 0.0,
                1.0 if (l3 and l3 in hl3c) else 0.0,
                1.0 if (sk is not None and sk in hsel) else 0.0,
                mjb,
                mjc,
                mjb if (c not in hb) else 0.0,
                mjc if (c not in hk) else 0.0,
                math.log1p(ip) / 5.0,
                -math.log(bm_rk[i]) / 3.0,
                (bm[i] - bmm) / bms,
                u_rep,
                u_buy,
                u_l3,
                math.log1p(n_p) / 4.0,
                has_h,
                math.log1p(ii) / 7.0,
                math.log1p(ic) / 6.0,
                (ic + 1.0) / (ii + 20.0),
                (ip + 0.5) / (ic + 15.0),
                (ip + 0.5) / (ii + 50.0) * 10.0,
                math.log1p(qii) / 5.0,
                math.log1p(qic) / 4.0,
                math.log1p(qip) / 3.0,
                (qic + 0.5) / (qii + 10.0),
                (qip + 0.2) / (qii + 20.0) * 10.0,
                math.log1p(sp) / 6.0,
                (sc_s + 2.0) / (si + 40.0),
                (sp + 1.0) / (sc_s + 20.0),
            ]

        x37 = augment_row_37(feats, bp)
        return dict(
            sid=int(sid),
            user=str(u),
            cls=str(lr["target_class_item"]),
            trap=bool(trap),
            gold_idx=int(gold_idx),
            base_prior=bp,
            x37=x37,
            rk_mp_full=rk_mp_full,
            rk_pb_full=rk_pb_full,
        )

    log_fn("5. Building 37-dim uncapped feature sets (138,261 train + 5,000 dev5000 + 19,790 test)...")
    by_bk: dict[int, list[int]] = collections.defaultdict(list)
    for sid in sel_tr:
        by_bk[get_bucket(ses_purch[sid][1])].append(sid)

    all_stat_buckets = (b_i_imp, b_i_clk, b_i_pur, b_qi_imp, b_qi_clk, b_qi_pur, b_s_imp, b_s_clk, b_s_pur)
    cum = [collections.Counter(x[0]) for x in all_stat_buckets]
    train_rows: list[dict[str, Any]] = []
    for k in range(WARMUP_BUCKETS, N_BUCKETS):
        for sid in by_bk[k]:
            train_rows.append(build_rich_row_37(sid, first_by["train"][sid], cum, is_eval=False))
        for ci, src_b in enumerate(all_stat_buckets):
            cum[ci].update(src_b[k])
        log_fn(f"  train bucket {k}/{N_BUCKETS - 1} built: total={len(train_rows)}")

    dev_rows = [build_rich_row_37(sid, first_by["dev"][sid], cum, is_eval=True) for sid in sel_dv]

    # Advance causal stats through dev window (< TEST_CUT!) for test_19790 (exact run_v7_rich.py lines 340-342)
    for ci, src_b in enumerate(all_stat_buckets):
        cum[ci].update(src_b[N_BUCKETS])
    test_rows = [build_rich_row_37(sid, first_by["test"][sid], cum, is_eval=True) for sid in sel_te]

    # Free ~25 GiB of intermediate counters/dicts immediately!
    del items_meta, hist, ses_purch, idf, cum
    del b_i_imp, b_i_clk, b_i_pur, b_qi_imp, b_qi_clk, b_qi_pur, b_s_imp, b_s_clk, b_s_pur
    del first_by, valid_by, by_bk
    gc.collect()

    # Parity verification against canonical mem_pop MRRs & v7_alwayson_test_ranks.jsonl!
    dev_mp_mrr = round(float(np.mean([1.0 / r["rk_mp_full"] for r in dev_rows])), 4)
    test_mp_mrr = round(float(np.mean([1.0 / r["rk_mp_full"] for r in test_rows])), 4)
    log_fn(
        f"Feature parity check: dev5000 mem_pop MRR={dev_mp_mrr:.4f} (expected {expected_dev5000_mem_pop_mrr}), "
        f"test_19790 mem_pop MRR={test_mp_mrr:.4f} (expected {expected_test_mem_pop_mrr})"
    )
    if expected_dev5000_mem_pop_mrr is not None and dev_mp_mrr != round(expected_dev5000_mem_pop_mrr, 4):
        raise AssertionError(
            f"dev5000 mem_pop MRR mismatch: got {dev_mp_mrr:.4f}, expected {expected_dev5000_mem_pop_mrr:.4f}"
        )
    if expected_test_mem_pop_mrr is not None and test_mp_mrr != round(expected_test_mem_pop_mrr, 4):
        raise AssertionError(
            f"test_19790 mem_pop MRR mismatch: got {test_mp_mrr:.4f}, expected {expected_test_mem_pop_mrr:.4f}"
        )

    v7_exact_mp_rk_matches = None
    if v7_test_ranks_jsonl_path is not None and os.path.exists(v7_test_ranks_jsonl_path):
        with open(v7_test_ranks_jsonl_path, "r", encoding="utf-8") as fh:
            v7_ref = [json.loads(line) for line in fh if line.strip()]
        assert len(test_rows) == len(v7_ref), f"test len {len(test_rows)} != v7_ref {len(v7_ref)}"
        assert [r["sid"] for r in test_rows] == [int(r["sid"]) for r in v7_ref], (
            "test_rows sid ordering mismatch vs v7_alwayson_test_ranks.jsonl!"
        )
        assert [r["rk_mp_full"] for r in test_rows] == [int(r["mp_rk"]) for r in v7_ref], (
            "test_rows rk_mp_full integer mismatch vs v7_alwayson_test_ranks.jsonl!"
        )
        assert [r["rk_pb_full"] for r in test_rows] == [int(r["pb_rk"]) for r in v7_ref], (
            "test_rows rk_pb_full integer mismatch vs v7_alwayson_test_ranks.jsonl!"
        )
        v7_exact_mp_rk_matches = len(test_rows)
        log_fn(
            f"Verified 100% exact sid, mp_rk, and pb_rk parity across all {v7_exact_mp_rk_matches} test rows!"
        )

    max_cands_tr = max(r["x37"].shape[0] for r in train_rows)
    max_cands_dv = max(r["x37"].shape[0] for r in dev_rows)
    max_cands_te = max(r["x37"].shape[0] for r in test_rows)
    total_cands_tr = sum(r["x37"].shape[0] for r in train_rows)
    total_cands_dv = sum(r["x37"].shape[0] for r in dev_rows)
    total_cands_te = sum(r["x37"].shape[0] for r in test_rows)

    meta = dict(
        n_train_sessions=len(train_rows),
        n_dev5000_sessions=len(dev_rows),
        n_test_19790_sessions=len(test_rows),
        n_dev_holdout_excluded=len(locked_dev_holdout_sids),
        dev_holdout_touched=False,
        banned_key_maps_loaded=False,
        warmup_cut=int(warmup_cut),
        max_train_time_index=int(last_train_t),
        dev_cut=int(dev_cut),
        test_cut=int(test_cut),
        dev5000_mem_pop_mrr=dev_mp_mrr,
        test_19790_mem_pop_mrr=test_mp_mrr,
        v7_test_exact_rank_parity_rows=v7_exact_mp_rk_matches,
        max_candidates=dict(train=int(max_cands_tr), dev5000=int(max_cands_dv), test_19790=int(max_cands_te)),
        total_candidates=dict(train=int(total_cands_tr), dev5000=int(total_cands_dv), test_19790=int(total_cands_te)),
        feature_dim=37,
        feature_names=list(FEATURE_NAMES_37),
    )
    log_fn(f"Datasets ready & intermediate memory freed: {json.dumps({k: v for k, v in meta.items() if k != 'feature_names'})}")
    return train_rows, dev_rows, test_rows, meta


def build_v7_causal_datasets_with_holdout(
    ks_dir: str,
    dev_split_sids_path: str,
    v7_test_ranks_jsonl_path: str | None = None,
    holdout_ref_ranks_jsonl_path: str | None = None,
    log_fn: Callable[[str], None] = print,
    expected_dev5000_mem_pop_mrr: float | None = 0.3424,
    expected_holdout_mem_pop_mrr: float | None = 0.3477,
    expected_test_mem_pop_mrr: float | None = 0.3577,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Build exact 37-dim causal splits for ONE-TIME frozen-model forward inference on `dev_holdout_15738`.

    Invariants enforced:
    1. NEVER loads or touches banned `item_key_map.parquet` or `seller_key_map.parquet`.
    2. `train_rows` (138,261), `dev_rows` (5,000), and `test_rows` (19,790) are built using the exact
       `sel_tr | sel_dv | sel_te` item universe (`need_items_base`), reproducing the audited `1a9ead9`
       feature tensors 100% bit-for-bit with zero `dev_holdout` influence.
    3. `holdout_rows` (15,738, in exact `dev_split_sids.json['dev_holdout']` order) is built strictly
       at the `< DEV_CUT` (`< TRAIN_CUT`, train buckets 0..9 only, zero dev-window or test-window funnel
       stats) causal boundary and `< T` user-event history boundary, matching `run_final_holdout_tab.py`
       (`mem_pop` MRR = 0.3477, 100% `sid`/`mp_rk`/`pb_rk` parity with `final_holdout_15738`).
    4. Also returns `holdout_rows_base_vocab` (built strictly with `need_items_base` IDF & seller counters)
       for read-only sensitivity auditing in `summary.json`.
    """
    with open(dev_split_sids_path, "r", encoding="utf-8") as fh:
        dev_split_obj = json.load(fh)
    locked_dev5000_sids: list[int] = [int(x) for x in dev_split_obj["dev5000"]]
    locked_dev_holdout_sids: list[int] = [int(x) for x in dev_split_obj["dev_holdout"]]

    log_fn("1. Loading purchase labels (train/dev/test)...")
    lab_all = pq.read_table(
        _safe_parquet_path(ks_dir, "labels.parquet"),
        columns=["session_id", "part", "row_type", "purchase_item_key", "target_class_item"],
        filters=[("row_type", "=", "purchase")],
    ).to_pylist()
    first_by: dict[str, dict[int, dict[str, Any]]] = {"train": {}, "dev": {}, "test": {}}
    for r in lab_all:
        p = r["part"]
        if p in first_by:
            first_by[p].setdefault(r["session_id"], r)
    del lab_all
    all_purch_sids = set(first_by["train"]) | set(first_by["dev"]) | set(first_by["test"])
    log_fn(
        f'Purchase labels: train={len(first_by["train"])}, '
        f'dev={len(first_by["dev"])}, test={len(first_by["test"])}'
    )

    log_fn("2. Scanning sessions.parquet to establish strict temporal cutoffs...")
    ses_purch: dict[int, tuple[str, int, str, list[int]]] = {}
    for b in pq.ParquetFile(_safe_parquet_path(ks_dir, "sessions.parquet")).iter_batches(
        columns=["session_id", "user_key", "time_index", "query", "candidates"],
        batch_size=500000,
    ):
        for sid, u, t, q, c in zip(
            b.column("session_id").to_pylist(),
            b.column("user_key").to_pylist(),
            b.column("time_index").to_pylist(),
            b.column("query").to_pylist(),
            b.column("candidates").to_pylist(),
        ):
            if sid in all_purch_sids:
                ses_purch[sid] = (u, t, q or "", list(c))

    valid_by: dict[str, list[int]] = {}
    for p in ("train", "dev", "test"):
        v = [
            sid
            for sid, lr in first_by[p].items()
            if sid in ses_purch and lr["purchase_item_key"] in ses_purch[sid][3]
        ]
        v.sort(key=lambda sid: (ses_purch[sid][1], sid))
        valid_by[p] = v

    dev_cut = ses_purch[valid_by["dev"][0]][1]
    test_cut = ses_purch[valid_by["test"][0]][1]
    last_train_t = ses_purch[valid_by["train"][-1]][1]
    assert last_train_t < dev_cut < test_cut, f"Temporal order violated: {last_train_t}, {dev_cut}, {test_cut}"

    bucket_edges = [
        ses_purch[valid_by["train"][int(i * len(valid_by["train"]) / N_BUCKETS)]][1]
        for i in range(N_BUCKETS)
    ]
    bucket_edges.append(dev_cut)
    warmup_cut = bucket_edges[WARMUP_BUCKETS]
    sel_tr = [sid for sid in valid_by["train"] if ses_purch[sid][1] >= warmup_cut]
    sel_dv = sorted(
        random.Random(42).sample(valid_by["dev"], min(5000, len(valid_by["dev"]))),
        key=lambda sid: (ses_purch[sid][1], sid),
    )
    sel_ho = locked_dev_holdout_sids
    sel_te = valid_by["test"]

    assert sel_dv == locked_dev5000_sids, "sel_dv does not match locked dev_split_sids.json['dev5000']!"
    valid_dev_set = set(valid_by["dev"])
    if not set(sel_ho).issubset(valid_dev_set):
        missing_ho = set(sel_ho) - valid_dev_set
        raise AssertionError(f"{len(missing_ho)} dev_holdout sids are missing from valid dev purchase sessions!")
    verify_split_disjointness(sel_tr, sel_dv, sel_ho, sel_te)

    min_ho_t = min(ses_purch[sid][1] for sid in sel_ho)
    max_ho_t = max(ses_purch[sid][1] for sid in sel_ho)
    assert last_train_t < dev_cut <= min_ho_t <= max_ho_t < test_cut, (
        f"dev_holdout time bounds [{min_ho_t}, {max_ho_t}] violate [DEV_CUT={dev_cut}, TEST_CUT={test_cut})"
    )
    log_fn(
        f"Splits verified: train={len(sel_tr)} (t>={warmup_cut}, max_train_t={last_train_t}), "
        f"dev5000={len(sel_dv)} (DEV_CUT={dev_cut}), dev_holdout={len(sel_ho)} (t in [{min_ho_t}, {max_ho_t}]), "
        f"test={len(sel_te)} (TEST_CUT={test_cut})"
    )

    def get_bucket(t: int) -> int:
        if t < warmup_cut:
            return 0
        if t < dev_cut:
            for k in range(WARMUP_BUCKETS, N_BUCKETS):
                if t < bucket_edges[k + 1]:
                    return k
            return N_BUCKETS - 1
        if t < test_cut:
            return N_BUCKETS  # dev window (< TEST_CUT)
        return N_BUCKETS + 1  # test window

    log_fn("3. Loading user_events.parquet & items.parquet (tracking exact base & full-dev item universes)...")
    sel_base = set(sel_tr) | set(sel_dv) | set(sel_te)
    sel_all = sel_base | set(sel_ho)
    needed_users = {ses_purch[sid][0] for sid in sel_all}
    hist: dict[str, list[tuple[int, int, int]]] = collections.defaultdict(list)
    for b in pq.ParquetFile(_safe_parquet_path(ks_dir, "user_events.parquet")).iter_batches(
        columns=["user_key", "time_index", "type", "item_key"],
        batch_size=1000000,
    ):
        for u, t, ty, k in zip(
            b.column("user_key").to_pylist(),
            b.column("time_index").to_pylist(),
            b.column("type").to_pylist(),
            b.column("item_key").to_pylist(),
        ):
            if u in needed_users:
                hist[u].append((t, 1 if ty == "purchase" else 0, k))
    for u in hist:
        hist[u].sort(key=lambda x: x[0])

    need_items_base: set[int] = set()
    need_items_all: set[int] = set()
    for sid in sel_all:
        u, T, _, cands = ses_purch[sid]
        in_base = sid in sel_base
        need_items_all.update(cands)
        if in_base:
            need_items_base.update(cands)
        hu = hist.get(u)
        if hu:
            idx = bisect.bisect_left(hu, (T, -1, -1))
            for j in range(max(0, idx - 30), idx):
                ik = hu[j][2]
                need_items_all.add(ik)
                if in_base:
                    need_items_base.add(ik)

    items_meta: dict[int, tuple[str, str, str, Any]] = {}
    for b in pq.ParquetFile(_safe_parquet_path(ks_dir, "items.parquet")).iter_batches(
        columns=["item_key", "title", "brand_name", "category_l3", "seller_key"],
        batch_size=500000,
    ):
        for k, ti, br, l3, sk in zip(
            b.column("item_key").to_pylist(),
            b.column("title").to_pylist(),
            b.column("brand_name").to_pylist(),
            b.column("category_l3").to_pylist(),
            b.column("seller_key").to_pylist(),
        ):
            if k in need_items_all:
                br_c = " ".join((br or "").split())
                l3_c = " ".join((l3 or "").split())
                items_meta[k] = (
                    " ".join((ti or "").split()),
                    "" if br_c.lower() in BAD_STR else br_c,
                    "" if l3_c.lower() in BAD_STR else l3_c,
                    sk,
                )
    del need_items_all
    n_items_base = sum(1 for k in items_meta if k in need_items_base)
    log_fn(
        f"Loaded {len(items_meta)} total items ({n_items_base} in locked 1a9ead9 base universe) "
        f"for {len(sel_all)} total sessions"
    )

    log_fn("4. Accumulating strictly causal rich behavioral funnels across <TEST_CUT sessions...")
    needed_qi: set[tuple[str, int]] = set()
    for sid in sel_all:
        _, _, q, cands = ses_purch[sid]
        if q:
            for c in cands:
                needed_qi.add((q, c))

    n_stat_b = N_BUCKETS + 1
    b_i_imp = [collections.Counter() for _ in range(n_stat_b)]
    b_i_clk = [collections.Counter() for _ in range(n_stat_b)]
    b_i_pur = [collections.Counter() for _ in range(n_stat_b)]
    b_qi_imp = [collections.Counter() for _ in range(n_stat_b)]
    b_qi_clk = [collections.Counter() for _ in range(n_stat_b)]
    b_qi_pur = [collections.Counter() for _ in range(n_stat_b)]
    b_s_imp_base = [collections.Counter() for _ in range(n_stat_b)]
    b_s_clk_base = [collections.Counter() for _ in range(n_stat_b)]
    b_s_pur_base = [collections.Counter() for _ in range(n_stat_b)]
    b_s_imp_all = [collections.Counter() for _ in range(n_stat_b)]
    b_s_clk_all = [collections.Counter() for _ in range(n_stat_b)]
    b_s_pur_all = [collections.Counter() for _ in range(n_stat_b)]

    for batch in pq.ParquetFile(_safe_parquet_path(ks_dir, "sessions.parquet")).iter_batches(
        columns=["time_index", "query", "candidates", "clicked", "purchased"],
        batch_size=500000,
    ):
        for t, q, cands, clks, purs in zip(
            batch.column("time_index").to_pylist(),
            batch.column("query").to_pylist(),
            batch.column("candidates").to_pylist(),
            batch.column("clicked").to_pylist(),
            batch.column("purchased").to_pylist(),
        ):
            if t >= test_cut:
                continue
            bk = get_bucket(t)
            if bk >= n_stat_b:
                continue
            q_s = q or ""
            if cands:
                for c in cands:
                    if c in items_meta:
                        b_i_imp[bk][c] += 1
                        sk = items_meta[c][3]
                        if sk is not None:
                            b_s_imp_all[bk][sk] += 1
                            if c in need_items_base:
                                b_s_imp_base[bk][sk] += 1
                        if q_s and (q_s, c) in needed_qi:
                            b_qi_imp[bk][(q_s, c)] += 1
            if clks:
                for c in clks:
                    if c in items_meta:
                        b_i_clk[bk][c] += 1
                        sk = items_meta[c][3]
                        if sk is not None:
                            b_s_clk_all[bk][sk] += 1
                            if c in need_items_base:
                                b_s_clk_base[bk][sk] += 1
                        if q_s and (q_s, c) in needed_qi:
                            b_qi_clk[bk][(q_s, c)] += 1
            if purs:
                for c in purs:
                    if c in items_meta:
                        b_i_pur[bk][c] += 1
                        sk = items_meta[c][3]
                        if sk is not None:
                            b_s_pur_all[bk][sk] += 1
                            if c in need_items_base:
                                b_s_pur_base[bk][sk] += 1
                        if q_s and (q_s, c) in needed_qi:
                            b_qi_pur[bk][(q_s, c)] += 1
    del needed_qi
    log_fn("Finished strictly causal funnel accumulation across all <TEST_CUT sessions!")

    # 5. BM25 char-bigram IDF (both locked 1a9ead9 base universe and canonical full-dev 10-arm universe)
    items_meta_base: dict[int, tuple[str, str, str, Any]] = {}
    df_base: collections.Counter[str] = collections.Counter()
    tot_base = 0
    df_all: collections.Counter[str] = collections.Counter()
    tot_all = 0
    n_base_docs = 0
    for ik, meta_val in items_meta.items():
        ti = meta_val[0]
        g = char_bigrams(ti)
        g_set = set(g)
        tot_all += len(g)
        df_all.update(g_set)
        if ik in need_items_base:
            items_meta_base[ik] = meta_val
            n_base_docs += 1
            tot_base += len(g)
            df_base.update(g_set)
    del need_items_base

    n_d_base = max(1, n_base_docs)
    avg_dl_base = tot_base / n_d_base
    idf_base = {g: math.log(1.0 + (n_d_base - c + 0.5) / (c + 0.5)) for g, c in df_base.items()}
    del df_base

    n_d_all = max(1, len(items_meta))
    avg_dl_all = tot_all / n_d_all
    idf_all = {g: math.log(1.0 + (n_d_all - c + 0.5) / (c + 0.5)) for g, c in df_all.items()}
    del df_all

    def build_rich_row_37_with_vocab(
        sid: int,
        lr: dict[str, Any],
        st: list[collections.Counter[Any]],
        items_use: dict[int, tuple[str, str, str, Any]],
        avg_dl_use: float,
        idf_use: dict[str, float],
        is_eval: bool = False,
    ) -> dict[str, Any]:
        i_imp, i_clk, i_pur, qi_imp, qi_clk, qi_pur, s_imp, s_clk, s_pur = st
        u, T, q, cands = ses_purch[sid]
        g = lr["purchase_item_key"]
        rng = random.Random(f"v7-{sid}")

        hu = hist.get(u, [])
        end_i = bisect.bisect_left(hu, (T, -1, -1))
        prior = hu[:end_i]
        n_p = len(prior)
        if n_p > 0:
            assert prior[-1][0] < T

        seen: set[int] = set()
        n_rep = 0
        n_buy = 0
        l3c: collections.Counter[str] = collections.Counter()
        hb, hc = set(), set()
        hcnt: collections.Counter[int] = collections.Counter()
        hlast: dict[int, int] = {}
        hmin: dict[int, int] = {}
        hbr, hl3b, hl3c, hsel = set(), set(), set(), set()
        for pc, (tev, ib, k) in enumerate(prior):
            if k in seen:
                n_rep += 1
            seen.add(k)
            if ib:
                n_buy += 1
                hb.add(k)
            else:
                hc.add(k)
            hcnt[k] += 1
            hlast[k] = tev
            hmin[k] = n_p - 1 - pc
            m = items_use.get(k)
            if m:
                if m[1]:
                    hbr.add(m[1])
                if m[2]:
                    l3c[m[2]] += 1
                    (hl3b if ib else hl3c).add(m[2])
                if m[3] is not None:
                    hsel.add(m[3])

        u_rep = n_rep / n_p if n_p else 0.0
        u_buy = n_buy / n_p if n_p else 0.0
        u_l3 = (l3c.most_common(1)[0][1] / sum(l3c.values())) if l3c else 0.0

        hbt: list[str] = []
        hct: list[str] = []
        sht: set[int] = set()
        for tev, ib, k in reversed(prior):
            if k in sht:
                continue
            sht.add(k)
            ti = items_use.get(k, ("", "", "", None))[0]
            if not ti:
                continue
            if ib and len(hbt) < 6:
                hbt.append(ti[:40])
            elif (not ib) and len(hct) < 6:
                hct.append(ti[:40])
            if len(hbt) >= 6 and len(hct) >= 6:
                break

        hk = hb | hc
        trap = any(c in hk for c in cands) and (g not in hk)

        cands_s = cands[:]
        rng.shuffle(cands_s)
        gold_idx = cands_s.index(g)
        has_h = 1.0 if any(c in hk for c in cands_s) else 0.0

        qg = set(char_bigrams(q))
        bm: list[float] = []
        cbg: list[set[str]] = []
        for c in cands_s:
            ti = items_use.get(c, ("", "", "", None))[0]
            gr = char_bigrams(ti)
            cs = set(gr)
            cbg.append(cs)
            if not qg or not gr:
                bm.append(0.0)
            else:
                db = 1.2 * (0.25 + 0.75 * len(gr) / avg_dl_use)
                hit = qg & cs
                s = 0.0
                if hit:
                    tf = collections.Counter(gr)
                    for gt in hit:
                        s += idf_use.get(gt, 0.0) * tf[gt] * 2.2 / (tf[gt] + db)
                bm.append(s)
        bmv = np.array(bm, dtype=np.float32)
        bmm, bms = float(bmv.mean()), float(bmv.std()) + 1e-6
        bm_order = sorted(range(len(cands_s)), key=lambda i: -bm[i] - 1e-9 * rng.random())
        bm_rk = [0] * len(cands_s)
        for rk_i, ci in enumerate(bm_order, 1):
            bm_rk[ci] = rk_i

        sc_base = np.array(
            [math.log1p(i_pur[c]) - 0.5 * math.log(bm_rk[i]) for i, c in enumerate(cands_s)],
            dtype=np.float32,
        )
        bp = sc_base - float(sc_base.mean())
        rk_mp_full = rk_pb_full = None
        if is_eval:
            conf_arr = np.array(
                [min(1.0, (3.0 * (c in hb) + 2.0 * (c in hc)) / 3.0) for c in cands_s],
                dtype=np.float32,
            )
            sc_mp = 10.0 * conf_arr + sc_base
            rk_pb_full = int(1 + np.sum(sc_base > sc_base[gold_idx]))
            rk_mp_full = int(1 + np.sum(sc_mp > sc_mp[gold_idx]))

        hbs = [set(char_bigrams(ht)) for ht in hbt if ht]
        hcs = [set(char_bigrams(ht)) for ht in hct if ht]
        feats = np.zeros((len(cands_s), 34), dtype=np.float32)
        for i, c in enumerate(cands_s):
            ti, br, l3, sk = items_use.get(c, ("", "", "", None))
            cs = cbg[i]
            mjb = max((len(cs & hs) / len(cs | hs) for hs in hbs if hs), default=0.0) if (cs and hbs) else 0.0
            mjc = max((len(cs & hs) / len(cs | hs) for hs in hcs if hs), default=0.0) if (cs and hcs) else 0.0
            ag = math.log1p(max(0, T - hlast[c])) / 14.0 if c in hlast else 1.0

            ii = i_imp[c]
            ic = i_clk[c]
            ip = i_pur[c]
            qii = qi_imp[(q, c)] if q else 0
            qic = qi_clk[(q, c)] if q else 0
            qip = qi_pur[(q, c)] if q else 0
            si = s_imp[sk] if sk is not None else 0
            sc_s = s_clk[sk] if sk is not None else 0
            sp = s_pur[sk] if sk is not None else 0

            feats[i] = [
                1.0 if c in hb else 0.0,
                1.0 if c in hc else 0.0,
                (1.0 / (1.0 + hmin[c])) if c in hmin else 0.0,
                math.log1p(hcnt[c]) / 3.0,
                ag,
                1.0 if (br and br in hbr) else 0.0,
                1.0 if (l3 and l3 in hl3b) else 0.0,
                1.0 if (l3 and l3 in hl3c) else 0.0,
                1.0 if (sk is not None and sk in hsel) else 0.0,
                mjb,
                mjc,
                mjb if (c not in hb) else 0.0,
                mjc if (c not in hk) else 0.0,
                math.log1p(ip) / 5.0,
                -math.log(bm_rk[i]) / 3.0,
                (bm[i] - bmm) / bms,
                u_rep,
                u_buy,
                u_l3,
                math.log1p(n_p) / 4.0,
                has_h,
                math.log1p(ii) / 7.0,
                math.log1p(ic) / 6.0,
                (ic + 1.0) / (ii + 20.0),
                (ip + 0.5) / (ic + 15.0),
                (ip + 0.5) / (ii + 50.0) * 10.0,
                math.log1p(qii) / 5.0,
                math.log1p(qic) / 4.0,
                math.log1p(qip) / 3.0,
                (qic + 0.5) / (qii + 10.0),
                (qip + 0.2) / (qii + 20.0) * 10.0,
                math.log1p(sp) / 6.0,
                (sc_s + 2.0) / (si + 40.0),
                (sp + 1.0) / (sc_s + 20.0),
            ]

        x37 = augment_row_37(feats, bp)
        return dict(
            sid=int(sid),
            user=str(u),
            cls=str(lr["target_class_item"]),
            trap=bool(trap),
            gold_idx=int(gold_idx),
            base_prior=bp,
            x37=x37,
            rk_mp_full=rk_mp_full,
            rk_pb_full=rk_pb_full,
        )

    log_fn(
        f"5. Building 37-dim uncapped feature sets ({len(sel_tr)} train + {len(sel_dv)} dev5000 + "
        f"{len(sel_ho)} dev_holdout + {len(sel_te)} test)..."
    )
    by_bk: dict[int, list[int]] = collections.defaultdict(list)
    for sid in sel_tr:
        by_bk[get_bucket(ses_purch[sid][1])].append(sid)

    stat_buckets_base = (
        b_i_imp, b_i_clk, b_i_pur, b_qi_imp, b_qi_clk, b_qi_pur, b_s_imp_base, b_s_clk_base, b_s_pur_base
    )
    cum_base = [collections.Counter(x[0]) for x in stat_buckets_base]
    train_rows: list[dict[str, Any]] = []
    for k in range(WARMUP_BUCKETS, N_BUCKETS):
        for sid in by_bk[k]:
            train_rows.append(
                build_rich_row_37_with_vocab(
                    sid, first_by["train"][sid], cum_base, items_meta_base, avg_dl_base, idf_base, is_eval=False
                )
            )
        for ci, src_b in enumerate(stat_buckets_base):
            cum_base[ci].update(src_b[k])
        log_fn(f"  train bucket {k}/{N_BUCKETS - 1} built: total={len(train_rows)}")

    # At this point cum_base has strictly < DEV_CUT (< TRAIN_CUT, buckets 0..9 only, ZERO dev/test stats)!
    dev_rows = [
        build_rich_row_37_with_vocab(
            sid, first_by["dev"][sid], cum_base, items_meta_base, avg_dl_base, idf_base, is_eval=True
        )
        for sid in sel_dv
    ]

    # Build canonical `< DEV_CUT` (`< TRAIN_CUT`) seller counters across full item universe for dev_holdout_15738
    cum_s_imp_all: collections.Counter[Any] = collections.Counter()
    cum_s_clk_all: collections.Counter[Any] = collections.Counter()
    cum_s_pur_all: collections.Counter[Any] = collections.Counter()
    for bk_idx in [0] + list(range(WARMUP_BUCKETS, N_BUCKETS)):
        cum_s_imp_all.update(b_s_imp_all[bk_idx])
        cum_s_clk_all.update(b_s_clk_all[bk_idx])
        cum_s_pur_all.update(b_s_pur_all[bk_idx])
    cum_all_before_dev = [
        cum_base[0],
        cum_base[1],
        cum_base[2],
        cum_base[3],
        cum_base[4],
        cum_base[5],
        cum_s_imp_all,
        cum_s_clk_all,
        cum_s_pur_all,
    ]

    holdout_rows = [
        build_rich_row_37_with_vocab(
            sid, first_by["dev"][sid], cum_all_before_dev, items_meta, avg_dl_all, idf_all, is_eval=True
        )
        for sid in sel_ho
    ]
    holdout_rows_base_vocab = [
        build_rich_row_37_with_vocab(
            sid, first_by["dev"][sid], cum_base, items_meta, avg_dl_base, idf_base, is_eval=True
        )
        for sid in sel_ho
    ]
    log_fn(f"  dev5000 ({len(dev_rows)}) and dev_holdout ({len(holdout_rows)}) built strictly at <DEV_CUT (<TRAIN_CUT)!")

    # Advance causal stats through dev window (< TEST_CUT!) ONLY for test_19790 parity verification
    del cum_all_before_dev, cum_s_imp_all, cum_s_clk_all, cum_s_pur_all
    for ci, src_b in enumerate(stat_buckets_base):
        cum_base[ci].update(src_b[N_BUCKETS])
    test_rows = [
        build_rich_row_37_with_vocab(
            sid, first_by["test"][sid], cum_base, items_meta_base, avg_dl_base, idf_base, is_eval=True
        )
        for sid in sel_te
    ]

    # Free intermediate counters/dicts immediately!
    del items_meta, items_meta_base, hist, ses_purch, idf_base, idf_all, cum_base
    del b_i_imp, b_i_clk, b_i_pur, b_qi_imp, b_qi_clk, b_qi_pur
    del b_s_imp_base, b_s_clk_base, b_s_pur_base, b_s_imp_all, b_s_clk_all, b_s_pur_all
    del first_by, valid_by, by_bk
    gc.collect()

    # Parity verification against canonical mem_pop MRRs & reference jsonls!
    dev_mp_mrr = round(float(np.mean([1.0 / r["rk_mp_full"] for r in dev_rows])), 4)
    ho_mp_mrr = round(float(np.mean([1.0 / r["rk_mp_full"] for r in holdout_rows])), 4)
    ho_pb_mrr = round(float(np.mean([1.0 / r["rk_pb_full"] for r in holdout_rows])), 4)
    test_mp_mrr = round(float(np.mean([1.0 / r["rk_mp_full"] for r in test_rows])), 4)
    log_fn(
        f"Feature parity check: dev5000 mem_pop={dev_mp_mrr:.4f} (expected {expected_dev5000_mem_pop_mrr}), "
        f"dev_holdout_15738 mem_pop={ho_mp_mrr:.4f} (expected {expected_holdout_mem_pop_mrr}, pop_bm25={ho_pb_mrr:.4f}), "
        f"test_19790 mem_pop={test_mp_mrr:.4f} (expected {expected_test_mem_pop_mrr})"
    )
    if expected_dev5000_mem_pop_mrr is not None and dev_mp_mrr != round(expected_dev5000_mem_pop_mrr, 4):
        raise AssertionError(
            f"dev5000 mem_pop MRR mismatch: got {dev_mp_mrr:.4f}, expected {expected_dev5000_mem_pop_mrr:.4f}"
        )
    if expected_holdout_mem_pop_mrr is not None and ho_mp_mrr != round(expected_holdout_mem_pop_mrr, 4):
        raise AssertionError(
            f"dev_holdout mem_pop MRR mismatch: got {ho_mp_mrr:.4f}, expected {expected_holdout_mem_pop_mrr:.4f}"
        )
    if expected_test_mem_pop_mrr is not None and test_mp_mrr != round(expected_test_mem_pop_mrr, 4):
        raise AssertionError(
            f"test_19790 mem_pop MRR mismatch: got {test_mp_mrr:.4f}, expected {expected_test_mem_pop_mrr:.4f}"
        )

    v7_exact_mp_rk_matches = None
    if v7_test_ranks_jsonl_path is not None and os.path.exists(v7_test_ranks_jsonl_path):
        with open(v7_test_ranks_jsonl_path, "r", encoding="utf-8") as fh:
            v7_ref = [json.loads(line) for line in fh if line.strip()]
        assert len(test_rows) == len(v7_ref), f"test len {len(test_rows)} != v7_ref {len(v7_ref)}"
        assert [r["sid"] for r in test_rows] == [int(r["sid"]) for r in v7_ref]
        assert [r["rk_mp_full"] for r in test_rows] == [int(r["mp_rk"]) for r in v7_ref]
        assert [r["rk_pb_full"] for r in test_rows] == [int(r["pb_rk"]) for r in v7_ref]
        v7_exact_mp_rk_matches = len(test_rows)
        log_fn(f"Verified 100% exact sid, mp_rk, and pb_rk parity across all {v7_exact_mp_rk_matches} test rows!")

    holdout_exact_mp_rk_matches = None
    if holdout_ref_ranks_jsonl_path is not None and os.path.exists(holdout_ref_ranks_jsonl_path):
        with open(holdout_ref_ranks_jsonl_path, "r", encoding="utf-8") as fh:
            ho_ref = [json.loads(line) for line in fh if line.strip()]
        assert len(holdout_rows) == len(ho_ref), f"holdout len {len(holdout_rows)} != ho_ref {len(ho_ref)}"
        assert [r["sid"] for r in holdout_rows] == [int(r["sid"]) for r in ho_ref], (
            "holdout_rows sid ordering mismatch vs final_holdout_15738 reference!"
        )
        assert [r["cls"] for r in holdout_rows] == [str(r["cls"]) for r in ho_ref], (
            "holdout_rows cls mismatch vs final_holdout_15738 reference!"
        )
        assert [bool(r["trap"]) for r in holdout_rows] == [bool(r["trap"]) for r in ho_ref], (
            "holdout_rows trap mismatch vs final_holdout_15738 reference!"
        )
        assert [r["rk_mp_full"] for r in holdout_rows] == [int(r["mp_rk"]) for r in ho_ref], (
            "holdout_rows rk_mp_full integer mismatch vs final_holdout_15738 reference!"
        )
        assert [r["rk_pb_full"] for r in holdout_rows] == [int(r["pb_rk"]) for r in ho_ref], (
            "holdout_rows rk_pb_full integer mismatch vs final_holdout_15738 reference!"
        )
        holdout_exact_mp_rk_matches = len(holdout_rows)
        log_fn(
            f"Verified 100% exact sid, cls, trap, mp_rk, and pb_rk parity across all "
            f"{holdout_exact_mp_rk_matches} dev_holdout_15738 rows!"
        )

    meta = dict(
        n_train_sessions=len(train_rows),
        n_dev5000_sessions=len(dev_rows),
        n_dev_holdout_sessions=len(holdout_rows),
        n_test_19790_sessions=len(test_rows),
        banned_key_maps_loaded=False,
        warmup_cut=int(warmup_cut),
        max_train_time_index=int(last_train_t),
        dev_cut=int(dev_cut),
        dev_holdout_min_time_index=int(min_ho_t),
        dev_holdout_max_time_index=int(max_ho_t),
        test_cut=int(test_cut),
        holdout_funnel_cutoff="strictly < DEV_CUT (train buckets 0..9 only, zero dev/test funnel stats)",
        dev5000_mem_pop_mrr=dev_mp_mrr,
        dev_holdout_15738_mem_pop_mrr=ho_mp_mrr,
        dev_holdout_15738_pop_bm25_mrr=ho_pb_mrr,
        test_19790_mem_pop_mrr=test_mp_mrr,
        v7_test_exact_rank_parity_rows=v7_exact_mp_rk_matches,
        final_holdout_exact_rank_parity_rows=holdout_exact_mp_rk_matches,
        n_items_base_1a9ead9=int(n_items_base),
        n_items_full_with_holdout=int(n_d_all),
        max_candidates=dict(
            train=int(max(r["x37"].shape[0] for r in train_rows)),
            dev5000=int(max(r["x37"].shape[0] for r in dev_rows)),
            dev_holdout_15738=int(max(r["x37"].shape[0] for r in holdout_rows)),
            test_19790=int(max(r["x37"].shape[0] for r in test_rows)),
        ),
        total_candidates=dict(
            train=int(sum(r["x37"].shape[0] for r in train_rows)),
            dev5000=int(sum(r["x37"].shape[0] for r in dev_rows)),
            dev_holdout_15738=int(sum(r["x37"].shape[0] for r in holdout_rows)),
            test_19790=int(sum(r["x37"].shape[0] for r in test_rows)),
        ),
        feature_dim=37,
        feature_names=list(FEATURE_NAMES_37),
    )
    log_fn(
        f"Datasets with dev_holdout_15738 ready & intermediate memory freed: "
        f"{json.dumps({k: v for k, v in meta.items() if k != 'feature_names'})}"
    )
    return train_rows, dev_rows, holdout_rows, holdout_rows_base_vocab, test_rows, meta
