"""JDsearch counterfactual pairing v1 (PAIRS_SPEC, JDsearch variant).

Mirrors KuaiSearch's PAIRS_SPEC (same group definitions, same bucket
scheme, same seed) with the differences forced by JDsearch's data shape:

1. One test query per user: H_true is that user's full pre-test-query
   history (history.parquet, already pre-cut per session_id).
2. No cross-user absolute time exists, so "H_foreign strictly earlier
   than this session" cannot be defined across users. H_foreign is the
   foreign user's own full pre-test-query history instead, capped like
   H_true to the most recent 200 events. See pairs/README.md.
3. Only purchase (ORD) and click (CLICK) events participate in matching
   and exclusion; cart and follow are dropped before windowing.
4. Category key is cate_id_3, falling back to cate_id_2 when empty/0.
5. Targets are primarily candidates with label 3.0 (purchase); click
   (label 1.0) candidates supplement a cell short of 10,000 pairs,
   counted separately as target_type=click.
6. Foreign donor: same split, same hist_bucket as H_true, preferring a
   donor whose H_foreign has an event sharing the target's cate_id_1
   (match_level=cate_id_1), else random (match_level=random).
7. Split is user_hash_split; train and test built independently with an
   assert that they share no users (trivially true from the hash split,
   checked anyway).

Writes 6 parquet files, SHA256SUMS, pairs_summary.json and
pairs/README.md to OUT_DIR.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from whh.data.jdsearch.rebuild_foreign_history import HIST_CAP, build_user_windows

SEED = 20261221
TARGET_PER_CELL = 10_000
MAX_FOREIGN_TRIES = 250
BUCKETS = [(1, 2), (3, 5), (6, 10), (11, 30), (31, 100), (101, 200)]
GROUPS = ["repurchase", "transfer", "null"]
SPLITS = ["train", "test"]

PAIRS_SCHEMA = pa.schema(
    [
        ("pair_id", pa.string()),
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("foreign_user_key", pa.string()),
        ("target_wid", pa.int64()),
        ("target_type", pa.string()),
        ("group", pa.string()),
        ("split", pa.string()),
        ("hist_bucket", pa.string()),
        ("match_level", pa.string()),
        ("h_true_len", pa.int64()),
        ("h_foreign_len", pa.int64()),
        ("h_true_match_type", pa.string()),
    ]
)

README = """# JDsearch counterfactual pairs v1

Mirrors KuaiSearch's PAIRS_SPEC (same repurchase / transfer / null group
definitions, same 6-bucket history-length scheme, same seed 20261221),
adjusted for JDsearch's data shape:

- One test query per user. H_true is that user's full pre-test-query
  history as stored in history.parquet.
- **Limitation (forced by the data, not a design choice): JDsearch has no
  absolute, cross-user timestamp -- only a relative rel_time within each
  user's own event sequence. "H_foreign strictly earlier than this
  session" therefore cannot be defined across users.** H_foreign is
  instead the foreign donor's own full pre-test-query history, capped
  like H_true to the most recent 200 events. There is no cross-user
  out-of-time guarantee for H_foreign; only the per-user
  history-before-test-query ordering holds, same as for H_true.
- Only purchase (ORD) and click (CLICK) history events participate in
  matching and exclusion; cart and follow events are dropped before
  windowing and do not affect group membership, hist_bucket, or
  h_true_len/h_foreign_len.
- Category key is cate_id_3, falling back to cate_id_2 when empty/0.
- Targets are primarily label=3.0 (purchase) candidates; a cell short of
  10,000 pairs is supplemented with label=1.0 (click) candidates,
  target_type=click, counted separately in pairs_summary.json.
- Foreign donor is drawn from the same user_hash_split, matched to the
  same hist_bucket as H_true; preferred to share the target's cate_id_1
  with an H_foreign event (match_level=cate_id_1), else random
  (match_level=random).
- Each (group, split) has at most one pair per user; the foreign donor is
  from the same split. train and test come from user_hash_split, which
  partitions users disjointly by construction (asserted at build time).

## Group definitions

- **repurchase**: target_wid appears in H_true (purchase or click).
  h_true_match_type is "purchase" if any H_true purchase event has that
  wid, else "click_only". H_foreign must not contain target_wid.
- **transfer**: target_wid is not in H_true, but H_true has an event
  with the same category key AND (same non-null brand_id OR same
  shop_id) as the target. H_foreign must not contain target_wid, nor any
  event sharing category key AND (brand_id or shop_id) with the target.
- **null**: target_wid is unrelated to H_true (not the wid, and no event
  sharing its category key at all). H_foreign must likewise not contain
  target_wid nor any event sharing its category key.

Target quantity is capped at 10,000 pairs per (group, split) cell; if a
cell falls short, pairs_summary.json reports the actual count, with
target_type=purchase and target_type=click counted separately. The
definitions above are not relaxed to hit the target.
"""


def bucket_of(n: int) -> str | None:
    for lo, hi in BUCKETS:
        if lo <= n <= hi:
            return f"{lo}-{hi}"
    return None


def resolve_category(cate3: int, cate2: int) -> int:
    return cate3 if cate3 else cate2


def load_items(build_dir: Path):
    table = pq.read_table(
        build_dir / "items.parquet",
        columns=["wid", "cate_id_1", "cate_id_2", "cate_id_3", "brand_id", "shop_id"],
    )
    df = table.to_pandas()
    max_wid = int(df["wid"].max())
    cate_key = np.zeros(max_wid + 1, dtype=np.int64)
    cate_1 = np.zeros(max_wid + 1, dtype=np.int64)
    brand_id = np.zeros(max_wid + 1, dtype=np.int64)
    shop_id = np.zeros(max_wid + 1, dtype=np.int64)
    known = np.zeros(max_wid + 1, dtype=bool)

    wid = df["wid"].to_numpy()
    cate_key[wid] = np.where(df["cate_id_3"] != 0, df["cate_id_3"], df["cate_id_2"])
    cate_1[wid] = df["cate_id_1"].to_numpy()
    brand_id[wid] = df["brand_id"].to_numpy()
    shop_id[wid] = df["shop_id"].to_numpy()
    known[wid] = True
    return {
        "max_wid": max_wid,
        "cate_key": cate_key,
        "cate_1": cate_1,
        "brand_id": brand_id,
        "shop_id": shop_id,
        "known": known,
    }


def safe_idx(items, wid_array):
    """Clip wids beyond max_wid (shouldn't happen, but defensive) to 0."""
    return np.clip(wid_array, 0, items["max_wid"])


def classify(items, target_wid, h_items, h_types):
    """Returns (group_or_None, h_true_match_type_or_None)."""
    if target_wid in h_items:
        mask = h_items == target_wid
        match_type = "purchase" if "purchase" in h_types[mask] else "click_only"
        return "repurchase", match_type

    tcat = items["cate_key"][target_wid]
    if tcat == 0 or len(h_items) == 0:
        return "null", None

    h_cats = items["cate_key"][safe_idx(items, h_items)]
    cat_mask = h_cats == tcat
    if not cat_mask.any():
        return "null", None

    sub = h_items[cat_mask]
    tbrand = items["brand_id"][target_wid]
    tshop = items["shop_id"][target_wid]
    brand_ok = tbrand != 0 and (items["brand_id"][safe_idx(items, sub)] == tbrand).any()
    shop_ok = (items["shop_id"][safe_idx(items, sub)] == tshop).any()
    if brand_ok or shop_ok:
        return "transfer", None
    return None, None  # category match without brand/shop match: drop, no group


def foreign_excluded(items, group, target_wid, f_items):
    if len(f_items) and (f_items == target_wid).any():
        return True
    if group in ("transfer", "null") and len(f_items):
        tcat = items["cate_key"][target_wid]
        if tcat == 0:
            return False
        f_cats = items["cate_key"][safe_idx(items, f_items)]
        cat_mask = f_cats == tcat
        if group == "null":
            return bool(cat_mask.any())
        if cat_mask.any():
            sub = f_items[cat_mask]
            tbrand = items["brand_id"][target_wid]
            tshop = items["shop_id"][target_wid]
            brand_ok = tbrand != 0 and (items["brand_id"][safe_idx(items, sub)] == tbrand).any()
            shop_ok = (items["shop_id"][safe_idx(items, sub)] == tshop).any()
            if brand_ok or shop_ok:
                return True
    return False


def match_tier(items, target_wid, f_items):
    if len(f_items) == 0:
        return "random"
    t1 = items["cate_1"][target_wid]
    if t1 != 0 and (items["cate_1"][safe_idx(items, f_items)] == t1).any():
        return "cate_id_1"
    return "random"


def main():
    t0 = time.time()
    log = lambda msg: print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

    build_dir = Path(os.environ.get("JD_BUILD_DIR", "/tmp/jd-build/build"))
    out_dir = Path(os.environ.get("JD_PAIRS_OUT", "/tmp/jd-build/pairs_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    log("loading items.parquet ...")
    items = load_items(build_dir)
    log(f"items loaded max_wid={items['max_wid']}")

    log("rebuilding per-user history windows from history.parquet ...")
    windows = build_user_windows(build_dir / "history.parquet", HIST_CAP)
    log(f"windows built for {len(windows)} sessions")

    log("loading sessions.parquet ...")
    sess_table = pq.read_table(
        build_dir / "sessions.parquet",
        columns=["session_id", "user_key", "candidates", "candidate_labels", "user_hash_split"],
    )
    sessions = sess_table.to_pandas()
    sess_by_id = sessions.set_index("session_id")
    users_by_split = {
        s: set(g["user_key"].tolist()) for s, g in sessions.groupby("user_hash_split")
    }
    uk_to_sid = dict(zip(sessions["user_key"], sessions["session_id"]))
    log(f"sessions loaded rows={len(sessions)}")

    def window_for_session(sid):
        w = windows.get(sid)
        if w is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=object)
        return w["items"], w["types"]

    def window_for_user(uk):
        sid = uk_to_sid.get(uk)
        if sid is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=object)
        return window_for_session(sid)

    # ---- build candidate pools per split ----
    def build_candidates(split):
        pools_purchase = defaultdict(list)
        pools_click = defaultdict(list)
        seen_users = {g: set() for g in GROUPS}
        drop_no_hist = 0

        rows = sessions[sessions["user_hash_split"] == split]
        for row in rows.itertuples(index=False):
            sid = row.session_id
            uk = row.user_key
            h_items, h_types = window_for_session(sid)
            h_len = len(h_items)
            if h_len == 0:
                drop_no_hist += 1
                continue
            bucket = bucket_of(h_len)
            if bucket is None:
                continue

            labels = row.candidate_labels
            cands = row.candidates
            purchase_wids = [c for c, l in zip(cands, labels) if l == 3.0]
            click_wids = [c for c, l in zip(cands, labels) if l == 1.0]

            for ttype, wids, pools in (
                ("purchase", purchase_wids, pools_purchase),
                ("click", click_wids, pools_click),
            ):
                for tw in wids:
                    group, match_type = classify(items, int(tw), h_items, h_types)
                    if group is None:
                        continue
                    if uk in seen_users[group]:
                        continue
                    seen_users[group].add(uk)
                    pools[group].append(
                        {
                            "session_id": int(sid),
                            "user_key": uk,
                            "target_wid": int(tw),
                            "target_type": ttype,
                            "hist_bucket": bucket,
                            "h_true_len": h_len,
                            "h_true_match_type": match_type,
                        }
                    )
                    break  # one target per session per type is enough
        return pools_purchase, pools_click, drop_no_hist

    results = {}
    train_used_users = defaultdict(set)
    overlap_removed = defaultdict(int)
    foreign_fail = defaultdict(int)
    drop_no_hist_total = {}

    for split in SPLITS:
        log(f"building candidates for split={split} ...")
        pools_purchase, pools_click, drop_no_hist = build_candidates(split)
        drop_no_hist_total[split] = drop_no_hist
        for group in GROUPS:
            log(
                f"  {split}/{group}: purchase_candidates={len(pools_purchase[group])} "
                f"click_candidates={len(pools_click[group])}"
            )

        pool_users = list(users_by_split.get(split, []))
        for group in GROUPS:
            cand_lists = [("purchase", pools_purchase[group]), ("click", pools_click[group])]
            final_pairs = []
            used_users = set()
            counts = {"purchase": 0, "click": 0}
            match_level_counts = defaultdict(int)
            bucket_counts = defaultdict(int)

            for ttype, cands in cand_lists:
                cand_rng = random.Random(str((SEED, split, group, ttype)))
                cands_shuffled = cands[:]
                cand_rng.shuffle(cands_shuffled)
                for c in cands_shuffled:
                    if len(final_pairs) >= TARGET_PER_CELL:
                        break
                    if ttype == "click" and counts["purchase"] >= TARGET_PER_CELL:
                        break
                    uk = c["user_key"]
                    if uk in used_users:
                        continue
                    if split == "test" and uk in train_used_users[group]:
                        overlap_removed[group] += 1
                        continue

                    search_rng = random.Random(
                        str((SEED, split, group, c["session_id"], c["target_wid"]))
                    )
                    tries = 0
                    chosen = None
                    chosen_tier = None
                    idx_ptr = search_rng.randrange(len(pool_users)) if pool_users else 0
                    seen_this = set()
                    while tries < MAX_FOREIGN_TRIES and tries < len(pool_users):
                        fu = pool_users[(idx_ptr + tries) % len(pool_users)]
                        tries += 1
                        if fu == uk or fu in seen_this:
                            continue
                        seen_this.add(fu)
                        f_items, _ = window_for_user(fu)
                        f_len = len(f_items)
                        if bucket_of(f_len) != c["hist_bucket"]:
                            continue
                        if foreign_excluded(items, group, c["target_wid"], f_items):
                            continue
                        tier = match_tier(items, c["target_wid"], f_items)
                        if chosen is None or tier == "cate_id_1":
                            chosen = (fu, f_len)
                            chosen_tier = tier
                            if tier == "cate_id_1":
                                break
                    if chosen is None:
                        foreign_fail[group] += 1
                        continue

                    used_users.add(uk)
                    counts[ttype] += 1
                    match_level_counts[chosen_tier] += 1
                    bucket_counts[c["hist_bucket"]] += 1
                    final_pairs.append(
                        {
                            "pair_id": f"{group}_{split}_{len(final_pairs)}",
                            "session_id": c["session_id"],
                            "user_key": uk,
                            "foreign_user_key": chosen[0],
                            "target_wid": c["target_wid"],
                            "target_type": ttype,
                            "group": group,
                            "split": split,
                            "hist_bucket": c["hist_bucket"],
                            "match_level": chosen_tier,
                            "h_true_len": c["h_true_len"],
                            "h_foreign_len": chosen[1],
                            "h_true_match_type": c["h_true_match_type"],
                        }
                    )
                if len(final_pairs) >= TARGET_PER_CELL:
                    break

            results[(group, split)] = {
                "pairs": final_pairs,
                "counts": dict(counts),
                "match_level_counts": dict(match_level_counts),
                "bucket_counts": dict(bucket_counts),
            }
            if split == "train":
                train_used_users[group] = used_users
            log(
                f"  {split}/{group}: final={len(final_pairs)} purchase={counts['purchase']} "
                f"click={counts['click']} foreign_fail={foreign_fail[group]}"
            )

    # ---- assert train/test user disjointness (user_hash_split guarantee) ----
    train_users = users_by_split.get("train", set())
    test_users = users_by_split.get("test", set())
    overlap = train_users & test_users
    assert len(overlap) == 0, f"user_hash_split train/test overlap: {len(overlap)} users"
    log(f"assert OK: train/test users disjoint ({len(train_users)} vs {len(test_users)})")

    # ---- per-cell user dedup assert ----
    for group in GROUPS:
        for split in SPLITS:
            pairs = results[(group, split)]["pairs"]
            seen = set()
            for p in pairs:
                assert p["user_key"] not in seen, f"dup user in {group}/{split}"
                seen.add(p["user_key"])
    log("assert OK: at most one pair per user per (group, split)")

    # ---- write parquet outputs ----
    file_rowcounts = {}
    for group in GROUPS:
        for split in SPLITS:
            pairs = results[(group, split)]["pairs"]
            fname = f"pairs_{group}_{split}.parquet"
            if pairs:
                cols = {k: [p[k] for p in pairs] for k in PAIRS_SCHEMA.names}
                table = pa.table(cols, schema=PAIRS_SCHEMA)
            else:
                table = pa.table({k: [] for k in PAIRS_SCHEMA.names}, schema=PAIRS_SCHEMA)
            pq.write_table(table, out_dir / fname, compression="zstd")
            file_rowcounts[fname] = len(pairs)
    log(f"wrote 6 pairs files: {file_rowcounts}")

    # ---- README ----
    (out_dir / "README.md").write_text(README)

    # ---- summary ----
    summary = {
        "wall_seconds": time.time() - t0,
        "drop_no_history": drop_no_hist_total,
        "overlap_removed": dict(overlap_removed),
        "foreign_match_failed": dict(foreign_fail),
        "cells": {},
    }
    for group in GROUPS:
        for split in SPLITS:
            r = results[(group, split)]
            summary["cells"][f"{group}_{split}"] = {
                "counts": r["counts"],
                "match_level_counts": r["match_level_counts"],
                "bucket_counts": r["bucket_counts"],
            }
    summary["checks"] = {
        "train_test_user_overlap": len(overlap),
        "per_cell_user_dedup": "PASS",
    }
    with open(out_dir / "pairs_summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log("wrote pairs_summary.json")

    # ---- SHA256SUMS ----
    sha_lines = []
    for group in GROUPS:
        for split in SPLITS:
            fname = f"pairs_{group}_{split}.parquet"
            digest = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
            sha_lines.append(f"{digest}  {fname}")
    for extra in ("pairs_summary.json", "README.md"):
        digest = hashlib.sha256((out_dir / extra).read_bytes()).hexdigest()
        sha_lines.append(f"{digest}  {extra}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n")
    log("wrote SHA256SUMS")

    log("DONE")


if __name__ == "__main__":
    main()
