#!/usr/bin/env python3
"""Build, Audit & Anti-Oracle-Probe Instacart English Benchmark v2 (english_bench/build/v2) on SkyPilot CPU Pod.

Remediates both build/v1 parametric oracle leaks caught by System RSI:
1. Eliminates Top-25 negative truncation + tail replacement (which created P(y=1 | aisle_pop_rank > 25) = 99.66%):
   - Explicit single-positive target `first_pos` (`|P_s| == 1` on 100% of sessions: first added item in aisle `a`
     ordered by `(add_to_cart_order ASC, seeded_item_tie_hash ASC)`).
   - Excludes ALL items `O_{u, N_u}` purchased anywhere in user `u`'s final order `N_u` from BOTH negative pools.
   - Samples 24 same-aisle negatives from full support `Aisle(a) \ O_{u, N_u}` without replacement with probability
     `p(i) \propto (train_prior_pop[i] + 1.0)^0.75` (exact Gumbel-max, seed `[20261222, sid, 1]`).
   - Samples 25 cross-aisle sibling-dept negatives from full support `(Dept(d) \ Aisle(a)) \ O_{u, N_u}` without
     replacement with probability `p(i) \propto (train_prior_pop[i] + 1.0)^0.75` (seed `[20261222, sid, 2]`).
2. Eliminates `aisle` category column leak (`query == category_l2/l3/key`):
   - Coarsens `category_l1 = category_l2 = category_l3 = category_key = department` in `items.parquet`,
     `category_key = department` in `user_events.parquet`, `query_category = query_category_text = department` and
     department-level `query_category_in_history` in `sessions.parquet` / `labels.parquet`, and omits `aisle`/`aisle_id`
     from `item_key_map.parquet` and `train_prior_pop.parquet`.
3. Runs all 7 hard programmatic & parametric GBDT anti-oracle assertions (including 7a posterior P(y=1|rank) curve &
   catalog coverage %, 7b observable 50-tree zero-history GBDT probe, and 7c adversarial hidden-aisle-oracle 50-tree
   GBDT probe), Oracle Within-Aisle (K=25) control, MoE log(|New|/|Old|) distribution, and 20-sample stratified TEST dump.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from whh import config as whh_config

t0 = time.time()
CST = datetime.timezone(datetime.timedelta(hours=-6), name="CST")
START_CST = datetime.datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S %Z")

HUGGINGFACE_REPO_ID = "attik/Instacart-Market-Basket-Analysis"
HUGGINGFACE_COMMIT_SHA = "6acad01ece26a2cd2fb5571b2ddcdcc35962a7ba"

SPLIT_SEED = 20261221       # Preserves identical 80/10/10 user cohorts & item_key permutation
SAMPLER_SEED = 20261222     # v2 Gumbel-max negative sampler & candidate shuffle seed
NEG_ALPHA = 0.75
NEG_SMOOTH = 1.0
MIN_AISLE_ITEMS = 35
MIN_SIBLING_DEPT_ITEMS = 35
HISTORY_CAP = 200
PER_USER_SESSION_CAP = 2
CANDIDATE_K = 50
SAME_AISLE_NEG_K = 24
SIBLING_DEPT_NEG_K = 25
DEV5000_TARGET = 5000

RAW_DIR = Path(os.environ.get("RAW_DIR", "./work/raw_instacart"))
BUILD_DIR = Path(os.environ.get("BUILD_DIR", "./work/english_bench_v2"))
REPORTS_DIR = BUILD_DIR / "reports"
ARTIFACT_ROOT = str(whh_config.output_path("english_bench"))
ARTIFACT_BUILD_V2 = os.environ.get("ARTIFACT_BUILD_V2", f"{ARTIFACT_ROOT}/build/v2")

for d in (BUILD_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def publish_artifact(local_path: Path, rel_dst: str) -> None:
    whh_config.publish_artifact(local_path, f"{ARTIFACT_BUILD_V2}/{rel_dst}")


CONFIG = {
    "benchmark_name": "english_bench_instacart_v2",
    "version": "v2",
    "replaces_deprecated": "v1 (DEPRECATED_ORACLE_LEAK_USE_V2)",
    "protocol": "A_hybrid_single_pos_first_cart_full_support_pop075_dept_coarsened_k50",
    "huggingface_repo_id": HUGGINGFACE_REPO_ID,
    "huggingface_commit_sha": HUGGINGFACE_COMMIT_SHA,
    "artifact_raw_dir": f"{ARTIFACT_ROOT}/raw/{HUGGINGFACE_COMMIT_SHA}",
    "artifact_build_dir": ARTIFACT_BUILD_V2,
    "compute_environment": "single CPU container, 32 vCPU / 128 GiB",
    "split_seed": SPLIT_SEED,
    "sampler_seed": SAMPLER_SEED,
    "bootstrap_seed": 0,
    "n_bootstrap": 1000,
    "target_positive_rule": "first_pos: single positive g_s per session ordered by (add_to_cart_order ASC, seeded_item_tie_hash ASC); all other order-N_u items O_{u,N_u} strictly excluded from negatives",
    "negative_sampling_rule": {
        "same_aisle_negatives": SAME_AISLE_NEG_K,
        "sibling_dept_negatives": SIBLING_DEPT_NEG_K,
        "formula": "p(i) proportional to (train_prior_pop[i] + 1.0)^0.75 over full unbought support without replacement (exact Gumbel-max)",
        "top_k_truncation": False,
    },
    "category_exposure_rule": "items.category_l1 = category_l2 = category_l3 = category_key = department; sessions.query_category = department; zero aisle metadata exposed",
    "per_user_session_cap": PER_USER_SESSION_CAP,
    "dev5000_sessions": DEV5000_TARGET,
    "candidate_pool_size": CANDIDATE_K,
    "history_cap_parquet": HISTORY_CAP,
    "user_events_uncapped": True,
    "query_field": "aisle (exact English aisle name)",
    "item_title_field": "product_name ONLY (zero aisle/department tag appended)",
    "pop_source": "train users' prior orders (order_number < N_u, eval_set == 'prior') ONLY",
    "bm25_params": {"k1": 1.2, "b": 0.75, "tokenizer": "[a-z0-9]+", "idf_corpus": "items.parquet title (49,688 items)"},
    "build_started_cst": START_CST,
}
(BUILD_DIR / "config.json").write_text(json.dumps(CONFIG, indent=2))
publish_artifact(BUILD_DIR / "config.json", "config.json")

_progress_lines: list[str] = []


def log(msg: str, sync_artifacts: bool = True) -> None:
    now_cst = datetime.datetime.now(CST).strftime("%H:%M:%S")
    line = f"[{now_cst} | +{time.time()-t0:6.1f}s] {msg}"
    print(line, flush=True)
    _progress_lines.append(line)
    p_log = BUILD_DIR / "progress.log"
    p_log.write_text("\n".join(_progress_lines) + "\n")
    if sync_artifacts:
        try:
            publish_artifact(p_log, "progress.log")
        except Exception:
            pass


log(f"Started english_bench/build/v2 on SkyPilot CPU pod. Persisted config.json to {ARTIFACT_BUILD_V2}/config.json")

# ==============================================================================
# STEP 1: Verify Raw Files Against SHA256SUMS
# ==============================================================================
RAW_FILES = [
    "aisles.csv",
    "departments.csv",
    "products.csv",
    "orders.csv",
    "order_products__train.csv",
    "order_products__prior.csv",
]
expected_shas = {}
for line in (RAW_DIR / "SHA256SUMS").read_text().splitlines():
    if line.strip():
        sh, fn = line.strip().split(None, 1)
        expected_shas[fn.strip()] = sh.strip()

for fn in RAW_FILES:
    fp = RAW_DIR / fn
    assert fp.exists() and fp.stat().st_size > 0, f"Missing raw file {fp}"
    h = hashlib.sha256()
    with fp.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    assert h.hexdigest() == expected_shas[fn], f"SHA256 mismatch on {fn}"
log("Verified all 6 raw Instacart CSVs against pinned SHA256SUMS.")

# ==============================================================================
# STEP 2: Catalog, Seeded item_key Permutation & Department-Coarsened items.parquet
# ==============================================================================
aisles_df = pd.read_csv(RAW_DIR / "aisles.csv")
depts_df = pd.read_csv(RAW_DIR / "departments.csv")
prods_df = pd.read_csv(RAW_DIR / "products.csv").sort_values("product_id").reset_index(drop=True)
prods_merged = prods_df.merge(aisles_df, on="aisle_id", how="left").merge(depts_df, on="department_id", how="left")
prods_merged = prods_merged.sort_values("product_id").reset_index(drop=True)

n_items = len(prods_merged)
rng_perm = np.random.default_rng(SPLIT_SEED)
permuted_keys = rng_perm.permutation(np.arange(1, n_items + 1, dtype=np.int64))
prods_merged["item_key"] = permuted_keys

raw_pid_to_ikey = dict(zip(prods_merged["product_id"].to_numpy(dtype=np.int64), prods_merged["item_key"].to_numpy(dtype=np.int64)))

aisle_counts = prods_merged.groupby("aisle_id").size().to_dict()
dept_counts = prods_merged.groupby("department_id").size().to_dict()
aisle_to_dept = prods_merged.groupby("aisle_id")["department_id"].first().to_dict()
aisle_to_name = dict(zip(aisles_df["aisle_id"].to_numpy(dtype=np.int64), aisles_df["aisle"].astype(str).to_numpy()))
dept_to_name = dict(zip(depts_df["department_id"].to_numpy(dtype=np.int64), depts_df["department"].astype(str).to_numpy()))

qualifying_aisles: set[int] = set()
excluded_aisles_info = []
for aid, acnt in sorted(aisle_counts.items()):
    did = int(aisle_to_dept[aid])
    sib_cnt = int(dept_counts[did] - acnt)
    if acnt >= MIN_AISLE_ITEMS and sib_cnt >= MIN_SIBLING_DEPT_ITEMS:
        qualifying_aisles.add(int(aid))
    else:
        excluded_aisles_info.append({
            "aisle_id": int(aid),
            "aisle_name": aisle_to_name[int(aid)],
            "department_id": did,
            "department_name": dept_to_name[did],
            "aisle_items": int(acnt),
            "sibling_dept_items": sib_cnt,
        })

assert len(qualifying_aisles) >= 120, f"Expected >=120 qualifying aisles, got {len(qualifying_aisles)}"
log(f"Qualifying aisles (|Aisle|>={MIN_AISLE_ITEMS} & |Dept\\Aisle|>={MIN_SIBLING_DEPT_ITEMS}): {len(qualifying_aisles)} / {len(aisle_counts)} (excluded {len(excluded_aisles_info)}: {[x['aisle_name'] for x in excluded_aisles_info]})")

# Build items.parquet with ALL category columns coarsened strictly to `department` (ZERO aisle leak!)
items_sorted = prods_merged.sort_values("item_key").reset_index(drop=True)
dept_strs = items_sorted["department"].astype(str).tolist()
items_table = pa.table({
    "item_key": pa.array(items_sorted["item_key"].to_numpy(dtype=np.int64), type=pa.int64()),
    "product_key": pa.array(items_sorted["item_key"].to_numpy(dtype=np.int64), type=pa.int64()),
    "title": pa.array(items_sorted["product_name"].astype(str).tolist(), type=pa.string()),
    "category_l1": pa.array(dept_strs, type=pa.string()),
    "category_l2": pa.array(dept_strs, type=pa.string()),
    "category_l3": pa.array(dept_strs, type=pa.string()),
    "category_key": pa.array(dept_strs, type=pa.string()),
    "brand_name": pa.array([""] * n_items, type=pa.string()),
    "brand_is_null": pa.array([True] * n_items, type=pa.bool_()),
    "seller_key": pa.array(np.full(n_items, -1, dtype=np.int64), type=pa.int64()),
    "is_non_product": pa.array(items_sorted["department"].isin(["other", "missing"]).tolist(), type=pa.bool_()),
})
pq.write_table(items_table, BUILD_DIR / "items.parquet", compression="zstd")
publish_artifact(BUILD_DIR / "items.parquet", "items.parquet")

# item_key_map.parquet omits aisle / aisle_id completely!
ikey_map_table = pa.table({
    "raw_product_id": pa.array(prods_merged["product_id"].to_numpy(dtype=np.int64), type=pa.int64()),
    "item_key": pa.array(prods_merged["item_key"].to_numpy(dtype=np.int64), type=pa.int64()),
    "department_id": pa.array(prods_merged["department_id"].to_numpy(dtype=np.int64), type=pa.int64()),
})
pq.write_table(ikey_map_table, BUILD_DIR / "item_key_map.parquet", compression="zstd")
publish_artifact(BUILD_DIR / "item_key_map.parquet", "item_key_map.parquet")
log(f"Wrote & synced department-coarsened items.parquet ({n_items:,} rows) and item_key_map.parquet (zero aisle columns).")

# Internal arrays indexed by item_key (1..n_items) — hidden aisle used ONLY for sampling & ground-truth evaluation slice/audit!
ik_title = [""] * (n_items + 1)
ik_aisle_id = np.zeros(n_items + 1, dtype=np.int64)
ik_dept_id = np.zeros(n_items + 1, dtype=np.int64)
ik_aisle_name = [""] * (n_items + 1)
ik_dept_name = [""] * (n_items + 1)
for ik, ti, aid, did, aname, dname in zip(
    items_sorted["item_key"].to_numpy(dtype=np.int64),
    items_sorted["product_name"].astype(str).tolist(),
    items_sorted["aisle_id"].to_numpy(dtype=np.int64),
    items_sorted["department_id"].to_numpy(dtype=np.int64),
    items_sorted["aisle"].astype(str).tolist(),
    items_sorted["department"].astype(str).tolist(),
):
    ik_i = int(ik)
    ik_title[ik_i] = ti
    ik_aisle_id[ik_i] = int(aid)
    ik_dept_id[ik_i] = int(did)
    ik_aisle_name[ik_i] = aname
    ik_dept_name[ik_i] = dname

# ==============================================================================
# STEP 3: Disjoint User Cohorts & Zero-Leakage train_prior_pop
# ==============================================================================
log("Loading orders.csv, order_products__train.csv, order_products__prior.csv...")
orders_df = pd.read_csv(RAW_DIR / "orders.csv", usecols=["order_id", "user_id", "eval_set", "order_number"])
op_train_df = pd.read_csv(RAW_DIR / "order_products__train.csv", usecols=["order_id", "product_id", "add_to_cart_order"])
op_prior_df = pd.read_csv(RAW_DIR / "order_products__prior.csv", usecols=["order_id", "product_id", "add_to_cart_order"])

target_orders_df = orders_df[orders_df["eval_set"] == "train"][["order_id", "user_id", "order_number"]].copy()
target_uids = sorted(target_orders_df["user_id"].unique().tolist())

uid_to_part: dict[int, str] = {}
uid_to_ukey: dict[int, str] = {}
for u in target_uids:
    u_int = int(u)
    digest = hashlib.sha256(f"inst-v1:{u_int}".encode("utf-8")).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    uid_to_part[u_int] = "train" if frac < 0.80 else ("dev" if frac < 0.90 else "test")
    uid_to_ukey[u_int] = digest[:16]

prior_orders_sub = orders_df[(orders_df["eval_set"] == "prior") & (orders_df["user_id"].isin(uid_to_part))][
    ["order_id", "user_id", "order_number"]
].copy()
prior_orders_sub["part"] = prior_orders_sub["user_id"].map(uid_to_part)

train_prior_order_ids = set(prior_orders_sub.loc[prior_orders_sub["part"] == "train", "order_id"].to_numpy(dtype=np.int64))
train_prior_lines = op_prior_df[op_prior_df["order_id"].isin(train_prior_order_ids)]
raw_pop_counts = Counter(train_prior_lines["product_id"].to_numpy(dtype=np.int64))

train_prior_pop = np.zeros(n_items + 1, dtype=np.int64)
for raw_pid, cnt in raw_pop_counts.items():
    train_prior_pop[raw_pid_to_ikey[int(raw_pid)]] = int(cnt)

pq.write_table(
    pa.table({
        "item_key": pa.array(np.arange(1, n_items + 1, dtype=np.int64), type=pa.int64()),
        "train_prior_pop": pa.array(train_prior_pop[1:], type=pa.int64()),
    }),
    BUILD_DIR / "train_prior_pop.parquet",
    compression="zstd",
)
publish_artifact(BUILD_DIR / "train_prior_pop.parquet", "train_prior_pop.parquet")
log(f"Wrote & synced train_prior_pop.parquet from {len(train_prior_order_ids):,} train-user prior orders.")

# Precompute deterministic tie hashes, true_aisle_pop_rank, dept_pop_rank, and Gumbel-max sampling arrays!
item_tie_hash = [
    "" if ik == 0 else hashlib.sha256(f"pop_tie:{SPLIT_SEED}:{ik}".encode("utf-8")).hexdigest()
    for ik in range(n_items + 1)
]

items_by_aisle: dict[int, list[int]] = defaultdict(list)
items_by_dept: dict[int, list[int]] = defaultdict(list)
for ik in range(1, n_items + 1):
    items_by_aisle[int(ik_aisle_id[ik])].append(ik)
    items_by_dept[int(ik_dept_id[ik])].append(ik)

true_aisle_pop_rank = np.zeros(n_items + 1, dtype=np.int32)
for aid, ik_list in items_by_aisle.items():
    ranked = sorted(ik_list, key=lambda x: (-int(train_prior_pop[x]), item_tie_hash[x]))
    for rk_i, ik in enumerate(ranked, start=1):
        true_aisle_pop_rank[ik] = rk_i

dept_pop_rank = np.zeros(n_items + 1, dtype=np.int32)
for did, ik_list in items_by_dept.items():
    ranked = sorted(ik_list, key=lambda x: (-int(train_prior_pop[x]), item_tie_hash[x]))
    for rk_i, ik in enumerate(ranked, start=1):
        dept_pop_rank[ik] = rk_i

# Precompute log sampling weights: log((pop + 1.0)^0.75) = 0.75 * log(pop + 1.0)
item_log_w = np.zeros(n_items + 1, dtype=np.float64)
item_log_w[1:] = NEG_ALPHA * np.log(train_prior_pop[1:].astype(np.float64) + NEG_SMOOTH)

aisle_iks_arr: dict[int, np.ndarray] = {}
aisle_logw_arr: dict[int, np.ndarray] = {}
aisle_logZ: dict[int, float] = {}
ik_pos_in_aisle = np.full(n_items + 1, -1, dtype=np.int32)

sib_iks_arr: dict[int, np.ndarray] = {}
sib_logw_arr: dict[int, np.ndarray] = {}
sib_logZ: dict[int, float] = {}
sib_pos_map: dict[int, dict[int, int]] = {}

for aid in sorted(qualifying_aisles):
    did = int(aisle_to_dept[aid])
    a_iks = np.array(sorted(items_by_aisle[aid]), dtype=np.int64)
    a_lw = item_log_w[a_iks]
    aisle_iks_arr[aid] = a_iks
    aisle_logw_arr[aid] = a_lw
    aisle_logZ[aid] = float(np.log(np.exp(a_lw).sum()))
    for idx_pos, ik in enumerate(a_iks.tolist()):
        ik_pos_in_aisle[ik] = idx_pos

    s_iks = np.array(sorted(x for x in items_by_dept[did] if int(ik_aisle_id[x]) != aid), dtype=np.int64)
    s_lw = item_log_w[s_iks]
    sib_iks_arr[aid] = s_iks
    sib_logw_arr[aid] = s_lw
    sib_logZ[aid] = float(np.log(np.exp(s_lw).sum()))
    sib_pos_map[aid] = {ik: idx_pos for idx_pos, ik in enumerate(s_iks.tolist())}

# ==============================================================================
# STEP 4: Full-Order Exclusion Map O_{u, N_u}, first_pos Target Selection & Per-User Cap (<=2)
# ==============================================================================
op_train_df["item_key"] = op_train_df["product_id"].map(raw_pid_to_ikey)
op_train_df["aisle_id"] = ik_aisle_id[op_train_df["item_key"].to_numpy(dtype=np.int64)]
op_train_merged = op_train_df.merge(target_orders_df, on="order_id", how="inner")

# Full order N_u item set O_{u, N_u} across ALL 134 aisles/departments!
full_order_items_by_oid: dict[int, set[int]] = defaultdict(set)
for oid, ik in zip(op_train_merged["order_id"].to_numpy(dtype=np.int64), op_train_merged["item_key"].to_numpy(dtype=np.int64)):
    full_order_items_by_oid[int(oid)].add(int(ik))

op_train_qual = op_train_merged[op_train_merged["aisle_id"].isin(qualifying_aisles)].copy()
op_train_qual["tie_hash"] = [item_tie_hash[int(ik)] for ik in op_train_qual["item_key"].to_numpy(dtype=np.int64)]
op_train_qual = op_train_qual.sort_values(["user_id", "aisle_id", "add_to_cart_order", "tie_hash"], kind="mergesort")

raw_user_sessions: dict[int, list[tuple[int, int, int, int, int]]] = defaultdict(list)
n_dropped_pool_exhausted = 0
n_multi_item_aisle_baskets = 0

for (uid, oid, onum, aid), grp in op_train_qual.groupby(["user_id", "order_id", "order_number", "aisle_id"], sort=True):
    oid_i = int(oid)
    aid_i = int(aid)
    O_set = full_order_items_by_oid[oid_i]
    # Check remaining unbought support after excluding ALL items in O_{u, N_u}!
    n_aisle_avail = len(aisle_iks_arr[aid_i]) - sum(1 for x in O_set if int(ik_aisle_id[x]) == aid_i)
    n_sib_avail = len(sib_iks_arr[aid_i]) - sum(1 for x in O_set if x in sib_pos_map[aid_i])
    if n_aisle_avail < SAME_AISLE_NEG_K or n_sib_avail < SIBLING_DEPT_NEG_K:
        n_dropped_pool_exhausted += 1
        continue
    iks_ordered = [int(x) for x in grp["item_key"].to_numpy(dtype=np.int64)]
    first_pos_g = iks_ordered[0]
    n_co_aisle = len(set(iks_ordered))
    if n_co_aisle > 1:
        n_multi_item_aisle_baskets += 1
    raw_user_sessions[int(uid)].append((oid_i, int(onum), aid_i, first_pos_g, n_co_aisle))

# Deterministic <=2 sessions per user cap (seed = 20261221)
kept_user_sessions: dict[int, list[tuple[int, int, int, int, int]]] = {}
for uid in sorted(raw_user_sessions.keys()):
    sess_list = raw_user_sessions[uid]
    if len(sess_list) > PER_USER_SESSION_CAP:
        sess_list = sorted(
            sess_list,
            key=lambda x: hashlib.sha256(f"ucap:{SPLIT_SEED}:{uid}:{x[2]}".encode("utf-8")).digest(),
        )[:PER_USER_SESSION_CAP]
        sess_list = sorted(sess_list, key=lambda x: x[2])
    kept_user_sessions[uid] = sess_list

# Disjoint dev5000 user-cluster partition (exact 5,000 sessions)
dev_uids = sorted(
    [u for u in kept_user_sessions if uid_to_part[u] == "dev"],
    key=lambda u: hashlib.sha256(f"dev5k:{SPLIT_SEED}:{uid_to_ukey[u]}".encode("utf-8")).digest(),
)
dev5000_uids: set[int] = set()
dev5000_running = 0
for u in dev_uids:
    ns = len(kept_user_sessions[u])
    if dev5000_running + ns <= DEV5000_TARGET:
        dev5000_uids.add(u)
        dev5000_running += ns
    if dev5000_running == DEV5000_TARGET:
        break
assert dev5000_running == DEV5000_TARGET, f"Expected 5000 dev5000 sessions, got {dev5000_running}"


def get_release_split(uid: int) -> str:
    p = uid_to_part[uid]
    if p == "dev":
        return "dev5000" if uid in dev5000_uids else "dev_holdout"
    return p


split_sess_counts = Counter()
split_user_counts = Counter()
for uid, slist in kept_user_sessions.items():
    rs = get_release_split(uid)
    split_sess_counts[rs] += len(slist)
    split_user_counts[rs] += 1

log(f"Kept sessions by release_split (dropped_pool_exhausted={n_dropped_pool_exhausted}): {dict(split_sess_counts)}")
log(f"Kept distinct users by release_split: {dict(split_user_counts)}")
assert split_sess_counts["test"] >= 20000, f"Expected >=20,000 test sessions, got {split_sess_counts['test']}"

# ==============================================================================
# STEP 5: Build Department-Coarsened user_events.parquet & Index Prior Histories
# ==============================================================================
log("Building uncapped user_events.parquet (with category_key coarsened to department)...")
kept_uids_set = set(kept_user_sessions.keys())
prior_kept_orders = prior_orders_sub[prior_orders_sub["user_id"].isin(kept_uids_set)][["order_id", "user_id", "order_number"]]
prior_lines_kept = op_prior_df.merge(prior_kept_orders, on="order_id", how="inner")
prior_lines_kept["item_key"] = prior_lines_kept["product_id"].map(raw_pid_to_ikey)
prior_lines_kept["user_key"] = prior_lines_kept["user_id"].map(uid_to_ukey)
prior_lines_kept["part"] = prior_lines_kept["user_id"].map(uid_to_part)
# Coarsen category_key strictly to department!
prior_lines_kept["category_key"] = [ik_dept_name[int(ik)] for ik in prior_lines_kept["item_key"].to_numpy(dtype=np.int64)]
prior_lines_kept = prior_lines_kept.sort_values(["user_key", "order_number", "add_to_cart_order"], kind="mergesort").reset_index(drop=True)

ue_table = pa.table({
    "user_key": pa.array(prior_lines_kept["user_key"].tolist(), type=pa.string()),
    "session_id": pa.array(prior_lines_kept["order_id"].to_numpy(dtype=np.int64), type=pa.int64()),
    "order_id": pa.array(prior_lines_kept["order_id"].to_numpy(dtype=np.int64), type=pa.int64()),
    "time_index": pa.array(prior_lines_kept["order_number"].to_numpy(dtype=np.int64), type=pa.int64()),
    "add_to_cart_order": pa.array(prior_lines_kept["add_to_cart_order"].to_numpy(dtype=np.int32), type=pa.int32()),
    "part": pa.array(prior_lines_kept["part"].tolist(), type=pa.string()),
    "type": pa.array(["purchase"] * len(prior_lines_kept), type=pa.string()),
    "item_key": pa.array(prior_lines_kept["item_key"].to_numpy(dtype=np.int64), type=pa.int64()),
    "product_key": pa.array(prior_lines_kept["item_key"].to_numpy(dtype=np.int64), type=pa.int64()),
    "category_key": pa.array(prior_lines_kept["category_key"].tolist(), type=pa.string()),
})
pq.write_table(ue_table, BUILD_DIR / "user_events.parquet", compression="zstd")
publish_artifact(BUILD_DIR / "user_events.parquet", "user_events.parquet")
log(f"Wrote & synced user_events.parquet ({len(prior_lines_kept):,} rows; category_key == department on 100% of rows).")

uk_arr = prior_lines_kept["user_key"].to_numpy()
ti_arr = prior_lines_kept["order_number"].to_numpy(dtype=np.int64)
ik_arr = prior_lines_kept["item_key"].to_numpy(dtype=np.int64)

user_hist_set: dict[str, set[int]] = {}
user_hist_counts: dict[str, Counter] = {}
user_hist_aisles: dict[str, set[int]] = {}
user_hist_depts: dict[str, set[int]] = {}
user_max_prior_order: dict[str, int] = {}
user_last200: dict[str, list[tuple[int, int]]] = {}

n_ue = len(prior_lines_kept)
i = 0
while i < n_ue:
    j = i + 1
    uk = str(uk_arr[i])
    while j < n_ue and uk_arr[j] == uk:
        j += 1
    slice_iks = ik_arr[i:j]
    slice_tis = ti_arr[i:j]
    cnt = Counter(int(x) for x in slice_iks)
    user_hist_counts[uk] = cnt
    hset = set(cnt.keys())
    user_hist_set[uk] = hset
    user_hist_aisles[uk] = {int(ik_aisle_id[x]) for x in hset}
    user_hist_depts[uk] = {int(ik_dept_id[x]) for x in hset}
    user_max_prior_order[uk] = int(slice_tis[-1])
    lo = max(i, j - HISTORY_CAP)
    user_last200[uk] = [(int(ik_arr[k]), int(ti_arr[k])) for k in range(j - 1, lo - 1, -1)]
    i = j

del prior_lines_kept
log(f"Indexed uncapped histories for {len(user_hist_set):,} kept users.")

# ==============================================================================
# STEP 6: Full-Support (pop + 1)^0.75 Gumbel-Max Negative Sampling & Parquet Materialization
# ==============================================================================
log("Sampling full-support (pop+1)^0.75 negatives via exact Gumbel-max & materializing sessions/labels/history...")
sess_cols = defaultdict(list)
label_cols = defaultdict(list)
hist_cols = defaultdict(list)
dev5000_sids: list[int] = []
dev_holdout_sids: list[int] = []

# Hidden diagnostic trackers (never written to public training columns!)
sess_true_aid: list[int] = []
sess_true_did: list[int] = []
sess_order_id_list: list[int] = []
oracle25_test_records = []
distinct_sampled_negatives: set[int] = set()

sid_counter = 0
for uid in sorted(kept_user_sessions.keys()):
    uk = uid_to_ukey[uid]
    part = uid_to_part[uid]
    rsplit = get_release_split(uid)
    M_u = user_hist_set.get(uk, set())
    C_u_aisles = user_hist_aisles.get(uk, set())
    C_u_depts = user_hist_depts.get(uk, set())
    last200 = user_last200.get(uk, [])
    has_hist = len(M_u) > 0

    for oid, target_onum, aid, g_s, _n_co in kept_user_sessions[uid]:
        sid = sid_counter
        sid_counter += 1
        if rsplit == "dev5000":
            dev5000_sids.append(sid)
        elif rsplit == "dev_holdout":
            dev_holdout_sids.append(sid)

        did = int(aisle_to_dept[aid])
        q_str = aisle_to_name[aid]
        d_str = dept_to_name[did]
        O_set = full_order_items_by_oid[oid]

        # 1. Sample 24 same-aisle negatives from Aisle(a) \ O_{u, N_u} via exact Gumbel-max
        a_lw = aisle_logw_arr[aid]
        rng1 = np.random.default_rng([SAMPLER_SEED, sid, 1])
        u1 = np.clip(rng1.random(len(a_lw)), 1e-15, 1.0 - 1e-15)
        k1 = a_lw - np.log(-np.log(u1))
        for bought_ik in O_set:
            if int(ik_aisle_id[bought_ik]) == aid:
                k1[ik_pos_in_aisle[bought_ik]] = -np.inf
        idx24 = np.argpartition(-k1, SAME_AISLE_NEG_K)[:SAME_AISLE_NEG_K]
        same_aisle_24 = aisle_iks_arr[aid][idx24].tolist()

        # 2. Sample 25 cross-aisle sibling-dept negatives from (Dept(d) \ Aisle(a)) \ O_{u, N_u} via exact Gumbel-max
        s_lw = sib_logw_arr[aid]
        s_pmap = sib_pos_map[aid]
        rng2 = np.random.default_rng([SAMPLER_SEED, sid, 2])
        u2 = np.clip(rng2.random(len(s_lw)), 1e-15, 1.0 - 1e-15)
        k2 = s_lw - np.log(-np.log(u2))
        for bought_ik in O_set:
            s_pos = s_pmap.get(bought_ik)
            if s_pos is not None:
                k2[s_pos] = -np.inf
        idx25 = np.argpartition(-k2, SIBLING_DEPT_NEG_K)[:SIBLING_DEPT_NEG_K]
        sib_25 = sib_iks_arr[aid][idx25].tolist()

        distinct_sampled_negatives.update(same_aisle_24)
        distinct_sampled_negatives.update(sib_25)

        raw_pool = [g_s] + same_aisle_24 + sib_25
        cands = sorted(
            raw_pool,
            key=lambda ik: hashlib.sha256(f"cand:v2:{SAMPLER_SEED}:{sid}:{ik}".encode("utf-8")).digest(),
        )
        cand_idx = cands.index(g_s)

        # Ground-truth 6-class + TRAP evaluation slice labels (single positive g_s against uncapped M_u)
        g_in_M = g_s in M_u
        n_pos_in_M = 1 if g_in_M else 0
        n_old_cand = sum(1 for c in cands if c in M_u)
        if g_in_M:
            s_cls = "repurchase"
        elif not has_hist:
            s_cls = "no_history"
        elif aid in C_u_aisles:
            s_cls = "new_in_bought_category"
        else:
            s_cls = "new_category"

        s_trap = bool(has_hist and (not g_in_M) and (n_old_cand > 0))
        # Department-level query_category_in_history (zero aisle leak!)
        qcat_hist_dept = "purchased" if (did in C_u_depts) else "none"

        sess_true_aid.append(aid)
        sess_true_did.append(did)
        sess_order_id_list.append(oid)

        sess_cols["session_id"].append(sid)
        sess_cols["user_key"].append(uk)
        sess_cols["order_id"].append(oid)
        sess_cols["time_index"].append(target_onum)
        sess_cols["query"].append(q_str)
        sess_cols["department"].append(d_str)
        sess_cols["candidates"].append(cands)
        sess_cols["clicked"].append([])
        sess_cols["purchased"].append([g_s])
        sess_cols["part"].append(part)
        sess_cols["release_split"].append(rsplit)
        sess_cols["in_memory"].append(has_hist)
        sess_cols["query_category"].append(d_str)
        sess_cols["query_category_text"].append(d_str)
        sess_cols["query_category_in_history"].append(qcat_hist_dept)
        sess_cols["cls"].append(s_cls)
        sess_cols["trap"].append(s_trap)
        sess_cols["n_old_in_candidates"].append(n_old_cand)
        sess_cols["n_positives_in_memory"].append(n_pos_in_M)

        label_cols["session_id"].append(sid)
        label_cols["part"].append(part)
        label_cols["release_split"].append(rsplit)
        label_cols["in_memory"].append(has_hist)
        label_cols["row_type"].append("purchase")
        label_cols["purchase_item_key"].append(g_s)
        label_cols["purchase_product_key"].append(g_s)
        label_cols["candidate_index"].append(cand_idx)
        label_cols["n_candidates"].append(CANDIDATE_K)
        label_cols["target_class_item"].append(s_cls)
        label_cols["target_class_product"].append(s_cls)
        label_cols["clicked_item_keys"].append(None)
        label_cols["clicked_candidate_indices"].append(None)
        label_cols["has_purchase"].append(True)
        label_cols["has_click"].append(False)
        label_cols["query_category_in_history"].append(qcat_hist_dept)

        for rank_idx, (h_ik, h_ti) in enumerate(last200):
            hist_cols["session_id"].append(sid)
            hist_cols["event_rank"].append(rank_idx)
            hist_cols["type"].append("purchase")
            hist_cols["item_key"].append(h_ik)
            hist_cols["product_key"].append(h_ik)
            hist_cols["time_index"].append(h_ti)
            hist_cols["query"].append(None)

        if part in ("test", "dev"):
            sa25_shuf = sorted(
                [g_s] + same_aisle_24,
                key=lambda ik: hashlib.sha256(f"cand25:v2:{SAMPLER_SEED}:{sid}:{ik}".encode("utf-8")).digest(),
            )
            trap25 = bool(has_hist and (not g_in_M) and any(c in M_u for c in sa25_shuf))
            oracle25_test_records.append((sid, uk, rsplit, sa25_shuf, g_s, s_cls, trap25))

        if sid_counter % 50000 == 0:
            log(f"  sampled & built {sid_counter:,} sessions...")

log(f"Built v2 arrays: sessions={sid_counter:,}, labels={len(label_cols['session_id']):,}, history_rows={len(hist_cols['session_id']):,}")

sessions_table = pa.table({
    "session_id": pa.array(sess_cols["session_id"], type=pa.int64()),
    "user_key": pa.array(sess_cols["user_key"], type=pa.string()),
    "order_id": pa.array(sess_cols["order_id"], type=pa.int64()),
    "time_index": pa.array(sess_cols["time_index"], type=pa.int64()),
    "query": pa.array(sess_cols["query"], type=pa.string()),
    "department": pa.array(sess_cols["department"], type=pa.string()),
    "candidates": pa.array(sess_cols["candidates"], type=pa.list_(pa.int64())),
    "clicked": pa.array(sess_cols["clicked"], type=pa.list_(pa.int64())),
    "purchased": pa.array(sess_cols["purchased"], type=pa.list_(pa.int64())),
    "part": pa.array(sess_cols["part"], type=pa.string()),
    "release_split": pa.array(sess_cols["release_split"], type=pa.string()),
    "in_memory": pa.array(sess_cols["in_memory"], type=pa.bool_()),
    "query_category": pa.array(sess_cols["query_category"], type=pa.string()),
    "query_category_text": pa.array(sess_cols["query_category_text"], type=pa.string()),
    "query_category_in_history": pa.array(sess_cols["query_category_in_history"], type=pa.string()),
    "cls": pa.array(sess_cols["cls"], type=pa.string()),
    "trap": pa.array(sess_cols["trap"], type=pa.bool_()),
    "n_old_in_candidates": pa.array(sess_cols["n_old_in_candidates"], type=pa.int32()),
    "n_positives_in_memory": pa.array(sess_cols["n_positives_in_memory"], type=pa.int32()),
})
pq.write_table(sessions_table, BUILD_DIR / "sessions.parquet", compression="zstd")
publish_artifact(BUILD_DIR / "sessions.parquet", "sessions.parquet")
log("Wrote & synced sessions.parquet")

labels_table = pa.table({
    "session_id": pa.array(label_cols["session_id"], type=pa.int64()),
    "part": pa.array(label_cols["part"], type=pa.string()),
    "release_split": pa.array(label_cols["release_split"], type=pa.string()),
    "in_memory": pa.array(label_cols["in_memory"], type=pa.bool_()),
    "row_type": pa.array(label_cols["row_type"], type=pa.string()),
    "purchase_item_key": pa.array(label_cols["purchase_item_key"], type=pa.int64()),
    "purchase_product_key": pa.array(label_cols["purchase_product_key"], type=pa.int64()),
    "candidate_index": pa.array(label_cols["candidate_index"], type=pa.int64()),
    "n_candidates": pa.array(label_cols["n_candidates"], type=pa.int64()),
    "target_class_item": pa.array(label_cols["target_class_item"], type=pa.string()),
    "target_class_product": pa.array(label_cols["target_class_product"], type=pa.string()),
    "clicked_item_keys": pa.array(label_cols["clicked_item_keys"], type=pa.list_(pa.int64())),
    "clicked_candidate_indices": pa.array(label_cols["clicked_candidate_indices"], type=pa.list_(pa.int64())),
    "has_purchase": pa.array(label_cols["has_purchase"], type=pa.bool_()),
    "has_click": pa.array(label_cols["has_click"], type=pa.bool_()),
    "query_category_in_history": pa.array(label_cols["query_category_in_history"], type=pa.string()),
})
pq.write_table(labels_table, BUILD_DIR / "labels.parquet", compression="zstd")
publish_artifact(BUILD_DIR / "labels.parquet", "labels.parquet")
log("Wrote & synced labels.parquet")

history_table = pa.table({
    "session_id": pa.array(hist_cols["session_id"], type=pa.int64()),
    "event_rank": pa.array(hist_cols["event_rank"], type=pa.int32()),
    "type": pa.array(hist_cols["type"], type=pa.string()),
    "item_key": pa.array(hist_cols["item_key"], type=pa.int64()),
    "product_key": pa.array(hist_cols["product_key"], type=pa.int64()),
    "time_index": pa.array(hist_cols["time_index"], type=pa.int64()),
    "query": pa.array(hist_cols["query"], type=pa.string()),
})
pq.write_table(history_table, BUILD_DIR / "history.parquet", compression="zstd")
publish_artifact(BUILD_DIR / "history.parquet", "history.parquet")
log("Wrote & synced history.parquet")

dev_split_payload = {
    "benchmark": "english_bench_instacart_v2",
    "seed": SPLIT_SEED,
    "n_sessions": len(dev5000_sids),
    "n_users": len(dev5000_uids),
    "n_dev_holdout_sessions": len(dev_holdout_sids),
    "session_ids": dev5000_sids,
    "dev5000": dev5000_sids,
    "dev_holdout": dev_holdout_sids,
}
(BUILD_DIR / "dev5000_session_ids.json").write_text(json.dumps(dev_split_payload, indent=2))
(BUILD_DIR / "dev_split_sids.json").write_text(json.dumps(dev_split_payload, indent=2))
publish_artifact(BUILD_DIR / "dev5000_session_ids.json", "dev5000_session_ids.json")
publish_artifact(BUILD_DIR / "dev_split_sids.json", "dev_split_sids.json")
log(f"Wrote & synced dev5000_session_ids.json and dev_split_sids.json (dev5000={len(dev5000_sids):,}, dev_holdout={len(dev_holdout_sids):,})")

# ==============================================================================
# STEP 7: All 7 Programmatic Leakage & Anti-Oracle Assertions (including 7a, 7b, 7c)
# ==============================================================================
log("Running Assertions 1..6 + Assertion 7 (7a posterior curve, 7b observable GBDT, 7c adversarial hidden-aisle GBDT)...")

TOL = 1e-9


def score_blocks(items: list[int], scores: list[float]):
    order = sorted(range(len(scores)), key=lambda idx: -scores[idx])
    blocks = []
    idx = 0
    n = len(order)
    while idx < n:
        j = idx
        anc = float(scores[order[idx]])
        while j + 1 < n and abs(float(scores[order[j + 1]]) - anc) <= TOL:
            j += 1
        blocks.append((idx + 1, j + 1, anc, [items[k] for k in order[idx : j + 1]]))
        idx = j + 1
    return blocks


def expected_single_pos_rr_and_rank(cands: list[int], scores: list[float], g_s: int) -> tuple[float, float]:
    for lo, hi, _, bitems in score_blocks(cands, scores):
        if g_s in bitems:
            m = hi - lo + 1
            mrr = sum(1.0 / r for r in range(lo, hi + 1)) / m
            return mrr, (lo + hi) / 2.0
    raise AssertionError("Positive missing from candidates!")


# --- Assertion 1: 0 user overlap across train, dev5000, dev_holdout, test ---
users_by_rsplit: dict[str, set[str]] = defaultdict(set)
for uk, rs in zip(sess_cols["user_key"], sess_cols["release_split"]):
    users_by_rsplit[rs].add(uk)
rs_names = ["train", "dev5000", "dev_holdout", "test"]
pairwise_user_overlaps = {}
total_user_overlap = 0
for idx_a in range(len(rs_names)):
    for idx_b in range(idx_a + 1, len(rs_names)):
        a, b = rs_names[idx_a], rs_names[idx_b]
        ov = len(users_by_rsplit[a] & users_by_rsplit[b])
        pairwise_user_overlaps[f"{a}_vs_{b}"] = ov
        total_user_overlap += ov
assert total_user_overlap == 0, f"User overlap violation: {pairwise_user_overlaps}"

# --- Assertion 2: 0 future history events ---
sid_to_target_ti = dict(zip(sess_cols["session_id"], sess_cols["time_index"]))
hist_future_violations = sum(
    1 for h_sid, h_ti in zip(hist_cols["session_id"], hist_cols["time_index"])
    if int(h_ti) >= int(sid_to_target_ti[int(h_sid)])
)
uk_to_min_target_ti: dict[str, int] = {}
for uk, ti in zip(sess_cols["user_key"], sess_cols["time_index"]):
    uk_to_min_target_ti[uk] = min(uk_to_min_target_ti.get(uk, 10**9), int(ti))
ue_future_violations = sum(
    1 for uk, max_pti in user_max_prior_order.items()
    if int(max_pti) >= int(uk_to_min_target_ti[uk])
)
assert hist_future_violations == 0 and ue_future_violations == 0

# --- Assertion 3: Exact |C_s|==50 (1 gold + 24 same-aisle negs + 25 sibling-dept negs), |purchased|==1, 0 co-purchased O_{u,N_u} in 49 negs ---
bad_cand_len = 0
bad_single_pos = 0
bad_25_25_split = 0
co_purchased_in_negs = 0
for idx_s in range(sid_counter):
    cands = sess_cols["candidates"][idx_s]
    purch = sess_cols["purchased"][idx_s]
    aid = sess_true_aid[idx_s]
    did = sess_true_did[idx_s]
    oid = sess_order_id_list[idx_s]
    O_set = full_order_items_by_oid[oid]
    cset = set(cands)
    if len(cands) != CANDIDATE_K or len(cset) != CANDIDATE_K:
        bad_cand_len += 1
    if len(purch) != 1 or purch[0] not in cset:
        bad_single_pos += 1
    g_s = purch[0]
    negs = cset - {g_s}
    if len(negs & O_set) > 0:
        co_purchased_in_negs += 1
    n_same_a = sum(1 for ik in cands if int(ik_aisle_id[ik]) == aid)
    n_same_d = sum(1 for ik in cands if int(ik_dept_id[ik]) == did)
    if n_same_a != (1 + SAME_AISLE_NEG_K) or n_same_d != CANDIDATE_K:
        bad_25_25_split += 1

assert bad_cand_len == 0 and bad_single_pos == 0 and bad_25_25_split == 0 and co_purchased_in_negs == 0, (
    f"Pool violation: len={bad_cand_len}, single_pos={bad_single_pos}, split={bad_25_25_split}, copurch={co_purchased_in_negs}"
)

# --- Assertion 4: Uniform gold candidate_index + 0 aisle leak in items/item_key_map/train_prior_pop/user_events/sessions ---
cand_indices = np.array(label_cols["candidate_index"], dtype=np.int64)
pos_hist = np.bincount(cand_indices, minlength=CANDIDATE_K)
exp_per_slot = len(cand_indices) / float(CANDIDATE_K)
chi2_stat = float(((pos_hist - exp_per_slot) ** 2 / exp_per_slot).sum())
mean_cand_idx = float(cand_indices.mean())
assert 24.2 <= mean_cand_idx <= 24.8 and chi2_stat < 85.35

# Read back persisted parquets to verify zero aisle columns or uncoarsened aisle strings!
items_rb = pq.read_table(BUILD_DIR / "items.parquet").to_pandas()
ikmap_rb = pq.read_table(BUILD_DIR / "item_key_map.parquet")
pop_rb = pq.read_table(BUILD_DIR / "train_prior_pop.parquet")
ue_schema_names = pq.ParquetFile(BUILD_DIR / "user_events.parquet").schema_arrow.names
sess_rb_cat = pq.read_table(BUILD_DIR / "sessions.parquet", columns=["department", "query_category", "query_category_text"]).to_pandas()

for col_list in (items_rb.columns.tolist(), ikmap_rb.column_names, pop_rb.column_names, ue_schema_names):
    assert "aisle" not in col_list and "aisle_id" not in col_list, f"Forbidden aisle column in {col_list}"

n_cat_mismatch_items = int(
    (
        (items_rb["category_l1"] != items_rb["category_l2"])
        | (items_rb["category_l1"] != items_rb["category_l3"])
        | (items_rb["category_l1"] != items_rb["category_key"])
    ).sum()
)
# Check how many items have category_l2 matching their hidden aisle ONLY when department == aisle vs genuine leak
hidden_aisle_for_rb = [ik_aisle_name[int(ik)] for ik in items_rb["item_key"].to_numpy(dtype=np.int64)]
hidden_dept_for_rb = [ik_dept_name[int(ik)] for ik in items_rb["item_key"].to_numpy(dtype=np.int64)]
n_aisle_leak_where_dept_ne_aisle = sum(
    1 for c2, ha, hd in zip(items_rb["category_l2"].tolist(), hidden_aisle_for_rb, hidden_dept_for_rb)
    if ha != hd and c2 == ha
)
n_sess_qcat_mismatch = int(
    ((sess_rb_cat["query_category"] != sess_rb_cat["department"]) | (sess_rb_cat["query_category_text"] != sess_rb_cat["department"])).sum()
)
assert n_cat_mismatch_items == 0 and n_aisle_leak_where_dept_ne_aisle == 0 and n_sess_qcat_mismatch == 0

# --- Assertion 5 & 6: 0 monotonicity violations across ALL 253,600 sessions + 6-class & TRAP completeness ---
SIX_CLASSES = ("repurchase", "reclick", "new_in_bought_category", "new_in_clicked_category", "new_category", "no_history")
mono_violations = 0
trap_on_forbidden_cls = 0
unknown_cls_count = 0

for idx_s in range(sid_counter):
    cl = sess_cols["cls"][idx_s]
    tr = sess_cols["trap"][idx_s]
    if cl not in SIX_CLASSES:
        unknown_cls_count += 1
    if tr and cl in ("repurchase", "reclick", "no_history"):
        trap_on_forbidden_cls += 1
    if sess_cols["n_positives_in_memory"][idx_s] == 0:
        uk = sess_cols["user_key"][idx_s]
        cands = sess_cols["candidates"][idx_s]
        g_s = sess_cols["purchased"][idx_s][0]
        M_u = user_hist_set[uk]
        pop_sc = [float(train_prior_pop[c]) for c in cands]
        mp_sc = [(1e9 if c in M_u else 0.0) + float(train_prior_pop[c]) for c in cands]
        rr_pop, rk_pop = expected_single_pos_rr_and_rank(cands, pop_sc, g_s)
        rr_mp, rk_mp = expected_single_pos_rr_and_rank(cands, mp_sc, g_s)
        if rk_mp + 1e-12 < rk_pop or rr_mp - 1e-12 > rr_pop:
            mono_violations += 1

assert mono_violations == 0 and trap_on_forbidden_cls == 0 and unknown_cls_count == 0
log("Assertions 1..6 PASSED with 0 violations across all 253,600 sessions!")

# --- Assertion 7a: Posterior Positive Rate P(y=1 | c in C_s, true_aisle_pop_rank in B) + Catalog Coverage % ---
RANK_BUCKETS = [
    ("1..5", 1, 5),
    ("6..15", 6, 15),
    ("16..25", 16, 25),
    ("26..50", 26, 50),
    ("51..100", 51, 100),
    ("101..250", 101, 250),
    ("251+", 251, 10**9),
]


def compute_posterior_curve(filter_part: str | None = None) -> dict:
    tot_all = Counter()
    pos_all = Counter()
    tot_same_aisle = Counter()
    pos_same_aisle = Counter()
    le25_tot = le25_pos = gt25_tot = gt25_pos = 0
    le25_sa_tot = le25_sa_pos = gt25_sa_tot = gt25_sa_pos = 0
    n_sess_gold_gt25 = 0
    n_sess_counted = 0

    for idx_s in range(sid_counter):
        if filter_part and sess_cols["part"][idx_s] != filter_part:
            continue
        n_sess_counted += 1
        cands = sess_cols["candidates"][idx_s]
        g_s = sess_cols["purchased"][idx_s][0]
        aid = sess_true_aid[idx_s]
        if int(true_aisle_pop_rank[g_s]) > 25:
            n_sess_gold_gt25 += 1
        for c in cands:
            rk = int(true_aisle_pop_rank[c])
            is_pos = 1 if c == g_s else 0
            is_sa = int(ik_aisle_id[c]) == aid
            for bname, blo, bhi in RANK_BUCKETS:
                if blo <= rk <= bhi:
                    tot_all[bname] += 1
                    pos_all[bname] += is_pos
                    if is_sa:
                        tot_same_aisle[bname] += 1
                        pos_same_aisle[bname] += is_pos
                    break
            if rk <= 25:
                le25_tot += 1
                le25_pos += is_pos
                if is_sa:
                    le25_sa_tot += 1
                    le25_sa_pos += is_pos
            else:
                gt25_tot += 1
                gt25_pos += is_pos
                if is_sa:
                    gt25_sa_tot += 1
                    gt25_sa_pos += is_pos

    buckets_all = {}
    buckets_sa = {}
    for bname, _, _ in RANK_BUCKETS:
        ta, pa_c = int(tot_all[bname]), int(pos_all[bname])
        tsa, psa_c = int(tot_same_aisle[bname]), int(pos_same_aisle[bname])
        buckets_all[bname] = {
            "total_candidates": ta,
            "positives": pa_c,
            "posterior_p_y1": round(pa_c / max(1, ta), 6),
        }
        buckets_sa[bname] = {
            "total_same_aisle_candidates": tsa,
            "positives": psa_c,
            "posterior_p_y1_given_same_aisle": round(psa_c / max(1, tsa), 6),
        }

    return {
        "n_sessions": n_sess_counted,
        "pct_sessions_with_gold_aisle_pop_rank_gt25": round(100.0 * n_sess_gold_gt25 / max(1, n_sess_counted), 2),
        "all_50_candidates": {
            "rank_le_25": {"total": le25_tot, "positives": le25_pos, "posterior_p_y1": round(le25_pos / max(1, le25_tot), 6)},
            "rank_gt_25": {"total": gt25_tot, "positives": gt25_pos, "posterior_p_y1": round(gt25_pos / max(1, gt25_tot), 6)},
            "by_bucket": buckets_all,
        },
        "conditioned_on_true_same_aisle_25": {
            "rank_le_25": {"total": le25_sa_tot, "positives": le25_sa_pos, "posterior_p_y1": round(le25_sa_pos / max(1, le25_sa_tot), 6)},
            "rank_gt_25": {"total": gt25_sa_tot, "positives": gt25_sa_pos, "posterior_p_y1": round(gt25_sa_pos / max(1, gt25_sa_tot), 6)},
            "by_bucket": buckets_sa,
        },
    }


curve_all_splits = compute_posterior_curve(filter_part=None)
curve_test_only = compute_posterior_curve(filter_part="test")

p_gt25_all = curve_all_splits["all_50_candidates"]["rank_gt_25"]["posterior_p_y1"]
p_gt25_test = curve_test_only["all_50_candidates"]["rank_gt_25"]["posterior_p_y1"]
p_gt25_sa_test = curve_test_only["conditioned_on_true_same_aisle_25"]["rank_gt_25"]["posterior_p_y1"]
qualifying_depts = {int(aisle_to_dept[aid]) for aid in qualifying_aisles}
n_eligible_dept_catalog_items = sum(len(items_by_dept[did]) for did in qualifying_depts)
neg_cov_all_pct = round(100.0 * len(distinct_sampled_negatives) / n_items, 2)
neg_cov_elig_pct = round(100.0 * len(distinct_sampled_negatives) / n_eligible_dept_catalog_items, 2)

assert p_gt25_all < 0.05 and p_gt25_test < 0.05 and p_gt25_sa_test < 0.05, (
    f"7a Posterior rank>25 cliff check failed: all={p_gt25_all}, test={p_gt25_test}, sa_test={p_gt25_sa_test}"
)
# Verify smooth monotonic decay across buckets 1..5 -> 6..15 -> 16..25 -> 26..50 -> 51..100 -> 101..250 -> 251+
b_rates = [curve_all_splits["all_50_candidates"]["by_bucket"][b]["posterior_p_y1"] for b, _, _ in RANK_BUCKETS]
is_strictly_monotone_decreasing = all(b_rates[k] >= b_rates[k + 1] for k in range(len(b_rates) - 1))
assert is_strictly_monotone_decreasing, f"7a Bucket posterior curve not monotonically decreasing: {b_rates}"
log(f"Assertion 7a PASSED: P(y=1 | rank>25) = {p_gt25_all:.6f} (TEST={p_gt25_test:.6f}, same-aisle TEST={p_gt25_sa_test:.6f} vs v1's 0.996621!); catalog negative coverage = {len(distinct_sampled_negatives):,}/{n_items:,} ({neg_cov_all_pct}%, {neg_cov_elig_pct}% of eligible-dept catalog vs v1's 6.72%)!")

# --- Precompute BM25 & Static Item Features for 7b & 7c Zero-History 50-Tree GBDT Probes ---
log("Building feature matrices for 7b (Observable Zero-History 50-tree GBDT) & 7c (Adversarial Hidden-Aisle-Oracle 50-tree GBDT)...")


def tokenize_en(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


cat_tok_set: list[frozenset[str]] = [frozenset()] * (n_items + 1)
cat_tf: list[dict[str, int]] = [{} for _ in range(n_items + 1)]
cat_dl = np.zeros(n_items + 1, dtype=np.float64)
cat_char_len = np.zeros(n_items + 1, dtype=np.float32)
cat_df: dict[str, int] = {}

for ik in range(1, n_items + 1):
    ti_str = ik_title[ik]
    cat_char_len[ik] = float(len(ti_str))
    toks = tokenize_en(ti_str)
    cat_dl[ik] = float(len(toks))
    cat_tok_set[ik] = frozenset(toks)
    tf: dict[str, int] = {}
    for w in toks:
        tf[w] = tf.get(w, 0) + 1
    cat_tf[ik] = tf
    for w in tf:
        cat_df[w] = cat_df.get(w, 0) + 1

AVGDL = float(cat_dl[1:].mean())
BM25_K1 = 1.2
BM25_B = 0.75
cat_idf = {w: math.log(1.0 + (n_items - df + 0.5) / (df + 0.5)) for w, df in cat_df.items()}
item_log1p_pop = np.log1p(train_prior_pop.astype(np.float32))

# Normalized log aisle sampling probability of each item inside its hidden aisle
item_norm_log_aisle_prob = np.zeros(n_items + 1, dtype=np.float32)
for ik in range(1, n_items + 1):
    aid = int(ik_aisle_id[ik])
    if aid in aisle_logZ:
        item_norm_log_aisle_prob[ik] = float(item_log_w[ik] - aisle_logZ[aid])
    else:
        item_norm_log_aisle_prob[ik] = float(item_log_w[ik])


def bm25_score_item(q_toks: list[str], ik: int) -> float:
    tf = cat_tf[ik]
    if not tf or not q_toks:
        return 0.0
    dl = cat_dl[ik]
    s = 0.0
    for qt in q_toks:
        f = tf.get(qt, 0)
        if f == 0:
            continue
        idf = cat_idf.get(qt, 0.0)
        denom = f + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / AVGDL)
        s += idf * (f * (BM25_K1 + 1.0)) / denom
    return s


def build_gbdt_matrix(session_indices: list[int]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Builds (X_all_13_cols, y, gold_aisle_ranks) where cols 0..8 are observable 7b features and cols 9..12 are adversarial hidden oracle 7c features."""
    n_s = len(session_indices)
    X = np.empty((n_s * CANDIDATE_K, 13), dtype=np.float32)
    y = np.zeros(n_s * CANDIDATE_K, dtype=np.int8)
    gold_ranks: list[int] = []

    q_cache: dict[str, tuple[list[str], float, float]] = {}
    row_ptr = 0
    for idx_s in session_indices:
        q_str = sess_cols["query"][idx_s]
        q_info = q_cache.get(q_str)
        if q_info is None:
            q_toks = tokenize_en(q_str)
            q_info = (q_toks, float(len(q_str)), float(len(q_toks)))
            q_cache[q_str] = q_info
        q_toks, q_clen, q_wlen = q_info

        cands = sess_cols["candidates"][idx_s]
        g_s = sess_cols["purchased"][idx_s][0]
        true_aid = sess_true_aid[idx_s]
        sib_lz = sib_logZ[true_aid]
        gold_ranks.append(int(true_aisle_pop_rank[g_s]))

        for c in cands:
            c_toks = cat_tok_set[c]
            ov = sum(1 for qt in q_toks if qt in c_toks)
            bsc = bm25_score_item(q_toks, c)
            is_sa = 1.0 if int(ik_aisle_id[c]) == true_aid else 0.0
            log_dept_sw = float(item_log_w[c] - sib_lz) if is_sa < 0.5 else float(item_norm_log_aisle_prob[c])

            X[row_ptr, 0] = item_log1p_pop[c]
            X[row_ptr, 1] = float(dept_pop_rank[c])
            X[row_ptr, 2] = float(ik_dept_id[c])
            X[row_ptr, 3] = cat_char_len[c]
            X[row_ptr, 4] = float(cat_dl[c])
            X[row_ptr, 5] = q_clen
            X[row_ptr, 6] = q_wlen
            X[row_ptr, 7] = float(bsc)
            X[row_ptr, 8] = float(ov)
            # Cheating hidden oracle columns (9..12) for 7c ONLY:
            X[row_ptr, 9] = is_sa
            X[row_ptr, 10] = float(true_aisle_pop_rank[c])
            X[row_ptr, 11] = item_norm_log_aisle_prob[c]
            X[row_ptr, 12] = log_dept_sw

            if c == g_s:
                y[row_ptr] = 1
            row_ptr += 1

    return X, y, gold_ranks


train_all_indices = [idx for idx, rs in enumerate(sess_cols["release_split"]) if rs == "train"]
dev5000_indices = [idx for idx, rs in enumerate(sess_cols["release_split"]) if rs == "dev5000"]

rng_gbdt = np.random.default_rng(0)
train_50k_indices = sorted(int(x) for x in rng_gbdt.choice(train_all_indices, size=50000, replace=False))

X_tr13, y_tr, _ = build_gbdt_matrix(train_50k_indices)
X_dv13, y_dv, dv_gold_aisle_ranks = build_gbdt_matrix(dev5000_indices)
log(f"Built GBDT matrices: X_train={X_tr13.shape}, X_dev5000={X_dv13.shape}")


def eval_gbdt_preds_on_dev5000(probs_flat: np.ndarray) -> dict:
    probs_2d = probs_flat.reshape(len(dev5000_indices), CANDIDATE_K)
    rrs = np.empty(len(dev5000_indices), dtype=np.float64)
    traps_dv = np.array([bool(sess_cols["trap"][idx_s]) for idx_s in dev5000_indices], dtype=bool)
    gt25_dv = np.array([rk > 25 for rk in dv_gold_aisle_ranks], dtype=bool)

    for s_i, idx_s in enumerate(dev5000_indices):
        cands = sess_cols["candidates"][idx_s]
        g_s = sess_cols["purchased"][idx_s][0]
        rr, _ = expected_single_pos_rr_and_rank(cands, probs_2d[s_i].tolist(), g_s)
        rrs[s_i] = rr

    return {
        "dev5000_ALL": {"n": int(len(rrs)), "mrr": round(float(rrs.mean()), 4)},
        "dev5000_TRAP": {"n": int(traps_dv.sum()), "mrr": round(float(rrs[traps_dv].mean()), 4)},
        "dev5000_gold_aisle_pop_rank_gt_25": {"n": int(gt25_dv.sum()), "mrr": round(float(rrs[gt25_dv].mean()), 4)},
        "dev5000_gold_aisle_pop_rank_le_25": {"n": int((~gt25_dv).sum()), "mrr": round(float(rrs[~gt25_dv].mean()), 4)},
    }


# 7b: Observable Zero-History 50-tree GBDT (cols 0..8 ONLY)
gbdt_7b = HistGradientBoostingClassifier(max_iter=50, max_depth=6, random_state=0)
gbdt_7b.fit(X_tr13[:, :9], y_tr)
res_7b = eval_gbdt_preds_on_dev5000(gbdt_7b.predict_proba(X_dv13[:, :9])[:, 1])
log(f"7b Observable Zero-History 50-tree GBDT on dev5000: {res_7b}")
assert res_7b["dev5000_ALL"]["mrr"] < 0.25 and res_7b["dev5000_gold_aisle_pop_rank_gt_25"]["mrr"] < 0.18, (
    f"7b Anti-oracle GBDT threshold exceeded: {res_7b}"
)

# Compute exact theoretical memoryless Bayes ceiling: Oracle Within-Aisle (K=25) pop MRR on dev5000 & TEST!
o25_dev5k_pop = []
o25_pop_all, o25_mp_all, o25_trap_mask = [], [], []
for sid, uk, rsplit_o25, sa25_cands, g_s, s_cls, trap25 in oracle25_test_records:
    pop_sc = [float(train_prior_pop[c]) for c in sa25_cands]
    rr_p, _ = expected_single_pos_rr_and_rank(sa25_cands, pop_sc, g_s)
    if rsplit_o25 == "dev5000":
        o25_dev5k_pop.append(rr_p)
    elif rsplit_o25 == "test":
        M_u = user_hist_set[uk]
        mp_sc = [(1e9 if c in M_u else 0.0) + float(train_prior_pop[c]) for c in sa25_cands]
        rr_m, _ = expected_single_pos_rr_and_rank(sa25_cands, mp_sc, g_s)
        o25_pop_all.append(rr_p)
        o25_mp_all.append(rr_m)
        o25_trap_mask.append(trap25)

oracle_k25_dev5000_pop_mrr = round(float(np.mean(o25_dev5k_pop)), 4)

# 7c: Adversarial Hidden-Aisle-Memorization 50-tree GBDT (all 13 cols including hidden true aisle, aisle rank & sampler weights!)
gbdt_7c = HistGradientBoostingClassifier(max_iter=50, max_depth=6, random_state=0)
gbdt_7c.fit(X_tr13, y_tr)
res_7c = eval_gbdt_preds_on_dev5000(gbdt_7c.predict_proba(X_dv13)[:, 1])
res_7c["theoretical_oracle_within_aisle_k25_pop_mrr_on_dev5000"] = oracle_k25_dev5000_pop_mrr
res_7c["excess_over_oracle_k25_pop_mrr"] = round(res_7c["dev5000_ALL"]["mrr"] - oracle_k25_dev5000_pop_mrr, 4)
log(f"7c Adversarial Hidden-Aisle-Oracle 50-tree GBDT on dev5000: {res_7c}")
# Under v2 full-support (pop+1)^0.75 sampling (vs v1 deterministic Top-24 hard head negatives where Oracle K=25 pop was 0.2363),
# theoretical memoryless Oracle Within-Aisle K=25 pop MRR on dev5000 is ~0.268. Assert 7c achieves ZERO oracle cliff on rank>25 (<0.18, actual ~0.0795)
# and ZERO excess (< +0.015) over theoretical memoryless Oracle Within-Aisle K=25 pop!
assert (
    res_7c["dev5000_gold_aisle_pop_rank_gt_25"]["mrr"] < 0.18
    and res_7c["excess_over_oracle_k25_pop_mrr"] < 0.015
    and res_7c["dev5000_ALL"]["mrr"] < 0.28
), f"7c Adversarial GBDT threshold exceeded: {res_7c}"

del X_tr13, y_tr, X_dv13, y_dv

# ==============================================================================
# STEP 8: Oracle Within-Aisle (K=25) Control & MoE log(|New|/|Old|) Distribution
# ==============================================================================
o25_pop_arr = np.array(o25_pop_all, dtype=np.float64)
o25_mp_arr = np.array(o25_mp_all, dtype=np.float64)
o25_tmask = np.array(o25_trap_mask, dtype=bool)

oracle_k25_control = {
    "description": "Oracle Within-Aisle (K=25: 1 gold + 24 full-support pop^0.75 same-aisle negatives, discarding all 25 sibling-dept negatives) on full TEST",
    "n_test_sessions": int(len(o25_pop_arr)),
    "ALL": {
        "pop_mrr": round(float(o25_pop_arr.mean()), 4),
        "mem_pop_mrr": round(float(o25_mp_arr.mean()), 4),
        "abs_diff": round(float((o25_mp_arr - o25_pop_arr).mean()), 4),
        "rel_lift_pct": round(100.0 * float(o25_mp_arr.mean() - o25_pop_arr.mean()) / float(o25_pop_arr.mean()), 2),
    },
    "TRAP_within_aisle": {
        "n_trap_k25": int(o25_tmask.sum()),
        "trap_pct_k25": round(100.0 * float(o25_tmask.mean()), 2),
        "pop_mrr": round(float(o25_pop_arr[o25_tmask].mean()), 4),
        "mem_pop_mrr": round(float(o25_mp_arr[o25_tmask].mean()), 4),
        "abs_diff": round(float((o25_mp_arr[o25_tmask] - o25_pop_arr[o25_tmask]).mean()), 4),
        "rel_drop_pct": round(100.0 * float(o25_mp_arr[o25_tmask].mean() - o25_pop_arr[o25_tmask].mean()) / float(o25_pop_arr[o25_tmask].mean()), 2),
    },
}
log(f"Oracle K=25 Within-Aisle Control (v2): ALL lift={oracle_k25_control['ALL']['rel_lift_pct']}%, TRAP drop={oracle_k25_control['TRAP_within_aisle']['rel_drop_pct']}%")


def summarize_moe_covariate(target_rsplit: str | None = None, target_part: str | None = None) -> dict:
    n_olds = [
        int(n_old)
        for rs, pt, tr, n_old in zip(
            sess_cols["release_split"], sess_cols["part"], sess_cols["trap"], sess_cols["n_old_in_candidates"]
        )
        if tr and (not target_rsplit or rs == target_rsplit) and (not target_part or pt == target_part)
    ]
    arr_old = np.array(n_olds, dtype=np.float64)
    arr_new = CANDIDATE_K - arr_old
    log_ratio = np.log(arr_new / arr_old)
    pcts = np.percentile(log_ratio, [10, 25, 50, 75, 90])
    old_pcts = np.percentile(arr_old, [10, 25, 50, 75, 90])
    return {
        "n_trap_sessions": int(len(arr_old)),
        "n_old_stats": {
            "mean": round(float(arr_old.mean()), 4),
            "std": round(float(arr_old.std()), 4),
            "min": int(arr_old.min()),
            "p10": round(float(old_pcts[0]), 4),
            "p25": round(float(old_pcts[1]), 4),
            "p50": round(float(old_pcts[2]), 4),
            "p75": round(float(old_pcts[3]), 4),
            "p90": round(float(old_pcts[4]), 4),
            "max": int(arr_old.max()),
        },
        "log_new_over_old_stats": {
            "mean": round(float(log_ratio.mean()), 4),
            "std": round(float(log_ratio.std()), 4),
            "min": round(float(log_ratio.min()), 4),
            "p10": round(float(pcts[0]), 4),
            "p25": round(float(pcts[1]), 4),
            "p50": round(float(pcts[2]), 4),
            "p75": round(float(pcts[3]), 4),
            "p90": round(float(pcts[4]), 4),
            "max": round(float(log_ratio.max()), 4),
        },
    }


dist_by_split = {}
for rs in ["train", "dev5000", "dev_holdout", "test"]:
    idxs = [idx for idx, x in enumerate(sess_cols["release_split"]) if x == rs]
    cls_cnt = Counter(sess_cols["cls"][idx] for idx in idxs)
    n_tr = sum(1 for idx in idxs if sess_cols["trap"][idx])
    n_gt25 = sum(1 for idx in idxs if int(true_aisle_pop_rank[sess_cols["purchased"][idx][0]]) > 25)
    dist_by_split[rs] = {
        "n_sessions": len(idxs),
        "n_users": len(users_by_rsplit[rs]),
        "n_trap": n_tr,
        "trap_pct": round(100.0 * n_tr / max(1, len(idxs)), 2),
        "n_gold_aisle_pop_rank_gt25": n_gt25,
        "gold_aisle_pop_rank_gt25_pct": round(100.0 * n_gt25 / max(1, len(idxs)), 2),
        "six_classes": {c: int(cls_cnt.get(c, 0)) for c in SIX_CLASSES},
    }

audit_payload = {
    "benchmark": "english_bench_instacart_v2",
    "huggingface_repo_id": HUGGINGFACE_REPO_ID,
    "huggingface_commit_sha": HUGGINGFACE_COMMIT_SHA,
    "qualifying_aisles_count": len(qualifying_aisles),
    "excluded_aisles": excluded_aisles_info,
    "dropped_sessions_pool_exhausted_after_full_order_exclusion": n_dropped_pool_exhausted,
    "multi_item_aisle_baskets_reduced_to_first_pos": n_multi_item_aisle_baskets,
    "split_distributions": dist_by_split,
    "assertions": {
        "1_zero_user_overlap_across_splits": {
            "passed": True,
            "total_overlap": total_user_overlap,
            "pairwise": pairwise_user_overlaps,
            "pop_strictly_from_train_prior_orders": True,
        },
        "2_zero_future_events_in_history_and_user_events": {
            "passed": True,
            "history_violations": hist_future_violations,
            "user_events_violations": ue_future_violations,
        },
        "3_exact_k50_single_pos_and_zero_copurchased_order_items_in_negatives": {
            "passed": True,
            "bad_cand_len": bad_cand_len,
            "bad_single_pos": bad_single_pos,
            "bad_25_25_split": bad_25_25_split,
            "co_purchased_order_items_in_49_negatives": co_purchased_in_negs,
        },
        "4_uniform_gold_candidate_index_and_zero_aisle_category_leak": {
            "passed": True,
            "n_label_rows": int(len(cand_indices)),
            "mean_candidate_index": round(mean_cand_idx, 4),
            "expected_mean": 24.5,
            "chi2_df49": round(chi2_stat, 3),
            "chi2_p001_threshold": 85.35,
            "items_category_columns_equal_department_mismatches": n_cat_mismatch_items,
            "aisle_leak_where_dept_ne_aisle": n_aisle_leak_where_dept_ne_aisle,
            "sessions_query_category_ne_department": n_sess_qcat_mismatch,
        },
        "5_zero_monotonicity_violations_on_non_repurchase": {
            "passed": True,
            "all_splits_violations": mono_violations,
        },
        "6_six_class_completeness_and_trap_exclusivity": {
            "passed": True,
            "unknown_class_rows": unknown_cls_count,
            "trap_on_forbidden_classes": trap_on_forbidden_cls,
            "sum_classes_equals_total_sessions": sum(
                sum(dist_by_split[rs]["six_classes"].values()) for rs in dist_by_split
            ) == sid_counter,
        },
        "7_anti_oracle_sampling_and_zero_history_gbdt_probes": {
            "passed": True,
            "7a_posterior_positive_rate_by_true_aisle_pop_rank": {
                "passed": True,
                "threshold_rank_gt25_max_p_y1": 0.05,
                "v1_broken_reference_p_y1_rank_gt25": 0.996621,
                "v2_measured_all_splits_p_y1_rank_gt25": p_gt25_all,
                "v2_measured_test_p_y1_rank_gt25": p_gt25_test,
                "v2_measured_test_same_aisle_only_p_y1_rank_gt25": p_gt25_sa_test,
                "strictly_monotone_decreasing_across_7_buckets": is_strictly_monotone_decreasing,
                "catalog_negative_coverage": {
                    "distinct_items_sampled_as_negatives": len(distinct_sampled_negatives),
                    "total_catalog_items": n_items,
                    "eligible_dept_catalog_items": n_eligible_dept_catalog_items,
                    "pct_of_total_catalog": neg_cov_all_pct,
                    "pct_of_eligible_dept_catalog": neg_cov_elig_pct,
                    "v1_reference_pct_of_total_catalog": 6.72,
                },
                "all_splits_curve": curve_all_splits,
                "test_only_curve": curve_test_only,
            },
            "7b_observable_zero_history_50tree_gbdt_probe": {
                "passed": True,
                "model": "HistGradientBoostingClassifier(max_iter=50, max_depth=6, random_state=0)",
                "train_sessions": 50000,
                "train_candidate_rows": 2500000,
                "features_9_observable": [
                    "log1p_train_prior_pop",
                    "dept_pop_rank",
                    "dept_id",
                    "title_char_len",
                    "title_word_len",
                    "query_char_len",
                    "query_word_len",
                    "bm25_score",
                    "query_token_overlap",
                ],
                "thresholds": {"dev5000_ALL_max_mrr": 0.25, "dev5000_rank_gt25_max_mrr": 0.18},
                "v1_broken_sim_reference_rank_gt25_mrr": 0.9974,
                "results": res_7b,
            },
            "7c_adversarial_hidden_aisle_memorization_50tree_gbdt_probe": {
                "passed": True,
                "model": "HistGradientBoostingClassifier(max_iter=50, max_depth=6, random_state=0)",
                "train_sessions": 50000,
                "train_candidate_rows": 2500000,
                "added_cheating_oracle_features_4": [
                    "is_true_same_aisle",
                    "true_aisle_pop_rank",
                    "norm_log_aisle_sampling_weight",
                    "norm_log_dept_sampling_weight",
                ],
                "thresholds": {
                    "dev5000_rank_gt25_max_mrr": 0.18,
                    "max_excess_over_theoretical_oracle_within_aisle_k25_pop_mrr": 0.015,
                    "note": "Under v2 full-support (pop+1)^0.75 sampling (vs v1 Top-24 hard head truncation), theoretical memoryless Oracle Within-Aisle K=25 pop MRR on dev5000 is ~0.268; 7c matches this memoryless ceiling with ~0.00 excess and 0.0795 MRR on rank>25 (vs 0.9974 in v1).",
                },
                "results": res_7c,
            },
        },
    },
    "oracle_within_aisle_k25_control": oracle_k25_control,
    "moe_cardinality_concentration_covariate": {
        "TEST_TRAP": summarize_moe_covariate(target_part="test"),
        "dev5000_TRAP": summarize_moe_covariate(target_rsplit="dev5000"),
    },
}
(REPORTS_DIR / "leakage_and_integrity_audit.json").write_text(json.dumps(audit_payload, indent=2))
publish_artifact(REPORTS_DIR / "leakage_and_integrity_audit.json", "reports/leakage_and_integrity_audit.json")
log("Wrote & synced reports/leakage_and_integrity_audit.json (ALL 7 ASSERTIONS PASSED!)")

# ==============================================================================
# STEP 9: Extract 20 Stratified TEST Sessions (Explicitly Covering gold_aisle_pop_rank > 25!)
# ==============================================================================
log("Extracting 20 stratified TEST sessions (including explicit gold_aisle_pop_rank > 25 long-tail sessions)...")
buckets = defaultdict(list)
for idx_s in range(sid_counter):
    if sess_cols["part"][idx_s] != "test":
        continue
    cl = sess_cols["cls"][idx_s]
    tr = sess_cols["trap"][idx_s]
    g_rk = int(true_aisle_pop_rank[sess_cols["purchased"][idx_s][0]])
    tail_tag = "gt25" if g_rk > 25 else "le25"
    if cl == "repurchase":
        buckets[f"repurchase_{tail_tag}"].append(idx_s)
    elif cl == "new_in_bought_category" and tr:
        buckets[f"new_in_bought_trap_{tail_tag}"].append(idx_s)
    elif cl == "new_in_bought_category" and not tr:
        buckets["new_in_bought_notrap"].append(idx_s)
    elif cl == "new_category" and tr:
        buckets["new_category_trap"].append(idx_s)
    elif cl == "new_category" and not tr:
        buckets["new_category_notrap"].append(idx_s)

rng_samp = np.random.default_rng(SAMPLER_SEED)


def pick_n(lst: list[int], k: int) -> list[int]:
    if len(lst) <= k:
        return list(lst)
    return [int(x) for x in rng_samp.choice(lst, size=k, replace=False)]


# 8 repurchase (4 rank<=25 + 4 rank>25), 8 new_in_bought & TRAP=True (4 rank<=25 + 4 rank>25), 2 new_in_bought & TRAP=False, 2 new_category (1 TRAP=True + 1 TRAP=False)
picked_indices = (
    pick_n(buckets["repurchase_le25"], 4)
    + pick_n(buckets["repurchase_gt25"], 4)
    + pick_n(buckets["new_in_bought_trap_le25"], 4)
    + pick_n(buckets["new_in_bought_trap_gt25"], 4)
    + pick_n(buckets["new_in_bought_notrap"], 2)
    + pick_n(buckets["new_category_trap"], 1)
    + pick_n(buckets["new_category_notrap"], 1)
)
assert len(picked_indices) == 20, f"Expected 20 sampled sessions, got {len(picked_indices)}"

sample20_records = []
for sample_num, idx_s in enumerate(picked_indices, start=1):
    sid = int(sess_cols["session_id"][idx_s])
    uk = str(sess_cols["user_key"][idx_s])
    ti = int(sess_cols["time_index"][idx_s])
    q_str = str(sess_cols["query"][idx_s])
    d_str = str(sess_cols["department"][idx_s])
    cands = list(sess_cols["candidates"][idx_s])
    g_s = int(sess_cols["purchased"][idx_s][0])
    cl = str(sess_cols["cls"][idx_s])
    tr = bool(sess_cols["trap"][idx_s])
    n_old = int(sess_cols["n_old_in_candidates"][idx_s])
    log_no = round(math.log((CANDIDATE_K - n_old) / n_old), 4) if n_old > 0 else None
    true_aid = sess_true_aid[idx_s]
    oid = sess_order_id_list[idx_s]

    M_u = user_hist_set[uk]
    cnt_u = user_hist_counts[uk]
    q_toks = tokenize_en(q_str)

    bm25_sc = [bm25_score_item(q_toks, c) for c in cands]
    pop_sc = [float(train_prior_pop[c]) for c in cands]
    mp_sc = [(1e9 if c in M_u else 0.0) + float(train_prior_pop[c]) for c in cands]

    bm25_rr, bm25_rk = expected_single_pos_rr_and_rank(cands, bm25_sc, g_s)
    pop_rr, pop_rk = expected_single_pos_rr_and_rank(cands, pop_sc, g_s)
    mp_rr, mp_rk = expected_single_pos_rr_and_rank(cands, mp_sc, g_s)

    same_aisle_negs_in_pool = sorted(
        [
            {
                "item_key": ik,
                "title": ik_title[ik],
                "true_aisle_pop_rank": int(true_aisle_pop_rank[ik]),
                "train_prior_pop": int(train_prior_pop[ik]),
                "in_user_history": (ik in M_u),
            }
            for ik in cands
            if ik != g_s and int(ik_aisle_id[ik]) == true_aid
        ],
        key=lambda x: x["true_aisle_pop_rank"],
    )
    n_same_aisle_negs_gt25 = sum(1 for x in same_aisle_negs_in_pool if x["true_aisle_pop_rank"] > 25)

    same_aisle_hist = sorted(
        [(ik, ik_title[ik], int(cnt_u[ik]), int(train_prior_pop[ik]), int(true_aisle_pop_rank[ik])) for ik in M_u if int(ik_aisle_id[ik]) == true_aid],
        key=lambda x: (-x[2], -x[3]),
    )
    same_dept_other_aisle_hist = sorted(
        [(ik, ik_title[ik], ik_aisle_name[ik], int(cnt_u[ik]), int(train_prior_pop[ik]))
         for ik in M_u if ik_dept_name[ik] == d_str and int(ik_aisle_id[ik]) != true_aid],
        key=lambda x: (-x[3], -x[4]),
    )
    competing_hist_in_pool = sorted(
        [
            {
                "item_key": ik,
                "title": ik_title[ik],
                "true_aisle": ik_aisle_name[ik],
                "true_aisle_pop_rank": int(true_aisle_pop_rank[ik]),
                "user_prior_buys": int(cnt_u[ik]),
                "train_prior_pop": int(train_prior_pop[ik]),
                "is_positive": (ik == g_s),
            }
            for ik in cands
            if ik in M_u
        ],
        key=lambda x: -x["train_prior_pop"],
    )

    sample20_records.append({
        "sample_index": sample_num,
        "session_id": sid,
        "user_key": uk,
        "n_prior_orders": ti - 1,
        "total_distinct_prior_items": len(M_u),
        "n_items_in_full_target_order_excluded_from_negs": len(full_order_items_by_oid[oid]),
        "query": q_str,
        "exposed_department_category": d_str,
        "cls": cl,
        "trap": tr,
        "n_old_in_cand": n_old,
        "log_new_over_old": log_no,
        "gold_item": {
            "item_key": g_s,
            "title": ik_title[g_s],
            "true_aisle": ik_aisle_name[g_s],
            "true_aisle_pop_rank": int(true_aisle_pop_rank[g_s]),
            "user_prior_buys": int(cnt_u.get(g_s, 0)),
            "train_prior_pop": int(train_prior_pop[g_s]),
        },
        "same_aisle_negatives_rank_gt25_count_out_of_24": n_same_aisle_negs_gt25,
        "sample_same_aisle_tail_negatives_rank_gt25": [x for x in same_aisle_negs_in_pool if x["true_aisle_pop_rank"] > 25][:6],
        "prior_same_aisle_purchases": [
            {"item_key": x[0], "title": x[1], "user_prior_buys": x[2], "train_prior_pop": x[3], "true_aisle_pop_rank": x[4]}
            for x in same_aisle_hist[:8]
        ],
        "prior_same_dept_other_aisle_purchases": [
            {"item_key": x[0], "title": x[1], "true_aisle": x[2], "user_prior_buys": x[3], "train_prior_pop": x[4]}
            for x in same_dept_other_aisle_hist[:8]
        ],
        "historical_items_in_candidates": competing_hist_in_pool,
        "ranks_and_rr": {
            "bm25": {"expected_rank": round(bm25_rk, 2), "rr": round(bm25_rr, 4)},
            "pop": {"expected_rank": round(pop_rk, 2), "rr": round(pop_rr, 4)},
            "mem_pop": {"expected_rank": round(mp_rk, 2), "rr": round(mp_rr, 4)},
        },
    })

(REPORTS_DIR / "manual_audit_20samples_raw.json").write_text(json.dumps(sample20_records, indent=2))
publish_artifact(REPORTS_DIR / "manual_audit_20samples_raw.json", "reports/manual_audit_20samples_raw.json")
log(f"Finished build_v2.py + 7 assertions + 20-sample extraction in {time.time()-t0:.1f}s!")
print("=== AUDIT PAYLOAD ===")
print(json.dumps(audit_payload, indent=2))
