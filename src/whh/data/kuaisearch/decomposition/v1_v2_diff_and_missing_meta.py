#!/usr/bin/env python3
import json, math, shutil, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

from whh import config as whh_config

V = str(whh_config.data_path("kuaisearch", "build", "v1.1"))
RUNS = str(whh_config.output_path("runs"))
KR = str(whh_config.output_path("kuaisearch", "ranks"))
DECOMP_V1 = str(whh_config.output_path("kuaisearch", "decomposition", "zam_tem"))
DECOMP_V2_OUT = str(whh_config.output_path("kuaisearch", "decomposition", "zam_tem_v2"))
LOCAL_OUT = Path("./work/zam_tem_v2_out")
LOCAL_OUT.mkdir(parents=True, exist_ok=True)

config = {
    "stage": "started",
    "commit": "02e7869",
    "inputs": {
        "zam_ranks": f"{KR}/zam/ranks.parquet",
        "tem_ranks": f"{KR}/tem/ranks.parquet",
    },
}
with open("./work/zam_tem_v2_out/config.json", "w") as f:
    json.dump(config, f, indent=1, default=str)

def dl(release_path, local_dst):
    """Stage one release file into the local scratch directory (idempotent)."""
    local_dst = Path(local_dst)
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    if local_dst.exists() and local_dst.stat().st_size > 0:
        return str(local_dst)
    shutil.copyfile(release_path, local_dst)
    return str(local_dst)

def upload(local_src, out_path):
    """Publish one produced file to the decomposition output directory."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local_src, out_path)

log_lines = []
def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)
    Path("./work/zam_tem_v2_out/progress.log").write_text("\n".join(log_lines))
    try:
        upload("./work/zam_tem_v2_out/progress.log", f"{DECOMP_V2_OUT}/progress.log")
    except Exception:
        pass

log("=== ZAM/TEM v2 (commit 02e7869) 6-class + TRAP decomposition, same def as v1 ===")

upload("./work/zam_tem_v2_out/config.json", f"{DECOMP_V2_OUT}/config.json")

# ---------- load v2 ranks ----------
zam2_lp = dl(f"{KR}/zam/ranks.parquet", "./work/zam_tem_v2/zam2_ranks.parquet")
tem2_lp = dl(f"{KR}/tem/ranks.parquet", "./work/zam_tem_v2/tem2_ranks.parquet")
zam2 = pq.read_table(zam2_lp).to_pandas()
tem2 = pq.read_table(tem2_lp).to_pandas()
log(f"loaded v2: zam={len(zam2)} tem={len(tem2)}")
log(f"v2 zam schema: {zam2.dtypes.to_dict()}")

# ---------- load v1 joined population (has v1 zam/tem ranks + cls/trap + n_candidates per session) ----------
v1_pop_lp = dl(f"{DECOMP_V1}/joined_population.parquet", "./work/zam_tem_v2/v1_joined_population.parquet")
v1pop = pq.read_table(v1_pop_lp).to_pandas().set_index("session_id")
log(f"loaded v1 joined_population: {len(v1pop)} rows, cols={list(v1pop.columns)}")

# ---------- v1 vs v2 per-session rank diff ----------
zam2_i = zam2.set_index("session_id")
tem2_i = tem2.set_index("session_id")

cmp = v1pop[["zam_rank", "zam_missing", "tem_rank", "tem_missing", "n_candidates", "cls", "trap", "user_key"]].copy()
cmp["zam_rank_v2"] = zam2_i["best_positive_rank"]
cmp["zam_missing_v2"] = zam2_i["missing"]
cmp["tem_rank_v2"] = tem2_i["best_positive_rank"]
cmp["tem_missing_v2"] = tem2_i["missing"]

def diff_stats(old_col, old_miss, new_col, new_miss, label):
    both_present = (~cmp[old_miss]) & (~cmp[new_miss])
    d = (cmp.loc[both_present, new_col] - cmp.loc[both_present, old_col])
    n_changed = int((d != 0).sum())
    n_total = int(both_present.sum())
    became_missing = int((cmp[new_miss] & ~cmp[old_miss]).sum())
    became_present = int((~cmp[new_miss] & cmp[old_miss]).sum())
    stats = {
        "n_both_present": n_total,
        "n_rank_changed": n_changed,
        "pct_changed": round(n_changed / n_total, 4) if n_total else None,
        "diff_mean": round(float(d.mean()), 4) if n_total else None,
        "diff_median": round(float(d.median()), 4) if n_total else None,
        "diff_abs_mean": round(float(d.abs().mean()), 4) if n_total else None,
        "diff_p10_p90": [float(d.quantile(0.1)), float(d.quantile(0.9))] if n_total else None,
        "became_missing_v2_only": became_missing,
        "became_present_v2_only": became_present,
    }
    log(f"[{label}] {stats}")
    return stats

diff_zam = diff_stats("zam_rank", "zam_missing", "zam_rank_v2", "zam_missing_v2", "zam v1->v2 rank diff")
diff_tem = diff_stats("tem_rank", "tem_missing", "tem_rank_v2", "tem_missing_v2", "tem v1->v2 rank diff")

cmp.reset_index().to_parquet("./work/zam_tem_v2_out/v1_v2_rank_diff.parquet", index=False)
upload("./work/zam_tem_v2_out/v1_v2_rank_diff.parquet", f"{DECOMP_V2_OUT}/v1_v2_rank_diff.parquet")

# ---------- -inf missing-metadata candidates: how many GOLD items have empty title-term representation ----------
log("computing missing-metadata gold items (exact repro of build_item_term_ids: title-only terms, 1-indexed vocab, min_freq=5) ...")
try:
    import jieba
except Exception as e:
    log(f"jieba import failed: {e}; will fall back to null/empty-title proxy only")
    jieba = None

lab_lp = dl(f"{V}/labels.parquet", "./work/zam_tem_v2/labels.parquet")
lab = pq.read_table(lab_lp, columns=["session_id", "part", "row_type", "purchase_item_key", "n_candidates"]).to_pandas()
lab_test = lab[(lab["part"] == "test") & (lab["row_type"] == "purchase")]
ses_lp = dl(f"{V}/sessions.parquet", "./work/zam_tem_v2/sessions.parquet")
ses_cols = pq.read_table(ses_lp, columns=["session_id", "candidates"]).to_pandas()
test_sids = set(lab_test["session_id"])
ses_test = ses_cols[ses_cols["session_id"].isin(test_sids)].set_index("session_id")

gold_by_sess = lab_test.groupby("session_id")["purchase_item_key"].apply(lambda s: set(s.tolist()))

# load word_to_id from the v2 precompute cache (exact vocab actually used for this run) -- avoid
# unpickling the full multi-GB `tables` object, only need the (small) word_to_id dict + items.title.
import pickletools
cache_src = str(whh_config.data_path("kuaisearch", "cache", "prodsearch_v2", "kuaisearch_precompute_cache_v2.pkl"))
word_to_id = None
try:
    log("attempting to load word_to_id from the real v2 precompute cache (this may take a while, 7.8GB pickle) ...")
    import prodsearch  # noqa: F401 -- makes `prodsearch.*` resolvable for unpickling KuaiSearchTables
    cache_lp = dl(cache_src, "./work/zam_tem_v2/kuaisearch_precompute_cache_v2.pkl")
    with open(cache_lp, "rb") as f:
        cache = pickle.load(f)
    word_to_id = cache["word_to_id"]
    log(f"loaded real word_to_id: {len(word_to_id)} terms")
    del cache
except Exception as e:
    log(f"could not load real precompute cache ({e}); falling back to null/empty-title proxy for missing-metadata count")

import re
def tokenize(text):
    if text is None:
        return []
    s = str(text).strip()
    if not s:
        return []
    if jieba is not None:
        return [t for t in jieba.lcut(s) if t.strip()]
    return re.findall(r"\w+", s)

it_lp = dl(f"{V}/items.parquet", "./work/zam_tem_v2/items_title_only.parquet")
# only load item_key + title (title is the ONLY field build_item_term_ids uses for ZAM/TEM's own item representation)
needed_items = set()
for c in ses_test["candidates"]:
    needed_items.update(c)
log(f"distinct candidate items across the 19,790 test sessions: {len(needed_items)}")

it_tbl = pq.read_table(it_lp, columns=["item_key", "title"], filters=[("item_key", "in", list(needed_items))])
it_df = it_tbl.to_pandas()
title_by_item = dict(zip(it_df["item_key"], it_df["title"]))
log(f"loaded titles for {len(title_by_item)} / {len(needed_items)} needed items")

if word_to_id is not None:
    has_meta = {}
    for item_key, title in title_by_item.items():
        terms = tokenize(title)
        ids = [word_to_id[t] for t in terms if t in word_to_id]
        has_meta[item_key] = len(ids) > 0
    meta_method = "exact (real v2 vocab, min_freq=5, jieba tokenize, title-only)" if jieba is not None else "approx (real v2 vocab, regex tokenize fallback)"
else:
    has_meta = {k: bool(v and str(v).strip()) for k, v in title_by_item.items()}
    meta_method = "proxy (null/empty title only, real vocab unavailable)"

log(f"missing-metadata determination method: {meta_method}")
n_items_missing_meta = sum(1 for v in has_meta.values() if not v)
log(f"items with NO metadata (title-term-list empty) among the {len(has_meta)} needed items: {n_items_missing_meta}")

gold_missing_meta_sessions = []
for sid, golds in gold_by_sess.items():
    if sid not in test_sids:
        continue
    if any(not has_meta.get(g, False) for g in golds):
        gold_missing_meta_sessions.append(sid)
n_gold_missing = len(gold_missing_meta_sessions)
log(f"test sessions where >=1 gold item has NO metadata (pushed to -inf, near-bottom rank by v2's new behavior): {n_gold_missing} / {len(test_sids)}")

# candidates-missing-meta count per session, for context
n_cand_missing_by_sess = {}
for sid, row in ses_test.iterrows():
    cands = row["candidates"]
    n_miss = sum(1 for c in cands if not has_meta.get(c, False))
    n_cand_missing_by_sess[sid] = n_miss

missing_meta_out = {
    "method": meta_method,
    "n_items_checked": len(has_meta),
    "n_items_missing_meta": n_items_missing_meta,
    "n_test_sessions": len(test_sids),
    "n_test_sessions_with_gold_missing_meta": n_gold_missing,
    "gold_missing_meta_session_ids_sample": gold_missing_meta_sessions[:20],
}
with open("./work/zam_tem_v2_out/missing_meta_result.json", "w") as f:
    json.dump(missing_meta_out, f, indent=1, default=str)
upload("./work/zam_tem_v2_out/missing_meta_result.json", f"{DECOMP_V2_OUT}/missing_meta_result.json")
log(f"missing_meta_result: {missing_meta_out}")

log("=== stage1 done ===")
print(json.dumps({
    "diff_zam": diff_zam, "diff_tem": diff_tem, "missing_meta": missing_meta_out,
}, default=str)[:60000])
