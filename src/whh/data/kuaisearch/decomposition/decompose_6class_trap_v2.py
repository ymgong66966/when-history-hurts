#!/usr/bin/env python3
import json, math, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from whh import config as whh_config

V = str(whh_config.data_path("kuaisearch", "build", "v1.1"))
RUNS = str(whh_config.output_path("runs"))
KR = str(whh_config.output_path("kuaisearch", "ranks"))
DECOMP_V1 = str(whh_config.output_path("kuaisearch", "decomposition", "zam_tem"))
DECOMP_V2_OUT = str(whh_config.output_path("kuaisearch", "decomposition", "zam_tem_v2"))
LOCAL_OUT = Path("./work/zam_tem_v2_decomp_out")
LOCAL_OUT.mkdir(parents=True, exist_ok=True)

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
    Path("./work/zam_tem_v2_decomp_out/progress.log").write_text("\n".join(log_lines))
    try:
        upload("./work/zam_tem_v2_decomp_out/progress.log", f"{DECOMP_V2_OUT}/decomp_progress.log")
    except Exception:
        pass

log("=== ZAM/TEM v2 full decomposition (6-class+TRAP, point+CI, paired vs v7_alwayson/tifu_knn) ===")

# ---------- load ----------
zam2_lp = dl(f"{KR}/zam/ranks.parquet", "./work/zam_tem_v2/zam2_ranks.parquet")
tem2_lp = dl(f"{KR}/tem/ranks.parquet", "./work/zam_tem_v2/tem2_ranks.parquet")
tifu_lp = dl(f"{RUNS}/tifu_knn/tifu_knn_test_ranks.parquet", "./work/zam_tem_v2/tifu_test_ranks.parquet")
v7_lp = dl(f"{RUNS}/v7_rich_kuaisearch/v7_alwayson_test_ranks.jsonl", "./work/zam_tem_v2/v7_alwayson_test_ranks.jsonl")
lab_lp = dl(f"{V}/labels.parquet", "./work/zam_tem_v2/labels.parquet")

zam2 = pq.read_table(zam2_lp).to_pandas()
tem2 = pq.read_table(tem2_lp).to_pandas()
tifu = pq.read_table(tifu_lp).to_pandas()
lab = pq.read_table(lab_lp, columns=["session_id", "part", "row_type", "purchase_item_key", "n_candidates"]).to_pandas()

v7_rows = []
with open(v7_lp) as f:
    for line in f:
        v7_rows.append(json.loads(line))
v7 = pd.DataFrame(v7_rows).rename(columns={"sid": "session_id", "user": "user_key"})

log(f"loaded: zam2={len(zam2)} tem2={len(tem2)} tifu={len(tifu)} v7={len(v7)}")

lab_test = lab[(lab["part"] == "test") & (lab["row_type"] == "purchase")].copy()
n_cand_by_sess = lab_test.groupby("session_id")["n_candidates"].first()
test_sids = set(n_cand_by_sess.index)
log(f"distinct test purchase sessions: {len(test_sids)}")

tifu_i = tifu.set_index("session_id")
v7_i = v7.set_index("session_id")
zam2_i = zam2.set_index("session_id")
tem2_i = tem2.set_index("session_id")

pop = pd.DataFrame({"session_id": sorted(test_sids)}).set_index("session_id")
pop["n_candidates"] = n_cand_by_sess
pop["cls"] = tifu_i["cls"]
pop["trap"] = tifu_i["trap"]
pop["user_key"] = tifu_i["user_key"]

v7_aligned = v7_i.reindex(pop.index)
cls_mismatch = int((pop["cls"].to_numpy() != v7_aligned["cls"].to_numpy()).sum())
trap_mismatch = int((pop["trap"].to_numpy() != v7_aligned["trap"].to_numpy()).sum())
log(f"cls/trap cross-check tifu vs v7 (should be 0/0): {cls_mismatch} / {trap_mismatch}")

pop["zam_rank"] = zam2_i["best_positive_rank"]
pop["zam_missing"] = zam2_i["missing"]
pop["tem_rank"] = tem2_i["best_positive_rank"]
pop["tem_missing"] = tem2_i["missing"]
pop["v7_rank"] = v7_i["rk"]
pop["tifu_rank"] = tifu_i["gold_rank"]
pop["tifu_rr"] = tifu_i["rr"]
pop["tifu_ndcg10"] = tifu_i["ndcg_at_10"]
pop["tifu_hits1"] = tifu_i["hits_at_1"]
pop["v7_alwayson_rr"] = v7_i["rr"]

log(f"zam2 missing: {int(pop['zam_missing'].sum())}; tem2 missing: {int(pop['tem_missing'].sum())}")

single_mask = pop["n_candidates"] == 1
n_single = int(single_mask.sum())
log(f"single-candidate sessions: {n_single}")

def rr_of(r):
    return 1.0 / r if pd.notna(r) and r > 0 else 0.0
def ndcg10_of(r):
    if pd.isna(r) or r <= 0 or r > 10:
        return 0.0
    return 1.0 / math.log2(r + 1)
def hit1_of(r):
    return 1.0 if (pd.notna(r) and r == 1) else 0.0

pop["zam_rank_imputed"] = pop["zam_rank"].mask(single_mask, 1)
pop["tem_rank_imputed"] = pop["tem_rank"].mask(single_mask, 1)

for m, rankcol in [("zam", "zam_rank"), ("tem", "tem_rank"), ("v7_alwayson", "v7_rank")]:
    pop[f"{m}_rr"] = pop[rankcol].apply(rr_of)
    pop[f"{m}_ndcg10"] = pop[rankcol].apply(ndcg10_of)
    pop[f"{m}_hits1"] = pop[rankcol].apply(hit1_of)
for m, rankcol in [("zam", "zam_rank_imputed"), ("tem", "tem_rank_imputed")]:
    pop[f"{m}_rr_imputed"] = pop[rankcol].apply(rr_of)
    pop[f"{m}_ndcg10_imputed"] = pop[rankcol].apply(ndcg10_of)
    pop[f"{m}_hits1_imputed"] = pop[rankcol].apply(hit1_of)
pop["v7_alwayson_rr_imputed"] = pop["v7_alwayson_rr"]
pop["v7_alwayson_ndcg10_imputed"] = pop["v7_alwayson_ndcg10"]
pop["v7_alwayson_hits1_imputed"] = pop["v7_alwayson_hits1"]
pop["tifu_knn_rr"] = pop["tifu_rr"]
pop["tifu_knn_ndcg10"] = pop["tifu_ndcg10"]
pop["tifu_knn_hits1"] = pop["tifu_hits1"]
pop["tifu_knn_rr_imputed"] = pop["tifu_rr"]
pop["tifu_knn_ndcg10_imputed"] = pop["tifu_ndcg10"]
pop["tifu_knn_hits1_imputed"] = pop["tifu_hits1"]

all_mrr_zam_excl = pop.loc[~pop["zam_missing"], "zam_rr"].mean()
all_mrr_tem_excl = pop.loc[~pop["tem_missing"], "tem_rr"].mean()
all_mrr_zam_imp = pop["zam_rr_imputed"].mean()
all_mrr_tem_imp = pop["tem_rr_imputed"].mean()
log(f"ZAM v2 ALL MRR: excl_single={all_mrr_zam_excl:.4f} rank1_imputed={all_mrr_zam_imp:.4f} (Modeling self-reported v2: 0.2987)")
log(f"TEM v2 ALL MRR: excl_single={all_mrr_tem_excl:.4f} rank1_imputed={all_mrr_tem_imp:.4f} (Modeling self-reported v2: 0.3026)")

def boot_mean_ci(values, users, B=1000, seed=0):
    df = pd.DataFrame({"v": values, "u": users}).dropna(subset=["v"])
    if len(df) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    by_user = df.groupby("u")["v"].agg(["mean", "size"])
    uids = by_user.index.to_numpy(); means = by_user["mean"].to_numpy(); sizes = by_user["size"].to_numpy()
    point = float(df["v"].mean())
    rng = np.random.default_rng(seed); n_u = len(uids); bs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n_u, n_u)
        bs[b] = (means[idx] * sizes[idx]).sum() / sizes[idx].sum()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, float(lo), float(hi), len(df)

def boot_paired_diff_ci(a_vals, b_vals, users, B=1000, seed=0):
    df = pd.DataFrame({"a": a_vals, "b": b_vals, "u": users}).dropna(subset=["a", "b"])
    if len(df) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    df["d"] = df["a"] - df["b"]
    by_user = df.groupby("u")["d"].agg(["mean", "size"])
    uids = by_user.index.to_numpy(); means = by_user["mean"].to_numpy(); sizes = by_user["size"].to_numpy()
    point = float(df["d"].mean())
    rng = np.random.default_rng(seed); n_u = len(uids); bs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n_u, n_u)
        bs[b] = (means[idx] * sizes[idx]).sum() / sizes[idx].sum()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, float(lo), float(hi), len(df)

METHODS = ["zam", "tem", "v7_alwayson", "tifu_knn"]
METRICS = ["rr", "ndcg10", "hits1"]
CLASSES = ["repurchase", "reclick", "new_in_bought_category", "new_in_clicked_category", "new_category", "no_history"]
SLICES = ["ALL", "TRAP"] + CLASSES

def slice_mask(df, sl):
    if sl == "ALL":
        return pd.Series(True, index=df.index)
    if sl == "TRAP":
        return df["trap"].fillna(False)
    return df["cls"] == sl

results = {}
paired = {}
for excl_single in (True, False):
    key = "excl_single_cand" if excl_single else "rank1_imputed_single_cand"
    pop_imp = pop[pop["n_candidates"] > 1].copy() if excl_single else pop.copy()
    suffix = "" if excl_single else "_imputed"
    results[key] = {}
    paired[key] = {}
    for m in METHODS:
        results[key][m] = {}
        for sl in SLICES:
            sub = pop_imp[slice_mask(pop_imp, sl)]
            results[key][m][sl] = {}
            for metric in METRICS:
                col = f"{m}_{metric}{suffix}"
                point, lo, hi, n = boot_mean_ci(sub[col].to_numpy(), sub["user_key"].to_numpy())
                results[key][m][sl][metric] = {"point": round(point, 4) if not math.isnan(point) else None,
                                                "ci_lo": round(lo, 4) if not math.isnan(lo) else None,
                                                "ci_hi": round(hi, 4) if not math.isnan(hi) else None, "n": n}
    # paired bootstrap: (zam - v7_alwayson), (zam - tifu_knn), (tem - v7_alwayson), (tem - tifu_knn), per class+TRAP+ALL, on rr metric
    for model in ("zam", "tem"):
        paired[key][model] = {}
        for baseline in ("v7_alwayson", "tifu_knn"):
            paired[key][model][baseline] = {}
            for sl in SLICES:
                sub = pop_imp[slice_mask(pop_imp, sl)]
                a = sub[f"{model}_rr{suffix}"].to_numpy()
                b = sub[f"{baseline}_rr{suffix}"].to_numpy()
                point, lo, hi, n = boot_paired_diff_ci(a, b, sub["user_key"].to_numpy())
                paired[key][model][baseline][sl] = {"diff": round(point, 4) if not math.isnan(point) else None,
                                                     "ci_lo": round(lo, 4) if not math.isnan(lo) else None,
                                                     "ci_hi": round(hi, 4) if not math.isnan(hi) else None, "n": n}
    log(f"[{key}] done: n_pop={len(pop_imp)}")

slice_n = {sl: int(slice_mask(pop, sl).sum()) for sl in SLICES}
log(f"slice sizes (full 19,790 pop): {slice_n}")

out = {
    "n_population_full": int(len(pop)),
    "n_single_candidate_sessions": n_single,
    "slice_sizes": slice_n,
    "validation": {
        "zam_v2_all_mrr_excl_single": round(float(all_mrr_zam_excl), 4),
        "tem_v2_all_mrr_excl_single": round(float(all_mrr_tem_excl), 4),
        "zam_v2_all_mrr_imputed": round(float(all_mrr_zam_imp), 4),
        "tem_v2_all_mrr_imputed": round(float(all_mrr_tem_imp), 4),
        "zam_missing_n": int(pop["zam_missing"].sum()),
        "tem_missing_n": int(pop["tem_missing"].sum()),
        "modeling_self_reported_zam_v2": 0.2987,
        "modeling_self_reported_tem_v2": 0.3026,
        "cls_mismatch_vs_v7": cls_mismatch,
        "trap_mismatch_vs_v7": trap_mismatch,
    },
    "results": results,
    "paired": paired,
}
with open("./work/zam_tem_v2_decomp_out/decomposition_result_v2.json", "w") as f:
    json.dump(out, f, indent=1, default=str)

examples = {}
for sl in SLICES:
    sub = pop[slice_mask(pop, sl)]
    if len(sub) == 0:
        continue
    row = sub.iloc[0]
    examples[sl] = {
        "session_id": int(sub.index[0]), "n_candidates": int(row["n_candidates"]),
        "zam_rank": None if pd.isna(row["zam_rank"]) else int(row["zam_rank"]),
        "zam_rr": round(float(row["zam_rr"]), 4), "zam_ndcg10": round(float(row["zam_ndcg10"]), 4), "zam_hits1": row["zam_hits1"],
        "v7_rank": None if pd.isna(row["v7_rank"]) else int(row["v7_rank"]), "v7_rr": round(float(row["v7_alwayson_rr"]), 4),
        "tifu_rank": None if pd.isna(row["tifu_rank"]) else float(row["tifu_rank"]), "tifu_rr": round(float(row["tifu_knn_rr"]), 4),
    }
with open("./work/zam_tem_v2_decomp_out/worked_examples_v2.json", "w") as f:
    json.dump(examples, f, indent=1, default=str)

pop.reset_index().to_parquet("./work/zam_tem_v2_decomp_out/joined_population_v2.parquet", index=False)

for fn in ["decomposition_result_v2.json", "worked_examples_v2.json", "joined_population_v2.parquet", "progress.log"]:
    upload(f"./work/zam_tem_v2_decomp_out/{fn}", f"{DECOMP_V2_OUT}/{fn}")

log("=== DONE ===")
print(json.dumps({"validation": out["validation"], "slice_sizes": out["slice_sizes"]}, default=str)[:60000])
