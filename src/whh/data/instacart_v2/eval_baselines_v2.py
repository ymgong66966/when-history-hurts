#!/usr/bin/env python3
"""Full 7-Arm Baseline Evaluator & Materialized Rank Exporter for Instacart English Benchmark v2 (english_bench/build/v2).

Reads strictly from persisted build/v2 parquets on SkyPilot CPU pod:
- Single-positive (`first_pos`, `|P_s| == 1` on 100% of sessions) exact-expectation tie-handling (`TOL=1e-9`)
- Evaluates 4 primary arms (`random`, `bm25`, `pop`, `mem_pop`) + 3 supplementary arms (`mem_cnt_pop`, `bm25_pop_rrf`, `mem_bm25_pop_rrf`)
- Computes `MRR`, `NDCG@5`, `NDCG@10`, `R@1`, `R@5`, `R@10` with `1,000x` `user_key`-clustered bootstrap 95% CIs (`seed=0`)
- Exports `ranks/<arm>/ranks.parquet` (`TEST`, `n=24,873`) and `ranks_dev5000/<arm>/ranks.parquet` (`dev5000`, `n=5,000`)
- Publishes all outputs to `$WHH_OUTPUT_DIR/english_bench/build/v2/`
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
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from whh import config as whh_config

t0 = time.time()
CST = datetime.timezone(datetime.timedelta(hours=-6), name="CST")

BUILD_DIR = Path(os.environ.get("BUILD_DIR", "/tmp/english_bench_v2"))
REPORTS_DIR = BUILD_DIR / "reports"
ARTIFACT_ROOT = str(whh_config.output_path("english_bench"))
ARTIFACT_BUILD_V2 = os.environ.get("ARTIFACT_BUILD_V2", f"{ARTIFACT_ROOT}/build/v2")

JITTER_SEED = 20261222
BOOTSTRAP_SEED = 0
N_BOOTSTRAP = 1000
TOL = 1e-9
BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60.0

METRIC_NAMES = ("mrr", "ndcg_at_5", "ndcg_at_10", "r_at_1", "r_at_5", "r_at_10")
SIX_CLASSES = (
    "repurchase",
    "reclick",
    "new_in_bought_category",
    "new_in_clicked_category",
    "new_category",
    "no_history",
)
SLICE_ORDER = ("ALL", "TRAP", "non_trap_explore") + SIX_CLASSES
ARMS = ("random", "bm25", "pop", "mem_pop", "mem_cnt_pop", "bm25_pop_rrf", "mem_bm25_pop_rrf")


def publish_artifact(local_path: Path, rel_dst: str) -> None:
    whh_config.publish_artifact(local_path, f"{ARTIFACT_BUILD_V2}/{rel_dst}")


_existing_log = (BUILD_DIR / "progress.log").read_text() if (BUILD_DIR / "progress.log").exists() else ""
_eval_log_lines: list[str] = [ln for ln in _existing_log.splitlines() if ln]


def log(msg: str) -> None:
    now_cst = datetime.datetime.now(CST).strftime("%H:%M:%S")
    line = f"[{now_cst} | eval_v2 +{time.time()-t0:6.1f}s] {msg}"
    print(line, flush=True)
    _eval_log_lines.append(line)
    p_log = BUILD_DIR / "progress.log"
    p_log.write_text("\n".join(_eval_log_lines) + "\n")
    try:
        publish_artifact(p_log, "progress.log")
    except Exception:
        pass


log("Starting standalone full 7-arm baseline evaluation on english_bench/build/v2...")

items_df = pq.read_table(BUILD_DIR / "items.parquet", columns=["item_key", "title"]).to_pandas()
pop_df = pq.read_table(BUILD_DIR / "train_prior_pop.parquet").to_pandas()
max_ik = int(items_df["item_key"].max())

ik_title = [""] * (max_ik + 1)
for ik, ti in zip(items_df["item_key"].to_numpy(dtype=np.int64), items_df["title"].astype(str).tolist()):
    ik_title[int(ik)] = ti

train_pop = np.zeros(max_ik + 1, dtype=np.float64)
for ik, p in zip(pop_df["item_key"].to_numpy(dtype=np.int64), pop_df["train_prior_pop"].to_numpy(dtype=np.float64)):
    train_pop[int(ik)] = float(p)


def tokenize_en(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


cat_tf: list[dict[str, int]] = [{} for _ in range(max_ik + 1)]
cat_dl = np.zeros(max_ik + 1, dtype=np.float64)
cat_df: dict[str, int] = {}
n_docs = len(items_df)
for ik in range(1, max_ik + 1):
    toks = tokenize_en(ik_title[ik])
    cat_dl[ik] = len(toks)
    tf: dict[str, int] = {}
    for w in toks:
        tf[w] = tf.get(w, 0) + 1
    cat_tf[ik] = tf
    for w in tf:
        cat_df[w] = cat_df.get(w, 0) + 1

AVGDL = float(cat_dl[1:].mean())
cat_idf = {w: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) for w, df in cat_df.items()}


def bm25_scores_for_candidates(q_toks: list[str], cands: list[int]) -> list[float]:
    if not q_toks:
        return [0.0] * len(cands)
    out = []
    for ik in cands:
        tf = cat_tf[ik]
        if not tf:
            out.append(0.0)
            continue
        dl = cat_dl[ik]
        s = 0.0
        for qt in q_toks:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = cat_idf.get(qt, 0.0)
            denom = f + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / AVGDL)
            s += idf * (f * (BM25_K1 + 1.0)) / denom
        out.append(s)
    return out


sess_df = pq.read_table(
    BUILD_DIR / "sessions.parquet",
    columns=["session_id", "user_key", "time_index", "query", "candidates", "purchased", "part", "release_split", "in_memory", "cls", "trap"],
).to_pandas()

eval_sess_df = sess_df[sess_df["release_split"].isin(["test", "dev5000"])].copy()
eval_users = set(eval_sess_df["user_key"].unique().tolist())

ue_df = pq.read_table(
    BUILD_DIR / "user_events.parquet",
    columns=["user_key", "time_index", "item_key"],
    filters=[("part", "in", ["test", "dev"])],
).to_pandas()
ue_df = ue_df[ue_df["user_key"].isin(eval_users)]

user_events_by_uk: dict[str, list[tuple[int, int]]] = {}
for uk, ti, ik in zip(ue_df["user_key"].to_numpy(), ue_df["time_index"].to_numpy(dtype=np.int64), ue_df["item_key"].to_numpy(dtype=np.int64)):
    user_events_by_uk.setdefault(str(uk), []).append((int(ti), int(ik)))

log(f"Loaded v2 eval sessions: test={int((eval_sess_df['part']=='test').sum()):,}, dev5000={int((eval_sess_df['release_split']=='dev5000').sum()):,}")


def score_blocks(items: list[int], scores: list[float]) -> list[tuple[int, int, float, list[int]]]:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    blocks = []
    i = 0
    n = len(order)
    while i < n:
        j = i
        anc = float(scores[order[i]])
        while j + 1 < n and abs(float(scores[order[j + 1]]) - anc) <= TOL:
            j += 1
        blocks.append((i + 1, j + 1, anc, [items[idx] for idx in order[i : j + 1]]))
        i = j + 1
    return blocks


def eval_and_materialize_single_pos(session_id: int, cands: list[int], scores: list[float], g_s: int) -> dict:
    blocks = score_blocks(cands, scores)
    pos_block = None
    for lo, hi, _, bitems in blocks:
        if g_s in bitems:
            pos_block = (lo, hi)
            break
    assert pos_block is not None, f"Gold positive {g_s} missing in session {session_id}"
    lo, hi = pos_block
    m = hi - lo + 1

    mrr = sum(1.0 / r for r in range(lo, hi + 1)) / m
    ndcg5 = sum(1.0 / math.log2(r + 1) for r in range(lo, min(5, hi) + 1)) / m if lo <= 5 else 0.0
    ndcg10 = sum(1.0 / math.log2(r + 1) for r in range(lo, min(10, hi) + 1)) / m if lo <= 10 else 0.0
    r1 = max(0, min(hi, 1) - lo + 1) / m
    r5 = max(0, min(hi, 5) - lo + 1) / m
    r10 = max(0, min(hi, 10) - lo + 1) / m

    score_map = dict(zip(cands, scores))
    ranked_items: list[int] = []
    ranked_scores: list[float] = []
    for _, _, _, bitems in blocks:
        if len(bitems) == 1:
            it = bitems[0]
            ranked_items.append(it)
            ranked_scores.append(float(score_map[it]))
        else:
            tied = sorted(
                bitems,
                key=lambda it: hashlib.sha256(f"{JITTER_SEED}:{session_id}:{it}".encode("utf-8")).digest(),
            )
            for it in tied:
                ranked_items.append(it)
                ranked_scores.append(float(score_map[it]))
    jitter_rk = ranked_items.index(g_s) + 1

    return {
        "mrr": mrr,
        "ndcg_at_5": ndcg5,
        "ndcg_at_10": ndcg10,
        "r_at_1": r1,
        "r_at_5": r5,
        "r_at_10": r10,
        "gold_rank": (lo + hi) / 2.0,
        "gold_rank_lo": lo,
        "gold_rank_hi": hi,
        "gold_rank_jitter": jitter_rk,
        "ranked_candidate_keys": ranked_items,
        "ranked_candidate_scores": ranked_scores,
    }


def block_mid_ranks(cands: list[int], scores: list[float]) -> dict[int, float]:
    out = {}
    for lo, hi, _, bitems in score_blocks(cands, scores):
        mid = (lo + hi) / 2.0
        for it in bitems:
            out[it] = mid
    return out


def cluster_bootstrap_matrix(user_keys: list[str], mat: np.ndarray, B: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED):
    n_rows, n_cols = mat.shape
    if n_rows == 0:
        return None
    u_to_i: dict[str, int] = {}
    u_idx = np.empty(n_rows, dtype=np.int64)
    for r_i, u in enumerate(user_keys):
        idx = u_to_i.get(u)
        if idx is None:
            idx = len(u_to_i)
            u_to_i[u] = idx
        u_idx[r_i] = idx
    n_u = len(u_to_i)
    u_cnt = np.bincount(u_idx, minlength=n_u).astype(np.float64)
    u_sum = np.zeros((n_u, n_cols), dtype=np.float64)
    np.add.at(u_sum, u_idx, mat)

    point = mat.mean(axis=0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_u, size=(B, n_u))
    samp_cnt = u_cnt[draws].sum(axis=1, keepdims=True)
    samp_sum = u_sum[draws].sum(axis=1)
    boot_means = samp_sum / samp_cnt
    lo, hi = np.percentile(boot_means, [2.5, 97.5], axis=0)
    return point, lo, hi, n_rows, n_u


RANKS_ARROW_SCHEMA = pa.schema([
    ("session_id", pa.int64()),
    ("user_key", pa.string()),
    ("part", pa.string()),
    ("release_split", pa.string()),
    ("time_index", pa.int64()),
    ("in_memory", pa.bool_()),
    ("cls", pa.string()),
    ("trap", pa.bool_()),
    ("n_candidates", pa.int32()),
    ("best_positive_rank", pa.int32()),
    ("first_positive_rank", pa.int32()),
    ("gold_rank_jitter", pa.int32()),
    ("gold_rank", pa.float64()),
    ("gold_rank_lo", pa.int32()),
    ("gold_rank_hi", pa.int32()),
    ("missing", pa.bool_()),
    ("rr", pa.float64()),
    ("ndcg_at_5", pa.float64()),
    ("ndcg_at_10", pa.float64()),
    ("ndcg_at_10_multipos", pa.float64()),
    ("hits_at_1", pa.float64()),
    ("hits_at_5", pa.float64()),
    ("hits_at_10", pa.float64()),
    ("set_recall_at_10", pa.float64()),
    ("ranked_candidate_keys", pa.list_(pa.int64())),
    ("ranked_candidate_scores", pa.list_(pa.float64())),
])


def evaluate_split(sub_df: pd.DataFrame, split_label: str, ranks_subdir: str) -> dict:
    log(f"Scoring {len(sub_df):,} single-positive sessions for {split_label} across {len(ARMS)} arms...")
    sub_df = sub_df.sort_values("session_id").reset_index(drop=True)
    n_sess = len(sub_df)

    arm_mats = {a: np.zeros((n_sess, len(METRIC_NAMES)), dtype=np.float64) for a in ARMS}
    rank_cols_by_arm = {a: {col.name: [] for col in RANKS_ARROW_SCHEMA} for a in ARMS}

    sids = sub_df["session_id"].to_numpy(dtype=np.int64)
    ukeys = sub_df["user_key"].astype(str).tolist()
    tis = sub_df["time_index"].to_numpy(dtype=np.int64)
    queries = sub_df["query"].astype(str).tolist()
    cands_col = sub_df["candidates"].tolist()
    purch_col = sub_df["purchased"].tolist()
    parts = sub_df["part"].astype(str).tolist()
    rsplits = sub_df["release_split"].astype(str).tolist()
    in_mems = sub_df["in_memory"].astype(bool).tolist()
    clss = sub_df["cls"].astype(str).tolist()
    traps = sub_df["trap"].astype(bool).tolist()

    for row_i in range(n_sess):
        sid = int(sids[row_i])
        uk = ukeys[row_i]
        ti = int(tis[row_i])
        q_toks = tokenize_en(queries[row_i])
        cands = [int(x) for x in cands_col[row_i]]
        purch_list = [int(x) for x in purch_col[row_i]]
        assert len(purch_list) == 1, f"Expected single positive in session {sid}, got {purch_list}"
        g_s = purch_list[0]

        cnt_u = Counter()
        for ev_ti, ev_ik in user_events_by_uk.get(uk, ()):
            if ev_ti < ti:
                cnt_u[ev_ik] += 1
            else:
                raise AssertionError(f"Future event detected for user {uk}: ev_ti={ev_ti} >= ti={ti}")
        M_u = set(cnt_u.keys())

        rand_sc = [0.0] * len(cands)
        bm25_sc = bm25_scores_for_candidates(q_toks, cands)
        pop_sc = [float(train_pop[c]) for c in cands]
        mem_pop_sc = [(1e9 if c in M_u else 0.0) + float(train_pop[c]) for c in cands]
        mem_cnt_pop_sc = [(1e9 * float(cnt_u[c]) if c in M_u else 0.0) + float(train_pop[c]) for c in cands]

        rb = block_mid_ranks(cands, bm25_sc)
        rp = block_mid_ranks(cands, pop_sc)
        rrf_sc = [1.0 / (RRF_K + rb[c]) + 1.0 / (RRF_K + rp[c]) for c in cands]
        mem_rrf_sc = [(1e9 if c in M_u else 0.0) + sc for c, sc in zip(cands, rrf_sc)]

        scores_by_arm = {
            "random": rand_sc,
            "bm25": bm25_sc,
            "pop": pop_sc,
            "mem_pop": mem_pop_sc,
            "mem_cnt_pop": mem_cnt_pop_sc,
            "bm25_pop_rrf": rrf_sc,
            "mem_bm25_pop_rrf": mem_rrf_sc,
        }

        for arm_name, sc_vec in scores_by_arm.items():
            ev = eval_and_materialize_single_pos(sid, cands, sc_vec, g_s)
            arm_mats[arm_name][row_i] = [ev[m] for m in METRIC_NAMES]

            rc = rank_cols_by_arm[arm_name]
            rc["session_id"].append(sid)
            rc["user_key"].append(uk)
            rc["part"].append(parts[row_i])
            rc["release_split"].append(rsplits[row_i])
            rc["time_index"].append(ti)
            rc["in_memory"].append(in_mems[row_i])
            rc["cls"].append(clss[row_i])
            rc["trap"].append(traps[row_i])
            rc["n_candidates"].append(len(cands))
            rc["best_positive_rank"].append(int(ev["gold_rank_jitter"]))
            rc["first_positive_rank"].append(int(ev["gold_rank_jitter"]))
            rc["gold_rank_jitter"].append(int(ev["gold_rank_jitter"]))
            rc["gold_rank"].append(float(ev["gold_rank"]))
            rc["gold_rank_lo"].append(int(ev["gold_rank_lo"]))
            rc["gold_rank_hi"].append(int(ev["gold_rank_hi"]))
            rc["missing"].append(False)
            rc["rr"].append(float(ev["mrr"]))
            rc["ndcg_at_5"].append(float(ev["ndcg_at_5"]))
            rc["ndcg_at_10"].append(float(ev["ndcg_at_10"]))
            rc["ndcg_at_10_multipos"].append(float(ev["ndcg_at_10"]))
            rc["hits_at_1"].append(float(ev["r_at_1"]))
            rc["hits_at_5"].append(float(ev["r_at_5"]))
            rc["hits_at_10"].append(float(ev["r_at_10"]))
            rc["set_recall_at_10"].append(float(ev["r_at_10"]))
            rc["ranked_candidate_keys"].append(ev["ranked_candidate_keys"])
            rc["ranked_candidate_scores"].append(ev["ranked_candidate_scores"])

        if (row_i + 1) % 10000 == 0:
            log(f"  [{split_label}] scored {row_i + 1:,} / {n_sess:,} sessions")

    ranks_base = BUILD_DIR / ranks_subdir
    for arm_name in ARMS:
        arm_dir = ranks_base / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        out_pq = arm_dir / "ranks.parquet"
        tbl = pa.table(rank_cols_by_arm[arm_name], schema=RANKS_ARROW_SCHEMA)
        pq.write_table(tbl, out_pq, compression="zstd")
        publish_artifact(out_pq, f"{ranks_subdir}/{arm_name}/ranks.parquet")
    log(f"Wrote & synced materialized ranks.parquet for all {len(ARMS)} arms under {ranks_subdir}/")

    cls_arr = np.array(clss)
    trap_arr = np.array(traps, dtype=bool)
    uk_arr = np.array(ukeys)

    def get_mask(sl: str) -> np.ndarray:
        if sl == "ALL":
            return np.ones(n_sess, dtype=bool)
        if sl == "TRAP":
            return trap_arr
        if sl == "non_trap_explore":
            return (cls_arr != "repurchase") & (cls_arr != "reclick") & (~trap_arr)
        return cls_arr == sl

    log(f"Running 1,000x user-clustered bootstrap CIs for {split_label}...")
    slices_report = {}
    paired_report = {}
    paired_specs = [
        ("mem_pop_minus_pop", "mem_pop", "pop"),
        ("mem_cnt_pop_minus_pop", "mem_cnt_pop", "pop"),
        ("mem_bm25_pop_rrf_minus_bm25_pop_rrf", "mem_bm25_pop_rrf", "bm25_pop_rrf"),
        ("mem_pop_minus_bm25", "mem_pop", "bm25"),
    ]

    for sl in SLICE_ORDER:
        mask = get_mask(sl)
        n_sl = int(mask.sum())
        u_sl = uk_arr[mask].tolist()
        slices_report[sl] = {
            "n_sessions": n_sl,
            "pct_of_total": round(100.0 * n_sl / max(1, n_sess), 2),
            "n_users": int(len(set(u_sl))),
            "arms": {},
        }
        paired_report[sl] = {"n_sessions": n_sl, "n_users": int(len(set(u_sl))), "diffs": {}}
        if n_sl == 0:
            for arm_name in ARMS:
                slices_report[sl]["arms"][arm_name] = None
            for dname, _, _ in paired_specs:
                paired_report[sl]["diffs"][dname] = None
            continue

        for arm_name in ARMS:
            sub_mat = arm_mats[arm_name][mask]
            pt, lo, hi, _, _ = cluster_bootstrap_matrix(u_sl, sub_mat)
            slices_report[sl]["arms"][arm_name] = {
                m_name: {
                    "point": round(float(pt[m_i]), 4),
                    "ci_lo": round(float(lo[m_i]), 4),
                    "ci_hi": round(float(hi[m_i]), 4),
                }
                for m_i, m_name in enumerate(METRIC_NAMES)
            }

        for dname, arm_a, arm_b in paired_specs:
            diff_mat = arm_mats[arm_a][mask] - arm_mats[arm_b][mask]
            base_means = arm_mats[arm_b][mask].mean(axis=0)
            pt, lo, hi, _, _ = cluster_bootstrap_matrix(u_sl, diff_mat)
            paired_report[sl]["diffs"][dname] = {
                m_name: {
                    "diff": round(float(pt[m_i]), 4),
                    "ci_lo": round(float(lo[m_i]), 4),
                    "ci_hi": round(float(hi[m_i]), 4),
                    "rel_pct": round(100.0 * float(pt[m_i]) / max(1e-9, float(base_means[m_i])), 2),
                }
                for m_i, m_name in enumerate(METRIC_NAMES)
            }

    return {
        "split": split_label,
        "n_total_sessions": n_sess,
        "n_total_users": int(len(set(ukeys))),
        "target_standard": "single_positive_first_cart_item_per_session (|P_s| == 1; best_positive_rank == first_positive_rank)",
        "bootstrap_resamples": N_BOOTSTRAP,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "slices": slices_report,
        "paired_diffs": paired_report,
    }


test_report = evaluate_split(eval_sess_df[eval_sess_df["part"] == "test"], "TEST", "ranks")
dev5000_report = evaluate_split(eval_sess_df[eval_sess_df["release_split"] == "dev5000"], "dev5000", "ranks_dev5000")

full_metrics_out = {
    "benchmark": "english_bench_instacart_v2",
    "evaluated_at_cst": datetime.datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S %Z"),
    "target_standard": "single_positive_first_cart_item_per_session (|P_s| == 1)",
    "tie_rule": "exact_analytic_expectation_over_uniform_permutations_TOL_1e-9",
    "bootstrap_rule": "1000x_user_key_clustered_session_weighted_percentile_95CI_seed_0",
    "primary_arms": ["random", "bm25", "pop", "mem_pop"],
    "supplementary_arms": ["mem_cnt_pop", "bm25_pop_rrf", "mem_bm25_pop_rrf"],
    "TEST": test_report,
    "dev5000": dev5000_report,
}
(REPORTS_DIR / "baseline_metrics_v2.json").write_text(json.dumps(full_metrics_out, indent=2))
publish_artifact(REPORTS_DIR / "baseline_metrics_v2.json", "reports/baseline_metrics_v2.json")
log(f"Wrote & synced reports/baseline_metrics_v2.json! Total eval_v2 elapsed={time.time()-t0:.1f}s")
print("=== EVAL DONE ===")
