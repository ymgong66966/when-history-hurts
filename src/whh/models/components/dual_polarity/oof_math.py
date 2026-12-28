"""3-Seed ensemble math, paired bootstrap, & 1-DOF `unit_std` interior-point 5-fold user-OOF for V13."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .data import CleanCSRSplit
from .metrics import (
    ALL_SLICES,
    build_records_from_flat_scores,
    compute_paired_diff_summary,
    first_positive_rank_from_scores,
    paired_user_bootstrap_ci,
    summarize_dev5000_records,
)

LIVE_EVAL_RE = re.compile(
    r"\[(ep\d+_step\d+)\].*?dev5000 ALL=([0-9.]+)\s+\(([0-9.]+)\)\s+TRAP=([0-9.]+)\s+new_cat=([0-9.]+)"
)

UNIT_STD_1DOF_GRID: tuple[float, ...] = (
    0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22,
    0.26, 0.30, 0.35, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00,
)


def logsumexp_per_session(lps_list: list[np.ndarray], cand_indptr: np.ndarray) -> np.ndarray:
    stack = np.stack([x.astype(np.float64) for x in lps_list], axis=0)
    mx = np.max(stack, axis=0)
    avg_p = np.exp(mx) * np.mean(np.exp(stack - mx[None, :]), axis=0)
    out_lp = np.empty(int(cand_indptr[-1]), dtype=np.float32)
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = avg_p[cs:ce]
        seg = seg / max(1e-12, float(seg.sum()))
        out_lp[cs:ce] = np.log(np.maximum(seg, 1e-12)).astype(np.float32)
    return out_lp


def logit_mean_per_session(lps_list: list[np.ndarray], cand_indptr: np.ndarray) -> np.ndarray:
    mean_lp = np.mean(np.stack([x.astype(np.float64) for x in lps_list], axis=0), axis=0)
    out_lp = np.empty(int(cand_indptr[-1]), dtype=np.float32)
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = mean_lp[cs:ce]
        m_v = float(np.max(seg))
        lse = m_v + float(np.log(np.sum(np.exp(seg - m_v))))
        out_lp[cs:ce] = (seg - lse).astype(np.float32)
    return out_lp


def summarize_3seed_stability(arm_dir: str | Path) -> dict[str, Any]:
    ap = Path(arm_dir)
    per_seed = []
    for s in (0, 1, 2):
        sd = ap / f"seed_{s}"
        entries: list[dict[str, Any]] = []
        if (sd / "live.log").exists():
            for line in (sd / "live.log").read_text(encoding="utf-8", errors="ignore").splitlines():
                m = LIVE_EVAL_RE.search(line)
                if m:
                    tag = m.group(1)
                    entries.append({
                        "tag": tag, "step": int(tag.split("_step")[-1]), "all_mrr": float(m.group(2)),
                        "all_mrr_exact": float(m.group(3)), "trap_mrr": float(m.group(4)), "new_cat_mrr": float(m.group(5)),
                    })
        if not entries and (sd / "dev5000_metrics.json").exists():
            payload = json.loads((sd / "dev5000_metrics.json").read_text(encoding="utf-8"))
            for h in payload.get("eval_history", []):
                entries.append({
                    "tag": str(h.get("tag", "")), "step": int(h.get("step", 0)),
                    "all_mrr": float(h.get("ALL", {}).get("mrr", 0.0)), "all_mrr_exact": float(h.get("ALL", {}).get("mrr_exact", 0.0)),
                    "trap_mrr": float(h.get("TRAP", {}).get("mrr", 0.0)), "new_cat_mrr": float(h.get("new_category", {}).get("mrr", 0.0)),
                })
        if entries:
            be, fe = max(entries, key=lambda x: x["all_mrr_exact"]), entries[-1]
            per_seed.append({
                "seed": s, "n_evals": len(entries), "best_tag": be["tag"], "final_tag": fe["tag"],
                "best_all_mrr_exact": round(be["all_mrr_exact"], 6), "final_all_mrr_exact": round(fe["all_mrr_exact"], 6),
                "best_minus_final_mrr_exact": round(be["all_mrr_exact"] - fe["all_mrr_exact"], 6),
                "final_trap_mrr": round(fe["trap_mrr"], 4), "final_new_cat_mrr": round(fe["new_cat_mrr"], 4),
            })
    if not per_seed:
        return {"seeds_parsed": 0}
    return {
        "seeds_parsed": len(per_seed),
        "mean_best_all_mrr_exact": round(float(np.mean([x["best_all_mrr_exact"] for x in per_seed])), 6),
        "mean_final_ep5_all_mrr_exact": round(float(np.mean([x["final_all_mrr_exact"] for x in per_seed])), 6),
        "mean_selection_optimism_exact": round(float(np.mean([x["best_minus_final_mrr_exact"] for x in per_seed])), 6),
        "per_seed": per_seed,
    }


def compute_3seed_mean_paired_bootstrap(
    arm_dir_a: str | Path, arm_dir_b: str | Path, dev_split: CleanCSRSplit, n_boot: int = 1000, seed: int = 0,
) -> dict[str, dict[str, Any]]:
    pa, pb = Path(arm_dir_a), Path(arm_dir_b)
    n = len(dev_split)
    rr_a, rr_b = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    for s in (0, 1, 2):
        lpa = np.load(pa / f"seed_{s}" / "dev5000_log_probs.npy")
        lpb = np.load(pb / f"seed_{s}" / "dev5000_log_probs.npy")
        ra = build_records_from_flat_scores(
            dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
            dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, lpa,
        )
        rb = build_records_from_flat_scores(
            dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
            dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, lpb,
        )
        rr_a += np.array([r["rr"] for r in ra], dtype=np.float64) / 3.0
        rr_b += np.array([r["rr"] for r in rb], dtype=np.float64) / 3.0

    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        pairs, vals_a, vals_b = [], [], []
        for i in range(n):
            take = True if sn == "ALL" else (bool(dev_split.trap[i]) if sn == "TRAP" else (dev_split.cls_list[i] == sn))
            if take:
                pairs.append((str(dev_split.user_keys[i]), float(rr_a[i] - rr_b[i])))
                vals_a.append(float(rr_a[i]))
                vals_b.append(float(rr_b[i]))
        if not pairs:
            continue
        diffs = [d for _, d in pairs]
        out[sn] = {
            "n": len(pairs), "arm_3seed_mean_mrr": round(float(np.mean(vals_a)), 4),
            "ctrl_3seed_mean_mrr": round(float(np.mean(vals_b)), 4),
            "diff_mrr": round(float(np.mean(diffs)), 4), "diff_mrr_exact": round(float(np.mean(diffs)), 6),
            "ci_95": paired_user_bootstrap_ci(pairs, n_boot=n_boot, seed=seed),
        }
    return out


def assign_user_key_folds(user_keys: list[str], n_folds: int = 5, seed: int = 42) -> np.ndarray:
    by_u: dict[str, list[int]] = collections.defaultdict(list)
    for idx, u in enumerate(user_keys):
        by_u[str(u)].append(idx)
    uniq_u = sorted(by_u.keys())
    rng = np.random.default_rng(seed)
    shuf_u = [uniq_u[int(i)] for i in rng.permutation(len(uniq_u))]
    shuf_u.sort(key=lambda u: -len(by_u[u]))
    counts = [0] * n_folds
    folds = np.full(len(user_keys), -1, dtype=np.int32)
    for u in shuf_u:
        bf = int(np.argmin(counts))
        folds[np.array(by_u[u], dtype=np.int64)] = bf
        counts[bf] += len(by_u[u])
    for f in range(n_folds):
        vu = {str(user_keys[i]) for i in range(len(user_keys)) if folds[i] == f}
        tu = {str(user_keys[i]) for i in range(len(user_keys)) if folds[i] != f}
        assert vu.isdisjoint(tu), f"user_key overlap in fold {f}"
    return folds


def canonicalize_unit_std_tie_safe(flat_scores: np.ndarray, cand_indptr: np.ndarray) -> np.ndarray:
    """Per-session zero-mean unit-std canonicalization with deterministic tiny tie spacing (`eval(w=1e-9)==eval(w=0)`)."""
    raw = np.asarray(flat_scores, dtype=np.float64)
    c_tot = int(cand_indptr[-1])
    if raw.shape != (c_tot,) or not np.all(np.isfinite(raw)):
        raise ValueError(f"Invalid flat_scores shape={raw.shape}")
    out = np.empty(c_tot, dtype=np.float64)
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = raw[cs:ce]
        mu, sd = float(seg.mean()), float(seg.std())
        vec = (seg - mu) / sd if sd > 1e-12 else np.zeros_like(seg)
        uniq_sorted = np.unique(vec)
        min_gap = float(np.min(np.diff(uniq_sorted))) if len(uniq_sorted) > 1 else 1.0
        tie_step = min(1e-5, max(1e-7, 0.05 * min_gap / max(1, len(seg))))
        seen_cnt: dict[float, int] = {}
        adj = vec.copy()
        for j, v in enumerate(vec.tolist()):
            c_idx = seen_cnt.get(v, 0)
            if c_idx > 0:
                adj[j] = v - tie_step * float(c_idx)
            seen_cnt[v] = c_idx + 1
        out[cs:ce] = adj
    return out


def build_sparse_topk_zero_mean_delta(
    scores: np.ndarray, sel_global: np.ndarray, sel_indptr: np.ndarray, cand_indptr: np.ndarray,
) -> np.ndarray:
    sc_all, sel_g = np.asarray(scores, dtype=np.float64), np.asarray(sel_global, dtype=np.int64)
    s_ptr, c_ptr = np.asarray(sel_indptr, dtype=np.int64), np.asarray(cand_indptr, dtype=np.int64)
    if s_ptr.shape != c_ptr.shape or sc_all.ndim != 1 or sel_g.shape != sc_all.shape or int(s_ptr[0]) != 0 or int(s_ptr[-1]) != len(sc_all):
        raise ValueError("Invalid sparse Top-K arrays")
    if not np.all(np.isfinite(sc_all)):
        raise ValueError("Non-finite scores in sparse Top-K tensor")
    delta = np.zeros(int(c_ptr[-1]), dtype=np.float64)
    for i in range(len(c_ptr) - 1):
        a, b = int(s_ptr[i]), int(s_ptr[i + 1])
        if b <= a:
            continue
        cs, ce = int(c_ptr[i]), int(c_ptr[i + 1])
        idx = sel_g[a:b]
        if bool(np.any((idx < cs) | (idx >= ce))) or len(np.unique(idx)) != len(idx):
            raise ValueError(f"Sparse Top-K sel_global out-of-bounds or duplicate in session {i}")
        seg = sc_all[a:b]
        sd = float(seg.std())
        if sd > 1e-6:
            delta[idx] = (seg - float(seg.mean())) / (sd + 1e-6)
    return delta


def eval_flat_ranks_and_mrr_exact(
    flat_scores: np.ndarray, cand_indptr: np.ndarray, gold_idx: np.ndarray, rows: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    idx_rows = np.arange(len(cand_indptr) - 1, dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    rks = np.empty(len(idx_rows), dtype=np.int64)
    for out_i, r in enumerate(idx_rows.tolist()):
        cs, ce = int(cand_indptr[r]), int(cand_indptr[r + 1])
        rks[out_i] = first_positive_rank_from_scores(flat_scores[cs:ce], int(gold_idx[r]), tie_break_position=True)
    return rks, (float(np.mean(1.0 / rks.astype(np.float64))) if len(rks) > 0 else 0.0)


def run_1dof_unit_std_5fold_user_oof(
    anchor_name: str,
    anchor_scores: np.ndarray,
    sparse_name: str,
    sparse_delta: np.ndarray,
    dev_split: CleanCSRSplit,
    grid: Sequence[float] = UNIT_STD_1DOF_GRID,
    n_folds: int = 5,
    seed: int = 42,
    verify_anchors: bool = True,
) -> dict[str, Any]:
    """1-DOF `unit_std` 5-fold user-disjoint OOF enforcing BOTH `eval(w=1e-9)==eval(w=0)` AND `w_k < max(grid)`."""
    anc_sig = canonicalize_unit_std_tie_safe(anchor_scores, dev_split.cand_indptr)
    sp_sig = np.asarray(sparse_delta, dtype=np.float64)
    rks_w0, mrr_w0 = eval_flat_ranks_and_mrr_exact(anc_sig, dev_split.cand_indptr, dev_split.gold_idx)
    rks_eps, mrr_eps = eval_flat_ranks_and_mrr_exact(anc_sig + 1e-9 * sp_sig, dev_split.cand_indptr, dev_split.gold_idx)
    if not np.array_equal(rks_eps, rks_w0) or abs(mrr_eps - mrr_w0) > 0.0:
        raise AssertionError(f"ZERO-WEIGHT INVARIANCE FAILED: eval(w=1e-9)={mrr_eps:.8f} != eval(w=0.0)={mrr_w0:.8f}")

    w_list = sorted(float(w) for w in grid)
    max_g = float(w_list[-1])
    folds = assign_user_key_folds(dev_split.user_keys, n_folds=n_folds, seed=seed)
    oof_flat = np.empty(int(dev_split.cand_indptr[-1]), dtype=np.float64)
    fold_weights: list[float] = []

    for f in range(n_folds):
        tr_rows, va_rows = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        best_w, best_obj = 0.0, -1.0
        for wv in w_list:
            sc_tr = anc_sig + wv * sp_sig
            rks_tr, mrr_tr = eval_flat_ranks_and_mrr_exact(sc_tr, dev_split.cand_indptr, dev_split.gold_idx, rows=tr_rows)
            ndcg_tr = float(np.mean(np.where(rks_tr <= 10, 1.0 / np.log2(rks_tr.astype(np.float64) + 1.0), 0.0)))
            obj = mrr_tr + 0.02 * ndcg_tr
            if obj > best_obj + 1e-8:
                best_obj, best_w = obj, wv
        if not (best_w < max_g):
            raise AssertionError(f"INTERIOR-POINT VIOLATION on fold {f}: best_w={best_w} >= max(grid)={max_g}")
        fold_weights.append(round(best_w, 4))
        sc_va = anc_sig + best_w * sp_sig
        for r in va_rows.tolist():
            cs, ce = int(dev_split.cand_indptr[r]), int(dev_split.cand_indptr[r + 1])
            oof_flat[cs:ce] = sc_va[cs:ce]

    anc_recs = build_records_from_flat_scores(
        dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
        dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, anc_sig, tie_break_position=True,
    )
    oof_recs = build_records_from_flat_scores(
        dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
        dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, oof_flat, tie_break_position=True,
    )
    anc_sm = summarize_dev5000_records(anc_recs, compute_ci=True, verify_anchors=verify_anchors)
    oof_sm = summarize_dev5000_records(oof_recs, compute_ci=True, verify_anchors=verify_anchors)
    return {
        "mode": "unit_std", "dof": 1, "anchor": anchor_name, "sparse_candidate": sparse_name,
        "grid_max": max_g, "fold_weights": fold_weights,
        "interior_point_verified": all(w < max_g for w in fold_weights),
        "zero_weight_invariance_verified": True,
        "w0_mrr_exact": round(mrr_w0, 6), "w_eps_1e9_mrr_exact": round(mrr_eps, 6),
        "anchor_all_mrr": anc_sm["ALL"]["mrr"], "anchor_all_mrr_exact": anc_sm["ALL"]["mrr_exact"],
        "oof_all_mrr": oof_sm["ALL"]["mrr"], "oof_all_mrr_exact": oof_sm["ALL"]["mrr_exact"],
        "oof_slices": oof_sm,
        "paired_vs_anchor_1000x_user_bootstrap": compute_paired_diff_summary(oof_recs, anc_recs, n_boot=1000, seed=0),
        "oof_flat_scores": oof_flat, "oof_records": oof_recs,
    }
