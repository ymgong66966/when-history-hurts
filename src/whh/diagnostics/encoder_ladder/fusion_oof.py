"""Strict 5-fold `user_key`-clustered Out-Of-Fold (OOF) multi-family fusion on locked `dev5000`."""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .data_cache import CleanCSRSplit, load_clean_shared_cache
from .metrics import (
    build_records_from_flat_scores,
    compute_paired_diff_summary,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)


def assign_user_key_folds(user_keys: list[str], n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Assigns sessions to `n_folds` balanced folds with ZERO `user_key` overlap across folds."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    n = len(user_keys)
    by_u: dict[str, list[int]] = collections.defaultdict(list)
    for idx, u in enumerate(user_keys):
        by_u[str(u)].append(idx)

    uniq_users = sorted(by_u.keys())
    rng = np.random.default_rng(seed)
    shuffled_users = [uniq_users[int(i)] for i in rng.permutation(len(uniq_users))]
    shuffled_users.sort(key=lambda u: -len(by_u[u]))

    fold_counts = [0] * n_folds
    folds = np.full(n, -1, dtype=np.int32)
    for u in shuffled_users:
        best_f = int(np.argmin(fold_counts))
        rows = by_u[u]
        folds[np.array(rows, dtype=np.int64)] = best_f
        fold_counts[best_f] += len(rows)

    for f in range(n_folds):
        val_u = {str(user_keys[i]) for i in range(n) if folds[i] == f}
        tr_u = {str(user_keys[i]) for i in range(n) if folds[i] != f}
        if not val_u.isdisjoint(tr_u):
            raise AssertionError(f"user_key leakage detected in fold {f}!")
    return folds


@dataclass
class FusionModelInput:
    name: str
    flat_scores: np.ndarray
    is_log_prob: bool = False
    gate_probs: np.ndarray | None = None


@dataclass
class PreparedFusionSignals:
    name: str
    flat_z: np.ndarray
    flat_logp: np.ndarray
    flat_prob: np.ndarray
    flat_rrf60: np.ndarray


def prepare_fusion_signals(inp: FusionModelInput, cand_indptr: np.ndarray) -> PreparedFusionSignals:
    n_sess = len(cand_indptr) - 1
    c_tot = int(cand_indptr[-1])
    raw = np.asarray(inp.flat_scores, dtype=np.float64)
    if raw.shape != (c_tot,) or not np.all(np.isfinite(raw)):
        raise ValueError(f"Invalid flat_scores for {inp.name}: shape={raw.shape}")

    flat_z = np.empty(c_tot, dtype=np.float64)
    flat_logp = np.empty(c_tot, dtype=np.float64)
    flat_prob = np.empty(c_tot, dtype=np.float64)
    flat_rrf = np.empty(c_tot, dtype=np.float64)

    for i in range(n_sess):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        nc = ce - cs
        seg = raw[cs:ce]
        mu, sd = float(seg.mean()), float(seg.std())
        z = (seg - mu) / (sd + 1e-6) if sd > 1e-12 else (seg - mu)
        flat_z[cs:ce] = z

        base_sm = seg if inp.is_log_prob else (2.2 * z)
        mx = float(base_sm.max())
        lp = base_sm - (mx + float(np.log(np.exp(base_sm - mx).sum())))
        pr = np.exp(lp)
        pr /= float(pr.sum())
        flat_logp[cs:ce] = lp
        flat_prob[cs:ce] = pr

        order_desc = np.argsort(-seg, kind="mergesort")
        rks = np.empty(nc, dtype=np.float64)
        rks[order_desc] = np.arange(1, nc + 1, dtype=np.float64)
        flat_rrf[cs:ce] = 1.0 / (25.0 + rks)

    return PreparedFusionSignals(inp.name, flat_z, flat_logp, flat_prob, flat_rrf)


def _build_fast_fold_index(row_indices: np.ndarray, cand_indptr: np.ndarray, gold_idx: np.ndarray) -> dict[str, Any]:
    rows = row_indices.astype(np.int64)
    starts, ends = cand_indptr[rows], cand_indptr[rows + 1]
    lens = (ends - starts).astype(np.int64)
    c_sub = int(lens.sum())
    flat_cands = np.empty(c_sub, dtype=np.int64)
    cand_row_id = np.empty(c_sub, dtype=np.int64)
    cand_gold_glob = np.empty(c_sub, dtype=np.int64)
    before_gold = np.zeros(c_sub, dtype=np.bool_)
    cur = 0
    for r_i, (s_i, l_i) in enumerate(zip(starts.tolist(), lens.tolist())):
        g_loc = int(gold_idx[rows[r_i]])
        flat_cands[cur : cur + l_i] = np.arange(s_i, s_i + l_i, dtype=np.int64)
        cand_row_id[cur : cur + l_i] = r_i
        cand_gold_glob[cur : cur + l_i] = s_i + g_loc
        if g_loc > 0:
            before_gold[cur : cur + g_loc] = True
        cur += l_i
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return {
        "n_r": len(rows), "dev": dev,
        "flat_cands_t": torch.from_numpy(flat_cands).to(dev),
        "cand_row_id_t": torch.from_numpy(cand_row_id).to(dev),
        "cand_gold_glob_t": torch.from_numpy(cand_gold_glob).to(dev),
        "before_gold_t": torch.from_numpy(before_gold).to(dev),
    }


@torch.inference_mode()
def _eval_weights_fast(cand_mat_t: torch.Tensor, w_grid: np.ndarray, fidx: dict[str, Any]) -> np.ndarray:
    n_r = fidx["n_r"]
    w_np = np.atleast_2d(np.asarray(w_grid, dtype=np.float64))
    if n_r == 0:
        return np.zeros(w_np.shape[0], dtype=np.float64)
    dev = fidx["dev"]
    blended = torch.from_numpy(w_np).to(dev, dtype=torch.float64) @ cand_mat_t.to(torch.float64)
    flat_c, row_id, gold_g, before_t = fidx["flat_cands_t"], fidx["cand_row_id_t"], fidx["cand_gold_glob_t"], fidx["before_gold_t"]
    out = np.empty(w_np.shape[0], dtype=np.float64)
    for st in range(0, w_np.shape[0], 128):
        en = min(w_np.shape[0], st + 128)
        ck = en - st
        bl = blended[st:en]
        c_sc, g_sc = bl[:, flat_c], bl[:, gold_g]
        gt = (c_sc > g_sc).to(torch.int32) + ((c_sc == g_sc) & before_t.unsqueeze(0)).to(torch.int32)
        rks = torch.ones((ck, n_r), dtype=torch.int32, device=dev)
        rks.scatter_add_(1, row_id.unsqueeze(0).expand(ck, -1), gt)
        rf = rks.to(torch.float32)
        rr = 1.0 / rf
        ndcg = torch.where(rf <= 10.0, 1.0 / torch.log2(rf + 1.0), torch.zeros_like(rf))
        out[st:en] = (rr.mean(dim=-1) + 0.05 * ndcg.mean(dim=-1)).cpu().numpy()
    return out


def _fit_simplex_weights(
    cand_mat: np.ndarray,
    train_rows: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    grid_step: float = 0.025,
) -> np.ndarray:
    n_m = cand_mat.shape[0]
    if n_m == 1:
        return np.array([1.0], dtype=np.float64)
    fidx = _build_fast_fold_index(train_rows, cand_indptr, gold_idx)
    cm_t = torch.from_numpy(np.ascontiguousarray(cand_mat, dtype=np.float64)).to(fidx["dev"])

    cands: list[np.ndarray] = [np.full(n_m, 1.0 / n_m, dtype=np.float64)]
    for m in range(n_m):
        e = np.zeros(n_m, dtype=np.float64)
        e[m] = 1.0
        cands.append(e)
    if n_m <= 4:
        units = int(round(1.0 / grid_step))
        for combo in itertools.product(range(units + 1), repeat=n_m - 1):
            s = sum(combo)
            if s <= units:
                cands.append(np.array(list(combo) + [units - s], dtype=np.float64) / float(units))
    else:
        rng = np.random.default_rng(12345)
        for alpha in (0.3, 0.7, 1.5, 3.0):
            cands.extend(list(rng.dirichlet(np.full(n_m, alpha), size=1000)))

    w_grid = np.vstack(cands)
    objs = _eval_weights_fast(cm_t, w_grid, fidx)
    best_idx = int(np.argmax(objs))
    best_w, best_obj = w_grid[best_idx].copy(), float(objs[best_idx])

    for delta in (0.04, 0.02, 0.01, 0.005, 0.002):
        improved = True
        while improved:
            improved = False
            nbrs = []
            for i in range(n_m):
                for j in range(n_m):
                    if i != j and best_w[j] >= delta:
                        cw = best_w.copy()
                        cw[i] += delta
                        cw[j] -= delta
                        nbrs.append(cw / cw.sum())
            if not nbrs:
                break
            n_mat = np.vstack(nbrs)
            n_objs = _eval_weights_fast(cm_t, n_mat, fidx)
            bi = int(np.argmax(n_objs))
            if float(n_objs[bi]) > best_obj + 1e-7:
                best_obj, best_w = float(n_objs[bi]), n_mat[bi].copy()
                improved = True
    return best_w


from .fusion_gated import fit_old_new_gated_oof_fold as _fit_old_new_gated_oof_fold


def run_5fold_user_oof_fusion(
    models: list[FusionModelInput],
    dev_split: CleanCSRSplit,
    out_dir: str | Path | None = None,
    n_folds: int = 5,
    seed: int = 42,
    verify_anchors: bool = True,
) -> dict[str, Any]:
    """Runs strict 5-fold `user_key` OOF fusion across `z_logit`, `logp_mix`, `prob_mix`, `rrf`, and `old_new_gated`."""
    n_sess = len(dev_split)
    c_tot = int(dev_split.cand_indptr[-1])
    folds = assign_user_key_folds(dev_split.user_keys, n_folds=n_folds, seed=seed)
    prepped = [prepare_fusion_signals(m, dev_split.cand_indptr) for m in models]

    z_mat = np.vstack([p.flat_z for p in prepped])
    lp_mat = np.vstack([p.flat_logp for p in prepped])
    pr_mat = np.vstack([p.flat_prob for p in prepped])
    rrf_mat = np.vstack([p.flat_rrf60 for p in prepped])
    is_old_flat = (dev_split.cand_x37[:, 0] > 0.5) | (dev_split.cand_x37[:, 1] > 0.5)

    oof_scores: dict[str, np.ndarray] = {k: np.zeros(c_tot, dtype=np.float64) for k in ("z_logit", "logp_mix", "prob_mix", "rrf", "old_new_gated")}
    fold_weights: dict[str, list[list[float]]] = collections.defaultdict(list)
    for f in range(n_folds):
        tr_rows = np.flatnonzero(folds != f)
        va_rows = np.flatnonzero(folds == f)
        wz = _fit_simplex_weights(z_mat, tr_rows, dev_split.cand_indptr, dev_split.gold_idx)
        wlp = _fit_simplex_weights(lp_mat, tr_rows, dev_split.cand_indptr, dev_split.gold_idx)
        wpr = _fit_simplex_weights(pr_mat, tr_rows, dev_split.cand_indptr, dev_split.gold_idx)
        wrr = _fit_simplex_weights(rrf_mat, tr_rows, dev_split.cand_indptr, dev_split.gold_idx)
        fold_weights["z_logit"].append([round(float(x), 4) for x in wz])
        fold_weights["logp_mix"].append([round(float(x), 4) for x in wlp])
        fold_weights["prob_mix"].append([round(float(x), 4) for x in wpr])
        fold_weights["rrf"].append([round(float(x), 4) for x in wrr])

        gated_va = _fit_old_new_gated_oof_fold(
            z_mat, lp_mat, is_old_flat, tr_rows, va_rows, dev_split.cand_indptr, dev_split.gold_idx, wlp
        )
        for r in va_rows.tolist():
            cs, ce = int(dev_split.cand_indptr[r]), int(dev_split.cand_indptr[r + 1])
            oof_scores["z_logit"][cs:ce] = wz @ z_mat[:, cs:ce]
            oof_scores["logp_mix"][cs:ce] = wlp @ lp_mat[:, cs:ce]
            oof_scores["prob_mix"][cs:ce] = wpr @ pr_mat[:, cs:ce]
            oof_scores["rrf"][cs:ce] = wrr @ rrf_mat[:, cs:ce]
            oof_scores["old_new_gated"][cs:ce] = gated_va[cs:ce]

    def _eval_flat(sc: np.ndarray):
        recs = build_records_from_flat_scores(
            session_ids=dev_split.session_ids, user_keys=dev_split.user_keys, cls_list=dev_split.cls_list,
            trap=dev_split.trap, cand_indptr=dev_split.cand_indptr, gold_idx=dev_split.gold_idx,
            mp_rk=dev_split.mp_rk, pb_rk=dev_split.pb_rk, flat_scores=sc, tie_break_position=True,
        )
        return summarize_dev5000_records(recs, compute_ci=True, verify_anchors=verify_anchors), recs

    indiv_summaries = {}
    indiv_records = {}
    best_indiv_name, best_indiv_mrr = "", -1.0
    for m in models:
        sm, rc = _eval_flat(m.flat_scores)
        indiv_summaries[m.name] = sm
        indiv_records[m.name] = rc
        if float(sm["ALL"]["mrr_exact"]) > best_indiv_mrr:
            best_indiv_mrr = float(sm["ALL"]["mrr_exact"])
            best_indiv_name = m.name

    method_summaries = {}
    method_records = {}
    best_method, best_oof_mrr = "", -1.0
    for mk, sc in oof_scores.items():
        sm, rc = _eval_flat(sc)
        method_summaries[mk] = sm
        method_records[mk] = rc
        if float(sm["ALL"]["mrr_exact"]) > best_oof_mrr:
            best_oof_mrr = float(sm["ALL"]["mrr_exact"])
            best_method = mk

    paired_vs_best_single = compute_paired_diff_summary(method_records[best_method], indiv_records[best_indiv_name])

    result = {
        "n_sessions": n_sess,
        "n_folds": n_folds,
        "models": [m.name for m in models],
        "best_single_model": best_indiv_name,
        "best_single_all_mrr": indiv_summaries[best_indiv_name]["ALL"]["mrr"],
        "best_single_all_mrr_exact": best_indiv_mrr,
        "best_oof_method": best_method,
        "best_oof_all_mrr": method_summaries[best_method]["ALL"]["mrr"],
        "best_oof_all_mrr_exact": best_oof_mrr,
        "delta_vs_best_single": paired_vs_best_single,
        "fold_weights": dict(fold_weights),
        "individual_models": indiv_summaries,
        "oof_methods": method_summaries,
    }
    if out_dir is not None:
        op = Path(out_dir)
        op.mkdir(parents=True, exist_ok=True)
        (op / "fusion_5fold_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(op / "dev5000_oof_scores.npz", **oof_scores, folds=folds)
        write_dev5000_ranks_parquet(
            method_records[best_method],
            str(op / "dev5000_ranks_oof_best.parquet"),
            expected_sids=dev_split.session_ids.tolist(),
        )
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model-spec", action="append", required=True, help="name:path_to_flat_scores.npy[:logp]")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    _, dv_sp, _, _, _ = load_clean_shared_cache(args.cache_dir, use_id=False, use_w2v=False, dense_mode="none")
    inputs: list[FusionModelInput] = []
    for sp_str in args.model_spec:
        parts = sp_str.split(":")
        nm, fp = parts[0], parts[1]
        is_lp = len(parts) > 2 and parts[2] == "logp"
        inputs.append(FusionModelInput(name=nm, flat_scores=np.load(fp), is_log_prob=is_lp))
    res = run_5fold_user_oof_fusion(inputs, dv_sp, out_dir=args.out_dir)
    print(
        f"[OOF Fusion] best_single={res['best_single_model']} ({res['best_single_all_mrr']:.4f}) -> "
        f"best_oof={res['best_oof_method']} ({res['best_oof_all_mrr']:.4f}, "
        f"delta={res['delta_vs_best_single']['ALL']['diff_mrr']:+.4f}, CI={res['delta_vs_best_single']['ALL']['ci_95']})"
    )


if __name__ == "__main__":
    main()
