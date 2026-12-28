"""Canonical `dev5000` evaluation metrics, user-disjoint fold assignment, & `w -> 0+` 5-fold OOF fusion vs `v12_arm1b_abc`."""
from __future__ import annotations

import collections
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ALL_SLICES: tuple[str, ...] = (
    "ALL",
    "TRAP",
    "repurchase",
    "reclick",
    "new_category",
    "new_in_bought_category",
    "new_in_clicked_category",
    "no_history",
)

RANKS_ARROW_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("best_positive_rank", pa.int64()),
        ("missing", pa.bool_()),
        ("rr", pa.float64()),
        ("cls", pa.string()),
        ("trap", pa.bool_()),
        ("p_repeat_gate", pa.float32()),
        ("mp_rk", pa.int64()),
        ("pb_rk", pa.int64()),
    ]
)

W_CONTINUOUS_GRID: tuple[float, ...] = (
    0.0,
    0.005,
    0.01,
    0.015,
    0.02,
    0.03,
    0.04,
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
)


def first_positive_rank_from_scores(scores: np.ndarray, gold_idx: int, tie_break_position: bool = False) -> int:
    """Canonical 1-indexed `first_positive_rank` on single canonical `gold_idx` (`1 + sum(sc > sc[gold_idx])`)."""
    sc = np.asarray(scores, dtype=np.float64)
    if sc.ndim != 1 or not (0 <= int(gold_idx) < sc.shape[0]):
        raise ValueError(f"Invalid scores shape {sc.shape} or gold_idx {gold_idx}")
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite candidate scores passed to first_positive_rank_from_scores")
    g_idx = int(gold_idx)
    g_sc = float(sc[g_idx])
    strictly_greater = int(np.sum(sc > g_sc))
    if tie_break_position:
        ties_other = int(np.sum(sc == g_sc)) - 1
        if ties_other > 0:
            ties_before = int(np.sum(sc[:g_idx] == g_sc))
            return int(1 + strictly_greater + ties_before)
    return int(1 + strictly_greater)


def compute_multi_metrics(ranks: list[int] | np.ndarray) -> dict[str, float]:
    r = np.asarray(ranks, dtype=np.float64)
    if r.size == 0:
        return {"mrr": 0.0, "mrr_exact": 0.0, "ndcg5": 0.0, "ndcg10": 0.0, "r1": 0.0, "r3": 0.0, "r5": 0.0, "r10": 0.0}
    if np.any(r < 1):
        raise ValueError("Ranks must be >= 1")
    rr = 1.0 / r
    return {
        "mrr": round(float(np.mean(rr)), 4),
        "mrr_exact": round(float(np.mean(rr)), 6),
        "ndcg5": round(float(np.mean(np.where(r <= 5, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "ndcg10": round(float(np.mean(np.where(r <= 10, 1.0 / np.log2(r + 1.0), 0.0))), 4),
        "r1": round(float(np.mean(r <= 1)), 4),
        "r3": round(float(np.mean(r <= 3)), 4),
        "r5": round(float(np.mean(r <= 5)), 4),
        "r10": round(float(np.mean(r <= 10)), 4),
    }


def paired_user_bootstrap_ci(pairs: list[tuple[str, float]], n_boot: int = 1000, seed: int = 0) -> list[float]:
    if not pairs:
        return [0.0, 0.0]
    by_u: dict[str, list[float]] = collections.defaultdict(list)
    for u, x in pairs:
        by_u[str(u)].append(float(x))
    us = list(by_u.keys())
    sums = np.array([np.sum(by_u[u]) for u in us], dtype=np.float64)
    counts = np.array([len(by_u[u]) for u in us], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_u = len(us)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def compute_paired_diff_summary(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    if len(records_a) != len(records_b):
        raise ValueError(f"Record length mismatch: {len(records_a)} vs {len(records_b)}")
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        pairs: list[tuple[str, float]] = []
        for ra, rb in zip(records_a, records_b):
            if int(ra["session_id"]) != int(rb["session_id"]):
                raise AssertionError(f"Session alignment mismatch: {ra['session_id']} != {rb['session_id']}")
            take = True if sn == "ALL" else (bool(ra["trap"]) if sn == "TRAP" else (str(ra["cls"]) == sn))
            if take:
                pairs.append((str(ra["user_key"]), float(ra["rr"]) - float(rb["rr"])))
        if not pairs:
            continue
        diffs = [d for _, d in pairs]
        out[sn] = {
            "n": len(pairs),
            "diff_mrr": round(float(np.mean(diffs)), 4),
            "diff_mrr_exact": round(float(np.mean(diffs)), 6),
            "ci_95": paired_user_bootstrap_ci(pairs, n_boot=n_boot, seed=seed),
        }
    return out


def build_records_from_flat_scores(
    session_ids: np.ndarray,
    user_keys: Sequence[str],
    cls_list: Sequence[str],
    trap: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    mp_rk: np.ndarray,
    pb_rk: np.ndarray,
    flat_scores: np.ndarray,
    tie_break_position: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i in range(len(session_ids)):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        sc = flat_scores[cs:ce]
        rk = first_positive_rank_from_scores(sc, int(gold_idx[i]), tie_break_position=tie_break_position)
        m_rk, p_rk = int(mp_rk[i]), int(pb_rk[i])
        records.append(
            {
                "session_id": int(session_ids[i]),
                "user_key": str(user_keys[i]),
                "cls": str(cls_list[i]),
                "trap": bool(trap[i]),
                "rk": rk,
                "rr": 1.0 / float(rk),
                "mp_rk": m_rk,
                "mp_rr": 1.0 / float(m_rk),
                "pb_rk": p_rk,
                "pb_rr": 1.0 / float(p_rk),
                "p_repeat_gate": 0.0,
                "is_mixed": False,
            }
        )
    return records


def summarize_dev5000_records(
    records: list[dict[str, Any]],
    compute_ci: bool = True,
    verify_anchors: bool = True,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sn in ALL_SLICES:
        ps = (
            records
            if sn == "ALL"
            else ([p for p in records if bool(p["trap"])] if sn == "TRAP" else [p for p in records if p["cls"] == sn])
        )
        if not ps:
            continue
        rks = np.array([int(p["rk"]) for p in ps], dtype=np.int64)
        rrs = 1.0 / rks.astype(np.float64)
        mp_rrs = np.array([float(p["mp_rr"]) for p in ps], dtype=np.float64)
        pb_rrs = np.array([float(p["pb_rr"]) for p in ps], dtype=np.float64)
        d: dict[str, Any] = {
            "n": len(ps),
            **compute_multi_metrics(rks),
            "mem_pop_mrr": round(float(np.mean(mp_rrs)), 4),
            "pop_bm25_mrr": round(float(np.mean(pb_rrs)), 4),
        }
        d["vs_mem_pop"] = round(d["mrr"] - d["mem_pop_mrr"], 4)
        d["vs_pop_bm25"] = round(d["mrr"] - d["pop_bm25_mrr"], 4)
        if compute_ci:
            d["mrr_ci"] = paired_user_bootstrap_ci([(str(p["user_key"]), float(rr)) for p, rr in zip(ps, rrs)])
            d["vs_mem_pop_ci"] = paired_user_bootstrap_ci(
                [(str(p["user_key"]), float(rr - mp_rr)) for p, rr, mp_rr in zip(ps, rrs, mp_rrs)]
            )
        out[sn] = d

    if verify_anchors and len(records) == 5000:
        if abs(out["ALL"]["mem_pop_mrr"] - 0.3424) > 1e-4:
            raise AssertionError(f"Canonical dev5000 ALL mem_pop_mrr drift: got {out['ALL']['mem_pop_mrr']}")
        if abs(out["ALL"]["pop_bm25_mrr"] - 0.3197) > 1e-4:
            raise AssertionError(f"Canonical dev5000 ALL pop_bm25_mrr drift: got {out['ALL']['pop_bm25_mrr']}")
        if abs(out["no_history"]["mem_pop_mrr"] - 0.3173) > 1e-4:
            raise AssertionError(f"Canonical dev5000 no_history mem_pop_mrr drift: got {out['no_history']['mem_pop_mrr']}")
    return out


def write_dev5000_ranks_parquet(
    records: list[dict[str, Any]],
    path: str,
    expected_sids: list[int] | None = None,
) -> pa.Table:
    arrays = [
        pa.array([int(r["session_id"]) for r in records], type=pa.int64()),
        pa.array([str(r["user_key"]) for r in records], type=pa.string()),
        pa.array([int(r["rk"]) for r in records], type=pa.int64()),
        pa.array([False for _ in records], type=pa.bool_()),
        pa.array([float(r["rr"]) for r in records], type=pa.float64()),
        pa.array([str(r["cls"]) for r in records], type=pa.string()),
        pa.array([bool(r["trap"]) for r in records], type=pa.bool_()),
        pa.array([np.float32(r.get("p_repeat_gate", 0.0)) for r in records], type=pa.float32()),
        pa.array([int(r["mp_rk"]) for r in records], type=pa.int64()),
        pa.array([int(r["pb_rk"]) for r in records], type=pa.int64()),
    ]
    tbl = pa.Table.from_arrays(arrays, schema=RANKS_ARROW_SCHEMA)
    if expected_sids is not None and tbl["session_id"].to_pylist() != expected_sids:
        raise AssertionError(f"dev5000 session_id mismatch when writing {path}")
    pq.write_table(tbl, path, compression="zstd")
    return tbl


def assign_user_key_folds(user_keys: Sequence[str], n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Assigns sessions to `n_folds` balanced, strictly `user_key`-disjoint folds."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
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
        if not vu.isdisjoint(tu):
            raise AssertionError(f"user_key overlap detected in fold {f}")
    return folds


def canonicalize_tie_safe_signal(
    flat_scores: np.ndarray,
    cand_indptr: np.ndarray,
    mode: str = "log_prob",
    is_log_prob: bool = True,
    temp_scale: float = 2.2,
) -> np.ndarray:
    """Normalizes per-session scores into tie-safe `log_prob` or `z_score` so `w -> 0+` is continuous."""
    raw = np.asarray(flat_scores, dtype=np.float64)
    c_tot = int(cand_indptr[-1])
    if raw.shape != (c_tot,) or not np.all(np.isfinite(raw)):
        raise ValueError(f"Invalid flat_scores shape={raw.shape} or non-finite values")
    out = np.empty(c_tot, dtype=np.float64)
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = raw[cs:ce]
        mu, sd = float(seg.mean()), float(seg.std())
        z = (seg - mu) / sd if sd > 1e-12 else np.zeros_like(seg)
        if mode == "log_prob":
            base = seg if is_log_prob else (float(temp_scale) * z)
            mx = float(base.max())
            vec = base - (mx + float(np.log(np.exp(base - mx).sum())))
        elif mode == "raw_temp_log_prob":
            base = float(temp_scale) * seg
            mx = float(base.max())
            vec = base - (mx + float(np.log(np.exp(base - mx).sum())))
        elif mode == "z_score":
            vec = z
        else:
            raise ValueError(f"Unknown canonicalize mode: {mode!r}")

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


def eval_flat_ranks_and_mrr_exact(
    flat_scores: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    rows: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    idx_rows = np.arange(len(cand_indptr) - 1, dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    rks = np.empty(len(idx_rows), dtype=np.int64)
    for out_i, r in enumerate(idx_rows.tolist()):
        cs, ce = int(cand_indptr[r]), int(cand_indptr[r + 1])
        rks[out_i] = first_positive_rank_from_scores(flat_scores[cs:ce], int(gold_idx[r]), tie_break_position=True)
    return rks, (float(np.mean(1.0 / rks.astype(np.float64))) if len(rks) > 0 else 0.0)


def blend_single_candidate(
    anchor_sig: np.ndarray,
    cand_sig: np.ndarray,
    w: float,
    is_additive: bool = False,
) -> np.ndarray:
    wv = float(w)
    if is_additive:
        return anchor_sig + wv * cand_sig
    return anchor_sig + wv * (cand_sig - anchor_sig)


def assert_w0plus_invariance(
    anchor_sig: np.ndarray,
    cand_sig: np.ndarray,
    cand_name: str,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    is_additive: bool = False,
    eps_w: float = 1e-9,
) -> dict[str, Any]:
    """Proves exact per-session rank invariance `eval(w = 1e-9) == eval(w = 0.0)` across all sessions."""
    rks_0, mrr_0 = eval_flat_ranks_and_mrr_exact(anchor_sig, cand_indptr, gold_idx)
    blended_eps = blend_single_candidate(anchor_sig, cand_sig, eps_w, is_additive=is_additive)
    rks_eps, mrr_eps = eval_flat_ranks_and_mrr_exact(blended_eps, cand_indptr, gold_idx)
    if not np.array_equal(rks_0, rks_eps) or abs(mrr_0 - mrr_eps) > 0.0:
        raise AssertionError(
            f"w -> 0+ invariance failed on {cand_name}: eval(w={eps_w})={mrr_eps:.8f} != eval(w=0.0)={mrr_0:.8f}"
        )
    return {
        "candidate": cand_name,
        "eps_w": eps_w,
        "w0_mrr_exact": round(mrr_0, 6),
        "weps_mrr_exact": round(mrr_eps, 6),
        "exact_rank_parity": True,
    }


def run_w0plus_5fold_user_oof_fusion(
    anchor_name: str,
    anchor_log_probs: np.ndarray,
    jina_cosine_scores: np.ndarray,
    session_ids: np.ndarray,
    user_keys: Sequence[str],
    cls_list: Sequence[str],
    trap: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    mp_rk: np.ndarray,
    pb_rk: np.ndarray,
    learned_inv_temp: float = 20.0,
    w_grid: Sequence[float] = W_CONTINUOUS_GRID,
    n_folds: int = 5,
    seed: int = 42,
    compute_ci: bool = True,
    verify_anchors: bool = True,
) -> dict[str, Any]:
    """Runs continuous `w -> 0+` 5-fold user-disjoint OOF residual fusion against `v12_arm1b_abc` (`0.3820`)."""
    anc_sig = canonicalize_tie_safe_signal(anchor_log_probs, cand_indptr, mode="log_prob", is_log_prob=True)

    sig_z_lp = canonicalize_tie_safe_signal(jina_cosine_scores, cand_indptr, mode="log_prob", is_log_prob=False, temp_scale=2.2)
    sig_cal_lp = canonicalize_tie_safe_signal(
        jina_cosine_scores, cand_indptr, mode="raw_temp_log_prob", is_log_prob=False, temp_scale=float(learned_inv_temp)
    )
    sig_add_z = canonicalize_tie_safe_signal(jina_cosine_scores, cand_indptr, mode="z_score", is_log_prob=False)

    families: list[tuple[str, np.ndarray, bool]] = [
        ("log_prob_z22", sig_z_lp, False),
        ("log_prob_cal_temp", sig_cal_lp, False),
        ("additive_z_on_logp", sig_add_z, True),
    ]

    invariance_proofs = {
        fam_nm: assert_w0plus_invariance(anc_sig, sig_vec, fam_nm, cand_indptr, gold_idx, is_additive=is_add, eps_w=1e-9)
        for fam_nm, sig_vec, is_add in families
    }

    folds = assign_user_key_folds(user_keys, n_folds=n_folds, seed=seed)
    anc_recs = build_records_from_flat_scores(
        session_ids, user_keys, cls_list, trap, cand_indptr, gold_idx, mp_rk, pb_rk, anc_sig, tie_break_position=True
    )
    anc_sm = summarize_dev5000_records(anc_recs, compute_ci=compute_ci, verify_anchors=verify_anchors)

    family_results: dict[str, Any] = {}
    best_fam_name = families[0][0]
    best_fam_mrr_exact = -1.0
    best_fam_flat: np.ndarray | None = None
    best_fam_recs: list[dict[str, Any]] | None = None

    for fam_nm, sig_vec, is_add in families:
        oof_flat = np.empty(int(cand_indptr[-1]), dtype=np.float64)
        fold_weights: list[float] = []
        w_curve_diag: dict[str, float] = {}
        for wv in w_grid:
            sc_all = blend_single_candidate(anc_sig, sig_vec, float(wv), is_additive=is_add)
            _, m_all = eval_flat_ranks_and_mrr_exact(sc_all, cand_indptr, gold_idx)
            w_curve_diag[f"{float(wv):.4f}"] = round(m_all, 6)

        for f in range(n_folds):
            tr_rows = np.flatnonzero(folds != f)
            va_rows = np.flatnonzero(folds == f)
            best_w = 0.0
            best_obj = -1.0
            for wv in w_grid:
                sc_tr = blend_single_candidate(anc_sig, sig_vec, float(wv), is_additive=is_add)
                rks_tr, mrr_tr = eval_flat_ranks_and_mrr_exact(sc_tr, cand_indptr, gold_idx, rows=tr_rows)
                ndcg_tr = float(np.mean(np.where(rks_tr <= 10, 1.0 / np.log2(rks_tr.astype(np.float64) + 1.0), 0.0)))
                obj = mrr_tr + 0.02 * ndcg_tr
                if obj > best_obj + 1e-8:
                    best_obj = obj
                    best_w = float(wv)
            fold_weights.append(round(best_w, 4))
            sc_va = blend_single_candidate(anc_sig, sig_vec, best_w, is_additive=is_add)
            for r in va_rows.tolist():
                cs, ce = int(cand_indptr[r]), int(cand_indptr[r + 1])
                oof_flat[cs:ce] = sc_va[cs:ce]

        oof_recs = build_records_from_flat_scores(
            session_ids, user_keys, cls_list, trap, cand_indptr, gold_idx, mp_rk, pb_rk, oof_flat, tie_break_position=True
        )
        oof_sm = summarize_dev5000_records(oof_recs, compute_ci=compute_ci, verify_anchors=verify_anchors)
        diff_vs_anc = (
            compute_paired_diff_summary(oof_recs, anc_recs, n_boot=1000, seed=0)
            if compute_ci
            else {
                "ALL": {
                    "n": len(oof_recs),
                    "diff_mrr": round(oof_sm["ALL"]["mrr"] - anc_sm["ALL"]["mrr"], 4),
                    "diff_mrr_exact": round(oof_sm["ALL"]["mrr_exact"] - anc_sm["ALL"]["mrr_exact"], 6),
                }
            }
        )
        fam_mrr_ex = float(oof_sm["ALL"]["mrr_exact"])
        family_results[fam_nm] = {
            "fold_weights": fold_weights,
            "mean_selected_w": round(float(np.mean(fold_weights)), 4),
            "oof_all_mrr": oof_sm["ALL"]["mrr"],
            "oof_all_mrr_exact": fam_mrr_ex,
            "oof_trap_mrr": oof_sm["TRAP"]["mrr"],
            "oof_new_category_mrr": oof_sm["new_category"]["mrr"],
            "delta_vs_anchor_all_mrr_exact": round(fam_mrr_ex - float(anc_sm["ALL"]["mrr_exact"]), 6),
            "paired_vs_anchor": diff_vs_anc,
            "oof_slices": oof_sm,
            "full_dev5000_w_curve_diagnostic": w_curve_diag,
        }
        if fam_mrr_ex > best_fam_mrr_exact:
            best_fam_mrr_exact = fam_mrr_ex
            best_fam_name = fam_nm
            best_fam_flat = oof_flat
            best_fam_recs = oof_recs

    # Nested 5-fold user-disjoint selection over (family, w) strictly on inner training folds (folds != f)
    nested_oof_flat = np.empty(int(cand_indptr[-1]), dtype=np.float64)
    nested_choices: list[dict[str, Any]] = []
    for f in range(n_folds):
        tr_rows = np.flatnonzero(folds != f)
        va_rows = np.flatnonzero(folds == f)
        best_choice = (families[0][0], families[0][1], families[0][2], 0.0)
        best_obj = -1.0
        for fam_nm, sig_vec, is_add in families:
            for wv in w_grid:
                sc_tr = blend_single_candidate(anc_sig, sig_vec, float(wv), is_additive=is_add)
                rks_tr, mrr_tr = eval_flat_ranks_and_mrr_exact(sc_tr, cand_indptr, gold_idx, rows=tr_rows)
                ndcg_tr = float(np.mean(np.where(rks_tr <= 10, 1.0 / np.log2(rks_tr.astype(np.float64) + 1.0), 0.0)))
                obj = mrr_tr + 0.02 * ndcg_tr
                if obj > best_obj + 1e-8:
                    best_obj = obj
                    best_choice = (fam_nm, sig_vec, is_add, float(wv))
        c_nm, c_sig, c_add, c_w = best_choice
        nested_choices.append({"fold": f, "family": c_nm, "w": round(c_w, 4)})
        sc_va = blend_single_candidate(anc_sig, c_sig, c_w, is_additive=c_add)
        for r in va_rows.tolist():
            cs, ce = int(cand_indptr[r]), int(cand_indptr[r + 1])
            nested_oof_flat[cs:ce] = sc_va[cs:ce]

    nested_recs = build_records_from_flat_scores(
        session_ids, user_keys, cls_list, trap, cand_indptr, gold_idx, mp_rk, pb_rk, nested_oof_flat, tie_break_position=True
    )
    nested_sm = summarize_dev5000_records(nested_recs, compute_ci=compute_ci, verify_anchors=verify_anchors)
    nested_diff = (
        compute_paired_diff_summary(nested_recs, anc_recs, n_boot=1000, seed=0)
        if compute_ci
        else {
            "ALL": {
                "n": len(nested_recs),
                "diff_mrr": round(nested_sm["ALL"]["mrr"] - anc_sm["ALL"]["mrr"], 4),
                "diff_mrr_exact": round(nested_sm["ALL"]["mrr_exact"] - anc_sm["ALL"]["mrr_exact"], 6),
            }
        }
    )

    # Canonical primary OOF metric matches `rl_v12_champion` `log_prob_z22` + nested inner-CV summary
    canon_z22 = family_results["log_prob_z22"]
    assert best_fam_flat is not None and best_fam_recs is not None
    return {
        "anchor_name": anchor_name,
        "anchor_all_mrr": anc_sm["ALL"]["mrr"],
        "anchor_all_mrr_exact": anc_sm["ALL"]["mrr_exact"],
        "anchor_trap_mrr": anc_sm["TRAP"]["mrr"],
        "w0plus_invariance_proofs": invariance_proofs,
        "canonical_log_prob_z22_oof": {
            "oof_all_mrr": canon_z22["oof_all_mrr"],
            "oof_all_mrr_exact": canon_z22["oof_all_mrr_exact"],
            "oof_trap_mrr": canon_z22["oof_trap_mrr"],
            "oof_new_category_mrr": canon_z22["oof_new_category_mrr"],
            "delta_all_mrr_exact": canon_z22["delta_vs_anchor_all_mrr_exact"],
            "fold_weights": canon_z22["fold_weights"],
            "paired_vs_anchor": canon_z22["paired_vs_anchor"],
        },
        "nested_5fold_oof": {
            "oof_all_mrr": nested_sm["ALL"]["mrr"],
            "oof_all_mrr_exact": nested_sm["ALL"]["mrr_exact"],
            "oof_trap_mrr": nested_sm["TRAP"]["mrr"],
            "oof_new_category_mrr": nested_sm["new_category"]["mrr"],
            "delta_all_mrr_exact": round(float(nested_sm["ALL"]["mrr_exact"]) - float(anc_sm["ALL"]["mrr_exact"]), 6),
            "fold_choices": nested_choices,
            "paired_vs_anchor": nested_diff,
            "oof_slices": nested_sm,
        },
        "best_fixed_family_5fold_oof": {
            "family": best_fam_name,
            "oof_all_mrr": family_results[best_fam_name]["oof_all_mrr"],
            "oof_all_mrr_exact": best_fam_mrr_exact,
            "oof_trap_mrr": family_results[best_fam_name]["oof_trap_mrr"],
            "delta_all_mrr_exact": family_results[best_fam_name]["delta_vs_anchor_all_mrr_exact"],
        },
        "families": family_results,
        "oof_flat_scores": nested_oof_flat.astype(np.float32),
        "oof_records": nested_recs,
    }
