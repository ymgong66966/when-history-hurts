"""CatBoost YetiRank (listwise GBDT) baseline on the exact 660d V12 feature matrix.

Memory-safe CSR implementation:
- Pre-allocates a single contiguous float32 sorted matrix (`<= 10.97 GiB`) without `np.vstack` double-buffering.
- Enforces deterministic ascending `session_id` ordering for `catboost.Pool(..., group_id=...)`
  and exact inverse-permutation restoration to canonical `dev5000` candidate order.
- Frees temporary numpy buffers immediately after `catboost.Pool` quantization before GPU fitting.
- Evaluates `depth in {6, 8}` across `ntree_end in {500, 1000, 1500, 2000, 2500, 3000}` strictly on `dev5000`.
"""
from __future__ import annotations

import gc
import os
import time
from typing import Any, Callable

import numpy as np

from whh.baselines.parity.feature_matrix import FEATURE_BLOCK_SLICES, V12ParitySplit
from whh.baselines.parity.metrics_eval import cgroup_mem_gb, evaluate_flat_scores_on_split

# CatBoost CUDA YetiRank kernel enforces max query size <= 1023 (querywise_targets_impl.h:319)
CATBOOST_GPU_MAX_GROUP_SIZE = 1023


def build_sorted_catboost_csr_matrix(
    split: V12ParitySplit,
    is_train: bool = False,
    max_group_size: int = CATBOOST_GPU_MAX_GROUP_SIZE,
) -> dict[str, Any]:
    """Sort sessions strictly by `session_id` ascending into a single pre-allocated buffer."""
    n_sessions = len(split)
    if n_sessions == 0:
        raise ValueError("split must be non-empty")

    sids = split.session_ids
    perm = sorted(range(n_sessions), key=lambda idx: int(sids[idx]))
    inv_perm = [0] * n_sessions
    for sorted_pos, orig_idx in enumerate(perm):
        inv_perm[orig_idx] = sorted_pos

    sorted_sids = [int(sids[idx]) for idx in perm]
    if len(set(sorted_sids)) != n_sessions:
        raise ValueError("Duplicate session_id detected; CatBoost group_id requires unique session_id")
    if any(sorted_sids[i] >= sorted_sids[i + 1] for i in range(n_sessions - 1)):
        raise AssertionError("sorted_sids is not strictly increasing!")

    counts = split.cand_counts
    max_orig_group = int(counts.max())
    d_feat = int(split.X.shape[1])

    if is_train:
        used_lengths = np.minimum(counts[perm], max_group_size).astype(np.int64)
    else:
        used_lengths = counts[perm].astype(np.int64)
    total_used = int(used_lengths.sum())

    x_mat = np.empty((total_used, d_feat), dtype=np.float32)
    y_vec = np.zeros(total_used, dtype=np.float32)
    gid_vec = np.empty(total_used, dtype=np.int64)

    indptr = split.cand_indptr
    golds = split.gold_idx
    bp_all = split.cand_bp
    X_src = split.X

    n_truncated_train_groups = 0
    cursor = 0
    for sorted_pos, orig_idx in enumerate(perm):
        sid = int(sids[orig_idx])
        cs = int(indptr[orig_idx])
        ce = int(indptr[orig_idx + 1])
        n_c = ce - cs
        g_idx = int(golds[orig_idx])

        if is_train and n_c > max_group_size:
            bp = bp_all[cs:ce]
            other_idx = [i for i in range(n_c) if i != g_idx]
            other_idx.sort(key=lambda i: float(-bp[i]))
            keep = sorted([g_idx] + other_idx[: max_group_size - 1])
            new_gold = keep.index(g_idx)
            used_n = len(keep)
            x_mat[cursor : cursor + used_n] = X_src[cs:ce][keep]
            y_vec[cursor + new_gold] = 1.0
            gid_vec[cursor : cursor + used_n] = sid
            cursor += used_n
            n_truncated_train_groups += 1
        else:
            x_mat[cursor : cursor + n_c] = X_src[cs:ce]
            y_vec[cursor + g_idx] = 1.0
            gid_vec[cursor : cursor + n_c] = sid
            cursor += n_c

    if cursor != total_used:
        raise AssertionError(f"Cursor {cursor} != total_used {total_used}")
    if gid_vec.size > 1 and not bool(np.all(np.diff(gid_vec) >= 0)):
        raise AssertionError("group_id array is not monotonically non-decreasing!")

    return dict(
        X=x_mat,
        y=y_vec,
        group_id=gid_vec,
        perm=perm,
        inv_perm=inv_perm,
        group_lengths_sorted=used_lengths,
        max_orig_group_size=max_orig_group,
        max_used_group_size=int(used_lengths.max()),
        n_truncated_train_groups=int(n_truncated_train_groups),
        n_sessions=n_sessions,
    )


def restore_flat_scores_to_csr(
    flat_preds_sorted: np.ndarray,
    group_lengths_sorted: np.ndarray,
    perm: list[int],
    orig_cand_indptr: np.ndarray,
) -> np.ndarray:
    """Restore sorted flat CatBoost predictions directly into canonical CSR flat candidate order."""
    total_expected = int(group_lengths_sorted.sum())
    preds = np.asarray(flat_preds_sorted, dtype=np.float32)
    if preds.shape != (total_expected,):
        raise ValueError(f"Prediction shape {preds.shape} != expected ({total_expected},)")
    if int(orig_cand_indptr[-1]) != total_expected:
        raise ValueError(f"orig_cand_indptr[-1]={orig_cand_indptr[-1]} != {total_expected}")

    out = np.empty(total_expected, dtype=np.float32)
    sorted_offsets = np.zeros(len(perm) + 1, dtype=np.int64)
    np.cumsum(group_lengths_sorted, out=sorted_offsets[1:])

    for sorted_pos, orig_idx in enumerate(perm):
        ss, se = int(sorted_offsets[sorted_pos]), int(sorted_offsets[sorted_pos + 1])
        oc_s, oc_e = int(orig_cand_indptr[orig_idx]), int(orig_cand_indptr[orig_idx + 1])
        if (se - ss) != (oc_e - oc_s):
            raise AssertionError(f"Group length mismatch at orig_idx={orig_idx}: {se - ss} vs {oc_e - oc_s}")
        out[oc_s:oc_e] = preds[ss:se]
    return out


def summarize_block_feature_importance(feat_imp: list[float]) -> dict[str, float]:
    if len(feat_imp) == 0:
        return {}
    arr = np.asarray(feat_imp, dtype=np.float64)
    tot = max(float(arr.sum()), 1e-12)
    out: dict[str, float] = {}
    for b_name, s_c, e_c in FEATURE_BLOCK_SLICES:
        out[b_name] = round(float(arr[s_c:e_c].sum() / tot * 100.0), 3)
    return out


def train_and_eval_catboost_v12_parity(
    train_split: V12ParitySplit,
    dev_split: V12ParitySplit,
    seed: int,
    depths: tuple[int, ...] = (6, 8),
    iterations: int = 3000,
    eval_checkpoints: tuple[int, ...] = (500, 1000, 1500, 2000, 2500, 3000),
    learning_rate: float = 0.05,
    task_type: str = "GPU",
    save_model_dir: str | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train CatBoost YetiRank across `depths` and evaluate checkpoint grid strictly on `dev5000`."""
    from catboost import CatBoostRanker, Pool

    random_seed = 8600 + int(seed)
    t_prep = time.time()
    tr_mat = build_sorted_catboost_csr_matrix(train_split, is_train=True)
    dv_mat = build_sorted_catboost_csr_matrix(dev_split, is_train=False)

    audit = dict(
        catboost_gpu_limit=CATBOOST_GPU_MAX_GROUP_SIZE,
        train_max_orig=tr_mat["max_orig_group_size"],
        train_max_used=tr_mat["max_used_group_size"],
        train_truncated_sessions=tr_mat["n_truncated_train_groups"],
        dev5000_max=dv_mat["max_orig_group_size"],
    )
    assert tr_mat["max_used_group_size"] <= CATBOOST_GPU_MAX_GROUP_SIZE

    log_fn(
        f"[CatBoost-660d s{seed}] Sorted matrices built in {time.time() - t_prep:.1f}s "
        f"(mem={cgroup_mem_gb()}GiB) | quantizing Pool..."
    )
    t_pool = time.time()
    train_pool = Pool(data=tr_mat["X"], label=tr_mat["y"], group_id=tr_mat["group_id"])
    # Free the 11 GiB temporary sorted numpy array immediately after Pool quantization!
    del tr_mat
    gc.collect()

    dev_X_pool = Pool(data=dv_mat["X"])
    dv_perm = dv_mat["perm"]
    dv_glens = dv_mat["group_lengths_sorted"]
    del dv_mat
    gc.collect()
    log_fn(f"[CatBoost-660d s{seed}] Pool quantized & temp buffers freed in {time.time() - t_pool:.1f}s (mem={cgroup_mem_gb()}GiB)")

    valid_ckpts = tuple(sorted({min(iterations, int(c)) for c in eval_checkpoints if int(c) > 0} | {iterations}))
    results_by_depth: dict[int, dict[str, Any]] = {}

    for depth in depths:
        t0 = time.time()
        loss_fn = "YetiRank:hints=skip_train~true" if task_type == "GPU" else "YetiRank"
        cb_params: dict[str, Any] = dict(
            loss_function=loss_fn,
            iterations=iterations,
            learning_rate=learning_rate,
            depth=int(depth),
            random_seed=random_seed,
            task_type=task_type,
            use_best_model=False,
            verbose=500,
        )
        if task_type == "GPU":
            cb_params["metric_period"] = max(1, min(500, iterations))

        log_fn(f"[CatBoost-660d s{seed}] Fitting depth={depth}, iterations={iterations}, lr={learning_rate} ({task_type})...")
        ranker = CatBoostRanker(**cb_params)
        ranker.fit(train_pool)
        fit_sec = round(time.time() - t0, 2)

        ckpt_curve: list[dict[str, Any]] = []
        best_ntree = valid_ckpts[-1]
        best_dev_mrr_exact = -1.0
        best_dev_summary: dict[str, Any] | None = None
        best_dev_flat_scores: np.ndarray | None = None
        best_tie_info: dict[str, Any] | None = None

        for nt in valid_ckpts:
            raw_dv = ranker.predict(dev_X_pool, ntree_end=nt)
            dv_flat = restore_flat_scores_to_csr(raw_dv, dv_glens, dv_perm, dev_split.cand_indptr)
            dv_sum, _, tie_info = evaluate_flat_scores_on_split(
                session_ids=dev_split.session_ids,
                user_keys=dev_split.user_keys,
                cls_list=dev_split.cls_list,
                trap=dev_split.trap,
                cand_indptr=dev_split.cand_indptr,
                gold_idx=dev_split.gold_idx,
                mp_rk=dev_split.mp_rk,
                pb_rk=dev_split.pb_rk,
                flat_scores=dv_flat,
                compute_ci=False,
            )
            mrr_ex = float(dv_sum["ALL"]["mrr_exact"])
            ckpt_curve.append(
                dict(
                    ntree_end=int(nt),
                    dev5000_all_mrr=float(dv_sum["ALL"]["mrr"]),
                    dev5000_all_mrr_exact=mrr_ex,
                    dev5000_all_ndcg10=float(dv_sum["ALL"]["ndcg10"]),
                    dev5000_trap_mrr=float(dv_sum["TRAP"]["mrr"]),
                    dev5000_non_trap_mrr=float(dv_sum["NON_TRAP"]["mrr"]),
                    dev5000_ties=int(tie_info["n_ties"]),
                )
            )
            log_fn(
                f"  [CatBoost depth={depth} s{seed}] ntree={nt:4d}: "
                f"dev5000_ALL={dv_sum['ALL']['mrr']:.4f} ({mrr_ex:.6f}) "
                f"NDCG10={dv_sum['ALL']['ndcg10']:.4f} TRAP={dv_sum['TRAP']['mrr']:.4f} "
                f"NON_TRAP={dv_sum['NON_TRAP']['mrr']:.4f} ties={tie_info['n_ties']}"
            )
            if mrr_ex > best_dev_mrr_exact:
                best_dev_mrr_exact = mrr_ex
                best_ntree = int(nt)
                best_dev_summary = dv_sum
                best_dev_flat_scores = dv_flat
                best_tie_info = tie_info

        assert best_dev_flat_scores is not None and best_dev_summary is not None and best_tie_info is not None
        try:
            feat_imp = [
                round(float(v), 6)
                for v in ranker.get_feature_importance(type="PredictionValuesChange")
            ]
        except Exception:
            feat_imp = []

        saved_cbm_path: str | None = None
        if save_model_dir:
            os.makedirs(save_model_dir, exist_ok=True)
            saved_cbm_path = os.path.join(save_model_dir, f"catboost_d{int(depth)}_s{int(seed)}.cbm")
            ranker.save_model(saved_cbm_path)

        results_by_depth[int(depth)] = dict(
            depth=int(depth),
            random_seed_used=random_seed,
            iterations_trained=iterations,
            learning_rate=learning_rate,
            best_ntree_on_dev5000=best_ntree,
            best_dev5000_mrr=float(best_dev_summary["ALL"]["mrr"]),
            best_dev5000_mrr_exact=best_dev_mrr_exact,
            best_dev5000_summary=best_dev_summary,
            best_dev5000_tie_audit=best_tie_info,
            checkpoint_curve=ckpt_curve,
            dev_flat_scores=best_dev_flat_scores,
            block_importance_pct=summarize_block_feature_importance(feat_imp),
            feature_importance=feat_imp,
            saved_cbm_path=saved_cbm_path,
            fit_wall_sec=fit_sec,
        )
        del ranker
        gc.collect()

    del train_pool, dev_X_pool
    gc.collect()

    return dict(
        seed=int(seed),
        random_seed_used=random_seed,
        group_size_audit=audit,
        by_depth=results_by_depth,
    )
