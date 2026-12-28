"""CatBoost YetiRank (listwise GBDT) baseline on exact 37-dimensional causal features.

Enforces:
- Deterministic `session_id` ascending sort before building `catboost.Pool(X, y, group_id=...)`
  and exact inverse-permutation score restoration back to canonical row ordering.
- Explicit check of CatBoost GPU YetiRank 1024-candidates-per-query group-size limit.
- Strict hyperparameter & iteration checkpoint selection on `dev5000` (`depth in {6, 8}`,
  `ntree_end in {500, 1000, 1500, 2000, 2500}`) with zero test peeking.
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from whh.baselines.tabular.features import get_row_x37
from whh.baselines.tabular.metrics import evaluate_scores_on_rows

# CatBoost CUDA YetiRank kernel enforces max query size <= 1023 (querywise_targets_impl.h:319)
CATBOOST_GPU_MAX_GROUP_SIZE = 1023


def build_sorted_catboost_matrix(
    rows: list[dict[str, Any]],
    is_train: bool = False,
    max_group_size: int = CATBOOST_GPU_MAX_GROUP_SIZE,
) -> dict[str, Any]:
    """Sort sessions strictly by `sid` ascending for CatBoost Pool and record exact inverse mapping."""
    if not rows:
        raise ValueError("rows must be non-empty")
    n_sessions = len(rows)
    perm = sorted(range(n_sessions), key=lambda idx: int(rows[idx]["sid"]))
    inv_perm = [0] * n_sessions
    for sorted_pos, orig_idx in enumerate(perm):
        inv_perm[orig_idx] = sorted_pos

    sorted_sids = [int(rows[idx]["sid"]) for idx in perm]
    if len(set(sorted_sids)) != n_sessions:
        raise ValueError("Duplicate session_id found in rows; CatBoost group_id requires unique session_id per session")
    if any(sorted_sids[i] >= sorted_sids[i + 1] for i in range(n_sessions - 1)):
        raise AssertionError("sorted_sids is not strictly increasing!")

    orig_lengths = [int(get_row_x37(r).shape[0]) for r in rows]
    max_orig_group = max(orig_lengths)

    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    gid_chunks: list[np.ndarray] = []
    group_lengths_sorted: list[int] = []
    n_truncated_train_groups = 0

    for orig_idx in perm:
        r = rows[orig_idx]
        sid = int(r["sid"])
        x = np.asarray(get_row_x37(r), dtype=np.float32)
        n_c = x.shape[0]
        g_idx = int(r["gold_idx"])

        if is_train and n_c > max_group_size:
            # Preserve gold candidate + top-(max_group_size - 1) candidates by base_prior in original shuffled order
            bp = np.asarray(r["base_prior"], dtype=np.float32)
            other_idx = [i for i in range(n_c) if i != g_idx]
            other_idx.sort(key=lambda i: float(-bp[i]))
            keep = sorted([g_idx] + other_idx[: max_group_size - 1])
            new_gold = keep.index(g_idx)
            x = x[keep]
            n_c = x.shape[0]
            g_idx = new_gold
            n_truncated_train_groups += 1
        elif (not is_train) and n_c > max_group_size:
            # Note: for eval inference we score X directly without group_id limit if > 1024,
            # while tracking whether Pool(group_id=...) can be passed as eval_set during GPU fit.
            pass

        y = np.zeros(n_c, dtype=np.float32)
        y[g_idx] = 1.0
        gid = np.full(n_c, sid, dtype=np.int64)

        x_chunks.append(x)
        y_chunks.append(y)
        gid_chunks.append(gid)
        group_lengths_sorted.append(n_c)

    x_mat = np.vstack(x_chunks).astype(np.float32, copy=False)
    y_vec = np.concatenate(y_chunks).astype(np.float32, copy=False)
    gid_vec = np.concatenate(gid_chunks).astype(np.int64, copy=False)

    if gid_vec.size > 1 and not bool(np.all(np.diff(gid_vec) >= 0)):
        raise AssertionError("group_id array is not monotonically non-decreasing!")

    return dict(
        X=x_mat,
        y=y_vec,
        group_id=gid_vec,
        perm=perm,
        inv_perm=inv_perm,
        group_lengths_sorted=np.asarray(group_lengths_sorted, dtype=np.int64),
        max_orig_group_size=int(max_orig_group),
        max_used_group_size=int(max(group_lengths_sorted)),
        n_truncated_train_groups=int(n_truncated_train_groups),
        n_sessions=n_sessions,
    )


def restore_session_scores(
    flat_preds_sorted: np.ndarray,
    group_lengths_sorted: np.ndarray,
    perm: list[int],
) -> list[np.ndarray]:
    """Slice sorted flat predictions and restore exact original session ordering."""
    total_expected = int(group_lengths_sorted.sum())
    if flat_preds_sorted.shape[0] != total_expected:
        raise ValueError(f"Prediction length {flat_preds_sorted.shape[0]} != expected {total_expected}")
    split_pts = np.cumsum(group_lengths_sorted[:-1])
    sorted_arrays = np.split(np.asarray(flat_preds_sorted, dtype=np.float32), split_pts)
    restored: list[np.ndarray | None] = [None] * len(perm)
    for sorted_pos, orig_idx in enumerate(perm):
        restored[orig_idx] = sorted_arrays[sorted_pos]
    return [arr for arr in restored if arr is not None]


def train_and_eval_catboost_yetirank_grid(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    seed: int,
    depths: tuple[int, ...] = (6, 8),
    iterations: int = 2500,
    eval_checkpoints: tuple[int, ...] = (500, 1000, 1500, 2000, 2500),
    learning_rate: float = 0.05,
    task_type: str = "GPU",
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train CatBoost YetiRank across `depths`, evaluate checkpoints on `dev5000`, and cache scores."""
    from catboost import CatBoostRanker, Pool

    random_seed = 8600 + int(seed)
    t_prep = time.time()
    tr_mat = build_sorted_catboost_matrix(train_rows, is_train=True)
    dv_mat = build_sorted_catboost_matrix(dev_rows, is_train=False)
    te_mat = build_sorted_catboost_matrix(test_rows, is_train=False)

    log_fn(
        f"[CatBoost s{seed}] Matrices built in {time.time() - t_prep:.1f}s | "
        f"max_group_size: train={tr_mat['max_orig_group_size']} (used={tr_mat['max_used_group_size']}, "
        f"trunc={tr_mat['n_truncated_train_groups']}), "
        f"dev5000={dv_mat['max_orig_group_size']}, test_19790={te_mat['max_orig_group_size']}"
    )
    assert tr_mat["max_used_group_size"] <= CATBOOST_GPU_MAX_GROUP_SIZE

    train_pool = Pool(data=tr_mat["X"], label=tr_mat["y"], group_id=tr_mat["group_id"])
    # Feature-only pools for fast multi-checkpoint tree scoring via ntree_end (no CPU PFound sync overhead during GPU fit)
    dev_X_pool = Pool(data=dv_mat["X"])
    test_X_pool = Pool(data=te_mat["X"])

    valid_ckpts = tuple(sorted({min(iterations, int(c)) for c in eval_checkpoints if int(c) > 0}))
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

        ranker = CatBoostRanker(**cb_params)
        ranker.fit(train_pool)
        fit_sec = round(time.time() - t0, 2)

        ckpt_curve: list[dict[str, Any]] = []
        best_ntree = valid_ckpts[-1]
        best_dev_mrr = -1.0
        best_dev_summary: dict[str, Any] | None = None
        best_dev_scores: list[np.ndarray] | None = None

        for nt in valid_ckpts:
            raw_dv = ranker.predict(dev_X_pool, ntree_end=nt)
            dv_scores = restore_session_scores(raw_dv, dv_mat["group_lengths_sorted"], dv_mat["perm"])
            dv_sum, _, n_ties = evaluate_scores_on_rows(dev_rows, dv_scores, compute_ci=False)
            mrr_v = float(dv_sum["ALL"]["mrr"])
            ckpt_curve.append(
                dict(
                    ntree_end=int(nt),
                    dev5000_all_mrr=mrr_v,
                    dev5000_all_ndcg10=float(dv_sum["ALL"]["ndcg10"]),
                    dev5000_trap_mrr=float(dv_sum["TRAP"]["mrr"]),
                    dev5000_ties=int(n_ties),
                )
            )
            log_fn(
                f"  [CatBoost YetiRank depth={depth} s{seed}] ntree={nt:4d}: "
                f"dev5000_ALL={mrr_v:.4f} NDCG10={dv_sum['ALL']['ndcg10']:.4f} "
                f"TRAP={dv_sum['TRAP']['mrr']:.4f} ties={n_ties}"
            )
            if mrr_v > best_dev_mrr:
                best_dev_mrr = mrr_v
                best_ntree = int(nt)
                best_dev_summary = dv_sum
                best_dev_scores = dv_scores

        assert best_dev_scores is not None and best_dev_summary is not None
        # Score test_19790 ONLY at the dev5000-selected best_ntree checkpoint for this depth
        raw_te = ranker.predict(test_X_pool, ntree_end=best_ntree)
        best_test_scores = restore_session_scores(raw_te, te_mat["group_lengths_sorted"], te_mat["perm"])

        try:
            feat_imp = [
                round(float(v), 5)
                for v in ranker.get_feature_importance(type="PredictionValuesChange")
            ]
        except Exception:
            feat_imp = []
        results_by_depth[int(depth)] = dict(
            depth=int(depth),
            random_seed_used=random_seed,
            iterations_trained=iterations,
            learning_rate=learning_rate,
            best_ntree_on_dev5000=best_ntree,
            best_dev5000_mrr=best_dev_mrr,
            best_dev5000_summary=best_dev_summary,
            checkpoint_curve=ckpt_curve,
            dev_scores=best_dev_scores,
            test_scores=best_test_scores,
            feature_importance=feat_imp,
            fit_wall_sec=fit_sec,
        )
        del ranker

    audit = dict(
        catboost_gpu_limit=CATBOOST_GPU_MAX_GROUP_SIZE,
        train_max_orig=tr_mat["max_orig_group_size"],
        train_max_used=tr_mat["max_used_group_size"],
        train_truncated_sessions=tr_mat["n_truncated_train_groups"],
        dev5000_max=dv_mat["max_orig_group_size"],
        test_19790_max=te_mat["max_orig_group_size"],
    )
    del train_pool, dev_X_pool, test_X_pool, tr_mat, dv_mat, te_mat

    return dict(
        seed=int(seed),
        random_seed_used=random_seed,
        group_size_audit=audit,
        by_depth=results_by_depth,
    )
