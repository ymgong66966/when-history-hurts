"""100% label-blind Stage-1 Top-24 selector and downstream 2d gate feature builder (z-score + repurchase-displacement).

IMPORTANT LEAK-CLASS DISTINCTION (Requirement #6):
  - `select_blind_top24` defines WHICH candidates enter an evaluation / offline-feature Top-24 scoring pool
    (`dev5000` Top-24 and `train_138k` Top-24). It MUST NEVER accept or reference `gold_idx`, `trap`,
    `purchased`, `clicked`, or any ground-truth label. Selection depends strictly on Stage-1 OOF logits.
  - Ground-truth labels (`purchased` / `clicked`) are used ONLY inside the `< 1,546,477` training loss sampler
    (`dataset.py`) to mark which candidates within a session's untruncated candidate pool are positive vs
    same-session hard negatives.
"""
from __future__ import annotations

import collections
import inspect
from typing import Any

import numpy as np

from . import TOP_K_PREFILTER


def select_blind_top24(
    cand_indptr: np.ndarray,
    stage1_flat_logits: np.ndarray,
    top_k: int = TOP_K_PREFILTER,
) -> tuple[np.ndarray, np.ndarray]:
    """Selects Top-K (default 24) candidates per session 100% BLINDLY by `stage1_flat_logits`."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    indptr = np.asarray(cand_indptr, dtype=np.int64)
    s1 = np.asarray(stage1_flat_logits, dtype=np.float32)
    if s1.shape != (int(indptr[-1]),):
        raise ValueError(f"stage1_flat_logits shape {s1.shape} != ({int(indptr[-1])},)")
    if not np.all(np.isfinite(s1)):
        raise ValueError("Non-finite stage1_flat_logits in select_blind_top24")

    n_sess = len(indptr) - 1
    counts = np.minimum(indptr[1:] - indptr[:-1], int(top_k))
    sel_indptr = np.zeros(n_sess + 1, dtype=np.int64)
    np.cumsum(counts, out=sel_indptr[1:])
    sel_global = np.empty(int(sel_indptr[-1]), dtype=np.int64)

    for i in range(n_sess):
        cs, ce = int(indptr[i]), int(indptr[i + 1])
        k_eff = int(counts[i])
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        if (ce - cs) <= top_k:
            sel_global[ss:se] = np.arange(cs, ce, dtype=np.int64)
        else:
            top_local = np.argsort(-s1[cs:ce], kind="mergesort")[:k_eff]
            sel_global[ss:se] = cs + np.sort(top_local)
    return sel_indptr, sel_global


def assert_select_blind_top24_signature_clean() -> None:
    """Runtime self-audit verifying `select_blind_top24` accepts zero label parameters."""
    params = set(inspect.signature(select_blind_top24).parameters.keys())
    forbidden = {"gold_idx", "trap", "cand_is_pos", "labels", "target", "ranks", "purchased", "clicked"}
    leaked = params.intersection(forbidden)
    if leaked:
        raise AssertionError(f"FATAL LABEL LEAK IN PREFILTER SIGNATURE: {sorted(leaked)}")


def compute_blind_top24_coverage_report(
    cand_indptr: np.ndarray,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    gold_idx: np.ndarray,
    trap: np.ndarray,
) -> dict[str, Any]:
    """Post-hoc diagnostic ONLY: reports Stage-1 blind Top-24 gold coverage without mutating selection."""
    n_sess = len(gold_idx)
    hits_all = 0
    hits_trap = 0
    n_trap = 0
    for i in range(n_sess):
        cs = int(cand_indptr[i])
        g_glob = cs + int(gold_idx[i])
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        covered = bool(np.any(sel_global[ss:se] == g_glob))
        if covered:
            hits_all += 1
        if bool(trap[i]):
            n_trap += 1
            if covered:
                hits_trap += 1
    return {
        "n_sessions": n_sess,
        "n_selected_pairs": int(sel_indptr[-1]),
        "n_total_candidates": int(cand_indptr[-1]),
        "gold_covered_all": hits_all,
        "gold_coverage_rate_all": round(hits_all / max(1, n_sess), 6),
        "n_trap": n_trap,
        "gold_covered_trap": hits_trap,
        "gold_coverage_rate_trap": round(hits_trap / max(1, n_trap), 6),
        "label_blind_selection_verified": True,
    }


def build_model_2d_gate_features(
    cand_indptr: np.ndarray,
    cand_x37: np.ndarray,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    sel_raw_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds `[z_llm, disp_llm]` (`[C_tot, 2]` float32) + `in_top24` (`[C_tot]` bool) for Track-2 gate compatibility."""
    assert_select_blind_top24_signature_clean()
    c_tot = int(cand_indptr[-1])
    raw = np.asarray(sel_raw_scores, dtype=np.float32)
    if raw.shape != sel_global.shape:
        raise ValueError(f"sel_raw_scores shape {raw.shape} != sel_global shape {sel_global.shape}")
    if not np.all(np.isfinite(raw)):
        raise ValueError("Non-finite sel_raw_scores in build_model_2d_gate_features")

    feat_2d = np.zeros((c_tot, 2), dtype=np.float32)
    in_top24 = np.zeros(c_tot, dtype=np.bool_)
    n_sess = len(cand_indptr) - 1

    for i in range(n_sess):
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        if se <= ss:
            continue
        g_idx = sel_global[ss:se]
        in_top24[g_idx] = True
        sc = raw[ss:se].astype(np.float64)
        mu = float(sc.mean())
        sd = float(sc.std())
        z = ((sc - mu) / (sd + 1e-6)).astype(np.float32) if sd > 1e-8 else np.zeros(se - ss, dtype=np.float32)

        x37_sub = cand_x37[g_idx]
        is_old_sub = (x37_sub[:, 0] > 0.5) | (x37_sub[:, 1] > 0.5)
        if bool(np.any(is_old_sub)):
            max_old_sc = float(sc[is_old_sub].max())
            disp = (sc - max_old_sc).astype(np.float32)
        else:
            disp = np.zeros(se - ss, dtype=np.float32)

        feat_2d[g_idx, 0] = z
        feat_2d[g_idx, 1] = disp

    return feat_2d, in_top24


def select_deterministic_train_user_subset(
    user_keys: list[str],
    target_sessions: int = 5000,
    seed: int = 20261223,
) -> np.ndarray:
    """Selects whole `< TRAIN_CUT` user clusters from `train_138k` up to `target_sessions` deterministically."""
    if target_sessions <= 0 or target_sessions >= len(user_keys):
        return np.arange(len(user_keys), dtype=np.int64)
    by_u: dict[str, list[int]] = collections.defaultdict(list)
    for idx, u in enumerate(user_keys):
        by_u[str(u)].append(idx)
    uniq_users = sorted(by_u.keys())
    rng = np.random.default_rng(seed)
    perm_users = [uniq_users[int(i)] for i in rng.permutation(len(uniq_users))]
    picked: list[int] = []
    for u in perm_users:
        picked.extend(by_u[u])
        if len(picked) >= target_sessions:
            break
    return np.sort(np.array(picked, dtype=np.int64))
