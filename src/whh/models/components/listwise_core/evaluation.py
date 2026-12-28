"""Evaluation, batching, optimizer, and V99-T teacher scoring helpers for `V12ChampionMoE`."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .collator import V12ChampionGPUCollator
from .data import CleanCatalogBanks, CleanCSRSplit, CleanNormStats
from .metrics import build_records_from_flat_scores, summarize_dev5000_records
from .models import V12ChampionMoE, build_v12_config


def set_global_seed(seed: int) -> None:
    s = 10000 + int(seed) * 997
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def verify_global_softmax_outputs(out: dict[str, torch.Tensor], cand_valid: torch.Tensor, atol: float = 1e-4) -> None:
    probs = out["probs"]
    if not torch.all(torch.isfinite(probs)):
        raise AssertionError("Non-finite candidate probabilities in V12ChampionMoE output")
    if bool(torch.any(probs < -1e-7)):
        raise AssertionError(f"Negative probability detected: {float(probs.min().item())}")
    if bool((~cand_valid).any()) and float(probs[~cand_valid].abs().max().item()) > 1e-7:
        raise AssertionError("Non-zero probability on padded candidate slots")
    max_err = float((probs.sum(dim=-1) - 1.0).abs().max().item())
    if max_err > atol:
        raise AssertionError(f"Single-Global-Softmax probabilities do not sum to 1.0: max_err={max_err}")


def pack_sorted_indices_capped(
    sorted_indices: np.ndarray, counts: np.ndarray,
    max_batch_size: int = 256, max_tokens: int = 16_384, max_quad: int = 1_600_000,
) -> list[np.ndarray]:
    batches: list[np.ndarray] = []
    n, st = int(len(sorted_indices)), 0
    while st < n:
        en = st + 1
        while en < n and (en - st) < max_batch_size:
            cand_c = int(counts[sorted_indices[en]])
            b_len = en - st + 1
            if b_len * cand_c > max_tokens or b_len * cand_c * cand_c > max_quad:
                break
            en += 1
        batches.append(sorted_indices[st:en])
        st = en
    return batches


def make_unbiased_macro_batches(
    split: CleanCSRSplit, macro_batch_size: int, seed: int, micro_max_batch: int = 256,
) -> list[list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(split))
    counts = split.cand_counts
    macros: list[list[np.ndarray]] = []
    for st in range(0, len(split), macro_batch_size):
        m_idx = perm[st : st + macro_batch_size]
        m_sorted = m_idx[np.argsort(counts[m_idx], kind="mergesort")]
        macros.append(pack_sorted_indices_capped(m_sorted, counts=counts, max_batch_size=min(micro_max_batch, macro_batch_size)))
    return macros


def build_optimizer(
    model: V12ChampionMoE, lr: float = 1e-3, weight_decay: float = 1e-2, lr_trunk_mult: float = 1.0,
) -> torch.optim.AdamW:
    trunk_set = model.shared_trunk_parameter_names()
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {(True, True): [], (True, False): [], (False, True): [], (False, False): []}
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_tr = nm in trunk_set
        is_dec = not (p.ndim < 2 or nm.endswith(".bias") or "norm" in nm.lower())
        groups[(is_tr, is_dec)].append(p)
    param_groups = []
    for (is_tr, is_dec), ps in groups.items():
        if ps:
            g_lr = lr * (lr_trunk_mult if is_tr else 1.0)
            param_groups.append({"params": ps, "lr": g_lr, "peak_lr": g_lr, "is_trunk": is_tr, "weight_decay": weight_decay if is_dec else 0.0})
    return torch.optim.AdamW(param_groups)


@torch.inference_mode()
def score_split_uncapped(
    model: V12ChampionMoE, collator: V12ChampionGPUCollator, split: CleanCSRSplit, batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    n = len(split)
    order = np.argsort(split.cand_counts, kind="mergesort")
    flat_lp = np.empty(int(split.cand_indptr[-1]), dtype=np.float32)
    gate_p = np.empty(n, dtype=np.float32)
    mixed_arr = np.empty(n, dtype=np.bool_)
    for idx in pack_sorted_indices_capped(order, counts=split.cand_counts, max_batch_size=batch_size):
        batch = collator.collate(split, idx)
        out = model.forward_purchase(batch)
        verify_global_softmax_outputs(out, batch["cand_valid"], atol=1e-3)
        lp_np = out["finite_log_probs"].detach().cpu().numpy().astype(np.float32)
        gp_np = out["p_repeat_gate"].detach().cpu().numpy().astype(np.float32)
        mx_np = out["is_mixed"].detach().cpu().numpy().astype(np.bool_)
        for b_loc, row_i in enumerate(idx.tolist()):
            cs, ce = int(split.cand_indptr[row_i]), int(split.cand_indptr[row_i + 1])
            flat_lp[cs:ce] = lp_np[b_loc, : ce - cs]
            gate_p[row_i] = gp_np[b_loc]
            mixed_arr[row_i] = mx_np[b_loc]
    return flat_lp, gate_p, mixed_arr


def evaluate_locked_dev5000(
    model: V12ChampionMoE, collator: V12ChampionGPUCollator, dev_split: CleanCSRSplit,
    compute_ci: bool = False, verify_anchors: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], np.ndarray, np.ndarray]:
    flat_lp, gate_p, mixed_arr = score_split_uncapped(model, collator, dev_split)
    records = build_records_from_flat_scores(
        dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
        dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk,
        flat_scores=flat_lp, gate_probs=gate_p, is_mixed=mixed_arr, verify_log_prob_sum=True,
    )
    return summarize_dev5000_records(records, compute_ci=compute_ci, verify_anchors=verify_anchors), records, flat_lp, gate_p


def precompute_v99t_teacher_on_train(
    teacher_ckpt_path: str | Path, train_split: CleanCSRSplit, dev_split: CleanCSRSplit,
    banks: CleanCatalogBanks, norm: CleanNormStats, device: str, verify_anchors: bool = True, log_fn=print,
) -> float:
    t_cfg = build_v12_config("teacher_inline_jina_qwen3_8b")
    teacher = V12ChampionMoE(t_cfg).to(device)
    ckpt = torch.load(teacher_ckpt_path, map_location=device, weights_only=False)
    teacher.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt, strict=True)
    teacher.eval()
    t_collator = V12ChampionGPUCollator(
        banks=banks, norm=norm, use_w2v=t_cfg.use_w2v, use_e1=t_cfg.use_e1,
        use_jina=t_cfg.use_jina, use_jina_emb=t_cfg.use_jina_emb, device=device,
    )
    dv_sm, _, _, _ = evaluate_locked_dev5000(teacher, t_collator, dev_split, compute_ci=False, verify_anchors=verify_anchors)
    t_mrr = float(dv_sm["ALL"]["mrr"])
    tr_lp, tr_gp, _ = score_split_uncapped(teacher, t_collator, train_split)
    train_split.teacher_log_probs, train_split.teacher_gate_probs = tr_lp, tr_gp
    n_rep = int(train_split.is_repeat_sess.sum()) if train_split.is_repeat_sess is not None else 0
    log_fn(f"[V99-T] Frozen teacher verified on dev5000 MRR={t_mrr:.4f}; cached 138k priors (repeat_rows={n_rep:,})")
    del teacher, t_collator, ckpt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return t_mrr
