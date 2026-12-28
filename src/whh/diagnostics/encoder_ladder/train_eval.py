"""Single-seed trainer, 20-step micro-loop, locked dev5000 evaluator, and 3-seed aggregator for `jina_qwen3_ladder`."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .collator import LadderMoEGPUCollator
from .data_cache import CleanCatalogBanks, CleanCSRSplit, CleanNormStats, load_clean_shared_cache
from .losses import compute_trap_moe_loss
from .metrics import (
    aggregate_3seed_summaries,
    build_records_from_flat_scores,
    cgroup_mem_gb,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)
from .models import ARM_SPECS, LadderLogitSpaceMoE, build_model_config
from .paths import assert_strict_train_cut_w2v_manifest, format_cst_eta


def set_global_seed(seed: int) -> None:
    s = 10000 + int(seed) * 997
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def publish_artifact(local_path: str | Path, artifact_uri: str | None, check: bool = True) -> None:
    whh_config.publish_artifact(local_path, artifact_uri, check=check)


def verify_global_softmax_outputs(out: dict[str, torch.Tensor], cand_valid: torch.Tensor, atol: float = 1e-4) -> None:
    probs = out["probs"]
    if not torch.all(torch.isfinite(probs)):
        raise AssertionError("Non-finite candidate probabilities in LadderLogitSpaceMoE output")
    if bool(torch.any(probs < -1e-7)):
        raise AssertionError(f"Negative probability detected: {float(probs.min().item())}")
    if bool((~cand_valid).any()) and float(probs[~cand_valid].abs().max().item()) > 1e-7:
        raise AssertionError("Non-zero probability on padded candidate slots")
    max_err = float((probs.sum(dim=-1) - 1.0).abs().max().item())
    if max_err > atol:
        raise AssertionError(f"Single-Global-Softmax probabilities do not sum to 1.0: max_err={max_err}")


def pack_sorted_indices_capped(
    sorted_indices: np.ndarray,
    counts: np.ndarray,
    max_batch_size: int = 256,
    max_tokens: int = 16_384,
    max_quad: int = 1_600_000,
) -> list[np.ndarray]:
    batches: list[np.ndarray] = []
    n = int(len(sorted_indices))
    st = 0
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
    split: CleanCSRSplit,
    macro_batch_size: int,
    seed: int,
    micro_max_batch: int = 256,
) -> list[list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(split))
    counts = split.cand_counts
    macro_batches: list[list[np.ndarray]] = []
    for st in range(0, len(split), macro_batch_size):
        macro_idx = perm[st : st + macro_batch_size]
        macro_sorted = macro_idx[np.argsort(counts[macro_idx], kind="mergesort")]
        macro_batches.append(
            pack_sorted_indices_capped(macro_sorted, counts=counts, max_batch_size=min(micro_max_batch, macro_batch_size))
        )
    return macro_batches


def build_optimizer(model: LadderLogitSpaceMoE, lr: float = 1e-3, weight_decay: float = 1e-2) -> torch.optim.AdamW:
    decay_p: list[nn.Parameter] = []
    no_decay_p: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_p, "lr": lr, "peak_lr": lr, "weight_decay": weight_decay},
            {"params": no_decay_p, "lr": lr, "peak_lr": lr, "weight_decay": 0.0},
        ]
    )


@torch.inference_mode()
def score_split_uncapped(
    model: LadderLogitSpaceMoE,
    collator: LadderMoEGPUCollator,
    split: CleanCSRSplit,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scores every uncapped session in `split` and returns `(flat_log_probs, gate_probs, is_mixed)`."""
    model.eval()
    n = len(split)
    order = np.argsort(split.cand_counts, kind="mergesort")
    flat_lp = np.empty(int(split.cand_indptr[-1]), dtype=np.float32)
    gate_p = np.empty(n, dtype=np.float32)
    mixed_arr = np.empty(n, dtype=np.bool_)

    for idx in pack_sorted_indices_capped(order, counts=split.cand_counts, max_batch_size=batch_size):
        batch = collator.collate(split, idx, cf_aug_prob=0.0)
        out = model(batch)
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
    model: LadderLogitSpaceMoE, collator: LadderMoEGPUCollator, dev_split: CleanCSRSplit,
    batch_size: int = 256, compute_ci: bool = True, verify_anchors: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], np.ndarray, np.ndarray]:
    flat_lp, gate_p, mixed_arr = score_split_uncapped(model, collator, dev_split, batch_size=batch_size)
    records = build_records_from_flat_scores(
        session_ids=dev_split.session_ids, user_keys=dev_split.user_keys, cls_list=dev_split.cls_list,
        trap=dev_split.trap, cand_indptr=dev_split.cand_indptr, gold_idx=dev_split.gold_idx,
        mp_rk=dev_split.mp_rk, pb_rk=dev_split.pb_rk, flat_scores=flat_lp,
        gate_probs=gate_p, is_mixed=mixed_arr, verify_log_prob_sum=True,
    )
    return summarize_dev5000_records(records, compute_ci=compute_ci, verify_anchors=verify_anchors), records, flat_lp, gate_p


def run_single_arm_seed(
    arm: str, seed: int, train_split: CleanCSRSplit, dev_split: CleanCSRSplit,
    norm: CleanNormStats, banks: CleanCatalogBanks, cache_manifest: dict[str, Any],
    out_dir: str | Path, artifact_out_dir: str | None = None, epochs: int = 5, batch_size: int = 512,
    lr: float = 1e-3, max_steps: int | None = None, verify_anchors: bool = True,
    require_strict_w2v: bool = True, export_train_logp: bool = False,
    device: str | None = None, git_commit: str = "unknown",
) -> dict[str, Any]:
    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    live_log_path = out_p / "live.log"
    live_log_path.write_text("", encoding="utf-8")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    artifact_base = artifact_out_dir.rstrip("/") if artifact_out_dir else None

    def log(msg: str, push: bool = False) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(live_log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push and artifact_base:
            publish_artifact(live_log_path, f"{artifact_base}/live.log", check=False)

    set_global_seed(seed)
    cfg = build_model_config(
        arm=arm, vocab_sizes=banks.vocab_sizes, dense_emb_dim=banks.dense_emb_dim, id_feat_dim=train_split.id_feat_dim
    )
    if cfg.use_w2v and require_strict_w2v:
        assert_strict_train_cut_w2v_manifest(cache_manifest)

    model = LadderLogitSpaceMoE(cfg).to(device)
    collator = LadderMoEGPUCollator(
        banks=banks, norm=norm, use_id=cfg.use_id, use_w2v=cfg.use_w2v, dense_mode=cfg.dense_mode,
        use_e1=cfg.use_e1, use_jina=cfg.use_jina, use_jina_emb=cfg.use_jina_emb, device=device,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    epoch_macros = [
        make_unbiased_macro_batches(train_split, macro_batch_size=batch_size, seed=seed * 100 + ep)
        for ep in range(1, epochs + 1)
    ]
    total_steps = sum(len(b) for b in epoch_macros)
    planned_steps = min(max_steps, total_steps) if max_steps is not None else total_steps
    warmup_steps = min(80, max(4, planned_steps // 15))

    cfg_payload = {
        "arm": arm, "arm_description": ARM_SPECS[arm]["description"],
        "dense_tier": banks.dense_tier, "dense_emb_dim": banks.dense_emb_dim,
        "seed": seed, "product_key_used": False, "strict_train_cut_w2v_verified": True,
        "trainable_params": int(n_params), "epochs": epochs, "macro_batch_size": batch_size,
        "lr": lr, "max_steps": max_steps,
        "eval_split": "STRICTLY locked dev5000 ONLY (test_19790 & dev_holdout_15738 UNTOUCHED)",
        "git_commit": git_commit,
    }
    (out_p / "config.json").write_text(json.dumps(cfg_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(out_p / "config.json", f"{artifact_base}/config.json" if artifact_base else None)
    log(
        f"=== Starting [{arm} | tier={banks.dense_tier} | seed={seed}] params={n_params:,} "
        f"planned_steps={planned_steps} cgroup={cgroup_mem_gb()}GB ===",
        push=True,
    )

    optimizer = build_optimizer(model, lr=lr)
    cf_rng = np.random.default_rng(70007 + seed * 131)
    best_mrr_exact = -1.0
    best_summary: dict[str, Any] | None = None
    best_records: list[dict[str, Any]] | None = None
    best_lp: np.ndarray | None = None
    best_gp: np.ndarray | None = None
    eval_history: list[dict[str, Any]] = []

    global_step = 0
    t_tr0 = time.time()
    stop_early = False

    for ep in range(1, epochs + 1):
        model.train()
        macros = epoch_macros[ep - 1]
        mid_m = max(1, len(macros) // 2)
        for m_i, micro_chunks in enumerate(macros, start=1):
            if global_step < warmup_steps:
                mult = float(global_step + 1) / float(warmup_steps)
            else:
                prog = float(global_step - warmup_steps) / float(max(1, planned_steps - warmup_steps))
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["peak_lr"] * mult

            optimizer.zero_grad(set_to_none=True)
            macro_f = float(max(1, sum(len(mc) for mc in micro_chunks)))
            step_loss = 0.0
            for mc_i, mc_idx in enumerate(micro_chunks):
                batch = collator.collate(
                    train_split, mc_idx, cf_aug_prob=(cfg.cf_aug_prob if cfg.use_e2 else 0.0), cf_rng=cf_rng
                )
                out = model(batch)
                if global_step == 0 and mc_i == 0:
                    verify_global_softmax_outputs(out, batch["cand_valid"], atol=1e-4)
                loss_sc, st = compute_trap_moe_loss(
                    out, cand_valid=batch["cand_valid"], gold_idx=batch["gold_idx"],
                    is_trap=batch["trap"], cand_is_pos=batch["cand_is_pos"], is_cf_aug=batch["is_cf_aug"],
                    disp_weight=(cfg.disp_weight if cfg.use_e2 else 0.0), trap_margin=cfg.trap_margin,
                    prior_preserving_e2=cfg.prior_preserving_e2, macro_denom=macro_f,
                )
                loss_sc.backward()
                step_loss += st["loss"] * (float(len(mc_idx)) / macro_f)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            global_step += 1

            hit_max = max_steps is not None and global_step >= max_steps
            if m_i == mid_m or m_i == len(macros) or hit_max:
                el = max(1e-6, time.time() - t_tr0)
                rem_s = (planned_steps - global_step) * (el / max(1, global_step))
                sm, recs, lp_arr, gp_arr = evaluate_locked_dev5000(
                    model, collator, dev_split, compute_ci=False, verify_anchors=verify_anchors
                )
                tag = f"ep{ep}_step{global_step}"
                mrr_ex = float(sm["ALL"]["mrr_exact"])
                eval_history.append({"tag": tag, "step": global_step, "ALL": sm["ALL"], "TRAP": sm.get("TRAP", {})})
                is_best = mrr_ex > best_mrr_exact
                if is_best:
                    best_mrr_exact = mrr_ex
                    best_records, best_lp, best_gp = recs, lp_arr, gp_arr
                    torch.save({"state_dict": model.state_dict(), "cfg": cfg.__dict__, "step": global_step}, out_p / "best.pt")
                log(
                    f"[{tag}] loss={step_loss:.4f} dev5000 ALL={sm['ALL']['mrr']:.4f} ({mrr_ex:.6f}) "
                    f"TRAP={sm.get('TRAP', {}).get('mrr', 0.0):.4f} new_cat={sm.get('new_category', {}).get('mrr', 0.0):.4f} "
                    f"{'*BEST*' if is_best else ''} | ETA={format_cst_eta(rem_s)}",
                    push=True,
                )
                model.train()
            if hit_max:
                stop_early = True
                break
        if stop_early:
            break

    assert best_records is not None and best_lp is not None and best_gp is not None
    best_summary = summarize_dev5000_records(best_records, compute_ci=True, verify_anchors=verify_anchors)
    np.save(out_p / "dev5000_log_probs.npy", best_lp)
    np.save(out_p / "dev5000_gate_probs.npy", best_gp)
    write_dev5000_ranks_parquet(best_records, str(out_p / "dev5000_ranks.parquet"), expected_sids=dev_split.session_ids.tolist())

    if export_train_logp:
        ckpt = torch.load(out_p / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        tr_lp, tr_gp, _ = score_split_uncapped(model, collator, train_split)
        np.save(out_p / "train_log_probs.npy", tr_lp)
        np.save(out_p / "train_gate_probs.npy", tr_gp)

    metrics_payload = {
        "arm": arm,
        "dense_tier": banks.dense_tier,
        "seed": seed,
        "best_mrr_exact": best_mrr_exact,
        "elapsed_sec": round(time.time() - t0, 2),
        "slices": best_summary,
        "eval_history": eval_history,
    }
    (out_p / "dev5000_metrics.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if artifact_base:
        for fn in ("best.pt", "dev5000_log_probs.npy", "dev5000_gate_probs.npy", "dev5000_ranks.parquet", "dev5000_metrics.json", "live.log"):
            if (out_p / fn).exists():
                publish_artifact(out_p / fn, f"{artifact_base}/{fn}")
        if export_train_logp:
            for fn in ("train_log_probs.npy", "train_gate_probs.npy"):
                publish_artifact(out_p / fn, f"{artifact_base}/{fn}")
    return metrics_payload


from .aggregate_3seed import aggregate_3seed_arm_dir
from whh import config as whh_config

__all__ = ["run_single_arm_seed", "aggregate_3seed_arm_dir", "verify_global_softmax_outputs"]
