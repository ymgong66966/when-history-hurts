"""End-to-end training, strict `dev5000` selection/backbone comparison, and single-shot locked `test`
evaluation driver for the fast-track 4-arm 3-seed comparison on Instacart `english_bench/build/v2`.

Modes:
  1. `smoke`             : 40-step real-data smoke test across all 4 arms (`no_hist`, `single_list`,
                           `separate_moe`, `logit_moe`), verifying probability simplex, loss decrease,
                           cold vs steady throughput, VRAM, cgroup RAM, and zero TRAP `is_old` leaks.
  2. `compare_backbones` : Head-to-head comparison of the 4 downloaded backbones (`rexbert_large`,
                           `gte_modernbert_base`, `jina_reranker_v35`, `zerank2_4b`, plus `all4_fused`)
                           strictly on locked `dev5000` (`0` `test` / `0` `dev_holdout`).
  3. `train_arm_dev`     : Trains 3 seeds (`0, 1, 2`) for one arm strictly on `train` (`202,167`),
                           selects best checkpoint per seed strictly on `dev5000` (`5,000`), and saves
                           `best_ckpt_s{0,1,2}.pt`, `dev5000_scores_3seed.npz`, `dev5000_ranks_*.parquet`,
                           and `dev5000_arm_summary.json` (zero `test` or `dev_holdout` rows loaded!).
  4. `lock_and_eval_test`: Freezes `dev5000_selection_lock.json` across all 4 arms x 3 seeds FIRST,
                           uploads it to S3, builds `test_37d.npz` (`24,873` sessions) via frozen
                           `stage0_global_stats.npz`, executes a single locked forward pass per seed,
                           and computes 1,000x user-clustered bootstrap 95% CIs (including paired CIs
                           vs `SIM`, `RepeatNet+Priors`, `DCN-v2`, `CatBoost YetiRank` when baseline
                           `ranks*.parquet` files are provided).
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn

from . import ARM_NAMES, ARTIFACT_PUB_ROOT, ARTIFACT_RUN_OUT
from .data import (
    EnrichedInstacartSplit,
    build_feature_manifest,
    compute_train_zscore_stats,
    load_enriched_split,
    load_offline_relevance_tables,
    load_w2v_128d_aligned,
    verify_stage0_meta_json,
)
from .metrics import (
    INSTACART_SLICES,
    compute_cross_model_paired_ci,
    compute_session_ranks_and_analytic_matrices,
    compute_trap_dose_response,
    ensemble_seed_scores,
    evaluate_instacart_split,
    per_session_metrics_from_ranks,
    summarize_3seed_mean_std,
    write_and_verify_ranks_parquet,
)
from .models import (
    FastTrackModelConfig,
    InstacartV2FastTrackModel,
    compute_fasttrack_loss,
    verify_prob_simplex,
)
from .test_builder_37d import build_locked_test_37d_npz, verify_selection_lock_exists
from whh import config as whh_config

EXPECTED_V2_DEV5000_ANCHOR_MRRS: dict[str, float] = {
    "pop": 0.1624,
    "bm25": 0.1218,
    "mem_pop": 0.5207,
    "mem_cnt_pop": 0.5786,
}


def cgroup_mem_gib() -> float:
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        if os.path.exists(p):
            try:
                return round(int(Path(p).read_text(encoding="utf-8").strip()) / (1024.0 ** 3), 2)
            except Exception:
                pass
    return -1.0


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def artifact_upload_file(local_path: Path, artifact_uri: str) -> None:
    if not local_path.is_file() or local_path.stat().st_size <= 0:
        raise AssertionError(f"Refusing to upload missing/empty file to S3: {local_path}")
    whh_config.publish_artifact(str(local_path), artifact_uri, check=True)


class GPUSplitTensors:
    """Resident GPU tensors for ultra-fast zero-PCIe-bottleneck epoch training & evaluation."""

    def __init__(
        self,
        split: EnrichedInstacartSplit,
        mean_f: np.ndarray,
        std_f: np.ndarray,
        device: torch.device,
    ) -> None:
        self.split = split
        self.n_sessions = split.n_sessions
        self.device = device

        x_norm_np = ((split.x_raw - mean_f[None, None, :]) / std_f[None, None, :]).astype(np.float32)

        # Store float features in fp16 on GPU (~1.6 GB for 202k x 50 x 79) and cast per-batch to fp32!
        self.cands = torch.from_numpy(split.cands).to(device=device, dtype=torch.int32)
        self.qids = torch.from_numpy(split.qids).to(device=device, dtype=torch.int32)
        self.first_gold_idx = torch.from_numpy(split.first_gold_idx).to(device=device, dtype=torch.long)
        self.cand_bp = torch.from_numpy(split.base_prior).to(device=device, dtype=torch.float32)
        self.cand_rel_z = torch.from_numpy(split.rel_z_mat).to(device=device, dtype=torch.float32)
        self.cand_x_raw = torch.from_numpy(split.x_raw).to(device=device, dtype=torch.float16)
        self.cand_x_norm = torch.from_numpy(np.clip(x_norm_np, -12.0, 12.0)).to(device=device, dtype=torch.float16)
        self.hist_iks = torch.from_numpy(split.hist_iks).to(device=device, dtype=torch.int32)
        self.hist_meta = torch.from_numpy(split.hist_meta).to(device=device, dtype=torch.float16)

    def get_batch(self, idx_t: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        batch = {
            "cands": self.cands[idx_t],
            "qids": self.qids[idx_t],
            "cand_bp": self.cand_bp[idx_t],
            "cand_rel_z": self.cand_rel_z[idx_t],
            "cand_x_raw": self.cand_x_raw[idx_t].float(),
            "cand_x_norm": self.cand_x_norm[idx_t].float(),
            "hist_iks": self.hist_iks[idx_t],
            "hist_meta": self.hist_meta[idx_t].float(),
        }
        return batch, self.first_gold_idx[idx_t]


@torch.inference_mode()
def predict_split_scores(
    model: InstacartV2FastTrackModel,
    gpu_split: GPUSplitTensors,
    batch_size: int = 1024,
    check_simplex: bool = False,
) -> np.ndarray:
    model.eval()
    n = gpu_split.n_sessions
    out_scores = np.empty((n, gpu_split.split.n_cands), dtype=np.float32)
    use_bf16 = gpu_split.device.type == "cuda" and torch.cuda.is_bf16_supported()
    for st in range(0, n, batch_size):
        en = min(n, st + batch_size)
        idx_t = torch.arange(st, en, device=gpu_split.device, dtype=torch.long)
        batch, _ = gpu_split.get_batch(idx_t)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch)
        else:
            out = model(batch)
        if check_simplex:
            verify_prob_simplex({k: v.float() if v.is_floating_point() else v for k, v in out.items()})
        out_scores[st:en] = out["scores"].float().cpu().numpy()
    return out_scores


def verify_dev5000_anchors(dev_split: EnrichedInstacartSplit) -> dict[str, float]:
    got: dict[str, float] = {}
    for name, sc_mat in (
        ("pop", dev_split.pop_scores),
        ("bm25", dev_split.bm25_scores),
        ("mem_pop", dev_split.mem_pop_scores),
        ("mem_cnt_pop", dev_split.mem_cnt_pop_scores),
    ):
        ana = compute_session_ranks_and_analytic_matrices(
            dev_split.sids, dev_split.cands, dev_split.first_gold_idx, sc_mat
        )["analytic_mat"]
        mrr = round(float(ana[:, 0].mean()), 4)
        exp = EXPECTED_V2_DEV5000_ANCHOR_MRRS[name]
        if mrr != exp:
            raise AssertionError(f"dev5000 anchor {name} mismatch: got {mrr:.4f}, expected {exp:.4f}")
        got[name] = mrr
    return got


def load_stage0_and_dev_bundle(
    cache_37d_dir: Path,
    bench_v2_dir: Path,
    w2v_npz_path: Path,
    rel_dir: Path,
    backbones: Sequence[str],
    use_rexbert_hist_emb: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Loads & audits `train` + `dev5000` ONLY (`0` `dev_holdout`, `0` `test`)."""
    t0 = time.time()
    stage0_meta = verify_stage0_meta_json(cache_37d_dir / "stage0_meta.json")
    queries_sorted, rel_tables, rel_masks = load_offline_relevance_tables(rel_dir, backbones)

    w2v_bundle = load_w2v_128d_aligned(
        w2v_npz_path=w2v_npz_path,
        items_parquet_path=bench_v2_dir / "items.parquet",
        queries_sorted=queries_sorted,
    )

    rex_emb_p = rel_dir / "emb_rexbert_large_1024d_fp16.npz"
    rex_item_emb_fp16: np.ndarray | None = None
    if use_rexbert_hist_emb and ("rexbert_large" in backbones) and rex_emb_p.is_file():
        with np.load(str(rex_emb_p), allow_pickle=False) as rz:
            rex_item_emb_fp16 = rz["item_emb_fp16"].astype(np.float16)

    fnames, non_hist_mask = build_feature_manifest(
        backbones=backbones,
        has_rexbert_emb=(rex_item_emb_fp16 is not None),
    )

    print(
        f"[data] Building enriched train & dev5000 splits (feat_dim={len(fnames)}, "
        f"backbones={list(backbones)}, rex_hist_emb={rex_item_emb_fp16 is not None})...",
        flush=True,
    )
    train_split = load_enriched_split(
        split_name="train",
        split_37d_npz=cache_37d_dir / "train_37d.npz",
        sessions_parquet=bench_v2_dir / "sessions.parquet",
        user_events_parquet=bench_v2_dir / "user_events.parquet",
        queries_sorted=queries_sorted,
        w2v_bundle=w2v_bundle,
        backbones=backbones,
        rel_tables=rel_tables,
        rel_masks=rel_masks,
        rex_item_emb_fp16=rex_item_emb_fp16,
        device=device,
    )
    dev_split = load_enriched_split(
        split_name="dev5000",
        split_37d_npz=cache_37d_dir / "dev5000_37d.npz",
        sessions_parquet=bench_v2_dir / "sessions.parquet",
        user_events_parquet=bench_v2_dir / "user_events.parquet",
        queries_sorted=queries_sorted,
        w2v_bundle=w2v_bundle,
        backbones=backbones,
        rel_tables=rel_tables,
        rel_masks=rel_masks,
        rex_item_emb_fp16=rex_item_emb_fp16,
        device=device,
    )

    dev_anchors = verify_dev5000_anchors(dev_split)
    mean_f, std_f = compute_train_zscore_stats(train_split.x_raw)
    print(
        f"[data] Ready in {time.time()-t0:.1f}s: train={train_split.n_sessions:,} dev5000={dev_split.n_sessions:,} "
        f"anchors={dev_anchors} cgroup={cgroup_mem_gib()}GiB",
        flush=True,
    )
    return {
        "stage0_meta": stage0_meta,
        "queries_sorted": queries_sorted,
        "rel_tables": rel_tables,
        "rel_masks": rel_masks,
        "w2v_bundle": w2v_bundle,
        "rex_item_emb_fp16": rex_item_emb_fp16,
        "feature_names": fnames,
        "non_hist_mask": non_hist_mask,
        "train_split": train_split,
        "dev_split": dev_split,
        "train_mean": mean_f,
        "train_std": std_f,
        "dev5000_anchors": dev_anchors,
    }


def train_single_seed(
    arm: str,
    seed: int,
    bundle: dict[str, Any],
    gpu_train: GPUSplitTensors,
    gpu_dev: GPUSplitTensors,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    max_steps_per_epoch: int = 0,
    log_prefix: str = "",
) -> dict[str, Any]:
    """Trains one `(arm, seed)` strictly on `train` and selects the best checkpoint strictly on `dev5000`."""
    seed_val = 202612 + seed * 151
    set_deterministic_seed(seed_val)

    fnames = bundle["feature_names"]
    cfg = FastTrackModelConfig(
        arm=arm,
        in_features=len(fnames),
        n_rel_backbones=int(gpu_train.cand_rel_z.shape[-1]),
    )
    model = InstacartV2FastTrackModel(
        cfg=cfg,
        non_hist_mask_np=bundle["non_hist_mask"],
        item_w2v_norm_np=bundle["w2v_bundle"]["item_w2v_norm"],
        query_w2v_norm_np=bundle["w2v_bundle"]["query_w2v_norm"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_train = gpu_train.n_sessions
    steps_full = (n_train + batch_size - 1) // batch_size
    steps_per_epoch = min(steps_full, max_steps_per_epoch) if max_steps_per_epoch > 0 else steps_full
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(steps_per_epoch, max(10, total_steps // 12))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(max(1, warmup_steps))
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    dev_ref_mats = {
        "pop": compute_session_ranks_and_analytic_matrices(
            gpu_dev.split.sids, gpu_dev.split.cands, gpu_dev.split.first_gold_idx, gpu_dev.split.pop_scores
        )["analytic_mat"],
        "bm25": compute_session_ranks_and_analytic_matrices(
            gpu_dev.split.sids, gpu_dev.split.cands, gpu_dev.split.first_gold_idx, gpu_dev.split.bm25_scores
        )["analytic_mat"],
        "mem_pop": compute_session_ranks_and_analytic_matrices(
            gpu_dev.split.sids, gpu_dev.split.cands, gpu_dev.split.first_gold_idx, gpu_dev.split.mem_pop_scores
        )["analytic_mat"],
        "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(
            gpu_dev.split.sids, gpu_dev.split.cands, gpu_dev.split.first_gold_idx, gpu_dev.split.mem_cnt_pop_scores
        )["analytic_mat"],
    }

    global_step = 0
    step1_sec: float | None = None
    steady_start_t: float | None = None
    steady_sessions = 0

    best_dev_mrr = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_dev_scores: np.ndarray | None = None
    epoch_history: list[dict[str, Any]] = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed_val + ep * 1009)
        perm = torch.randperm(n_train, generator=gen).to(device)

        loss_sum = ce_sum = gate_sum = 0.0
        n_batches = 0

        for b_i in range(steps_per_epoch):
            st = b_i * batch_size
            en = min(n_train, st + batch_size)
            idx_t = perm[st:en]
            t_b0 = time.time()

            for pg in opt.param_groups:
                pg["lr"] = lr * _lr_mult(global_step)

            batch, gold_t = gpu_train.get_batch(idx_t)
            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(batch)
                out_f32 = {k: v.float() if v.is_floating_point() else v for k, v in out.items()}
            else:
                out_f32 = model(batch)

            if global_step == 0:
                verify_prob_simplex(out_f32)

            loss, lstats = compute_fasttrack_loss(model, out_f32, gold_t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if device.type == "cuda" and global_step < 2:
                torch.cuda.synchronize()
            if global_step == 0:
                step1_sec = round(time.time() - t_b0, 4)
                steady_start_t = time.time()
            else:
                steady_sessions += int(en - st)

            loss_sum += lstats["loss"]
            ce_sum += lstats["ce"]
            gate_sum += lstats["gate_bce"]
            n_batches += 1
            global_step += 1

        dev_scores = predict_split_scores(model, gpu_dev, batch_size=1024, check_simplex=(ep == 1))
        ev = evaluate_instacart_split(gpu_dev.split, dev_scores, compute_ci=False, reference_mats=dev_ref_mats)
        dev_all = float(ev["summary"]["ALL"]["mrr"])
        dev_trap = float(ev["summary"]["TRAP"]["mrr"])
        dev_rep = float(ev["summary"]["repurchase"]["mrr"])
        dev_exp = float(ev["summary"]["non_trap_explore"]["mrr"])

        ep_rec = {
            "epoch": ep,
            "train_loss": round(loss_sum / max(1, n_batches), 5),
            "train_ce": round(ce_sum / max(1, n_batches), 5),
            "train_gate_bce": round(gate_sum / max(1, n_batches), 5),
            "dev5000_all_mrr": round(dev_all, 4),
            "dev5000_trap_mrr": round(dev_trap, 4),
            "dev5000_repurchase_mrr": round(dev_rep, 4),
            "dev5000_non_trap_explore_mrr": round(dev_exp, 4),
            "epoch_sec": round(time.time() - ep_t0, 2),
        }
        epoch_history.append(ep_rec)

        improved = dev_all > best_dev_mrr
        if improved:
            best_dev_mrr = dev_all
            best_epoch = ep
            best_dev_scores = dev_scores.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 2) if device.type == "cuda" else 0.0
        print(
            f"{log_prefix}[{arm} s{seed} ep={ep:02d}/{epochs:02d}] "
            f"ce={ep_rec['train_ce']:.4f} gate={ep_rec['train_gate_bce']:.4f} | "
            f"dev5000 ALL={dev_all:.4f} TRAP={dev_trap:.4f} REP={dev_rep:.4f} EXP={dev_exp:.4f} "
            f"{'*BEST*' if improved else ''} ({ep_rec['epoch_sec']:.1f}s, vram={vram_gb}GiB, cgroup={cgroup_mem_gib()}GiB)",
            flush=True,
        )

    assert best_state is not None and best_dev_scores is not None
    steady_elapsed = max(1e-6, (time.time() - steady_start_t) if steady_start_t is not None else (time.time() - t_start))
    steady_rate = round(float(steady_sessions) / steady_elapsed, 1)

    return {
        "arm": arm,
        "seed": seed,
        "n_params": int(n_params),
        "best_epoch": best_epoch,
        "best_dev5000_mrr": round(best_dev_mrr, 4),
        "step1_cold_sec": step1_sec,
        "steady_sessions_per_sec": steady_rate,
        "wall_sec": round(time.time() - t_start, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 2) if device.type == "cuda" else 0.0,
        "cgroup_gib": cgroup_mem_gib(),
        "epoch_history": epoch_history,
        "best_state_dict": best_state,
        "best_dev5000_scores": best_dev_scores,
        "model_cfg": cfg,
    }


def run_smoke_mode(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    bundle = load_stage0_and_dev_bundle(
        cache_37d_dir=Path(args.cache_37d_dir),
        bench_v2_dir=Path(args.bench_v2_dir),
        w2v_npz_path=Path(args.w2v_npz),
        rel_dir=Path(args.rel_dir),
        backbones=args.backbones,
        use_rexbert_hist_emb=not args.no_rexbert_hist_emb,
        device=device,
    )
    gpu_train = GPUSplitTensors(bundle["train_split"], bundle["train_mean"], bundle["train_std"], device)
    gpu_dev = GPUSplitTensors(bundle["dev_split"], bundle["train_mean"], bundle["train_std"], device)

    smoke_arms: dict[str, Any] = {}
    for arm in ARM_NAMES:
        res = train_single_seed(
            arm=arm,
            seed=0,
            bundle=bundle,
            gpu_train=gpu_train,
            gpu_dev=gpu_dev,
            epochs=2,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
            max_steps_per_epoch=20,
            log_prefix="[SMOKE] ",
        )
        ep1_ce = res["epoch_history"][0]["train_ce"]
        ep2_ce = res["epoch_history"][-1]["train_ce"]
        if arm in ("no_hist", "single_list") and res["epoch_history"][-1]["train_gate_bce"] != 0.0:
            raise AssertionError(f"Expected 0.0 gate_bce for {arm}")
        if arm in ("separate_moe", "logit_moe") and res["epoch_history"][-1]["train_gate_bce"] <= 0.0:
            raise AssertionError(f"Expected positive gate_bce for {arm}")
        smoke_arms[arm] = {
            "n_params": res["n_params"],
            "ep1_ce": ep1_ce,
            "ep2_ce": ep2_ce,
            "loss_decreased": bool(ep2_ce < ep1_ce),
            "best_dev5000_mrr": res["best_dev5000_mrr"],
            "dev5000_trap_mrr": res["epoch_history"][-1]["dev5000_trap_mrr"],
            "step1_cold_sec": res["step1_cold_sec"],
            "steady_sessions_per_sec": res["steady_sessions_per_sec"],
            "peak_vram_gib": res["peak_vram_gib"],
            "cgroup_gib": res["cgroup_gib"],
        }

    report = {
        "mode": "smoke_40steps_all_4_arms",
        "backbones": list(args.backbones),
        "feat_dim": len(bundle["feature_names"]),
        "dev5000_anchors": bundle["dev5000_anchors"],
        "dev_holdout_touched": False,
        "test_touched": False,
        "arms": smoke_arms,
    }
    out_p = Path(args.out_dir) / "smoke_4arm_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.artifact_out_prefix:
        artifact_upload_file(out_p, f"{args.artifact_out_prefix.rstrip('/')}/smoke/smoke_4arm_report.json")
    print(json.dumps(report, indent=2), flush=True)
    return report


def run_compare_backbones_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Compares each individual offline backbone + `all4_fused` on `logit_moe` (`seed=0`, `dev5000` ONLY)."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    candidates_to_test: list[tuple[str, list[str], bool]] = []
    for bb in args.backbones:
        candidates_to_test.append((bb, [bb], bb == "rexbert_large"))
    if len(args.backbones) > 1:
        candidates_to_test.append(("all_fused", list(args.backbones), True))

    results: dict[str, Any] = {}
    for label, bbs, use_rex_h in candidates_to_test:
        bundle = load_stage0_and_dev_bundle(
            cache_37d_dir=Path(args.cache_37d_dir),
            bench_v2_dir=Path(args.bench_v2_dir),
            w2v_npz_path=Path(args.w2v_npz),
            rel_dir=Path(args.rel_dir),
            backbones=bbs,
            use_rexbert_hist_emb=use_rex_h,
            device=device,
        )
        gpu_train = GPUSplitTensors(bundle["train_split"], bundle["train_mean"], bundle["train_std"], device)
        gpu_dev = GPUSplitTensors(bundle["dev_split"], bundle["train_mean"], bundle["train_std"], device)

        res = train_single_seed(
            arm="logit_moe",
            seed=0,
            bundle=bundle,
            gpu_train=gpu_train,
            gpu_dev=gpu_dev,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
            log_prefix=f"[BB:{label}] ",
        )
        ev = evaluate_instacart_split(bundle["dev_split"], res["best_dev5000_scores"], compute_ci=True)
        results[label] = {
            "backbones": bbs,
            "use_rexbert_hist_emb": use_rex_h,
            "feat_dim": len(bundle["feature_names"]),
            "best_epoch": res["best_epoch"],
            "wall_sec": res["wall_sec"],
            "dev5000_ALL": ev["summary"]["ALL"],
            "dev5000_TRAP": ev["summary"]["TRAP"],
            "dev5000_non_trap_explore": ev["summary"]["non_trap_explore"],
            "dev5000_repurchase": ev["summary"]["repurchase"],
        }
        del gpu_train, gpu_dev, bundle
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    winner = max(results.keys(), key=lambda k: float(results[k]["dev5000_ALL"]["mrr"]))
    report = {
        "mode": "compare_backbones_dev5000_only",
        "epochs": args.epochs,
        "dev_holdout_touched": False,
        "test_touched": False,
        "selected_on_dev5000": winner,
        "selected_backbones": results[winner]["backbones"],
        "selected_use_rexbert_hist_emb": results[winner]["use_rexbert_hist_emb"],
        "comparisons": results,
    }
    out_p = Path(args.out_dir) / "backbone_comparison_dev5000.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.artifact_out_prefix:
        artifact_upload_file(out_p, f"{args.artifact_out_prefix.rstrip('/')}/offline_relevance/backbone_comparison_dev5000.json")
    print(json.dumps({"winner": winner, "summary": {k: {"ALL": v["dev5000_ALL"]["mrr"], "TRAP": v["dev5000_TRAP"]["mrr"], "sec": v["wall_sec"]} for k, v in results.items()}}, indent=2), flush=True)
    return report


def run_train_arm_dev_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Trains all requested seeds (default `0, 1, 2`) for `--arm` strictly on `train` + `dev5000`."""
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    arm = args.arm
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_stage0_and_dev_bundle(
        cache_37d_dir=Path(args.cache_37d_dir),
        bench_v2_dir=Path(args.bench_v2_dir),
        w2v_npz_path=Path(args.w2v_npz),
        rel_dir=Path(args.rel_dir),
        backbones=args.backbones,
        use_rexbert_hist_emb=not args.no_rexbert_hist_emb,
        device=device,
    )
    gpu_train = GPUSplitTensors(bundle["train_split"], bundle["train_mean"], bundle["train_std"], device)
    gpu_dev = GPUSplitTensors(bundle["dev_split"], bundle["train_mean"], bundle["train_std"], device)
    dev_split = bundle["dev_split"]

    per_seed_meta: dict[str, Any] = {}
    seed_dev_summaries: list[dict[str, dict[str, Any]]] = []
    scores_by_seed: list[np.ndarray] = []
    parquet_verifs: dict[str, Any] = {}

    for s in args.seeds:
        res = train_single_seed(
            arm=arm,
            seed=s,
            bundle=bundle,
            gpu_train=gpu_train,
            gpu_dev=gpu_dev,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
        )
        ckpt_path = out_dir / f"best_ckpt_s{s}.pt"
        torch.save(
            {
                "arm": arm,
                "seed": s,
                "best_epoch": res["best_epoch"],
                "best_dev5000_mrr": res["best_dev5000_mrr"],
                "backbones": list(args.backbones),
                "use_rexbert_hist_emb": bool(bundle["rex_item_emb_fp16"] is not None),
                "feature_names": bundle["feature_names"],
                "non_hist_mask": bundle["non_hist_mask"],
                "train_mean": bundle["train_mean"],
                "train_std": bundle["train_std"],
                "state_dict": res["best_state_dict"],
            },
            str(ckpt_path),
        )

        ev_s = evaluate_instacart_split(dev_split, res["best_dev5000_scores"], compute_ci=True)
        pq_s = write_and_verify_ranks_parquet(
            ev_s["records"],
            out_dir / f"dev5000_ranks_s{s}.parquet",
            expected_sids=dev_split.sids,
        )
        parquet_verifs[f"dev5000_ranks_s{s}.parquet"] = pq_s
        seed_dev_summaries.append(ev_s["summary"])
        scores_by_seed.append(res["best_dev5000_scores"])

        per_seed_meta[f"s{s}"] = {
            "seed": s,
            "n_params": res["n_params"],
            "best_epoch_on_dev5000": res["best_epoch"],
            "best_dev5000_all_mrr": res["best_dev5000_mrr"],
            "best_dev5000_trap_mrr": ev_s["summary"]["TRAP"]["mrr"],
            "step1_cold_sec": res["step1_cold_sec"],
            "steady_sessions_per_sec": res["steady_sessions_per_sec"],
            "wall_sec": res["wall_sec"],
            "peak_vram_gib": res["peak_vram_gib"],
            "epoch_history": res["epoch_history"],
            "dev5000_summary": ev_s["summary"],
        }

        if args.artifact_out_prefix:
            artifact_arm_dir = f"{args.artifact_out_prefix.rstrip('/')}/arms/{arm}"
            artifact_upload_file(ckpt_path, f"{artifact_arm_dir}/{ckpt_path.name}")
            artifact_upload_file(out_dir / f"dev5000_ranks_s{s}.parquet", f"{artifact_arm_dir}/dev5000_ranks_s{s}.parquet")

    ens_dev_scores = ensemble_seed_scores(scores_by_seed)
    ev_ens = evaluate_instacart_split(dev_split, ens_dev_scores, compute_ci=True)
    pq_ens = write_and_verify_ranks_parquet(
        ev_ens["records"],
        out_dir / "dev5000_ranks_ens3.parquet",
        expected_sids=dev_split.sids,
    )
    parquet_verifs["dev5000_ranks_ens3.parquet"] = pq_ens

    mean_std_3s = summarize_3seed_mean_std(seed_dev_summaries)
    trap_dr = compute_trap_dose_response(
        users=dev_split.users,
        traps=dev_split.traps,
        x37=dev_split.x37_view,
        rr_vec=ev_ens["materialized_mat"][:, 0],
    )

    scores_npz = out_dir / "dev5000_scores_3seed.npz"
    save_dict = {f"scores_s{s}": sc for s, sc in zip(args.seeds, scores_by_seed)}
    save_dict["scores_ens3"] = ens_dev_scores
    save_dict["sids"] = dev_split.sids
    np.savez_compressed(str(scores_npz), **save_dict)

    summary_obj = {
        "arm": arm,
        "git_commit_sha": args.git_sha,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "benchmark": "english_bench/build/v2",
        "rank_convention": "first_positive_rank",
        "backbones": list(args.backbones),
        "use_rexbert_hist_emb": bool(bundle["rex_item_emb_fp16"] is not None),
        "feat_dim": len(bundle["feature_names"]),
        "feature_names": bundle["feature_names"],
        "seeds": list(args.seeds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dev_holdout_touched": False,
        "test_touched": False,
        "banned_key_maps_loaded": False,
        "product_key_read": False,
        "dev5000_step0_anchors": bundle["dev5000_anchors"],
        "per_seed": per_seed_meta,
        "dev5000_mean_std_3seed": mean_std_3s,
        "dev5000_ens3": ev_ens["summary"],
        "dev5000_ens3_analytic_tie_metrics": ev_ens["analytic_tie_metrics"],
        "dev5000_trap_dose_response_log_new_over_old": trap_dr,
        "parquet_verifications": parquet_verifs,
        "total_wall_sec": round(time.time() - t0, 2),
    }
    summary_p = out_dir / "dev5000_arm_summary.json"
    summary_p.write_text(json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8")

    if args.artifact_out_prefix:
        artifact_arm_dir = f"{args.artifact_out_prefix.rstrip('/')}/arms/{arm}"
        artifact_upload_file(out_dir / "dev5000_ranks_ens3.parquet", f"{artifact_arm_dir}/dev5000_ranks_ens3.parquet")
        artifact_upload_file(scores_npz, f"{artifact_arm_dir}/{scores_npz.name}")
        artifact_upload_file(summary_p, f"{artifact_arm_dir}/{summary_p.name}")

    print(
        f"[DONE train_arm_dev {arm}] 3s_mean={mean_std_3s['ALL']['mrr_mean_pm_std']} "
        f"(TRAP {mean_std_3s['TRAP']['mrr_mean_pm_std']}) | "
        f"ens3={ev_ens['summary']['ALL']['mrr']:.4f} (TRAP {ev_ens['summary']['TRAP']['mrr']:.4f}) "
        f"in {summary_obj['total_wall_sec']}s",
        flush=True,
    )
    return summary_obj


def _load_external_ranks_parquet_mat(parquet_path: Path, expected_sids: np.ndarray) -> np.ndarray | None:
    if not parquet_path.is_file():
        return None
    schema_names = set(pq.read_schema(str(parquet_path)).names)
    rk_col = "first_positive_rank" if "first_positive_rank" in schema_names else "best_positive_rank"
    if rk_col not in schema_names:
        return None
    tbl = pq.read_table(str(parquet_path), columns=["session_id", rk_col])
    sids = tbl["session_id"].to_numpy().astype(np.int64)
    rks = tbl[rk_col].to_numpy().astype(np.int64)
    if not np.array_equal(sids, expected_sids):
        order = np.argsort(sids)
        sids = sids[order]
        rks = rks[order]
    if not np.array_equal(sids, expected_sids):
        return None
    return per_session_metrics_from_ranks(rks)


def run_lock_and_eval_test_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Freezes `dev5000_selection_lock.json` FIRST across all 4 arms x 3 seeds, uploads lock to S3,
    then builds `test_37d.npz` once and evaluates all 12 frozen checkpoints + 4 `ens3` ensembles.
    """
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    arms_root = Path(args.arms_root_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read ONLY dev5000 summaries and freeze selection lock BEFORE touching test!
    dev_arm_summaries: dict[str, Any] = {}
    locked_arms_spec: dict[str, Any] = {}
    ref_backbones: list[str] | None = None
    ref_use_rex: bool | None = None

    for arm in ARM_NAMES:
        p = arms_root / arm / "dev5000_arm_summary.json"
        if not p.is_file():
            raise FileNotFoundError(f"Cannot freeze dev5000 lock: missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("test_touched") is not False or d.get("dev_holdout_touched") is not False:
            raise PermissionError(f"Arm {arm} violated split quarantine prior to lock!")
        dev_arm_summaries[arm] = d
        bbs = list(d["backbones"])
        urex = bool(d["use_rexbert_hist_emb"])
        if ref_backbones is None:
            ref_backbones = bbs
            ref_use_rex = urex
        elif bbs != ref_backbones or urex != ref_use_rex:
            raise AssertionError(f"Inconsistent feature configuration across arms: {arm} has {bbs}/{urex}")

        locked_arms_spec[arm] = {
            "per_seed_best_epoch_on_dev5000": {
                k: int(v["best_epoch_on_dev5000"]) for k, v in d["per_seed"].items()
            },
            "per_seed_dev5000_all_mrr": {
                k: float(v["best_dev5000_all_mrr"]) for k, v in d["per_seed"].items()
            },
            "per_seed_dev5000_trap_mrr": {
                k: float(v["best_dev5000_trap_mrr"]) for k, v in d["per_seed"].items()
            },
            "dev5000_3seed_mean_pm_std_all_mrr": d["dev5000_mean_std_3seed"]["ALL"]["mrr_mean_pm_std"],
            "dev5000_3seed_mean_pm_std_trap_mrr": d["dev5000_mean_std_3seed"]["TRAP"]["mrr_mean_pm_std"],
            "dev5000_ens3_all_mrr": d["dev5000_ens3"]["ALL"]["mrr"],
            "dev5000_ens3_trap_mrr": d["dev5000_ens3"]["TRAP"]["mrr"],
        }

    assert ref_backbones is not None and ref_use_rex is not None
    lock_obj = {
        "benchmark": "english_bench/build/v2",
        "rank_convention": "first_positive_rank",
        "dev5000_selection_locked": True,
        "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit_sha": args.git_sha,
        "test_split_loaded_before_lock": False,
        "dev_holdout_touched": False,
        "backbones": ref_backbones,
        "use_rexbert_hist_emb": ref_use_rex,
        "seeds": list(args.seeds),
        "arms": locked_arms_spec,
    }
    lock_path = out_dir / "dev5000_selection_lock.json"
    lock_path.write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    if args.artifact_out_prefix:
        artifact_upload_file(lock_path, f"{args.artifact_out_prefix.rstrip('/')}/dev5000_selection_lock.json")

    verify_selection_lock_exists(lock_path)
    print(f"[LOCK] Frozen dev5000_selection_lock.json verified and persisted! Building locked test split...", flush=True)

    # 2. Build locked test_37d.npz from frozen stage0_global_stats.npz and enrich identically
    cache_37d_dir = Path(args.cache_37d_dir)
    bench_v2_dir = Path(args.bench_v2_dir)
    rel_dir = Path(args.rel_dir)

    test_37d_npz = build_locked_test_37d_npz(
        data_dir=bench_v2_dir,
        stage0_global_stats_npz=cache_37d_dir / "stage0_global_stats.npz",
        selection_lock_json=lock_path,
        out_test_npz=out_dir / "_locked_test_37d.npz",
        verify_anchors=True,
    )

    queries_sorted, rel_tables, rel_masks = load_offline_relevance_tables(rel_dir, ref_backbones)
    w2v_bundle = load_w2v_128d_aligned(
        w2v_npz_path=Path(args.w2v_npz),
        items_parquet_path=bench_v2_dir / "items.parquet",
        queries_sorted=queries_sorted,
    )
    rex_emb_p = rel_dir / "emb_rexbert_large_1024d_fp16.npz"
    rex_item_emb_fp16 = None
    if ref_use_rex and rex_emb_p.is_file():
        with np.load(str(rex_emb_p), allow_pickle=False) as rz:
            rex_item_emb_fp16 = rz["item_emb_fp16"].astype(np.float16)

    test_split = load_enriched_split(
        split_name="test",
        split_37d_npz=test_37d_npz,
        sessions_parquet=bench_v2_dir / "sessions.parquet",
        user_events_parquet=bench_v2_dir / "user_events.parquet",
        queries_sorted=queries_sorted,
        w2v_bundle=w2v_bundle,
        backbones=ref_backbones,
        rel_tables=rel_tables,
        rel_masks=rel_masks,
        rex_item_emb_fp16=rex_item_emb_fp16,
        device=device,
    )
    dev_split = load_enriched_split(
        split_name="dev5000",
        split_37d_npz=cache_37d_dir / "dev5000_37d.npz",
        sessions_parquet=bench_v2_dir / "sessions.parquet",
        user_events_parquet=bench_v2_dir / "user_events.parquet",
        queries_sorted=queries_sorted,
        w2v_bundle=w2v_bundle,
        backbones=ref_backbones,
        rel_tables=rel_tables,
        rel_masks=rel_masks,
        rex_item_emb_fp16=rex_item_emb_fp16,
        device=device,
    )

    test_ref_mats = {
        "pop": compute_session_ranks_and_analytic_matrices(
            test_split.sids, test_split.cands, test_split.first_gold_idx, test_split.pop_scores
        )["analytic_mat"],
        "bm25": compute_session_ranks_and_analytic_matrices(
            test_split.sids, test_split.cands, test_split.first_gold_idx, test_split.bm25_scores
        )["analytic_mat"],
        "mem_pop": compute_session_ranks_and_analytic_matrices(
            test_split.sids, test_split.cands, test_split.first_gold_idx, test_split.mem_pop_scores
        )["analytic_mat"],
        "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(
            test_split.sids, test_split.cands, test_split.first_gold_idx, test_split.mem_cnt_pop_scores
        )["analytic_mat"],
    }

    # 3. Single-shot forward pass per frozen checkpoint on locked test (24,873 sessions)
    arm_final_results: dict[str, Any] = {}
    ens_test_mats: dict[str, np.ndarray] = {}
    ens_dev_mats: dict[str, np.ndarray] = {}

    for arm in ARM_NAMES:
        arm_in_dir = arms_root / arm
        arm_out_dir = out_dir / arm
        arm_out_dir.mkdir(parents=True, exist_ok=True)

        dev_npz = np.load(str(arm_in_dir / "dev5000_scores_3seed.npz"), allow_pickle=False)
        dev_ens_sc = dev_npz["scores_ens3"].astype(np.float32)
        ens_dev_mats[arm] = compute_session_ranks_and_analytic_matrices(
            dev_split.sids, dev_split.cands, dev_split.first_gold_idx, dev_ens_sc
        )["materialized_mat"]

        seed_test_scores: list[np.ndarray] = []
        seed_test_summaries: list[dict[str, dict[str, Any]]] = []
        pq_verifs: dict[str, Any] = {}

        for s in args.seeds:
            ckpt = torch.load(str(arm_in_dir / f"best_ckpt_s{s}.pt"), map_location="cpu", weights_only=False)
            mean_f = ckpt["train_mean"].astype(np.float32)
            std_f = ckpt["train_std"].astype(np.float32)
            non_hist_mask = ckpt["non_hist_mask"].astype(np.float32)

            gpu_test = GPUSplitTensors(test_split, mean_f, std_f, device)
            cfg = FastTrackModelConfig(
                arm=arm,
                in_features=int(len(ckpt["feature_names"])),
                n_rel_backbones=len(ref_backbones),
            )
            model = InstacartV2FastTrackModel(
                cfg=cfg,
                non_hist_mask_np=non_hist_mask,
                item_w2v_norm_np=w2v_bundle["item_w2v_norm"],
                query_w2v_norm_np=w2v_bundle["query_w2v_norm"],
            ).to(device)
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.eval()

            te_sc = predict_split_scores(model, gpu_test, batch_size=1024, check_simplex=True)
            ev_te_s = evaluate_instacart_split(test_split, te_sc, compute_ci=True, reference_mats=test_ref_mats)
            pq_s = write_and_verify_ranks_parquet(
                ev_te_s["records"],
                arm_out_dir / f"ranks_s{s}.parquet",
                expected_sids=test_split.sids,
            )
            pq_verifs[f"ranks_s{s}.parquet"] = pq_s
            seed_test_scores.append(te_sc)
            seed_test_summaries.append(ev_te_s["summary"])
            del gpu_test, model

        ens_te_sc = ensemble_seed_scores(seed_test_scores)
        ev_te_ens = evaluate_instacart_split(test_split, ens_te_sc, compute_ci=True, reference_mats=test_ref_mats)
        ens_test_mats[arm] = ev_te_ens["materialized_mat"]

        pq_ens = write_and_verify_ranks_parquet(
            ev_te_ens["records"],
            arm_out_dir / "ranks_ens3.parquet",
            expected_sids=test_split.sids,
        )
        pq_canon = write_and_verify_ranks_parquet(
            ev_te_ens["records"],
            arm_out_dir / "ranks.parquet",
            expected_sids=test_split.sids,
        )
        pq_verifs["ranks_ens3.parquet"] = pq_ens
        pq_verifs["ranks.parquet"] = pq_canon

        mean_std_te = summarize_3seed_mean_std(seed_test_summaries)
        trap_dr_te = compute_trap_dose_response(
            users=test_split.users,
            traps=test_split.traps,
            x37=test_split.x37_view,
            rr_vec=ev_te_ens["materialized_mat"][:, 0],
        )

        te_scores_npz = arm_out_dir / "test_scores_3seed.npz"
        tdict = {f"scores_s{s}": sc for s, sc in zip(args.seeds, seed_test_scores)}
        tdict["scores_ens3"] = ens_te_sc
        tdict["sids"] = test_split.sids
        np.savez_compressed(str(te_scores_npz), **tdict)

        arm_summary = {
            "arm": arm,
            "git_commit_sha": args.git_sha,
            "benchmark": "english_bench/build/v2",
            "rank_convention": "first_positive_rank",
            "dev5000_selection_frozen_before_test": True,
            "dev5000_selection_locked_at_utc": lock_obj["locked_at_utc"],
            "dev_holdout_touched": False,
            "banned_key_maps_loaded": False,
            "product_key_read": False,
            "backbones": ref_backbones,
            "use_rexbert_hist_emb": ref_use_rex,
            "dev5000": {
                "mean_std_3seed": dev_arm_summaries[arm]["dev5000_mean_std_3seed"],
                "ens3": dev_arm_summaries[arm]["dev5000_ens3"],
                "trap_dose_response_log_new_over_old": dev_arm_summaries[arm]["dev5000_trap_dose_response_log_new_over_old"],
            },
            "test": {
                "per_seed": {f"s{s}": sm for s, sm in zip(args.seeds, seed_test_summaries)},
                "mean_std_3seed": mean_std_te,
                "ens3": ev_te_ens["summary"],
                "ens3_analytic_tie_metrics": ev_te_ens["analytic_tie_metrics"],
                "trap_dose_response_log_new_over_old": trap_dr_te,
            },
            "parquet_verifications": pq_verifs,
        }
        arm_sum_p = arm_out_dir / "summary.json"
        arm_sum_p.write_text(json.dumps(arm_summary, indent=2) + "\n", encoding="utf-8")
        (arm_out_dir / "dev5000_selection_lock.json").write_text(
            json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8"
        )

        if args.artifact_out_prefix:
            artifact_arm_dir = f"{args.artifact_out_prefix.rstrip('/')}/arms/{arm}"
            for fn in (
                "ranks.parquet",
                "ranks_ens3.parquet",
                *[f"ranks_s{s}.parquet" for s in args.seeds],
                "test_scores_3seed.npz",
                "summary.json",
                "dev5000_selection_lock.json",
            ):
                artifact_upload_file(arm_out_dir / fn, f"{artifact_arm_dir}/{fn}")

        arm_final_results[arm] = arm_summary
        print(
            f"[LOCKED TEST {arm}] 3s_mean={mean_std_te['ALL']['mrr_mean_pm_std']} "
            f"(TRAP {mean_std_te['TRAP']['mrr_mean_pm_std']}) | "
            f"ens3={ev_te_ens['summary']['ALL']['mrr']:.4f} (TRAP {ev_te_ens['summary']['TRAP']['mrr']:.4f})",
            flush=True,
        )

    # 4. Cross-arm & external baseline paired 1,000x user-clustered bootstrap CIs
    cross_arm_dev: dict[str, Any] = {}
    cross_arm_test: dict[str, Any] = {}
    arm_pairs = [
        ("logit_moe", "single_list"),
        ("logit_moe", "separate_moe"),
        ("logit_moe", "no_hist"),
        ("single_list", "separate_moe"),
    ]
    for a, b in arm_pairs:
        cross_arm_dev[f"{a}_minus_{b}"] = compute_cross_model_paired_ci(
            dev_split.users, dev_split.clss, dev_split.traps, ens_dev_mats[a], ens_dev_mats[b]
        )
        cross_arm_test[f"{a}_minus_{b}"] = compute_cross_model_paired_ci(
            test_split.users, test_split.clss, test_split.traps, ens_test_mats[a], ens_test_mats[b]
        )

    # TRAP log(|New|/|Old|) differential dose-response slopes (cardinality bias diagnosis!)
    diff_dr = {
        "dev5000_single_minus_separate": compute_trap_dose_response(
            dev_split.users, dev_split.traps, dev_split.x37_view,
            ens_dev_mats["single_list"][:, 0] - ens_dev_mats["separate_moe"][:, 0],
        ),
        "dev5000_logit_minus_separate": compute_trap_dose_response(
            dev_split.users, dev_split.traps, dev_split.x37_view,
            ens_dev_mats["logit_moe"][:, 0] - ens_dev_mats["separate_moe"][:, 0],
        ),
        "test_single_minus_separate": compute_trap_dose_response(
            test_split.users, test_split.traps, test_split.x37_view,
            ens_test_mats["single_list"][:, 0] - ens_test_mats["separate_moe"][:, 0],
        ),
        "test_logit_minus_separate": compute_trap_dose_response(
            test_split.users, test_split.traps, test_split.x37_view,
            ens_test_mats["logit_moe"][:, 0] - ens_test_mats["separate_moe"][:, 0],
        ),
    }

    external_paired: dict[str, Any] = {"dev5000": {}, "test": {}}
    if args.external_baselines_dir:
        ext_root = Path(args.external_baselines_dir)
        for ext_name in ("sim", "repeatnet", "dcn_v2", "catboost_yetirank"):
            dv_mat = _load_external_ranks_parquet_mat(ext_root / ext_name / "dev5000_ranks_ens3.parquet", dev_split.sids)
            if dv_mat is not None:
                external_paired["dev5000"][f"logit_moe_ens3_minus_{ext_name}_ens3"] = compute_cross_model_paired_ci(
                    dev_split.users, dev_split.clss, dev_split.traps, ens_dev_mats["logit_moe"], dv_mat
                )
            te_mat = _load_external_ranks_parquet_mat(ext_root / ext_name / "ranks_ens3.parquet", test_split.sids)
            if te_mat is None:
                te_mat = _load_external_ranks_parquet_mat(ext_root / ext_name / "ranks.parquet", test_split.sids)
            if te_mat is not None:
                external_paired["test"][f"logit_moe_ens3_minus_{ext_name}_ens3"] = compute_cross_model_paired_ci(
                    test_split.users, test_split.clss, test_split.traps, ens_test_mats["logit_moe"], te_mat
                )

    master_summary = {
        "experiment": "instacart_v2_4arm_fasttrack",
        "benchmark": "english_bench/build/v2",
        "git_commit_sha": args.git_sha,
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "rank_convention": "first_positive_rank",
        "second_pi_guardrails": {
            "dev5000_selection_frozen_before_test": True,
            "dev_holdout_touched": False,
            "banned_key_maps_loaded": False,
            "product_key_read": False,
            "eval_cls_trap_fed_to_model_or_gate": False,
            "is_old_definition": "x_raw[..., 0] > 0.5 (exact_buy ONLY)",
        },
        "backbones": ref_backbones,
        "use_rexbert_hist_emb": ref_use_rex,
        "selection_lock": lock_obj,
        "arms": arm_final_results,
        "cross_arm_paired_bootstrap_ci": {
            "dev5000_ens3": cross_arm_dev,
            "test_ens3": cross_arm_test,
        },
        "trap_cardinality_bias_dose_response": diff_dr,
        "paired_vs_external_baselines": external_paired,
        "wall_sec": round(time.time() - t0, 2),
    }
    master_p = out_dir / "summary_all_4arms.json"
    master_p.write_text(json.dumps(master_summary, indent=2) + "\n", encoding="utf-8")
    if args.artifact_out_prefix:
        artifact_upload_file(master_p, f"{args.artifact_out_prefix.rstrip('/')}/summary_all_4arms.json")

    return master_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        required=True,
        choices=["smoke", "compare_backbones", "train_arm_dev", "lock_and_eval_test"],
    )
    ap.add_argument("--arm", choices=list(ARM_NAMES), default="logit_moe")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--backbones", nargs="+", default=["jina_reranker_v35"])
    ap.add_argument("--no-rexbert-hist-emb", action="store_true")
    ap.add_argument("--cache-37d-dir", default="/tmp/eb_ft_data")
    ap.add_argument("--bench-v2-dir", default="/tmp/eb_ft_data")
    ap.add_argument(
        "--w2v-npz",
        default="/tmp/eb_ft_data/instacart_train_only_sppmi_w2v_128d_clean_v2.npz",
    )
    ap.add_argument("--rel-dir", default="/tmp/eb_ft_rel_tables")
    ap.add_argument("--arms-root-dir", default="/tmp/eb_ft_arms")
    ap.add_argument("--external-baselines-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-prefix", default=ARTIFACT_RUN_OUT)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--git-sha", default="unknown")
    args = ap.parse_args()

    if args.mode == "smoke":
        run_smoke_mode(args)
    elif args.mode == "compare_backbones":
        run_compare_backbones_mode(args)
    elif args.mode == "train_arm_dev":
        run_train_arm_dev_mode(args)
    elif args.mode == "lock_and_eval_test":
        run_lock_and_eval_test_mode(args)
    else:
        raise ValueError(args.mode)


if __name__ == "__main__":
    main()
