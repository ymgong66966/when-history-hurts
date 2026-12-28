"""Runtime telemetry, CST clock helpers, batched flat scorer, & 20-step real-data L40S micro-loop."""
from __future__ import annotations

import datetime
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .data import GPUListwiseSplit, compute_train_zscore_stats, load_jd39_npz
from .metrics import compute_first_positive_ranks
from .models import JD39ListwiseModel, JD39ModelConfig, compute_jd39_loss, verify_prob_simplex

CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def now_cst_str() -> str:
    return datetime.datetime.now(CST_TZ).strftime("%Y-%m-%d %H:%M:%S CST")


def eta_cst_str(rem_sec: float) -> str:
    dt = datetime.datetime.now(CST_TZ) + datetime.timedelta(seconds=max(0.0, float(rem_sec)))
    return dt.strftime("%Y-%m-%d %H:%M:%S CST")


def read_cgroup_and_gpu_mem() -> dict[str, Any]:
    cur_b, max_b = 0, 64 * (1024**3)
    for p_cur, p_max in (
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
        ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        if os.path.exists(p_cur):
            try:
                cur_b = int(Path(p_cur).read_text().strip())
                raw_m = Path(p_max).read_text().strip()
                if raw_m.isdigit():
                    max_b = int(raw_m)
                break
            except Exception:
                pass
    gpu_alloc = float(torch.cuda.memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    gpu_max = float(torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    cur_gib = round(cur_b / (1024**3), 3)
    max_gib = round(max_b / (1024**3), 3)
    return {
        "cgroup_current_gib": cur_gib,
        "cgroup_max_gib": max_gib,
        "cgroup_headroom_gib": round(max_gib - cur_gib, 3),
        "cuda_alloc_gib": round(gpu_alloc, 3),
        "cuda_max_alloc_gib": round(gpu_max, 3),
    }


def set_deterministic_seed(seed: int) -> int:
    actual = 9100 + int(seed) * 997
    random.seed(actual)
    np.random.seed(actual)
    torch.manual_seed(actual)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(actual)
    return actual


@torch.no_grad()
def predict_flat_scores(
    model: JD39ListwiseModel,
    gpu_split: GPUListwiseSplit,
    batch_size: int = 512,
    verify_simplex: bool = False,
) -> np.ndarray:
    model.eval()
    flat_out = np.empty(gpu_split.total_cands, dtype=np.float32)
    n = gpu_split.n_sessions
    all_idx = torch.arange(n, device=gpu_split.device, dtype=torch.int64)
    cursor = 0
    for st in range(0, n, batch_size):
        en = min(n, st + batch_size)
        b_sids = all_idx[st:en]
        batch = gpu_split.gather_batch(b_sids)
        out = model(batch)
        if verify_simplex:
            verify_prob_simplex(out, batch["cand_valid"])
        sc_cpu = out["scores"].detach().cpu().numpy()
        lens = gpu_split.lengths_cpu[st:en]
        for row_i, l in enumerate(lens):
            li = int(l)
            flat_out[cursor : cursor + li] = sc_cpu[row_i, :li]
            cursor += li
    if cursor != gpu_split.total_cands:
        raise AssertionError(f"Scored {cursor} candidates != {gpu_split.total_cands}")
    return flat_out


def run_micro_20_steps(
    npz_path: str | Path,
    out_json_path: str | Path,
    batch_size: int = 256,
    planned_epochs: int = 16,
    lr: float = 1e-3,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    packs = load_jd39_npz(npz_path, splits=("train", "dev"))
    mean39, std39 = compute_train_zscore_stats(packs["train"].X)
    tr_gpu = GPUListwiseSplit(packs["train"], mean39, std39, device=device)
    dv_gpu = GPUListwiseSplit(packs["dev"], mean39, std39, device=device)

    set_deterministic_seed(0)
    cfg = JD39ModelConfig(arm="logit_space_moe")
    model = JD39ListwiseModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    perm = torch.randperm(tr_gpu.n_sessions, device=device)
    step_times: list[float] = []
    losses: list[float] = []

    model.train()
    for step in range(1, 21):
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        st = (step - 1) * batch_size
        b_sids = perm[st : st + batch_size]
        batch = tr_gpu.gather_batch(b_sids)
        opt.zero_grad(set_to_none=True)
        out = model(batch)
        verify_prob_simplex(out, batch["cand_valid"])
        loss, stats = compute_jd39_loss(model, out, batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts
        step_times.append(dt)
        losses.append(stats["loss"])
        if step in (1, 5, 10, 15, 20):
            print(
                f"[micro20 | {now_cst_str()}] step={step:02d}/20 loss={stats['loss']:.4f} "
                f"step_ms={dt*1000:.1f} it/s={1.0/max(dt,1e-6):.2f}",
                flush=True,
            )

    t_eval0 = time.perf_counter()
    dv_scores = predict_flat_scores(model, dv_gpu, batch_size=512, verify_simplex=True)
    dv_rks, _, dv_ties = compute_first_positive_ranks(
        dv_scores, packs["dev"].labels, packs["dev"].offsets, packs["dev"].lengths
    )
    dev_eval_sec = time.perf_counter() - t_eval0
    dev_mrr_20 = round(float(np.mean(1.0 / dv_rks.astype(np.float64))), 4)

    steady_sec = float(np.mean(step_times[1:]))
    it_per_sec = 1.0 / max(steady_sec, 1e-6)
    sess_per_sec = it_per_sec * batch_size
    steps_per_ep = math.ceil(tr_gpu.n_sessions / batch_size)
    est_1seed_sec = planned_epochs * (steps_per_ep * steady_sec + dev_eval_sec) + dev_eval_sec * 2.0
    est_3seed_sec = 3.0 * est_1seed_sec
    mem = read_cgroup_and_gpu_mem()

    report = {
        "status": "MICRO20_PASSED",
        "arm": "logit_space_moe",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "n_parameters": int(n_params),
        "batch_size": batch_size,
        "steps_run": 20,
        "step1_cold_sec": round(float(step_times[0]), 4),
        "steady_step_sec_2_to_20": round(steady_sec, 5),
        "steady_it_per_sec": round(it_per_sec, 2),
        "steady_sessions_per_sec": round(sess_per_sec, 1),
        "loss_step1": round(float(losses[0]), 4),
        "loss_step20": round(float(losses[-1]), 4),
        "dev_17335_eval_sec": round(dev_eval_sec, 3),
        "dev_17335_mrr_after_20steps": dev_mrr_20,
        "dev_17335_ties_after_20steps": int(dv_ties),
        "memory_telemetry": mem,
        "eta_projection": {
            "planned_epochs": planned_epochs,
            "steps_per_epoch": steps_per_ep,
            "est_single_seed_sec": round(est_1seed_sec, 1),
            "est_single_gpu_3seed_sec": round(est_3seed_sec, 1),
            "est_single_gpu_3seed_min": round(est_3seed_sec / 60.0, 2),
        },
        "total_wall_sec": round(time.time() - t0, 2),
    }
    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[micro20] DONE: {json.dumps(report['eta_projection'])} mem={mem}", flush=True)
    return report
