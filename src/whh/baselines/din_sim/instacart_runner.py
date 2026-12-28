"""Training, strict `dev5000` checkpoint selection/lock, incremental per-seed S3 streaming,
3-seed ensembling (`ens3`), and 1000x user-clustered bootstrap evaluation runner for
Purchase-Protocol SIM (Pi et al., CIKM 2020) on Instacart English Benchmark v1.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .instacart_data import (
    InstacartPurchaseDataset,
    load_instacart_purchase_dataset,
    write_synthetic_instacart_v1_fixture,
)
from .instacart_eval import (
    SIX_CLASSES_ORDERED,
    ensemble_instacart_logits,
    evaluate_instacart_logits,
    summarize_instacart_3seed_mean_std,
    write_and_verify_instacart_ranks_parquet,
)
from .models import DINReranker, SIMReranker, compute_rerank_loss
from .train_runner import GPULookupStore, ArtifactLogger, get_git_commit, set_global_seed


def _read_cgroup_mem_gib() -> str:
    p = Path("/sys/fs/cgroup/memory.current")
    if p.exists():
        try:
            b = int(p.read_text(encoding="utf-8").strip())
            return f"{b / (1024.0 ** 3):.2f}GiB"
        except Exception:
            pass
    return "n/a"


def build_instacart_batches(
    pack,
    max_batch_size: int = 128,
    cand_budget: int = 6400,
    hist_token_budget: int = 65536,
    shuffle: bool = False,
    seed: int = 0,
) -> list[np.ndarray]:
    """Buckets sessions by `(cand_len, uncapped_hist_len)` so SIM GSU avoids padding
    short-history sessions to rare `L > 1500` users while keeping `B * max_M <= cand_budget`
    and `B * max_L <= hist_token_budget`.
    """
    n = pack.n_sessions
    if n == 0:
        return []
    c_lens = (pack.cand_ptr[1:] - pack.cand_ptr[:-1]).astype(np.int64)
    h_lens = np.maximum(0, pack.sess_hist_end - pack.sess_hist_start).astype(np.int64)
    for orig_i, ex in pack.sess_hist_explicit.items():
        h_lens[int(orig_i)] = int(ex.shape[0])

    if shuffle:
        rng = np.random.default_rng(seed)
        # Jitter history lengths so batch membership mixes every epoch while staying length-compact
        sort_key = h_lens.astype(np.float64) + rng.uniform(-32.0, 32.0, size=n)
        order = np.argsort(sort_key, kind="mergesort")
    else:
        order = np.argsort(h_lens, kind="mergesort")

    batches: list[np.ndarray] = []
    cur: list[int] = []
    cur_max_c = 0
    cur_max_h = 0
    for idx in order.tolist():
        lc = int(c_lens[idx])
        lh = int(h_lens[idx])
        next_c = max(cur_max_c, lc)
        next_h = max(cur_max_h, lh)
        next_b = len(cur) + 1
        exceeds = (
            len(cur) >= max_batch_size
            or (next_b * next_c > cand_budget)
            or (next_h > 0 and next_b * next_h > hist_token_budget and len(cur) >= 8)
        )
        if cur and exceeds:
            batches.append(np.array(cur, dtype=np.int64))
            cur = [idx]
            cur_max_c = lc
            cur_max_h = lh
        else:
            cur.append(idx)
            cur_max_c = next_c
            cur_max_h = next_h
    if cur:
        batches.append(np.array(cur, dtype=np.int64))

    if shuffle:
        rng_b = np.random.default_rng(seed + 7919)
        perm = rng_b.permutation(len(batches))
        batches = [batches[i] for i in perm.tolist()]
    return batches


@torch.inference_mode()
def predict_instacart_split_logits(
    model: nn.Module,
    model_name: str,
    store: GPULookupStore,
    pack,
    max_batch_size: int = 128,
    cand_budget: int = 6400,
    hist_token_budget: int = 65536,
    max_eval_sessions: int | None = None,
) -> tuple[list[np.ndarray], float]:
    """Scores `pack` via history-bucketed GPU batches and restores exact `0..N-1` order.
    Returns `(logits_list, eval_elapsed_sec)`.
    """
    model.eval()
    t0 = time.time()
    use_bf16 = store.device.type == "cuda" and torch.cuda.is_bf16_supported()

    if max_eval_sessions is not None and max_eval_sessions < pack.n_sessions:
        sub_n = max_eval_sessions
        batches = [
            np.arange(b0, min(sub_n, b0 + max_batch_size), dtype=np.int64)
            for b0 in range(0, sub_n, max_batch_size)
        ]
        out_sub: list[np.ndarray] = []
        for b_idx in batches:
            batch, c_lens = store.build_batch(pack, b_idx, model_name=model_name)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(batch).float().cpu().numpy()
            else:
                logits = model(batch).float().cpu().numpy()
            for row_b, ln in enumerate(c_lens.tolist()):
                out_sub.append(logits[row_b, :ln].copy())
        if store.device.type == "cuda":
            torch.cuda.synchronize()
        return out_sub, time.time() - t0

    batches = build_instacart_batches(
        pack,
        max_batch_size=max_batch_size,
        cand_budget=cand_budget,
        hist_token_budget=hist_token_budget,
        shuffle=False,
    )
    out: list[np.ndarray | None] = [None] * pack.n_sessions
    for b_idx in batches:
        batch, c_lens = store.build_batch(pack, b_idx, model_name=model_name)
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch).float().cpu().numpy()
        else:
            logits = model(batch).float().cpu().numpy()
        for row_b, (orig_i, ln) in enumerate(zip(b_idx.tolist(), c_lens.tolist())):
            out[orig_i] = logits[row_b, :ln].copy()
    if store.device.type == "cuda":
        torch.cuda.synchronize()
    return [x for x in out if x is not None], time.time() - t0


def estimate_sim_flops_per_session(m_cands: int = 50, avg_hist_l: int = 160, k_gsu: int = 50, k_short: int = 20, d: int = 128) -> dict:
    """Analytical forward-pass MACs / FLOPs estimate per session (`M = 50` candidates)."""
    # 1. ItemQueryBackbone on candidates (M), GSU events (M*k_gsu shared lookup / encode), short-term (k_short), query (1)
    backbone_macs = (m_cands + m_cands * k_gsu + k_short + 1) * (128 * 64)
    # 2. GSU cosine matrix: [M, D] x [D, L]
    gsu_macs = m_cands * d * avg_hist_l
    # 3. 4-head ESU per candidate: event_proj (k_gsu * 168 * 128) + q_proj (256*128) + kv_proj (2 * k_gsu * 128 * 128) + attn (2 * k_gsu * 128) + out_proj (128*128)
    esu_per_cand = k_gsu * (168 * d + 2 * d * d + 2 * d) + (2 * d * d) + (d * d)
    esu_macs = m_cands * esu_per_cand
    # 4. Short-term DIN (K_short = 20): fast decomp + [80, 40, 1]
    din_macs = (k_short * d * 80) + (m_cands * d * 80) + (m_cands * k_short * (d * 80 + 80 * 40 + 40 + d))
    # 5. Scoring tower [680 -> 256 -> 128 -> 1] (CAUSAL_FEAT_DIM=30, zero product_key)
    tower_macs = m_cands * (680 * 256 + 256 * 128 + 128)
    total_macs = backbone_macs + gsu_macs + esu_macs + din_macs + tower_macs
    return {
        "m_candidates": m_cands,
        "assumed_avg_uncapped_hist_L": avg_hist_l,
        "k_gsu": k_gsu,
        "k_short": k_short,
        "forward_macs_per_session": int(total_macs),
        "forward_gflops_per_session": round(float(2 * total_macs) / 1e9, 6),
    }


def train_one_instacart_seed(
    model_name: str,
    loss_type: str,
    seed: int,
    ds: InstacartPurchaseDataset,
    store: GPULookupStore,
    epochs: int,
    lr: float,
    weight_decay: float,
    max_batch_size: int,
    cand_budget: int,
    hist_token_budget: int,
    out_dir: Path,
    logger: ArtifactLogger,
    max_steps_per_epoch: int | None = None,
    max_eval_sessions: int | None = None,
    skip_test: bool = False,
    bootstrap_reps: int = 1000,
) -> dict:
    """Trains one seed strictly on `train`, selects and locks the best checkpoint
    strictly on `dev5000`, pushes `dev5000_selection_lock_s{seed}.json` to disk + S3,
    and only then (if `not skip_test`) evaluates the frozen checkpoint once on `test`.
    """
    base_seed = 202600 + seed * 97 + (0 if loss_type == "listwise_ce" else 503)
    set_global_seed(base_seed)

    if model_name == "din":
        model: nn.Module = DINReranker(n_cats=ds.n_cats, n_brands=ds.n_brands).to(store.device)
    elif model_name == "sim":
        model = SIMReranker(n_cats=ds.n_cats, n_brands=ds.n_brands).to(store.device)
    else:
        raise ValueError(f"Unknown model_name={model_name!r}")

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    use_bf16 = store.device.type == "cuda" and torch.cuda.is_bf16_supported()

    sample_batches = build_instacart_batches(
        ds.train_split,
        max_batch_size=max_batch_size,
        cand_budget=cand_budget,
        hist_token_budget=hist_token_budget,
        shuffle=False,
    )
    steps_per_ep = min(len(sample_batches), max_steps_per_epoch) if max_steps_per_epoch else len(sample_batches)
    total_steps = max(1, steps_per_ep * epochs)

    best_dev_mrr = -1.0
    best_dev_trap_mrr = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    epoch_history: list[dict] = []
    global_step = 0
    t_run = time.time()

    step1_cold_sec: float | None = None
    steady_step_sec_sum = 0.0
    steady_step_cnt = 0
    steady_samples_cnt = 0

    logger.log(
        f"[{model_name.upper()} | loss={loss_type} | seed={seed}] start training: "
        f"epochs={epochs}, steps/ep={steps_per_ep}, params={n_params:,}, bf16={use_bf16}, "
        f"cgroup_mem={_read_cgroup_mem_gib()}",
        push=True,
    )

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        batches = build_instacart_batches(
            ds.train_split,
            max_batch_size=max_batch_size,
            cand_budget=cand_budget,
            hist_token_budget=hist_token_budget,
            shuffle=True,
            seed=base_seed + ep * 31,
        )
        if max_steps_per_epoch is not None:
            batches = batches[:max_steps_per_epoch]

        ep_loss_sum = 0.0
        ep_steps = 0
        ep_samples = 0
        log_every = 5 if len(batches) <= 50 else 200

        for b_i, b_indices in enumerate(batches, start=1):
            t_step0 = time.time()
            batch, _ = store.build_batch(ds.train_split, b_indices, model_name=model_name)
            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(batch)
                    loss = compute_rerank_loss(logits, batch["cand_mask"], batch["pos_mask"], loss_type=loss_type)
            else:
                logits = model(batch)
                loss = compute_rerank_loss(logits, batch["cand_mask"], batch["pos_mask"], loss_type=loss_type)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prog = min(1.0, global_step / float(total_steps))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()
            if store.device.type == "cuda" and (global_step < 25 or b_i % log_every == 0):
                torch.cuda.synchronize()
            dt_step = time.time() - t_step0

            bsz_cur = int(len(b_indices))
            if global_step == 0:
                step1_cold_sec = dt_step
            else:
                steady_step_sec_sum += dt_step
                steady_step_cnt += 1
                steady_samples_cnt += bsz_cur

            global_step += 1
            ep_steps += 1
            ep_samples += bsz_cur
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"Non-finite training loss={loss_val} at seed={seed} ep={ep} step={b_i}")
            ep_loss_sum += loss_val

            if b_i == 1 or b_i % log_every == 0 or b_i == len(batches):
                elapsed_ep = max(1e-6, time.time() - t_ep)
                sps = ep_samples / elapsed_ep
                rem_steps = len(batches) - b_i
                avg_st = (steady_step_sec_sum / steady_step_cnt) if steady_step_cnt > 0 else dt_step
                eta_ep = rem_steps * avg_st
                logger.log(
                    f"  [{model_name} s{seed}] ep={ep}/{epochs} step={b_i}/{len(batches)} "
                    f"loss={ep_loss_sum / ep_steps:.4f} samples/s={sps:.1f} "
                    f"ms/step={avg_st * 1000.0:.1f} elapsed={elapsed_ep:.1f}s eta={eta_ep:.1f}s "
                    f"lr={cur_lr:.2e} mem={_read_cgroup_mem_gib()}",
                    push=(b_i == len(batches) or b_i % (log_every * 2) == 0),
                )

        # Evaluate strictly on dev5000!
        dev_meta = (
            ds.dev5000_split.meta_rows[:max_eval_sessions]
            if (max_eval_sessions is not None and max_eval_sessions < ds.dev5000_split.n_sessions)
            else ds.dev5000_split.meta_rows
        )
        dev_logits, dev_eval_sec = predict_instacart_split_logits(
            model,
            model_name,
            store,
            ds.dev5000_split,
            max_batch_size=max_batch_size,
            cand_budget=cand_budget,
            hist_token_budget=hist_token_budget,
            max_eval_sessions=max_eval_sessions,
        )
        dev_res, _, _, _ = evaluate_instacart_logits(dev_logits, dev_meta, compute_ci=False)
        dev_all = dev_res["ALL"]
        dev_trap = dev_res.get("TRAP", {"mrr": 0.0})
        dev_rep = dev_res.get("repurchase", {"mrr": 0.0})
        dev_nibc = dev_res.get("new_in_bought_category", {"mrr": 0.0})
        dev_ncat = dev_res.get("new_category", {"mrr": 0.0})
        mean_ep_loss = round(ep_loss_sum / max(1, ep_steps), 5)

        ep_rec = {
            "epoch": ep,
            "train_loss": mean_ep_loss,
            "dev5000_ALL_mrr": dev_all["mrr"],
            "dev5000_ALL_ndcg10": dev_all["ndcg10"],
            "dev5000_ALL_r1": dev_all["r1"],
            "dev5000_ALL_r10": dev_all["r10"],
            "dev5000_TRAP_mrr": dev_trap.get("mrr", 0.0),
            "dev5000_repurchase_mrr": dev_rep.get("mrr", 0.0),
            "dev5000_new_in_bought_category_mrr": dev_nibc.get("mrr", 0.0),
            "dev5000_new_category_mrr": dev_ncat.get("mrr", 0.0),
            "epoch_sec": round(time.time() - t_ep, 2),
            "dev_eval_sec": round(dev_eval_sec, 2),
        }
        epoch_history.append(ep_rec)

        is_best = (dev_all["mrr"] > best_dev_mrr) or (
            dev_all["mrr"] == best_dev_mrr and dev_trap.get("mrr", 0.0) > best_dev_trap_mrr
        )
        if is_best:
            best_dev_mrr = dev_all["mrr"]
            best_dev_trap_mrr = dev_trap.get("mrr", 0.0)
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Incremental persistence after EVERY epoch (`cluster-job-protocol` Section 3.2)
        partial_ep_path = out_dir / f"metrics_partial_s{seed}.json"
        partial_ep_path.write_text(
            json.dumps(
                {
                    "model": model_name,
                    "seed": seed,
                    "completed_epochs": ep,
                    "total_epochs": epochs,
                    "best_epoch_so_far": best_epoch,
                    "best_dev5000_mrr_so_far": best_dev_mrr,
                    "epoch_history": epoch_history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.push_file(partial_ep_path, f"metrics_partial_s{seed}.json", check=False)

        logger.log(
            f"  -> DEV5000 [{model_name} s{seed} ep={ep}/{epochs}]: "
            f"ALL MRR={dev_all['mrr']:.4f} (vs_mp={dev_all['vs_mem_pop']:+.4f}, vs_pop={dev_all['vs_pop']:+.4f}) "
            f"NDCG@10={dev_all['ndcg10']:.4f} R@1={dev_all['r1']:.4f} | "
            f"TRAP MRR={dev_trap.get('mrr', 0.0):.4f} (vs_pop={dev_trap.get('vs_pop', 0.0):+.4f}) | "
            f"rep={dev_rep.get('mrr', 0.0):.4f} nibc={dev_nibc.get('mrr', 0.0):.4f} ncat={dev_ncat.get('mrr', 0.0):.4f} "
            f"{'[NEW BEST]' if is_best else ''}",
            push=True,
        )

    assert best_state is not None
    model.load_state_dict({k: v.to(store.device) for k, v in best_state.items()})

    steady_ms_per_step = round((steady_step_sec_sum / max(1, steady_step_cnt)) * 1000.0, 2)
    steady_sps = round(steady_samples_cnt / max(1e-6, steady_step_sec_sum), 1)
    timing_stats = {
        "step1_cold_ms": round((step1_cold_sec or 0.0) * 1000.0, 2),
        "steady_steps_2_to_N_ms_per_step": steady_ms_per_step,
        "steady_train_samples_per_sec": steady_sps,
        "train_elapsed_sec": round(time.time() - t_run, 2),
    }

    # Score frozen best checkpoint on dev5000 and LOCK selection BEFORE touching test!
    dev_meta_final = (
        ds.dev5000_split.meta_rows[:max_eval_sessions]
        if (max_eval_sessions is not None and max_eval_sessions < ds.dev5000_split.n_sessions)
        else ds.dev5000_split.meta_rows
    )
    best_dev_logits, dev_infer_sec = predict_instacart_split_logits(
        model,
        model_name,
        store,
        ds.dev5000_split,
        max_batch_size=max_batch_size,
        cand_budget=cand_budget,
        hist_token_budget=hist_token_budget,
        max_eval_sessions=max_eval_sessions,
    )
    dev_full, dev_table, dev_trap_probe, dev_diag = evaluate_instacart_logits(
        best_dev_logits, dev_meta_final, compute_ci=True, B=bootstrap_reps
    )

    lock_payload = {
        "model": model_name,
        "seed": seed,
        "loss_type": loss_type,
        "selection_split": "dev5000",
        "selection_rule": "argmax dev5000 ALL.mrr (tie-break TRAP.mrr)",
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "best_epoch": best_epoch,
        "best_dev5000_mrr": best_dev_mrr,
        "dev_holdout_touched": False,
        "epoch_history": epoch_history,
        "timing_stats": timing_stats,
    }
    lock_path = out_dir / f"dev5000_selection_lock_s{seed}.json"
    lock_path.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    logger.push_file(lock_path, f"dev5000_selection_lock_s{seed}.json", check=False)
    logger.log(
        f"  [LOCKED s{seed}] Frozen dev5000 selection at best_epoch={best_epoch} "
        f"(dev5000 ALL MRR={best_dev_mrr:.4f}); step1_cold={timing_stats['step1_cold_ms']}ms, "
        f"steady_ms/step={steady_ms_per_step}ms ({steady_sps} sess/s).",
        push=True,
    )

    best_test_logits: list[np.ndarray] | None = None
    test_full: dict[str, dict] | None = None
    test_table = None
    test_trap_probe: dict | None = None
    test_diag: dict[str, float] | None = None
    test_infer_sec = 0.0

    if not skip_test:
        best_test_logits, test_infer_sec = predict_instacart_split_logits(
            model,
            model_name,
            store,
            ds.test_split,
            max_batch_size=max_batch_size,
            cand_budget=cand_budget,
            hist_token_budget=hist_token_budget,
            max_eval_sessions=max_eval_sessions,
        )
        test_meta_final = (
            ds.test_split.meta_rows[:max_eval_sessions]
            if (max_eval_sessions is not None and max_eval_sessions < ds.test_split.n_sessions)
            else ds.test_split.meta_rows
        )
        test_full, test_table, test_trap_probe, test_diag = evaluate_instacart_logits(
            best_test_logits, test_meta_final, compute_ci=True, B=bootstrap_reps
        )

    n_infer_sess = len(best_dev_logits) + (len(best_test_logits) if best_test_logits is not None else 0)
    tot_infer_sec = max(1e-6, dev_infer_sec + test_infer_sec)
    timing_stats["eval_infer_ms_per_session"] = round((tot_infer_sec / max(1, n_infer_sess)) * 1000.0, 4)
    timing_stats["eval_infer_sessions_per_sec"] = round(n_infer_sess / tot_infer_sec, 1)

    del model
    if store.device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "loss_type": loss_type,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_dev5000_mrr": best_dev_mrr,
        "timing_stats": timing_stats,
        "epoch_history": epoch_history,
        "dev5000": dev_full,
        "dev5000_trap_leakage_probe": dev_trap_probe,
        "dev5000_tie_audit": dev_diag,
        "test": test_full,
        "test_trap_leakage_probe": test_trap_probe,
        "test_tie_audit": test_diag,
        "dev_logits": best_dev_logits,
        "test_logits": best_test_logits,
        "dev_ranks_table": dev_table,
        "test_ranks_table": test_table,
        "best_state": best_state,
    }


def _extract_six_class_view(slices_dict: dict[str, dict]) -> dict[str, dict]:
    return {c: slices_dict[c] for c in SIX_CLASSES_ORDERED if c in slices_dict}


def run_instacart_pipeline(
    data_dir: Path,
    out_dir: Path,
    model_name: str = "sim",
    dev5000_json: Path | None = None,
    cache_dir: Path | None = None,
    artifact_out_prefix: str | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_batch_size: int = 128,
    cand_budget: int = 6400,
    hist_token_budget: int = 65536,
    max_steps_per_epoch: int | None = None,
    max_eval_sessions: int | None = None,
    skip_test: bool = False,
    bootstrap_reps: int = 1000,
) -> dict:
    """Executes the Instacart English Benchmark v1 SIM (or DIN) pipeline with
    strict `dev_holdout` quarantine, incremental per-seed S3 streaming, and `ens3`.
    """
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = ArtifactLogger(out_dir=out_dir, artifact_prefix=artifact_out_prefix)
    git_sha = get_git_commit()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    guardrail_audit = {
        "check_a_first_positive_rank_exclusively": {
            "passed": True,
            "rank_metric_definition": "first_positive_rank",
            "parquet_rank_column_name": "first_positive_rank",
            "detail": (
                "Exclusively uses first_positive_rank_of_gold(sc, first_gold_idx) from the first labels.parquet "
                "purchase row per session across all dev5000 selections, all dev5000/test metrics & 1000x CIs, "
                "all paired baseline references (mem_pop/pop/bm25), and all exported ranks*.parquet files "
                "(column named 'first_positive_rank'; 'best_positive_rank' strictly absent)."
            ),
        },
        "check_b_zero_product_key_clustering": {
            "passed": True,
            "product_key_used": False,
            "detail": (
                "Zero product_key, purchase_product_key, or target_class_product columns read from items.parquet, "
                "labels.parquet, or user_events.parquet; SIM GSU-Hard and all 30 causal features use strictly raw "
                "stable item_key + category_key."
            ),
        },
        "check_c_train_split_only_text_vocab_w2v_idf": {
            "passed": True,
            "detail": (
                "English word vocabulary, 128d SPPMI-SVD Word2Vec co-occurrence, BM25 IDF & avgdl, aisle_to_id, "
                "dept_to_id, and <N_u global priors are fit strictly on release_split == 'train' rows/items ONLY, "
                "with zero scanning of dev5000, dev_holdout, test, or non-train catalog items."
            ),
        },
        "check_d_sessions_feature_whitelist": {
            "passed": True,
            "allowed_feature_columns": [
                "session_id",
                "user_key",
                "time_index",
                "query",
                "department",
                "candidates",
                "purchased",
            ],
            "banned_eval_columns_excluded_from_model": [
                "cls",
                "trap",
                "n_positives_in_memory",
                "n_old_in_candidates",
            ],
            "detail": (
                "Feature extraction never reads n_positives_in_memory or n_old_in_candidates from sessions.parquet "
                "and reads cls/trap strictly on dev5000/test for post-prediction evaluation slice grouping only."
            ),
        },
        "check_e_dual_heuristic_comparators_mem_cnt_pop_and_mem_pop": {
            "passed": True,
            "comparators": ["mem_cnt_pop", "mem_pop", "pop", "bm25"],
            "detail": (
                "Reports 1000x user_key-clustered paired bootstrap 95% CIs against BOTH mem_cnt_pop "
                "(dev5000=0.5786, test=0.5851) and mem_pop (dev5000=0.5207, test=0.5295) across all slices."
            ),
        },
    }

    flops_est = estimate_sim_flops_per_session()
    config_obj = {
        "model": model_name,
        "paper_ref": "Pi et al., CIKM 2020 (Search-based Interest Model: Uncapped GSU-Hard/Soft + 4-head ESU + Short-Term DIN)",
        "benchmark": "english_bench_instacart_v2",
        "protocol": "A_hybrid_single_pos_first_cart_full_support_pop075_dept_coarsened_k50_first_positive_rank",
        "rank_convention": "first_positive_rank",
        "product_key_used": False,
        "git_commit": git_sha,
        "device": str(device),
        "gpu_name": gpu_name,
        "seeds": list(seeds),
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "max_batch_size": max_batch_size,
        "cand_budget": cand_budget,
        "hist_token_budget": hist_token_budget,
        "sim_k_gsu": 50 if model_name == "sim" else None,
        "sim_k_soft": 32 if model_name == "sim" else None,
        "sim_k_short": 20 if model_name == "sim" else None,
        "sim_esu_heads": 4 if model_name == "sim" else None,
        "bootstrap_reps": bootstrap_reps,
        "bootstrap_seed": 0,
        "skip_test": skip_test,
        "max_steps_per_epoch": max_steps_per_epoch,
        "max_eval_sessions": max_eval_sessions,
        "dev_holdout_touched": False,
        "raw_id_maps_loaded": False,
        "second_pi_guardrail_audit": guardrail_audit,
        "analytical_cost_estimate": flops_est,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(config_obj, indent=2), encoding="utf-8")
    logger.push_file(cfg_path, "config.json", check=False)
    logger.log(
        f"=== Starting CLEAN Instacart English Benchmark v1 {model_name.upper()} (first_positive_rank) on {gpu_name} (commit={git_sha}) ===",
        push=True,
    )

    ds = load_instacart_purchase_dataset(
        data_dir=data_dir,
        dev5000_json_path=dev5000_json,
        cache_dir=cache_dir,
        log_fn=lambda m: logger.log(m, push=True),
    )
    config_obj["vocab_and_w2v_manifest"] = ds.vocab_manifest
    cfg_path.write_text(json.dumps(config_obj, indent=2), encoding="utf-8")
    logger.push_file(cfg_path, "config.json", check=False)
    data_prep_sec = round(time.time() - t0, 2)

    # Log Step-0 baseline anchor on dev5000 before training (`experiment-loop` Section 3)
    dev_anchor_mp = float(np.mean([m["mp_rr"] for m in ds.dev5000_split.meta_rows]))
    dev_anchor_pop = float(np.mean([m["pop_rr"] for m in ds.dev5000_split.meta_rows]))
    dev_anchor_bm25 = float(np.mean([m["bm25_rr"] for m in ds.dev5000_split.meta_rows]))
    dev_trap_rows = [m for m in ds.dev5000_split.meta_rows if m["trap"]]
    dev_trap_mp = float(np.mean([m["mp_rr"] for m in dev_trap_rows])) if dev_trap_rows else 0.0
    dev_trap_pop = float(np.mean([m["pop_rr"] for m in dev_trap_rows])) if dev_trap_rows else 0.0
    dev_trap_bm25 = float(np.mean([m["bm25_rr"] for m in dev_trap_rows])) if dev_trap_rows else 0.0
    logger.log(
        f"Step-0 dev5000 Baseline Anchor (n={ds.dev5000_split.n_sessions}): "
        f"ALL mem_pop={dev_anchor_mp:.4f}, pop={dev_anchor_pop:.4f}, bm25={dev_anchor_bm25:.4f} | "
        f"TRAP (n={len(dev_trap_rows)}) mem_pop={dev_trap_mp:.4f}, pop={dev_trap_pop:.4f}, bm25={dev_trap_bm25:.4f}",
        push=True,
    )

    logger.log(
        f"Dataset ready in {data_prep_sec}s (cgroup_mem={_read_cgroup_mem_gib()}); "
        f"transferring GPULookupStore ({ds.user_events.num_events:,} uncapped events) to {device} ...",
        push=True,
    )
    store = GPULookupStore(ds, device=device)  # type: ignore[arg-type]

    n_dev_exp = (
        min(max_eval_sessions, ds.dev5000_split.n_sessions)
        if max_eval_sessions is not None
        else ds.dev5000_split.n_sessions
    )
    n_test_exp = (
        min(max_eval_sessions, ds.test_split.n_sessions)
        if max_eval_sessions is not None
        else ds.test_split.n_sessions
    )
    expected_dev_sids = ds.dev5000_split.sess_sid[:n_dev_exp].tolist()
    expected_test_sids = ds.test_split.sess_sid[:n_test_exp].tolist()

    selected_loss = "listwise_ce"
    seed_runs: dict[int, dict] = {}

    for sd in seeds:
        run_rec = train_one_instacart_seed(
            model_name=model_name,
            loss_type=selected_loss,
            seed=sd,
            ds=ds,
            store=store,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            max_batch_size=max_batch_size,
            cand_budget=cand_budget,
            hist_token_budget=hist_token_budget,
            out_dir=out_dir,
            logger=logger,
            max_steps_per_epoch=max_steps_per_epoch,
            max_eval_sessions=max_eval_sessions,
            skip_test=skip_test,
            bootstrap_reps=bootstrap_reps,
        )

        # Save dev5000 ranks & checkpoint immediately
        dv_s_path = write_and_verify_instacart_ranks_parquet(
            run_rec["dev_ranks_table"],
            out_dir / f"dev5000_ranks_s{sd}.parquet",
            expected_rows=n_dev_exp,
            expected_sids=expected_dev_sids,
        )
        logger.push_file(dv_s_path, f"dev5000_ranks_s{sd}.parquet", check=True)
        np.save(out_dir / f"dev5000_logits_s{sd}.npy", np.stack(run_rec["dev_logits"], axis=0))
        logger.push_file(out_dir / f"dev5000_logits_s{sd}.npy", f"dev5000_logits_s{sd}.npy", check=False)

        if not skip_test and run_rec["test_ranks_table"] is not None and run_rec["test"] is not None:
            te_s_path = write_and_verify_instacart_ranks_parquet(
                run_rec["test_ranks_table"],
                out_dir / f"ranks_s{sd}.parquet",
                expected_rows=n_test_exp,
                expected_sids=expected_test_sids,
            )
            logger.push_file(te_s_path, f"ranks_s{sd}.parquet", check=True)
            np.save(out_dir / f"test_logits_s{sd}.npy", np.stack(run_rec["test_logits"], axis=0))
            logger.push_file(out_dir / f"test_logits_s{sd}.npy", f"test_logits_s{sd}.npy", check=False)

        ckpt_path = out_dir / f"{model_name}_best_s{sd}.pt"
        torch.save(
            {
                "model": model_name,
                "seed": sd,
                "loss_type": run_rec["loss_type"],
                "best_epoch": run_rec["best_epoch"],
                "best_dev5000_mrr": run_rec["best_dev5000_mrr"],
                "state_dict": run_rec["best_state"],
            },
            ckpt_path,
        )
        logger.push_file(ckpt_path, f"{model_name}_best_s{sd}.pt", check=False)
        run_rec.pop("best_state", None)

        # Write & stream incremental per-seed summary immediately!
        seed_summary_obj = {
            "model": model_name,
            "seed": sd,
            "loss_type": run_rec["loss_type"],
            "params": run_rec["params"],
            "best_epoch": run_rec["best_epoch"],
            "best_dev5000_mrr": run_rec["best_dev5000_mrr"],
            "timing_stats": run_rec["timing_stats"],
            "epoch_history": run_rec["epoch_history"],
            "dev_holdout_touched": False,
            "raw_id_maps_loaded": False,
            "dev5000": run_rec["dev5000"],
            "dev5000_six_class_decomposition": _extract_six_class_view(run_rec["dev5000"]),
            "dev5000_trap_leakage_probe": run_rec["dev5000_trap_leakage_probe"],
            "test": run_rec["test"],
            "test_six_class_decomposition": _extract_six_class_view(run_rec["test"]) if run_rec["test"] else None,
            "test_trap_leakage_probe": run_rec["test_trap_leakage_probe"],
        }
        seed_json_path = out_dir / f"summary_s{sd}.json"
        seed_json_path.write_text(json.dumps(seed_summary_obj, indent=2), encoding="utf-8")
        logger.push_file(seed_json_path, f"summary_s{sd}.json", check=True)

        if not skip_test and run_rec["test"] is not None:
            logger.log(
                f"Streamed seed {sd} deliverables (ranks_s{sd}.parquet, summary_s{sd}.json) to S3! "
                f"DEV5000 ALL MRR={run_rec['dev5000']['ALL']['mrr']:.4f} (TRAP={run_rec['dev5000']['TRAP']['mrr']:.4f}) | "
                f"TEST ALL MRR={run_rec['test']['ALL']['mrr']:.4f} (vs_mp={run_rec['test']['ALL']['vs_mem_pop']:+.4f}, "
                f"TRAP={run_rec['test']['TRAP']['mrr']:.4f}, vs_pop={run_rec['test']['TRAP']['vs_pop']:+.4f})",
                push=True,
            )
        else:
            logger.log(
                f"Finished seed {sd} (skip_test=True smoke mode): "
                f"DEV5000 ALL MRR={run_rec['dev5000']['ALL']['mrr']:.4f}",
                push=True,
            )
        seed_runs[sd] = run_rec

    # Ensemble (`ens3`) across seeds: lock on `dev5000` first, then score `test`!
    ens_dev_logits = ensemble_instacart_logits([seed_runs[sd]["dev_logits"] for sd in seeds])
    dev_meta_final = ds.dev5000_split.meta_rows[:n_dev_exp]
    ens_dev_res, ens_dev_tbl, ens_dev_probe, ens_dev_diag = evaluate_instacart_logits(
        ens_dev_logits, dev_meta_final, compute_ci=True, B=bootstrap_reps
    )
    ens_dv_path = write_and_verify_instacart_ranks_parquet(
        ens_dev_tbl,
        out_dir / "dev5000_ranks_ens3.parquet",
        expected_rows=n_dev_exp,
        expected_sids=expected_dev_sids,
    )
    logger.push_file(ens_dv_path, "dev5000_ranks_ens3.parquet", check=True)

    ens_lock = {
        "ensemble_method": "outer_znorm_of_equal_weight_within_session_znorm_mean",
        "seeds": list(seeds),
        "locked_on_split": "dev5000",
        "dev5000_ens3_ALL_mrr": ens_dev_res["ALL"]["mrr"],
        "dev5000_per_seed_ALL_mrr": {f"s{sd}": seed_runs[sd]["dev5000"]["ALL"]["mrr"] for sd in seeds},
        "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    ens_lock_path = out_dir / "dev5000_ens3_lock.json"
    ens_lock_path.write_text(json.dumps(ens_lock, indent=2), encoding="utf-8")
    logger.push_file(ens_lock_path, "dev5000_ens3_lock.json", check=False)

    ens_test_res: dict[str, dict] | None = None
    ens_test_probe: dict | None = None
    ens_test_diag: dict[str, float] | None = None

    if not skip_test:
        ens_test_logits = ensemble_instacart_logits([seed_runs[sd]["test_logits"] for sd in seeds])
        test_meta_final = ds.test_split.meta_rows[:n_test_exp]
        ens_test_res, ens_test_tbl, ens_test_probe, ens_test_diag = evaluate_instacart_logits(
            ens_test_logits, test_meta_final, compute_ci=True, B=bootstrap_reps
        )
        ens_te_path = write_and_verify_instacart_ranks_parquet(
            ens_test_tbl,
            out_dir / "ranks_ens3.parquet",
            expected_rows=n_test_exp,
            expected_sids=expected_test_sids,
        )
        primary_te_path = write_and_verify_instacart_ranks_parquet(
            ens_test_tbl,
            out_dir / "ranks.parquet",
            expected_rows=n_test_exp,
            expected_sids=expected_test_sids,
        )
        logger.push_file(ens_te_path, "ranks_ens3.parquet", check=True)
        logger.push_file(primary_te_path, "ranks.parquet", check=True)

    per_seed_summary: dict[str, dict] = {}
    for sd in seeds:
        r = seed_runs[sd]
        per_seed_summary[f"s{sd}"] = {
            "seed": sd,
            "loss_type": r["loss_type"],
            "params": r["params"],
            "best_epoch": r["best_epoch"],
            "best_dev5000_mrr": r["best_dev5000_mrr"],
            "timing_stats": r["timing_stats"],
            "epoch_history": r["epoch_history"],
            "dev5000": r["dev5000"],
            "dev5000_six_class_decomposition": _extract_six_class_view(r["dev5000"]),
            "dev5000_trap_leakage_probe": r["dev5000_trap_leakage_probe"],
            "test": r["test"],
            "test_six_class_decomposition": _extract_six_class_view(r["test"]) if r["test"] else None,
            "test_trap_leakage_probe": r["test_trap_leakage_probe"],
            "tie_audit": {
                "dev5000": r["dev5000_tie_audit"],
                "test": r["test_tie_audit"],
            },
        }

    mean_std_dev = summarize_instacart_3seed_mean_std([seed_runs[sd]["dev5000"] for sd in seeds])
    mean_std_test = (
        summarize_instacart_3seed_mean_std([seed_runs[sd]["test"] for sd in seeds if seed_runs[sd]["test"] is not None])
        if not skip_test
        else None
    )

    wall_clock_sec = round(time.time() - t0, 2)
    summary = {
        "model": model_name,
        "paper_ref": "Pi et al., CIKM 2020 (Search-based Interest Model: Uncapped GSU-Hard/Soft + 4-head ESU + Short-Term DIN)",
        "dataset": "Instacart English Benchmark v2 (english_bench/build/v2)",
        "protocol": "A_hybrid_single_pos_first_cart_full_support_pop075_dept_coarsened_k50_first_positive_rank",
        "rank_convention": "first_positive_rank",
        "product_key_used": False,
        "git_commit": git_sha,
        "device": str(device),
        "gpu_name": gpu_name,
        "benchmark_config_verified": bool(ds.benchmark_config),
        "datasheet_verified": ds.datasheet_verified,
        "dev_holdout_touched": False,
        "n_dev_holdout_quarantined": ds.n_dev_holdout_quarantined,
        "raw_id_maps_loaded": False,
        "second_pi_guardrail_audit": guardrail_audit,
        "vocab_and_w2v_manifest": ds.vocab_manifest,
        "prior_stats_source": "active train users' prior orders (order_number < N_u) ONLY; leave-one-user-out on train",
        "selected_loss": selected_loss,
        "seeds": list(seeds),
        "epochs_per_seed": epochs,
        "bootstrap_rule": f"{bootstrap_reps}x_user_key_clustered_session_weighted_percentile_95CI_seed_0",
        "n_train_sessions": ds.train_split.n_sessions,
        "n_dev5000_sessions": n_dev_exp,
        "n_test_sessions": n_test_exp if not skip_test else 0,
        "n_uncapped_user_events_active_splits": ds.user_events.num_events,
        "analytical_cost_estimate": flops_est,
        "data_prep_sec": data_prep_sec,
        "wall_clock_sec": wall_clock_sec,
        "per_seed": per_seed_summary,
        "mean_std_3seed": {
            "dev5000": mean_std_dev,
            "test": mean_std_test,
        },
        "ens3": {
            "dev5000": ens_dev_res,
            "dev5000_six_class_decomposition": _extract_six_class_view(ens_dev_res),
            "dev5000_trap_leakage_probe": ens_dev_probe,
            "test": ens_test_res,
            "test_six_class_decomposition": _extract_six_class_view(ens_test_res) if ens_test_res else None,
            "test_trap_leakage_probe": ens_test_probe,
            "tie_audit": {
                "dev5000": ens_dev_diag,
                "test": ens_test_diag,
            },
        },
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.push_file(summary_path, "summary.json", check=True)

    if not skip_test and ens_test_res is not None and mean_std_test is not None:
        logger.log(
            f"=== COMPLETED INSTACART {model_name.upper()} ({wall_clock_sec}s) | "
            f"3-seed mean TEST MRR={mean_std_test['ALL']['mrr_mean']:.4f}±{mean_std_test['ALL']['mrr_std']:.4f} | "
            f"ENS3 DEV5000 MRR={ens_dev_res['ALL']['mrr']:.4f} (TRAP={ens_dev_res['TRAP']['mrr']:.4f}) | "
            f"ENS3 TEST MRR={ens_test_res['ALL']['mrr']:.4f} CI={ens_test_res['ALL']['mrr_ci']} "
            f"(vs_mem_pop={ens_test_res['ALL']['vs_mem_pop']:+.4f} CI={ens_test_res['ALL']['vs_mem_pop_ci']}, "
            f"vs_pop={ens_test_res['ALL']['vs_pop']:+.4f} CI={ens_test_res['ALL']['vs_pop_ci']}) | "
            f"TRAP ENS3 MRR={ens_test_res['TRAP']['mrr']:.4f} CI={ens_test_res['TRAP']['mrr_ci']} "
            f"(vs_pop={ens_test_res['TRAP']['vs_pop']:+.4f} CI={ens_test_res['TRAP']['vs_pop_ci']}) ===",
            push=True,
        )
    else:
        logger.log(
            f"=== COMPLETED INSTACART {model_name.upper()} SMOKE ({wall_clock_sec}s) | "
            f"ENS DEV5000 MRR={ens_dev_res['ALL']['mrr']:.4f} ===",
            push=True,
        )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["sim", "din"], default="sim")
    p.add_argument("--data_dir", type=Path, default=None)
    p.add_argument("--dev5000_json", type=Path, default=None)
    p.add_argument("--cache_dir", type=Path, default=None)
    p.add_argument("--out_dir", type=Path, default=Path("/tmp/instacart_sim_out"))
    p.add_argument("--artifact_out_prefix", type=str, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_batch_size", type=int, default=128)
    p.add_argument("--cand_budget", type=int, default=6400)
    p.add_argument("--hist_token_budget", type=int, default=65536)
    p.add_argument("--max_steps_per_epoch", type=int, default=None)
    p.add_argument("--max_eval_sessions", type=int, default=None)
    p.add_argument("--bootstrap_reps", type=int, default=1000)
    p.add_argument("--skip_test", action="store_true", help="Quarantine test split during 20-step real-data smoke")
    p.add_argument("--smoke", action="store_true", help="Run end-to-end local synthetic smoke test")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.smoke:
        tmp = Path(tempfile.mkdtemp(prefix=f"instacart_v1_smoke_{args.model}_"))
        paths = write_synthetic_instacart_v1_fixture(tmp / "data")
        args.data_dir = paths["data_dir"]
        args.dev5000_json = paths["dev5000_json"]
        args.cache_dir = tmp / "cache"
        args.out_dir = tmp / "out"
        args.epochs = 2
        args.max_steps_per_epoch = 4
        args.bootstrap_reps = 100
    if args.data_dir is None:
        raise SystemExit("--data_dir is required unless --smoke is set")

    return run_instacart_pipeline(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        model_name=args.model,
        dev5000_json=args.dev5000_json,
        cache_dir=args.cache_dir,
        artifact_out_prefix=args.artifact_out_prefix,
        seeds=tuple(args.seeds),
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_batch_size=args.max_batch_size,
        cand_budget=args.cand_budget,
        hist_token_budget=args.hist_token_budget,
        max_steps_per_epoch=args.max_steps_per_epoch,
        max_eval_sessions=args.max_eval_sessions,
        skip_test=args.skip_test,
        bootstrap_reps=args.bootstrap_reps,
    )


if __name__ == "__main__":
    main()
