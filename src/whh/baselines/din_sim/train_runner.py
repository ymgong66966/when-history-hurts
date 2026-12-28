"""Training, `dev5000` checkpoint/loss selection, 3-seed ensembling, and S3 runner
for Leak-Free Purchase-Protocol DIN (KDD 2018) and SIM (CIKM 2020) on KuaiSearch v1.1.

Benchmark audit remediation:
  1. Zero `product_key` reads, features, or GSU matching (`item_key` only).
  2. Strict `first_positive_rank` across all `dev5000` loss/checkpoint selection,
     all `dev5000`/`test_19790` evaluations, and all exported `ranks*.parquet`
     (matching `v7_alwayson`, `DCN-v2`, and `CatBoost`).
  3. Strictly `time_index < 1,546,477` train-only Jieba vocabulary (`min_freq=5`),
     128d Skip-Gram Word2Vec embeddings, BM25 char-bigram IDF, and categorical ID
     tables (`prodsearch_v1/v2` full-corpus caches hard-banned).
  4. `dev_holdout` (`15,738` sessions) strictly untouched (`dev_holdout_touched = False`).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .data import (
    CAUSAL_FEAT_DIM,
    TRAIN_CUT,
    TEST_CUT,
    KuaiSearchPurchaseDataset,
    SplitPack,
    load_kuaisearch_purchase_dataset,
    write_synthetic_kuaisearch_v11_fixture,
)
from .evaluate import (
    ensemble_session_logits,
    evaluate_session_logits,
    summarize_3seed_mean_std,
    write_and_verify_ranks_parquet,
)
from .models import (
    DINReranker,
    SIMReranker,
    bucket_time_delta,
    compute_rerank_loss,
)
from whh import config as whh_config


def get_git_commit() -> str:
    env_sha = os.environ.get("GIT_COMMIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


class ArtifactLogger:
    """Writes timestamped lines to stdout + `live.log` and optionally pushes to S3."""

    def __init__(self, out_dir: Path, artifact_prefix: str | None = None) -> None:
        self.t0 = time.time()
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "live.log"
        self.artifact_prefix = artifact_prefix.rstrip("/") if artifact_prefix else None

    def push_file(self, local_path: str | Path, remote_name: str, check: bool = True) -> None:
        if not self.artifact_prefix:
            return
        whh_config.publish_artifact(local_path, f"{self.artifact_prefix}/{remote_name}", check=check)

    def log(self, msg: str, push: bool = False) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        elapsed = time.time() - self.t0
        line = f"[{ts} | +{elapsed:7.1f}s] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push and self.artifact_prefix:
            self.push_file(self.log_path, "live.log", check=False)


class GPULookupStore:
    """Holds compact item tables and uncapped `user_events` arrays on target device (zero `product_key`)."""

    def __init__(self, ds: KuaiSearchPurchaseDataset, device: torch.device) -> None:
        self.device = device
        self.item_w2v = torch.from_numpy(ds.item_w2v).to(device)            # float16[M+1, 128]
        self.item_w2v_norm = torch.from_numpy(ds.item_w2v_norm).to(device)  # float16[M+1, 128]
        self.item_cat = torch.from_numpy(ds.item_cat).long().to(device)     # int64[M+1]
        self.item_brand = torch.from_numpy(ds.item_brand).long().to(device)  # int64[M+1]

        ue = ds.user_events
        self.ev_item = torch.from_numpy(ue.ev_item_id).long().to(device)
        self.ev_cat = torch.from_numpy(ue.ev_cat_id).long().to(device)
        self.ev_brand = torch.from_numpy(ue.ev_brand_id).long().to(device)
        self.ev_type = torch.from_numpy(ue.ev_type).long().to(device)
        self.ev_time = torch.from_numpy(ue.ev_time).long().to(device)

    def build_batch(
        self,
        pack: SplitPack,
        indices: Sequence[int] | np.ndarray,
        model_name: str,
        din_k: int = 50,
        sim_k_short: int = 20,
    ) -> tuple[dict[str, torch.Tensor], np.ndarray]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.shape[0])
        starts = pack.cand_ptr[idx_arr]
        ends = pack.cand_ptr[idx_arr + 1]
        c_lens = (ends - starts).astype(np.int64)
        max_m = max(1, int(c_lens.max()))

        cand_ids_np = np.zeros((bsz, max_m), dtype=np.int64)
        cand_mask_np = np.zeros((bsz, max_m), dtype=bool)
        pos_mask_np = np.zeros((bsz, max_m), dtype=bool)
        cand_feats_np = np.zeros((bsz, max_m, CAUSAL_FEAT_DIM), dtype=np.float32)

        for b, (s_i, e_i, ln) in enumerate(zip(starts.tolist(), ends.tolist(), c_lens.tolist())):
            cand_ids_np[b, :ln] = pack.cand_item_id[s_i:e_i]
            cand_mask_np[b, :ln] = True
            pos_mask_np[b, :ln] = pack.cand_pos_mask[s_i:e_i]
            cand_feats_np[b, :ln] = pack.cand_feats[s_i:e_i]

        dev = self.device
        cand_ids = torch.from_numpy(cand_ids_np).to(dev)
        cand_mask = torch.from_numpy(cand_mask_np).to(dev)
        pos_mask = torch.from_numpy(pos_mask_np).to(dev)
        cand_feats = torch.from_numpy(cand_feats_np).to(dev)
        query_w2v = torch.from_numpy(pack.sess_query_w2v[idx_arr]).to(dev)
        query_norm = torch.from_numpy(pack.sess_query_norm[idx_arr]).to(dev)
        sess_time = torch.from_numpy(pack.sess_time[idx_arr]).to(dev)

        batch: dict[str, torch.Tensor] = {
            "cand_item": cand_ids,
            "cand_mask": cand_mask,
            "pos_mask": pos_mask,
            "cand_feats": cand_feats,
            "cand_w2v": self.item_w2v[cand_ids].float(),
            "cand_w2v_norm": self.item_w2v_norm[cand_ids].float(),
            "cand_cat": self.item_cat[cand_ids],
            "cand_brand": self.item_brand[cand_ids],
            "query_w2v": query_w2v,
            "query_w2v_norm": query_norm,
            "sess_time": sess_time,
        }

        h_starts = pack.sess_hist_start[idx_arr]
        h_ends = pack.sess_hist_end[idx_arr]

        if model_name == "din":
            hist_ev_np = np.zeros((bsz, din_k), dtype=np.int64)
            hist_mk_np = np.zeros((bsz, din_k), dtype=bool)
            for b, (orig_i, hs, he) in enumerate(zip(idx_arr.tolist(), h_starts.tolist(), h_ends.tolist())):
                if orig_i in pack.sess_hist_explicit:
                    ev_slice = pack.sess_hist_explicit[orig_i][-din_k:]
                    ln_h = int(ev_slice.shape[0])
                    if ln_h > 0:
                        hist_ev_np[b, :ln_h] = ev_slice
                        hist_mk_np[b, :ln_h] = True
                else:
                    tot_h = he - hs
                    if tot_h > 0:
                        take = min(din_k, tot_h)
                        hist_ev_np[b, :take] = np.arange(he - take, he, dtype=np.int64)
                        hist_mk_np[b, :take] = True

            hist_ev = torch.from_numpy(hist_ev_np).to(dev)
            hist_mk = torch.from_numpy(hist_mk_np).to(dev)
            ev_items = torch.where(hist_mk, self.ev_item[hist_ev], torch.zeros_like(hist_ev))
            batch["hist_mask"] = hist_mk
            batch["hist_w2v"] = self.item_w2v[ev_items].float()
            batch["hist_cat"] = torch.where(hist_mk, self.ev_cat[hist_ev], torch.zeros_like(hist_ev))
            batch["hist_brand"] = torch.where(hist_mk, self.ev_brand[hist_ev], torch.zeros_like(hist_ev))
            batch["hist_type"] = torch.where(hist_mk, self.ev_type[hist_ev], torch.zeros_like(hist_ev))
            return batch, c_lens

        # SIM: (1) full uncapped `< T` history for GSU (strictly `item_key` + `category_key`) + (2) `K_short = 20`
        h_lens = []
        raw_slices: list[tuple[int, int] | np.ndarray] = []
        for orig_i, hs, he in zip(idx_arr.tolist(), h_starts.tolist(), h_ends.tolist()):
            if orig_i in pack.sess_hist_explicit:
                ex = pack.sess_hist_explicit[orig_i]
                h_lens.append(int(ex.shape[0]))
                raw_slices.append(ex)
            else:
                ln_h = max(0, he - hs)
                h_lens.append(ln_h)
                raw_slices.append((hs, he))

        max_l = max(h_lens) if h_lens else 0
        if max_l > 0:
            full_ev_np = np.zeros((bsz, max_l), dtype=np.int64)
            full_mk_np = np.zeros((bsz, max_l), dtype=bool)
            for b, (ln_h, sl) in enumerate(zip(h_lens, raw_slices)):
                if ln_h <= 0:
                    continue
                if isinstance(sl, np.ndarray):
                    full_ev_np[b, :ln_h] = sl
                else:
                    full_ev_np[b, :ln_h] = np.arange(sl[0], sl[1], dtype=np.int64)
                full_mk_np[b, :ln_h] = True
            full_ev = torch.from_numpy(full_ev_np).to(dev)
            full_mk = torch.from_numpy(full_mk_np).to(dev)
            f_items = torch.where(full_mk, self.ev_item[full_ev], torch.zeros_like(full_ev))
            batch["full_hist_item"] = f_items
            batch["full_hist_cat"] = torch.where(full_mk, self.ev_cat[full_ev], torch.zeros_like(full_ev))
            batch["full_hist_type"] = torch.where(full_mk, self.ev_type[full_ev], torch.zeros_like(full_ev))
            batch["full_hist_time"] = torch.where(full_mk, self.ev_time[full_ev], torch.zeros_like(full_ev))
            batch["full_hist_w2v_norm"] = self.item_w2v_norm[f_items].float()
            batch["full_hist_mask"] = full_mk
        else:
            z_e = torch.zeros((bsz, 0), dtype=torch.long, device=dev)
            batch["full_hist_item"] = z_e
            batch["full_hist_cat"] = z_e
            batch["full_hist_type"] = z_e
            batch["full_hist_time"] = z_e
            batch["full_hist_w2v_norm"] = torch.zeros((bsz, 0, 128), dtype=torch.float32, device=dev)
            batch["full_hist_mask"] = torch.zeros((bsz, 0), dtype=torch.bool, device=dev)

        short_ev_np = np.zeros((bsz, sim_k_short), dtype=np.int64)
        short_mk_np = np.zeros((bsz, sim_k_short), dtype=bool)
        for b, (ln_h, sl) in enumerate(zip(h_lens, raw_slices)):
            if ln_h <= 0:
                continue
            take = min(sim_k_short, ln_h)
            if isinstance(sl, np.ndarray):
                short_ev_np[b, :take] = sl[-take:]
            else:
                short_ev_np[b, :take] = np.arange(sl[1] - take, sl[1], dtype=np.int64)
            short_mk_np[b, :take] = True

        short_ev = torch.from_numpy(short_ev_np).to(dev)
        short_mk = torch.from_numpy(short_mk_np).to(dev)
        s_items = torch.where(short_mk, self.ev_item[short_ev], torch.zeros_like(short_ev))
        s_times = torch.where(short_mk, self.ev_time[short_ev], torch.zeros_like(short_ev))
        batch["short_mask"] = short_mk
        batch["short_w2v"] = self.item_w2v[s_items].float()
        batch["short_cat"] = torch.where(short_mk, self.ev_cat[short_ev], torch.zeros_like(short_ev))
        batch["short_brand"] = torch.where(short_mk, self.ev_brand[short_ev], torch.zeros_like(short_ev))
        batch["short_type"] = torch.where(short_mk, self.ev_type[short_ev], torch.zeros_like(short_ev))
        batch["short_time_bucket"] = bucket_time_delta(sess_time.unsqueeze(1) - s_times, short_mk)

        batch["item_w2v_table"] = self.item_w2v
        batch["item_cat_table"] = self.item_cat
        batch["item_brand_table"] = self.item_brand
        return batch, c_lens


def build_length_bucketed_batches(
    pack: SplitPack,
    max_batch_size: int = 64,
    cand_budget: int = 6400,
    shuffle: bool = False,
    seed: int = 0,
) -> list[np.ndarray]:
    """Groups sessions of comparable candidate count so `B * max_M <= cand_budget`."""
    n = pack.n_sessions
    if n == 0:
        return []
    c_lens = (pack.cand_ptr[1:] - pack.cand_ptr[:-1]).astype(np.float64)
    if shuffle:
        rng = np.random.default_rng(seed)
        key = c_lens + rng.uniform(-6.0, 6.0, size=n)
        order = np.argsort(key, kind="mergesort")
    else:
        order = np.argsort(c_lens, kind="mergesort")

    batches: list[np.ndarray] = []
    cur: list[int] = []
    cur_max = 0
    for idx in order.tolist():
        ln = int(c_lens[idx])
        next_max = max(cur_max, ln)
        if cur and (len(cur) >= max_batch_size or (len(cur) + 1) * next_max > cand_budget):
            batches.append(np.array(cur, dtype=np.int64))
            cur = [idx]
            cur_max = ln
        else:
            cur.append(idx)
            cur_max = next_max
    if cur:
        batches.append(np.array(cur, dtype=np.int64))

    if shuffle:
        rng_b = np.random.default_rng(seed + 7919)
        perm = rng_b.permutation(len(batches))
        batches = [batches[i] for i in perm.tolist()]
    return batches


@torch.inference_mode()
def predict_split_logits(
    model: nn.Module,
    model_name: str,
    store: GPULookupStore,
    pack: SplitPack,
    max_batch_size: int = 64,
    cand_budget: int = 6400,
) -> list[np.ndarray]:
    """Scores every session in `pack` via length-bucketed GPU batches and restores
    exact `0 .. pack.n_sessions - 1` order.
    """
    model.eval()
    use_bf16 = store.device.type == "cuda" and torch.cuda.is_bf16_supported()
    batches = build_length_bucketed_batches(
        pack, max_batch_size=max_batch_size, cand_budget=cand_budget, shuffle=False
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
    return [x for x in out if x is not None]


def set_global_seed(seed_val: int) -> None:
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)


def train_one_seed(
    model_name: str,
    loss_type: str,
    seed: int,
    ds: KuaiSearchPurchaseDataset,
    store: GPULookupStore,
    epochs: int,
    lr: float,
    weight_decay: float,
    max_batch_size: int,
    cand_budget: int,
    logger: ArtifactLogger,
    max_steps_per_epoch: int | None = None,
) -> dict:
    """Trains one `(model_name, loss_type, seed)` run for `epochs` epochs,
    evaluating on `dev5000` (`first_positive_rank`) after every epoch and selecting
    the best checkpoint strictly by `dev5000` `ALL` MRR.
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

    sample_batches = build_length_bucketed_batches(
        ds.train_split, max_batch_size=max_batch_size, cand_budget=cand_budget, shuffle=False
    )
    steps_per_ep = min(len(sample_batches), max_steps_per_epoch) if max_steps_per_epoch else len(sample_batches)
    total_steps = max(1, steps_per_ep * epochs)

    best_dev_mrr = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    epoch_history: list[dict] = []
    global_step = 0
    t_run = time.time()

    logger.log(
        f"[{model_name.upper()} | loss={loss_type} | seed={seed}] start training: "
        f"epochs={epochs}, steps/ep~{steps_per_ep}, params={n_params:,}, bf16={use_bf16}",
        push=True,
    )

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        batches = build_length_bucketed_batches(
            ds.train_split,
            max_batch_size=max_batch_size,
            cand_budget=cand_budget,
            shuffle=True,
            seed=base_seed + ep * 31,
        )
        if max_steps_per_epoch is not None:
            batches = batches[:max_steps_per_epoch]

        ep_loss_sum = 0.0
        ep_steps = 0
        # Log step 1 (cold start) + every 200 steps per cluster-job-protocol & experiment-loop
        step1_sec: float | None = None
        t_after_step1: float | None = None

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

            global_step += 1
            ep_steps += 1
            ep_loss_sum += float(loss.item())

            if b_i == 1:
                step1_sec = time.time() - t_step0
                t_after_step1 = time.time()
            if b_i == 1 or b_i == min(20, len(batches)) or b_i % 200 == 0 or b_i == len(batches):
                steady_ms = (
                    ((time.time() - t_after_step1) * 1000.0 / max(1, b_i - 1))
                    if (b_i > 1 and t_after_step1 is not None)
                    else ((step1_sec or 0.0) * 1000.0)
                )
                logger.log(
                    f"  [{model_name} s{seed} {loss_type}] ep={ep}/{epochs} "
                    f"step={b_i}/{len(batches)} loss={ep_loss_sum / ep_steps:.4f} "
                    f"lr={cur_lr:.2e} steady_ms/step={steady_ms:.1f} ({time.time() - t_ep:.1f}s)",
                    push=(b_i % 600 == 0 or b_i == len(batches) or b_i == min(20, len(batches))),
                )

        # Evaluate strictly on dev5000 via `first_positive_rank`!
        dev_logits = predict_split_logits(
            model, model_name, store, ds.dev5000_split, max_batch_size=max_batch_size, cand_budget=cand_budget
        )
        dev_res, _, _, _ = evaluate_session_logits(
            dev_logits, ds.dev5000_split.meta_rows, compute_ci=False, include_v7_ref=False
        )
        dev_all = dev_res["ALL"]
        dev_trap = dev_res.get("TRAP", {"mrr": 0.0})
        mean_ep_loss = round(ep_loss_sum / max(1, ep_steps), 5)
        epoch_history.append(
            {
                "epoch": ep,
                "train_loss": mean_ep_loss,
                "dev5000_ALL_mrr": dev_all["mrr"],
                "dev5000_ALL_ndcg10": dev_all["ndcg10"],
                "dev5000_TRAP_mrr": dev_trap["mrr"],
                "epoch_sec": round(time.time() - t_ep, 2),
            }
        )
        is_best = dev_all["mrr"] > best_dev_mrr
        if is_best:
            best_dev_mrr = dev_all["mrr"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        logger.log(
            f"  -> DEV5000 (first_positive_rank) [{model_name} s{seed} {loss_type} ep={ep}]: "
            f"ALL MRR={dev_all['mrr']:.4f} (vs_mp={dev_all['vs_mem_pop']:+.4f}) "
            f"NDCG@10={dev_all['ndcg10']:.4f} R@1={dev_all['r1']:.4f} "
            f"TRAP MRR={dev_trap['mrr']:.4f} {'[NEW BEST]' if is_best else ''}",
            push=True,
        )

    assert best_state is not None
    model.load_state_dict({k: v.to(store.device) for k, v in best_state.items()})

    best_dev_logits = predict_split_logits(
        model, model_name, store, ds.dev5000_split, max_batch_size=max_batch_size, cand_budget=cand_budget
    )
    best_test_logits = predict_split_logits(
        model, model_name, store, ds.test_split, max_batch_size=max_batch_size, cand_budget=cand_budget
    )

    dev_full, dev_table, _, dev_tie_diag = evaluate_session_logits(
        best_dev_logits, ds.dev5000_split.meta_rows, compute_ci=True, include_v7_ref=False
    )
    test_full, test_table, _, test_tie_diag = evaluate_session_logits(
        best_test_logits, ds.test_split.meta_rows, compute_ci=True, include_v7_ref=True
    )

    del model
    if store.device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "loss_type": loss_type,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_dev5000_mrr": best_dev_mrr,
        "train_elapsed_sec": round(time.time() - t_run, 2),
        "epoch_history": epoch_history,
        "dev5000": dev_full,
        "test_19790": test_full,
        "dev5000_tie_audit": dev_tie_diag,
        "test_19790_tie_audit": test_tie_diag,
        "dev_logits": best_dev_logits,
        "test_logits": best_test_logits,
        "dev_ranks_table": dev_table,
        "test_ranks_table": test_table,
        "best_state": best_state,
    }


def run_pipeline(
    model_name: str,
    data_dir: Path,
    dev_split_json: Path,
    out_dir: Path,
    v7_test_ranks_jsonl: Path | None = None,
    cache_dir: Path | None = None,
    artifact_out_prefix: str | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_batch_size: int = 64,
    cand_budget: int = 6400,
    max_steps_per_epoch: int | None = None,
    vocab_min_freq: int = 5,
    w2v_min_count: int = 5,
    w2v_epochs: int = 3,
    w2v_workers: int = 8,
) -> dict:
    """Executes the full leak-free 3-seed purchase-protocol pipeline for `din` or `sim`."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = ArtifactLogger(out_dir=out_dir, artifact_prefix=artifact_out_prefix)
    git_sha = get_git_commit()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    remediation_manifest = {
        "audit_item": "item_37_reopened_second_pi_integrity_remediation",
        "fix_1_product_key_removed": {
            "applied": True,
            "product_key_used": False,
            "detail": (
                "Removed all reads and uses of items.parquet/labels.parquet/user_events.parquet product_key "
                "(dropped all 8 product_key history/prior features -> CAUSAL_FEAT_DIM=30; replaced SIM GSU-Hard "
                "product_key matching with category_key + exact raw stable item_key matching)."
            ),
        },
        "fix_2_first_positive_rank_convention": {
            "applied": True,
            "rank_metric_definition": "first_positive_rank",
            "parquet_rank_column_name": "best_positive_rank",
            "tie_break_rule": "rank_of_gold_over_v7_sid_shuffled_candidates",
            "detail": (
                "Switched all dev5000 loss/checkpoint selection, all dev5000/test_19790 multi-metric evaluations, "
                "and all exported ranks*.parquet files strictly from multi-purchase min_{g in pos_set} rank(g) to "
                "first_positive_rank (first_by[part][sid]['purchase_item_key']), matching v7_alwayson, DCN-v2, "
                "and CatBoost metric definition and 7-column RANKS_ARROW_SCHEMA exactly."
            ),
        },
        "fix_3_train_only_lt_1546477_vocab_and_embeddings": {
            "applied": True,
            "train_cut": TRAIN_CUT,
            "banned_full_corpus_caches": ["prodsearch_v1", "prodsearch_v2", "v420887", "v420888"],
            "detail": (
                "Hard-banned prodsearch_v1/v2 full-corpus w2v/CSR caches; fit Jieba word vocabulary, "
                "128d Skip-Gram Word2Vec embeddings, char-bigram BM25 IDF, and category/brand/seller/query "
                "vocabularies strictly on rows and items observed at time_index < 1,546,477 (zero dev/test scan)."
            ),
        },
    }

    config_obj = {
        "model": model_name,
        "protocol": "kuaisearch_v1.1_purchase_reranking_uncapped_first_positive_rank_clean",
        "git_commit": git_sha,
        "device": str(device),
        "gpu_name": gpu_name,
        "seeds": list(seeds),
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "max_batch_size": max_batch_size,
        "cand_budget": cand_budget,
        "causal_feat_dim": CAUSAL_FEAT_DIM,
        "din_history_k": 50 if model_name == "din" else None,
        "sim_k_gsu": 50 if model_name == "sim" else None,
        "sim_k_soft": 32 if model_name == "sim" else None,
        "sim_k_short": 20 if model_name == "sim" else None,
        "sim_esu_heads": 4 if model_name == "sim" else None,
        "train_cut": TRAIN_CUT,
        "test_cut": TEST_CUT,
        "vocab_min_freq": vocab_min_freq,
        "w2v_min_count": w2v_min_count,
        "w2v_epochs": w2v_epochs,
        "dev_holdout_touched": False,
        "raw_id_maps_loaded": False,
        "product_key_used": False,
        "rank_convention": "first_positive_rank",
        "integrity_remediation": remediation_manifest,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(config_obj, indent=2), encoding="utf-8")
    logger.push_file(cfg_path, "config.json", check=False)
    logger.log(
        f"=== Starting CLEAN Purchase-Protocol {model_name.upper()} on {gpu_name} (commit={git_sha}) ===",
        push=True,
    )

    ds = load_kuaisearch_purchase_dataset(
        data_dir=data_dir,
        dev_split_json_path=dev_split_json,
        v7_test_ranks_jsonl_path=v7_test_ranks_jsonl,
        cache_dir=cache_dir,
        vocab_min_freq=vocab_min_freq,
        w2v_min_count=w2v_min_count,
        w2v_epochs=w2v_epochs,
        w2v_workers=w2v_workers,
        log_fn=lambda m: logger.log(m, push=True),
    )
    config_obj["vocab_and_w2v_manifest"] = ds.vocab_manifest
    cfg_path.write_text(json.dumps(config_obj, indent=2), encoding="utf-8")
    logger.push_file(cfg_path, "config.json", check=False)

    data_prep_sec = round(time.time() - t0, 2)
    logger.log(f"Clean dataset ready in {data_prep_sec}s; transferring lookup store to {device} ...", push=True)
    store = GPULookupStore(ds, device=device)

    expected_dev_sids = ds.dev5000_split.sess_sid.tolist()
    expected_test_sids = ds.test_split.sess_sid.tolist()
    n_dev = ds.dev5000_split.n_sessions
    n_test = ds.test_split.n_sessions

    ablation_loss_dev5000: dict | None = None
    alt_loss_seed0_caveat: dict | None = None
    seed_runs: dict[int, dict] = {}

    if model_name == "din":
        logger.log(
            "--- DIN Seed 0 Loss Selection on dev5000 (first_positive_rank): BCEWithLogitsLoss vs Listwise CE ---",
            push=True,
        )
        run_bce_s0 = train_one_seed(
            model_name="din",
            loss_type="bce",
            seed=seeds[0],
            ds=ds,
            store=store,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            max_batch_size=max_batch_size,
            cand_budget=cand_budget,
            logger=logger,
            max_steps_per_epoch=max_steps_per_epoch,
        )
        run_ce_s0 = train_one_seed(
            model_name="din",
            loss_type="listwise_ce",
            seed=seeds[0],
            ds=ds,
            store=store,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            max_batch_size=max_batch_size,
            cand_budget=cand_budget,
            logger=logger,
            max_steps_per_epoch=max_steps_per_epoch,
        )
        if run_ce_s0["best_dev5000_mrr"] >= run_bce_s0["best_dev5000_mrr"]:
            selected_loss = "listwise_ce"
            winner_s0, loser_s0 = run_ce_s0, run_bce_s0
        else:
            selected_loss = "bce"
            winner_s0, loser_s0 = run_bce_s0, run_ce_s0

        ablation_loss_dev5000 = {
            "selection_split": "dev5000",
            "selection_metric": "ALL.mrr (first_positive_rank)",
            "selected_loss": selected_loss,
            "bce": {
                "best_epoch": run_bce_s0["best_epoch"],
                "best_dev5000_mrr": run_bce_s0["best_dev5000_mrr"],
                "epoch_history": run_bce_s0["epoch_history"],
                "dev5000": run_bce_s0["dev5000"],
            },
            "listwise_ce": {
                "best_epoch": run_ce_s0["best_epoch"],
                "best_dev5000_mrr": run_ce_s0["best_dev5000_mrr"],
                "epoch_history": run_ce_s0["epoch_history"],
                "dev5000": run_ce_s0["dev5000"],
            },
        }
        alt_loss_seed0_caveat = {
            "note": (
                "Seed-0 evaluation of non-selected DIN loss formulation (reported as honest caveat; "
                "winner selected strictly on dev5000 ALL first_positive_rank MRR)."
            ),
            "loss_type": loser_s0["loss_type"],
            "best_epoch": loser_s0["best_epoch"],
            "best_dev5000_mrr": loser_s0["best_dev5000_mrr"],
            "dev5000_ALL": loser_s0["dev5000"]["ALL"],
            "test_19790_ALL": loser_s0["test_19790"]["ALL"],
            "test_19790_TRAP": loser_s0["test_19790"].get("TRAP"),
        }
        logger.log(
            f"DIN Loss Selection locked on dev5000 (first_positive_rank): winner={selected_loss} "
            f"(dev5000 MRR: listwise_ce={run_ce_s0['best_dev5000_mrr']:.4f} vs bce={run_bce_s0['best_dev5000_mrr']:.4f})",
            push=True,
        )
        del loser_s0
        seed_runs[seeds[0]] = winner_s0
    else:
        selected_loss = "listwise_ce"
        seed_runs[seeds[0]] = train_one_seed(
            model_name="sim",
            loss_type=selected_loss,
            seed=seeds[0],
            ds=ds,
            store=store,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            max_batch_size=max_batch_size,
            cand_budget=cand_budget,
            logger=logger,
            max_steps_per_epoch=max_steps_per_epoch,
        )

    def _export_seed_artifacts(sd: int, run_rec: dict, is_primary_seed0: bool = False) -> None:
        te_s_path = write_and_verify_ranks_parquet(
            run_rec["test_ranks_table"],
            out_dir / f"ranks_s{sd}.parquet",
            expected_rows=n_test,
            expected_sids=expected_test_sids,
        )
        dv_s_path = write_and_verify_ranks_parquet(
            run_rec["dev_ranks_table"],
            out_dir / f"dev5000_ranks_s{sd}.parquet",
            expected_rows=n_dev,
            expected_sids=expected_dev_sids,
        )
        logger.push_file(te_s_path, f"ranks_s{sd}.parquet")
        logger.push_file(dv_s_path, f"dev5000_ranks_s{sd}.parquet")
        if is_primary_seed0:
            primary_path = write_and_verify_ranks_parquet(
                run_rec["test_ranks_table"],
                out_dir / "ranks.parquet",
                expected_rows=n_test,
                expected_sids=expected_test_sids,
            )
            logger.push_file(primary_path, "ranks.parquet")
        partial_path = out_dir / f"metrics_seed_s{sd}.json"
        partial_path.write_text(
            json.dumps(
                {
                    "model": model_name,
                    "seed": sd,
                    "loss_type": run_rec["loss_type"],
                    "best_epoch": run_rec["best_epoch"],
                    "best_dev5000_mrr": run_rec["best_dev5000_mrr"],
                    "dev5000_ALL": run_rec["dev5000"]["ALL"],
                    "dev5000_TRAP": run_rec["dev5000"].get("TRAP"),
                    "test_19790_ALL": run_rec["test_19790"]["ALL"],
                    "test_19790_TRAP": run_rec["test_19790"].get("TRAP"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.push_file(partial_path, f"metrics_seed_s{sd}.json")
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
        logger.push_file(ckpt_path, f"{model_name}_best_s{sd}.pt")
        run_rec.pop("best_state", None)
        logger.log(
            f"Streamed seed {sd} clean ranks_s{sd}.parquet ({n_test} rows) + checkpoint to S3! "
            f"DEV5000 ALL MRR={run_rec['dev5000']['ALL']['mrr']:.4f} | "
            f"TEST ALL MRR={run_rec['test_19790']['ALL']['mrr']:.4f} "
            f"(vs_mem_pop={run_rec['test_19790']['ALL']['vs_mem_pop']:+.4f})",
            push=True,
        )

    _export_seed_artifacts(seeds[0], seed_runs[seeds[0]], is_primary_seed0=True)

    for sd in seeds[1:]:
        seed_runs[sd] = train_one_seed(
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
            logger=logger,
            max_steps_per_epoch=max_steps_per_epoch,
        )
        _export_seed_artifacts(sd, seed_runs[sd], is_primary_seed0=False)

    ens_dev_logits = ensemble_session_logits([seed_runs[sd]["dev_logits"] for sd in seeds])
    ens_test_logits = ensemble_session_logits([seed_runs[sd]["test_logits"] for sd in seeds])

    ens_dev_res, ens_dev_tbl, _, ens_dev_ties = evaluate_session_logits(
        ens_dev_logits, ds.dev5000_split.meta_rows, compute_ci=True, include_v7_ref=False
    )
    ens_test_res, ens_test_tbl, _, ens_test_ties = evaluate_session_logits(
        ens_test_logits, ds.test_split.meta_rows, compute_ci=True, include_v7_ref=True
    )

    ens_te_path = write_and_verify_ranks_parquet(
        ens_test_tbl,
        out_dir / "ranks_ens3.parquet",
        expected_rows=n_test,
        expected_sids=expected_test_sids,
    )
    ens_dv_path = write_and_verify_ranks_parquet(
        ens_dev_tbl,
        out_dir / "dev5000_ranks_ens3.parquet",
        expected_rows=n_dev,
        expected_sids=expected_dev_sids,
    )
    logger.push_file(ens_te_path, "ranks_ens3.parquet")
    logger.push_file(ens_dv_path, "dev5000_ranks_ens3.parquet")

    per_seed_summary: dict[str, dict] = {}
    for sd in seeds:
        r = seed_runs[sd]
        per_seed_summary[f"s{sd}"] = {
            "seed": sd,
            "loss_type": r["loss_type"],
            "params": r["params"],
            "best_epoch": r["best_epoch"],
            "best_dev5000_mrr": r["best_dev5000_mrr"],
            "train_elapsed_sec": r["train_elapsed_sec"],
            "epoch_history": r["epoch_history"],
            "dev5000": r["dev5000"],
            "test_19790": r["test_19790"],
            "tie_audit": {
                "dev5000": r["dev5000_tie_audit"],
                "test_19790": r["test_19790_tie_audit"],
            },
        }

    mean_std_dev = summarize_3seed_mean_std([seed_runs[sd]["dev5000"] for sd in seeds])
    mean_std_test = summarize_3seed_mean_std([seed_runs[sd]["test_19790"] for sd in seeds])

    blocked_before = (
        {"test_3seed_mean_mrr": 0.3642, "test_ens3_mrr": 0.3662, "dev5000_3seed_mean_mrr": 0.3536, "dev5000_ens3_mrr": 0.3553}
        if model_name == "din"
        else {"test_3seed_mean_mrr": 0.3712, "test_ens3_mrr": 0.3756, "dev5000_3seed_mean_mrr": 0.3543, "dev5000_ens3_mrr": 0.3575}
    )

    wall_clock_sec = round(time.time() - t0, 2)
    summary = {
        "model": model_name,
        "paper_ref": (
            "Zhou et al., KDD 2018 (Deep Interest Network)"
            if model_name == "din"
            else "Pi et al., CIKM 2020 (Search-based Interest Model with GSU + ESU)"
        ),
        "dataset": "KuaiSearch v1.1",
        "protocol": "purchase_reranking_uncapped_first_positive_rank_clean",
        "git_commit": git_sha,
        "device": str(device),
        "gpu_name": gpu_name,
        "dev_holdout_touched": False,
        "raw_id_maps_loaded": False,
        "product_key_used": False,
        "rank_convention": "first_positive_rank",
        "integrity_remediation": remediation_manifest,
        "vocab_and_w2v_manifest": ds.vocab_manifest,
        "selected_loss": selected_loss,
        "seeds": list(seeds),
        "epochs_per_seed": epochs,
        "n_train_sessions": ds.train_split.n_sessions,
        "n_dev5000_sessions": n_dev,
        "n_test_19790_sessions": n_test,
        "n_uncapped_user_events": ds.user_events.num_events,
        "data_prep_sec": data_prep_sec,
        "wall_clock_sec": wall_clock_sec,
        "blocked_before_comparison": {
            "blocked_v2": blocked_before,
            "clean_v2": {
                "dev5000_3seed_mean_mrr": mean_std_dev["ALL"]["mrr_mean"],
                "dev5000_ens3_mrr": ens_dev_res["ALL"]["mrr"],
                "test_3seed_mean_mrr": mean_std_test["ALL"]["mrr_mean"],
                "test_ens3_mrr": ens_test_res["ALL"]["mrr"],
            },
            "delta_clean_minus_blocked": {
                "dev5000_3seed_mean_mrr": round(mean_std_dev["ALL"]["mrr_mean"] - blocked_before["dev5000_3seed_mean_mrr"], 4),
                "dev5000_ens3_mrr": round(ens_dev_res["ALL"]["mrr"] - blocked_before["dev5000_ens3_mrr"], 4),
                "test_3seed_mean_mrr": round(mean_std_test["ALL"]["mrr_mean"] - blocked_before["test_3seed_mean_mrr"], 4),
                "test_ens3_mrr": round(ens_test_res["ALL"]["mrr"] - blocked_before["test_ens3_mrr"], 4),
            },
        },
        "ablation_loss_dev5000": ablation_loss_dev5000,
        "alternative_loss_seed0_caveat": alt_loss_seed0_caveat,
        "per_seed": per_seed_summary,
        "mean_std_3seed": {
            "dev5000": mean_std_dev,
            "test_19790": mean_std_test,
        },
        "ens3": {
            "dev5000": ens_dev_res,
            "test_19790": ens_test_res,
            "tie_audit": {
                "dev5000": ens_dev_ties,
                "test_19790": ens_test_ties,
            },
        },
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.push_file(summary_path, "summary.json")

    logger.log(
        f"=== COMPLETED CLEAN {model_name.upper()} ({wall_clock_sec}s) | "
        f"3-seed mean TEST MRR={mean_std_test['ALL']['mrr_mean']:.4f}±{mean_std_test['ALL']['mrr_std']:.4f} | "
        f"ENS3 TEST MRR={ens_test_res['ALL']['mrr']:.4f} (vs_mem_pop={ens_test_res['ALL']['vs_mem_pop']:+.4f} "
        f"CI={ens_test_res['ALL']['vs_mem_pop_ci']}) | "
        f"TRAP ENS3 MRR={ens_test_res['TRAP']['mrr']:.4f} ===",
        push=True,
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["din", "sim"], required=True)
    p.add_argument("--data_dir", type=Path, default=None)
    p.add_argument("--dev_split_json", type=Path, default=None)
    p.add_argument("--v7_test_ranks_jsonl", type=Path, default=None)
    p.add_argument("--cache_dir", type=Path, default=None)
    p.add_argument("--out_dir", type=Path, default=Path("/tmp/din_sim_clean_out"))
    p.add_argument("--artifact_out_prefix", type=str, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_batch_size", type=int, default=64)
    p.add_argument("--cand_budget", type=int, default=6400)
    p.add_argument("--max_steps_per_epoch", type=int, default=None)
    p.add_argument("--vocab_min_freq", type=int, default=5)
    p.add_argument("--w2v_min_count", type=int, default=5)
    p.add_argument("--w2v_epochs", type=int, default=3)
    p.add_argument("--w2v_workers", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="Run end-to-end smoke test on synthetic v1.1 fixture")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.smoke:
        tmp = Path(tempfile.mkdtemp(prefix=f"ks_v11_clean_smoke_{args.model}_"))
        paths = write_synthetic_kuaisearch_v11_fixture(tmp / "data")
        args.data_dir = paths["data_dir"]
        args.dev_split_json = paths["dev_split_json"]
        args.v7_test_ranks_jsonl = paths["v7_test_ranks_jsonl"]
        args.cache_dir = tmp / "clean_cache"
        args.out_dir = tmp / "out"
        args.epochs = 2
        args.max_steps_per_epoch = 6
        args.w2v_workers = 1
    if args.data_dir is None or args.dev_split_json is None:
        raise SystemExit("--data_dir and --dev_split_json are required unless --smoke is set")

    return run_pipeline(
        model_name=args.model,
        data_dir=args.data_dir,
        dev_split_json=args.dev_split_json,
        out_dir=args.out_dir,
        v7_test_ranks_jsonl=args.v7_test_ranks_jsonl,
        cache_dir=args.cache_dir,
        artifact_out_prefix=args.artifact_out_prefix,
        seeds=tuple(args.seeds),
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_batch_size=args.max_batch_size,
        cand_budget=args.cand_budget,
        max_steps_per_epoch=args.max_steps_per_epoch,
        vocab_min_freq=args.vocab_min_freq,
        w2v_min_count=args.w2v_min_count,
        w2v_epochs=args.w2v_epochs,
        w2v_workers=args.w2v_workers,
    )


if __name__ == "__main__":
    main()
