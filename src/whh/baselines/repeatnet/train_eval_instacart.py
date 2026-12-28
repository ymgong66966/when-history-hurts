"""3-seed RepeatNet (Full-Prior & Pure-Sequence Control) training, strict dev5000 checkpoint selection,
incremental S3 streaming export, and ens3 evaluation on the Instacart English Benchmark v1.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from .data import (
    POOL_GATE_DIM,
    PRIOR_DIM,
    GPUCollator,
    PackedSplit,
    SharedCatalogTables,
)
from .instacart_data import InstacartSplitMeta, load_and_pack_instacart
from .instacart_metrics import (
    aggregate_instacart_seed_mean_std,
    eval_and_materialize_instacart_session,
    summarize_instacart_records,
    write_instacart_ranks_parquet,
)
from .model import RepeatNetConfig, RepeatNetReranker, multi_positive_nll_loss
from .train_eval import (
    _verify_batch_probabilities,
    make_bucketed_train_batches,
    artifact_upload_file,
    set_global_seed,
)


def _slice_packed_split_prefix(
    split: PackedSplit,
    meta: InstacartSplitMeta,
    max_n: int,
) -> tuple[PackedSplit, InstacartSplitMeta]:
    """Takes the first `max_n` sessions for fast smoke verification without touching production data."""
    n = min(len(split), max_n)
    h_end = int(split.hist_indptr[n])
    c_end = int(split.cand_indptr[n])
    sub_sp = PackedSplit(
        name=split.name,
        session_ids=split.session_ids[:n],
        user_keys=split.user_keys[:n],
        cls_list=split.cls_list[:n],
        trap=split.trap[:n],
        mp_rk=split.mp_rk[:n],
        mp_rr=split.mp_rr[:n],
        v7_rr=None,
        query_bank_idx=split.query_bank_idx[:n],
        pool_gate_feats=split.pool_gate_feats[:n],
        hist_indptr=split.hist_indptr[: n + 1].copy(),
        hist_local_item=split.hist_local_item[:h_end],
        hist_query_idx=split.hist_query_idx[:h_end],
        hist_type_id=split.hist_type_id[:h_end],
        hist_recency=split.hist_recency[:h_end],
        cand_indptr=split.cand_indptr[: n + 1].copy(),
        cand_local_item=split.cand_local_item[:c_end],
        cand_priors=split.cand_priors[:c_end],
        cand_base_prior=split.cand_base_prior[:c_end],
        cand_is_pos=split.cand_is_pos[:c_end],
    )
    sub_meta = InstacartSplitMeta(
        part=meta.part[:n],
        release_split=meta.release_split[:n],
        time_index=meta.time_index[:n],
        in_memory=meta.in_memory[:n],
        first_pos_raw_key=meta.first_pos_raw_key[:n],
        cand_raw_keys=meta.cand_raw_keys[:c_end],
        ref_baselines={k: v[:n] for k, v in meta.ref_baselines.items()},
    )
    return sub_sp, sub_meta


def _records_from_instacart_flat_scores(
    split: PackedSplit,
    meta: InstacartSplitMeta,
    flat_log_probs: np.ndarray,
    gate_probs: np.ndarray,
    has_rep_arr: np.ndarray,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i in range(len(split)):
        sid = int(split.session_ids[i])
        cs = int(split.cand_indptr[i])
        ce = int(split.cand_indptr[i + 1])
        cands = meta.cand_raw_keys[cs:ce].tolist()
        lp = flat_log_probs[cs:ce].tolist()
        # Hard rule (a): use single `first_positive_rank` ({first_pos}) EXCLUSIVELY for all selection/eval/export!
        first_pos_singleton = {int(meta.first_pos_raw_key[i])}

        ev = eval_and_materialize_instacart_session(
            session_id=sid,
            cands=cands,
            scores=lp,
            pos_set=first_pos_singleton,
            materialize=True,
        )
        records.append(
            {
                "session_id": sid,
                "user_key": split.user_keys[i],
                "part": meta.part[i],
                "release_split": meta.release_split[i],
                "time_index": int(meta.time_index[i]),
                "in_memory": bool(meta.in_memory[i]),
                "cls": split.cls_list[i],
                "trap": bool(split.trap[i]),
                "n_candidates": len(cands),
                "missing": False,
                "p_repeat_gate": float(gate_probs[i]),
                "has_repeat_cand": bool(has_rep_arr[i]),
                **ev,
            }
        )
    return records


@torch.inference_mode()
def evaluate_instacart_split(
    model: RepeatNetReranker,
    collator: GPUCollator,
    split: PackedSplit,
    meta: InstacartSplitMeta,
    batch_size: int = 512,
    compute_ci: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Scores every session in `split` on GPU and computes exact-expectation metrics & CIs."""
    model.eval()
    n = len(split)
    counts = split.cand_counts
    order = np.argsort(counts, kind="mergesort")

    flat_probs = np.empty(int(split.cand_indptr[-1]), dtype=np.float64)
    flat_log_probs = np.empty(int(split.cand_indptr[-1]), dtype=np.float64)
    gate_probs = np.empty(n, dtype=np.float32)
    has_rep_arr = np.empty(n, dtype=np.bool_)

    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        batch = collator.collate(split, idx)
        out = model(batch)
        _verify_batch_probabilities(out, atol=1e-4)

        probs_np = out["probs"].detach().cpu().numpy().astype(np.float64)
        lprobs_np = out["log_probs"].detach().cpu().numpy().astype(np.float64)
        gates_np = out["p_repeat_gate"].detach().cpu().numpy().astype(np.float32)
        has_rep_np = out["has_repeat_support"].detach().cpu().numpy().astype(np.bool_)

        for local_b, row_i in enumerate(idx.tolist()):
            cs = int(split.cand_indptr[row_i])
            ce = int(split.cand_indptr[row_i + 1])
            cl = ce - cs
            p_slice = probs_np[local_b, :cl]
            p_sum = float(p_slice.sum())
            if abs(p_sum - 1.0) >= 1e-5:
                raise AssertionError(f"Eval session {split.session_ids[row_i]} sum(P)={p_sum} != 1.0")
            flat_probs[cs:ce] = p_slice / p_sum
            flat_log_probs[cs:ce] = lprobs_np[local_b, :cl]
            gate_probs[row_i] = gates_np[local_b]
            has_rep_arr[row_i] = has_rep_np[local_b]

    records = _records_from_instacart_flat_scores(split, meta, flat_log_probs, gate_probs, has_rep_arr)
    summary = summarize_instacart_records(
        records,
        ref_baselines=meta.ref_baselines,
        compute_ci=compute_ci,
    )
    return summary, records, flat_probs, gate_probs


def evaluate_instacart_ensemble(
    split: PackedSplit,
    meta: InstacartSplitMeta,
    seed_flat_probs: list[np.ndarray],
    seed_gate_probs: list[np.ndarray],
    has_rep_arr: np.ndarray,
    compute_ci: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Computes exact probability-mixture ensemble P_ens(c) = mean_s P_s(c)."""
    k = float(len(seed_flat_probs))
    ens_probs = sum(seed_flat_probs) / k
    ens_gates = (sum(g.astype(np.float64) for g in seed_gate_probs) / k).astype(np.float32)

    for i in range(len(split)):
        cs = int(split.cand_indptr[i])
        ce = int(split.cand_indptr[i + 1])
        s_val = float(ens_probs[cs:ce].sum())
        if abs(s_val - 1.0) >= 1e-5:
            raise AssertionError(f"Ensemble probability sum drift at row {i}: {s_val}")

    ens_log_probs = np.log(np.maximum(ens_probs, 1e-300))
    records = _records_from_instacart_flat_scores(split, meta, ens_log_probs, ens_gates, has_rep_arr)
    summary = summarize_instacart_records(
        records,
        ref_baselines=meta.ref_baselines,
        compute_ci=compute_ci,
    )
    return summary, records


def train_and_evaluate_instacart_seeds(
    catalog: SharedCatalogTables,
    train_split: PackedSplit,
    dev_split: PackedSplit,
    test_split: PackedSplit,
    dev_meta: InstacartSplitMeta,
    test_meta: InstacartSplitMeta,
    data_stats: dict[str, Any],
    out_dir: str | Path,
    artifact_out_prefix: str | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 6,
    batch_size: int = 512,
    eval_batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    d_model: int = 256,
    dropout: float = 0.1,
    history_limit: int = 200,
    pure_sequence: bool = False,
    max_train_steps: int | None = None,
    max_eval_sessions: int | None = None,
    skip_test_eval: bool = False,
    device: str | None = None,
    git_commit: str = "unknown",
    t0_global: float | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Runs multi-seed RepeatNet training on Instacart v1, freezes dev5000 selection, and exports test."""
    is_smoke = (max_train_steps is not None) or (max_eval_sessions is not None) or skip_test_eval
    if is_smoke and artifact_out_prefix:
        norm_pfx = artifact_out_prefix.rstrip("/")
        for prod_tail in (
            "/baselines_v2_instacart/repeatnet",
            "/baselines_v2_instacart/repeatnet_pure_seq",
            "/baselines_v2_instacart_v2/repeatnet",
            "/baselines_v2_instacart_v2/repeatnet_pure_seq",
        ):
            if norm_pfx.endswith(prod_tail):
                raise ValueError(
                    f"Refusing to write smoke/truncated run into production S3 prefix: {artifact_out_prefix}"
                )

    t_run0 = t0_global if t0_global is not None else time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if max_eval_sessions is not None:
        dev_split, dev_meta = _slice_packed_split_prefix(dev_split, dev_meta, max_eval_sessions)
        if not skip_test_eval:
            test_split, test_meta = _slice_packed_split_prefix(test_split, test_meta, max_eval_sessions)

    collator = GPUCollator(catalog, history_limit=history_limit, device=device)
    model_cfg = RepeatNetConfig(
        w2v_dim=int(catalog.item_w2v.shape[1]),
        num_categories=max(4, catalog.num_categories),
        num_brands=max(4, catalog.num_brands),
        num_sellers=max(4, catalog.num_sellers),
        prior_dim=PRIOR_DIM,
        pool_gate_dim=POOL_GATE_DIM,
        d_model=d_model,
        dropout=dropout,
        pure_sequence=pure_sequence,
    )
    n_params = sum(p.numel() for p in RepeatNetReranker(model_cfg).parameters())

    method_name = (
        "RepeatNet Pure-Sequence Control (Ren et al., AAAI 2019; zero handcrafted priors)"
        if pure_sequence
        else "RepeatNet (Ren et al., AAAI 2019; with strictly < N_u train-only feature-prior augmentation)"
    )

    est_steps_per_ep = math.ceil(len(train_split) / float(batch_size))
    if max_train_steps is not None:
        est_steps_per_ep = min(est_steps_per_ep, max_train_steps)

    run_config = {
        "method": method_name,
        "pure_sequence": pure_sequence,
        "handcrafted_priors_enabled": not pure_sequence,
        "dataset": f"Instacart English Benchmark ({data_stats.get('benchmark', 'english_bench_instacart_v2')})",
        "is_smoke": is_smoke,
        "seeds": list(seeds),
        "epochs": epochs,
        "steps_per_epoch": est_steps_per_ep,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "d_model": d_model,
        "dropout": dropout,
        "history_limit": history_limit,
        "n_parameters": n_params,
        "device": device,
        "git_commit": git_commit,
        "artifact_out_prefix": artifact_out_prefix,
        "dev_holdout_touched": False,
        "data_stats": data_stats,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    if artifact_out_prefix:
        artifact_upload_file(cfg_path, f"{artifact_out_prefix.rstrip('/')}/config.json", log_fn=log_fn)

    log_fn(
        f"[config] params={n_params:,}, train_n={len(train_split):,}, dev5000_n={len(dev_split):,}, "
        f"test_n={len(test_split):,} (skip_test={skip_test_eval}), steps/ep={est_steps_per_ep}, "
        f"step0_dev5000_mem_pop_mrr={data_stats['step0_anchors_dev5000']['mem_pop_mrr']:.4f}"
    )

    expected_dev_sids = dev_split.session_ids.tolist()
    expected_test_sids = test_split.session_ids.tolist()

    per_seed_dev_summaries: dict[str, dict[str, Any]] = {}
    per_seed_test_summaries: dict[str, dict[str, Any]] = {}
    per_seed_meta: dict[str, dict[str, Any]] = {}

    dev_flat_probs_list: list[np.ndarray] = []
    dev_gates_list: list[np.ndarray] = []
    test_flat_probs_list: list[np.ndarray] = []
    test_gates_list: list[np.ndarray] = []
    dev_has_rep_ref: np.ndarray | None = None
    test_has_rep_ref: np.ndarray | None = None

    for seed in seeds:
        s_tag = f"s{seed}"
        t_seed0 = time.time()
        log_fn(
            f"\n=== [RepeatNet-Instacart seed={seed} pure_seq={pure_sequence}] "
            f"Training {epochs} epochs ({est_steps_per_ep} steps/ep, bs={batch_size}, d={d_model}, dev={device}) ==="
        )
        set_global_seed(10000 + seed * 997)
        model = RepeatNetReranker(model_cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        total_steps = max(1, est_steps_per_ep * epochs)
        best_dev_mrr_exact = -1.0
        best_epoch = -1
        best_state: dict[str, torch.Tensor] | None = None
        epoch_curve: list[dict[str, Any]] = []
        global_step = 0

        for ep in range(1, epochs + 1):
            t_ep0 = time.time()
            model.train()
            batches = make_bucketed_train_batches(train_split, batch_size=batch_size, seed=seed * 100 + ep)
            if max_train_steps is not None:
                batches = batches[:max_train_steps]
            n_batches = len(batches)
            running_loss = 0.0
            samples_seen = 0
            step1_ms = 0.0
            t_steady_start = 0.0
            steady_samples = 0

            for b_idx, idx_arr in enumerate(batches, start=1):
                t_b0 = time.time()
                prog = global_step / float(max(1, total_steps))
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                batch = collator.collate(train_split, idx_arr)
                out = model(batch)
                if b_idx == 1:
                    _verify_batch_probabilities(out, atol=1e-4)

                loss = multi_positive_nll_loss(out["log_probs_finite"], batch["cand_is_pos"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if device.startswith("cuda") and b_idx in (1, 20):
                    torch.cuda.synchronize()

                step_dt = time.time() - t_b0
                if b_idx == 1:
                    step1_ms = step_dt * 1000.0
                    t_steady_start = time.time()
                else:
                    steady_samples += len(idx_arr)

                running_loss += float(loss.item())
                samples_seen += len(idx_arr)
                global_step += 1

                if b_idx == 20 or (b_idx % 200 == 0) or (b_idx == n_batches):
                    el = max(1e-6, time.time() - t_ep0)
                    sps = samples_seen / el
                    eta = (n_batches - b_idx) * (el / float(b_idx))
                    steady_dt = max(1e-6, time.time() - t_steady_start) if b_idx > 1 else el
                    steady_ms = (steady_dt * 1000.0 / float(max(1, b_idx - 1))) if b_idx > 1 else step1_ms
                    log_fn(
                        f"    [seed={seed} ep={ep} step {b_idx}/{n_batches}] "
                        f"loss={running_loss / b_idx:.4f} sps={sps:.0f} "
                        f"(step1={step1_ms:.1f}ms, steady={steady_ms:.1f}ms/step) "
                        f"elapsed={el:.1f}s eta={eta:.1f}s"
                    )

            mean_tr_loss = running_loss / float(max(1, n_batches))
            # Checkpoint selection STRICTLY on dev5000 (NEVER dev_holdout, NEVER test!)
            dv_sum, _, _, _ = evaluate_instacart_split(
                model, collator, dev_split, dev_meta, batch_size=eval_batch_size, compute_ci=False
            )
            dv_all = dv_sum["ALL"]
            dv_trap = dv_sum["TRAP"]
            ep_sec = time.time() - t_ep0
            epoch_curve.append(
                {
                    "epoch": ep,
                    "train_nll": round(mean_tr_loss, 5),
                    "dev5000_all_mrr": dv_all["mrr"],
                    "dev5000_all_mrr_exact": dv_all["mrr_exact"],
                    "dev5000_all_ndcg10": dv_all["ndcg10"],
                    "dev5000_all_r1": dv_all["r1"],
                    "dev5000_trap_mrr": dv_trap.get("mrr", 0.0),
                    "dev5000_vs_mem_pop": dv_all.get("vs_mem_pop", 0.0),
                    "dev5000_mean_p_repeat_gate": dv_all["mean_p_repeat_gate"],
                    "epoch_sec": round(ep_sec, 2),
                }
            )
            log_fn(
                f"  [seed={seed} ep={ep}/{epochs} {ep_sec:.1f}s] train_nll={mean_tr_loss:.4f} | "
                f"DEV5000 ALL MRR={dv_all['mrr']:.4f} (exact={dv_all['mrr_exact']:.6f}, "
                f"vs_mp={dv_all.get('vs_mem_pop', 0.0):+.4f}) NDCG10={dv_all['ndcg10']:.4f} "
                f"R@1={dv_all['r1']:.4f} | TRAP MRR={dv_trap.get('mrr', 0.0):.4f} | "
                f"gate={dv_all['mean_p_repeat_gate']:.4f}"
            )

            if dv_all["mrr_exact"] > best_dev_mrr_exact:
                best_dev_mrr_exact = dv_all["mrr_exact"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        # Freeze dev5000 checkpoint selection before touching test!
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        ckpt_path = out_dir / f"repeatnet_{s_tag}_best.pt"
        torch.save(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "best_dev5000_mrr_exact": best_dev_mrr_exact,
                "config": model_cfg.__dict__,
                "state_dict": best_state,
            },
            ckpt_path,
        )

        dv_best_sum, dv_best_recs, dv_flat_p, dv_gates = evaluate_instacart_split(
            model, collator, dev_split, dev_meta, batch_size=eval_batch_size, compute_ci=True
        )
        dev_flat_probs_list.append(dv_flat_p)
        dev_gates_list.append(dv_gates)
        if dev_has_rep_ref is None:
            dev_has_rep_ref = np.array([r["has_repeat_cand"] for r in dv_best_recs], dtype=np.bool_)

        dv_pq_path = out_dir / f"dev5000_ranks_{s_tag}.parquet"
        write_instacart_ranks_parquet(dv_best_recs, str(dv_pq_path), expected_sids=expected_dev_sids)
        if artifact_out_prefix:
            artifact_upload_file(dv_pq_path, f"{artifact_out_prefix.rstrip('/')}/dev5000_ranks_{s_tag}.parquet", log_fn=log_fn)

        per_seed_dev_summaries[s_tag] = dv_best_sum

        if not skip_test_eval:
            te_best_sum, te_best_recs, te_flat_p, te_gates = evaluate_instacart_split(
                model, collator, test_split, test_meta, batch_size=eval_batch_size, compute_ci=True
            )
            test_flat_probs_list.append(te_flat_p)
            test_gates_list.append(te_gates)
            if test_has_rep_ref is None:
                test_has_rep_ref = np.array([r["has_repeat_cand"] for r in te_best_recs], dtype=np.bool_)

            te_pq_path = out_dir / f"ranks_{s_tag}.parquet"
            write_instacart_ranks_parquet(te_best_recs, str(te_pq_path), expected_sids=expected_test_sids)
            if artifact_out_prefix:
                artifact_upload_file(te_pq_path, f"{artifact_out_prefix.rstrip('/')}/ranks_{s_tag}.parquet", log_fn=log_fn)

            if seed == seeds[0]:
                canon_pq_path = out_dir / "ranks.parquet"
                write_instacart_ranks_parquet(te_best_recs, str(canon_pq_path), expected_sids=expected_test_sids)
                if artifact_out_prefix:
                    artifact_upload_file(canon_pq_path, f"{artifact_out_prefix.rstrip('/')}/ranks.parquet", log_fn=log_fn)

            per_seed_test_summaries[s_tag] = te_best_sum

        seed_sec = time.time() - t_seed0
        per_seed_meta[s_tag] = {
            "seed": seed,
            "best_epoch": best_epoch,
            "best_dev5000_mrr_exact": best_dev_mrr_exact,
            "pure_sequence": pure_sequence,
            "beta_exact_item_learned": round(float(model.beta_exact_item.item()), 4),
            "alpha_base_prior_learned": round(float(model.alpha_base_prior.item()), 4),
            "beta_w2v_qc_learned": (
                round(float(model.beta_w2v_qc.item()), 4) if model.beta_w2v_qc is not None else None
            ),
            "seed_elapsed_sec": round(seed_sec, 2),
            "epoch_curve": epoch_curve,
        }

        if not skip_test_eval:
            te_all = per_seed_test_summaries[s_tag]["ALL"]
            te_trap = per_seed_test_summaries[s_tag]["TRAP"]
            log_fn(
                f"=== [RepeatNet-Instacart {s_tag} DONE in {seed_sec:.1f}s | best_ep={best_epoch}] "
                f"TEST ALL MRR={te_all['mrr']:.4f} CI={te_all.get('mrr_ci')} "
                f"(vs_mp={te_all.get('vs_mem_pop', 0.0):+.4f} CI={te_all.get('vs_mem_pop_ci')}) "
                f"NDCG5={te_all['ndcg5']:.4f} NDCG10={te_all['ndcg10']:.4f} "
                f"R@1={te_all['r1']:.4f} R@3={te_all['r3']:.4f} R@5={te_all['r5']:.4f} R@10={te_all['r10']:.4f} | "
                f"TRAP MRR={te_trap.get('mrr', 0.0):.4f} R@1={te_trap.get('r1', 0.0):.4f} "
                f"gate={te_trap.get('mean_p_repeat_gate', 0.0):.4f} ==="
            )

        # Incremental summary.json streaming after every seed
        partial_summary: dict[str, Any] = {
            "method": method_name,
            "pure_sequence": pure_sequence,
            "handcrafted_priors_enabled": not pure_sequence,
            "dataset": f"Instacart English Benchmark ({data_stats.get('benchmark', 'english_bench_instacart_v2')})",
            "is_smoke": is_smoke,
            "status": "in_progress" if seed != seeds[-1] else "finalizing_ensemble",
            "completed_seeds": list(per_seed_meta.keys()),
            "dev_holdout_touched": False,
            "git_commit": git_commit,
            "data_stats": data_stats,
            "seed_training_details": per_seed_meta,
            "dev5000": {"n_sessions": len(dev_split), "per_seed": per_seed_dev_summaries},
            "test": {"n_sessions": 0 if skip_test_eval else len(test_split), "per_seed": per_seed_test_summaries},
            "wall_clock_sec": round(time.time() - t_run0, 2),
        }
        sum_path = out_dir / "summary.json"
        sum_path.write_text(json.dumps(partial_summary, indent=2), encoding="utf-8")
        if artifact_out_prefix:
            artifact_upload_file(sum_path, f"{artifact_out_prefix.rstrip('/')}/summary.json", log_fn=log_fn)

        del model, optimizer, best_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert dev_has_rep_ref is not None
    ens_tag = f"ens{len(seeds)}"
    dv_ens_sum, dv_ens_recs = evaluate_instacart_ensemble(
        dev_split, dev_meta, dev_flat_probs_list, dev_gates_list, dev_has_rep_ref, compute_ci=True
    )
    dv_ens_pq = out_dir / f"dev5000_ranks_{ens_tag}.parquet"
    write_instacart_ranks_parquet(dv_ens_recs, str(dv_ens_pq), expected_sids=expected_dev_sids)
    if artifact_out_prefix:
        artifact_upload_file(dv_ens_pq, f"{artifact_out_prefix.rstrip('/')}/dev5000_ranks_{ens_tag}.parquet", log_fn=log_fn)
    dv_mean_std = aggregate_instacart_seed_mean_std(list(per_seed_dev_summaries.values()))

    te_block: dict[str, Any] = {"skipped": True}
    if not skip_test_eval:
        assert test_has_rep_ref is not None
        te_ens_sum, te_ens_recs = evaluate_instacart_ensemble(
            test_split, test_meta, test_flat_probs_list, test_gates_list, test_has_rep_ref, compute_ci=True
        )
        te_ens_pq = out_dir / f"ranks_{ens_tag}.parquet"
        write_instacart_ranks_parquet(te_ens_recs, str(te_ens_pq), expected_sids=expected_test_sids)
        if artifact_out_prefix:
            artifact_upload_file(te_ens_pq, f"{artifact_out_prefix.rstrip('/')}/ranks_{ens_tag}.parquet", log_fn=log_fn)
        te_mean_std = aggregate_instacart_seed_mean_std(list(per_seed_test_summaries.values()))
        te_block = {
            "n_sessions": len(test_split),
            "per_seed": per_seed_test_summaries,
            "mean_std_3seed": te_mean_std,
            ens_tag: te_ens_sum,
        }

    wall_clock_sec = round(time.time() - t_run0, 2)
    final_summary: dict[str, Any] = {
        "method": method_name,
        "pure_sequence": pure_sequence,
        "handcrafted_priors_enabled": not pure_sequence,
        "dataset": f"Instacart English Benchmark ({data_stats.get('benchmark', 'english_bench_instacart_v2')})",
        "is_smoke": is_smoke,
        "status": "completed",
        "positive_rank_rule": "first_positive_rank_exclusively (single first_pos; best_positive_rank banned)",
        "item_grouping_rule": "raw_stable_item_key_only (product_key clustering banned; 1:1 item_key)",
        "corpus_fit_scope": "release_split==train_lt_Nu_only (0 dev5000/dev_holdout/test or unseen item scanning)",
        "tie_rule": "exact_analytic_expectation_over_uniform_permutations_TOL_1e-9",
        "bootstrap_rule": "1000x_user_key_clustered_session_weighted_percentile_95CI_seed_0",
        "seeds": list(seeds),
        "canonical_ranks_parquet_seed": seeds[0],
        "dev_holdout_touched": False,
        "git_commit": git_commit,
        "wall_clock_sec": wall_clock_sec,
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "data_stats": data_stats,
        "seed_training_details": per_seed_meta,
        "dev5000": {
            "n_sessions": len(dev_split),
            "per_seed": per_seed_dev_summaries,
            "mean_std_3seed": dv_mean_std,
            ens_tag: dv_ens_sum,
        },
        "test": te_block,
    }
    sum_path = out_dir / "summary.json"
    sum_path.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    if artifact_out_prefix:
        artifact_upload_file(sum_path, f"{artifact_out_prefix.rstrip('/')}/summary.json", log_fn=log_fn)

    if not skip_test_eval:
        te_e = te_block[ens_tag]["ALL"]
        te_tr = te_block[ens_tag]["TRAP"]
        log_fn(
            f"\n=== [RepeatNet-Instacart {ens_tag} FINAL | pure_seq={pure_sequence}] "
            f"DEV5000 {ens_tag} ALL MRR={dv_ens_sum['ALL']['mrr']:.4f} | "
            f"TEST 3-seed mean={te_block['mean_std_3seed']['ALL']['mrr_mean']:.4f}±"
            f"{te_block['mean_std_3seed']['ALL']['mrr_std']:.4f} | "
            f"TEST {ens_tag} ALL MRR={te_e['mrr']:.4f} CI={te_e.get('mrr_ci')} "
            f"(vs_mp={te_e.get('vs_mem_pop', 0.0):+.4f} CI={te_e.get('vs_mem_pop_ci')}) "
            f"NDCG5={te_e['ndcg5']:.4f} NDCG10={te_e['ndcg10']:.4f} "
            f"R@1={te_e['r1']:.4f} R@3={te_e['r3']:.4f} R@5={te_e['r5']:.4f} R@10={te_e['r10']:.4f} | "
            f"TRAP MRR={te_tr.get('mrr', 0.0):.4f} CI={te_tr.get('mrr_ci')} | "
            f"wall_clock={wall_clock_sec}s ==="
        )
    else:
        log_fn(
            f"\n=== [RepeatNet-Instacart SMOKE DONE | pure_seq={pure_sequence}] "
            f"DEV5000 {ens_tag} ALL MRR={dv_ens_sum['ALL']['mrr']:.4f} | test_unsealed=False | "
            f"wall_clock={wall_clock_sec}s ==="
        )
    return final_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="RepeatNet 3-seed + ens3 training & evaluation on Instacart English Benchmark v1"
    )
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--dev5000_json", type=Path, default=None)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--artifact_out_prefix", type=str, default=None)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--w2v_dim", type=int, default=128)
    p.add_argument("--history_limit", type=int, default=200)
    p.add_argument(
        "--pure-sequence",
        "--disable-handcrafted-priors",
        dest="pure_sequence",
        action="store_true",
        default=False,
        help="Pure-sequence RepeatNet control (zero handcrafted priors / popularity / BM25).",
    )
    p.add_argument(
        "--mask-aisle-category",
        dest="mask_aisle_category",
        action="store_true",
        default=False,
        help="Mask items.category_key / aisle shelf labels when query is aisle name.",
    )
    p.add_argument("--max_train_steps", type=int, default=None)
    p.add_argument("--max_eval_sessions", type=int, default=None)
    p.add_argument("--skip_test_eval", action="store_true", default=False)
    p.add_argument("--no_strict_v1_counts", action="store_true", default=False)
    p.add_argument("--cache_dir", type=Path, default=None)
    p.add_argument("--git_commit", type=str, default="unknown")
    p.add_argument("--live_log_path", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    live_log = args.live_log_path or (args.out_dir / "live.log")

    def log_fn(msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time() - t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(live_log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    log_fn(
        f"Starting RepeatNet Instacart English Benchmark v1 pipeline "
        f"(pure_sequence={args.pure_sequence}, seeds={seeds}, epochs={args.epochs}, "
        f"history_limit={args.history_limit}, max_train_steps={args.max_train_steps}, "
        f"git_commit={args.git_commit})"
    )

    cache_file: Path | None = None
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        tag_mode = "pure" if args.pure_sequence else "full"
        cat_tag = "maskedcat" if args.mask_aisle_category else "cat"
        cache_file = (
            args.cache_dir
            / f"instacart_v2_firstpos_{tag_mode}_{cat_tag}_L{args.history_limit}_w{args.w2v_dim}.pt"
        )

    if cache_file is not None and cache_file.exists() and cache_file.stat().st_size > 0:
        t_c0 = time.time()
        bundle = torch.load(cache_file, map_location="cpu", weights_only=False)
        catalog = bundle["catalog"]
        train_split = bundle["train_split"]
        dev_split = bundle["dev_split"]
        test_split = bundle["test_split"]
        dev_meta = bundle["dev_meta"]
        test_meta = bundle["test_meta"]
        data_stats = bundle["data_stats"]
        log_fn(f"[instacart-data] Loaded packed CSR cache {cache_file} in {time.time() - t_c0:.2f}s")
    else:
        catalog, train_split, dev_split, test_split, dev_meta, test_meta, data_stats = load_and_pack_instacart(
            data_dir=args.data_dir,
            dev5000_json_path=args.dev5000_json,
            history_limit=args.history_limit,
            w2v_dim=args.w2v_dim,
            strict_v1_counts=not args.no_strict_v1_counts,
            pure_sequence=args.pure_sequence,
            mask_aisle_category=args.mask_aisle_category,
            log_fn=log_fn,
        )
        if cache_file is not None:
            tmp_cf = cache_file.with_suffix(".pt.tmp")
            torch.save(
                {
                    "catalog": catalog,
                    "train_split": train_split,
                    "dev_split": dev_split,
                    "test_split": test_split,
                    "dev_meta": dev_meta,
                    "test_meta": test_meta,
                    "data_stats": data_stats,
                },
                tmp_cf,
            )
            tmp_cf.replace(cache_file)
            log_fn(f"[instacart-data] Saved reusable packed CSR cache -> {cache_file}")

    return train_and_evaluate_instacart_seeds(
        catalog=catalog,
        train_split=train_split,
        dev_split=dev_split,
        test_split=test_split,
        dev_meta=dev_meta,
        test_meta=test_meta,
        data_stats=data_stats,
        out_dir=args.out_dir,
        artifact_out_prefix=args.artifact_out_prefix,
        seeds=seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        d_model=args.d_model,
        dropout=args.dropout,
        history_limit=args.history_limit,
        pure_sequence=args.pure_sequence,
        max_train_steps=args.max_train_steps,
        max_eval_sessions=args.max_eval_sessions,
        skip_test_eval=args.skip_test_eval,
        git_commit=args.git_commit,
        t0_global=t0,
        log_fn=log_fn,
    )


if __name__ == "__main__":
    main()
