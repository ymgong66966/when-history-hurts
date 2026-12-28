"""8xL40S DDP Pure-Text Qwen3-Reranker-8B Domain Fine-Tuner with 15-min Checkpoints & Blind Top-24 + V12 OOF Export."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from . import ARTIFACT_DOMAIN_OUT_URI, ARTIFACT_QWEN8B_MODEL_URI, TOP_K_PREFILTER, TRAIN_CUT
from .blind_top24 import assert_select_blind_top24_signature_clean, build_model_2d_gate_features
from .compliance import cgroup_mem_gb, format_cst_eta, now_cst_str, now_utc_str, publish_artifact, verify_artifact_nonempty
from .dataset import MmapDomainTrainSampler, MmapUTF8Bank, build_domain_pure_text_cache
from .metrics_oof import (
    build_records_from_flat_scores,
    evaluate_blind_top24_scores,
    run_v12_5fold_user_oof_fusion,
    score_pair_arrays_ddp,
    subset_eval_npz_for_rows,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)
from .modeling_lora import (
    Qwen3YesNoTemplateTokenizer,
    assert_intact_frozen_lm_head,
    compute_session_rerank_loss,
    extract_lora_state_dict,
    forward_yes_no_scores,
    load_lora_state_dict,
    load_qwen3_reranker_for_domain_ft,
    supports_logits_to_keep,
)


def _cosine_lr(step: int, warmup_steps: int, horizon_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= horizon_steps:
        return min_lr
    prog = float(step - warmup_steps) / float(max(1, horizon_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _load_npz_dict(path: str | Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _build_session_pair_arrays_full(cand_indptr: np.ndarray, query_id: np.ndarray, cand_doc_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = (cand_indptr[1:] - cand_indptr[:-1]).astype(np.int64)
    pair_q = np.repeat(query_id.astype(np.int32), counts)
    return pair_q, cand_doc_id.astype(np.int32)


def _build_session_pair_arrays_top24(
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    query_id: np.ndarray,
    cand_doc_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    counts = (sel_indptr[1:] - sel_indptr[:-1]).astype(np.int64)
    pair_q = np.repeat(query_id.astype(np.int32), counts)
    pair_d = cand_doc_id[sel_global].astype(np.int32)
    return pair_q, pair_d


def evaluate_and_checkpoint_15m(
    ckpt_tag: str,
    opt_step: int,
    cum_train_sec: float,
    sessions_seen: int,
    pairs_seen: int,
    model: torch.nn.Module,
    helper: Qwen3YesNoTemplateTokenizer,
    query_bank: MmapUTF8Bank,
    doc_bank: MmapUTF8Bank,
    dev_eval: dict[str, Any],
    tr_probe_eval: dict[str, Any],
    v12_anchor_lp: np.ndarray | None,
    out_dir: Path,
    artifact_out_dir: str | None,
    device: torch.device,
    eval_max_bs: int,
    rank: int,
    world_size: int,
) -> dict[str, Any]:
    """Runs 8-GPU collective evaluation on `dev5000` (full pool + blind Top-24 + V12 5-fold OOF) & `train_138k` blind Top-24 probe."""
    t_ev0 = time.time()
    dev_q, dev_d = _build_session_pair_arrays_full(dev_eval["cand_indptr"], dev_eval["query_id"], dev_eval["cand_doc_id"])
    dev_full_scores, dev_sc_stats = score_pair_arrays_ddp(
        model=model,
        helper=helper,
        pair_query_ids=dev_q,
        pair_doc_ids=dev_d,
        query_bank=query_bank,
        doc_bank=doc_bank,
        device=device,
        max_batch_size=eval_max_bs,
        rank=rank,
        world_size=world_size,
        tag=f"{ckpt_tag}:dev5000_full",
    )

    pr_q, pr_d = _build_session_pair_arrays_top24(
        tr_probe_eval["sel_top24_indptr"],
        tr_probe_eval["sel_top24_global"],
        tr_probe_eval["query_id"],
        tr_probe_eval["cand_doc_id"],
    )
    pr_top24_scores, pr_sc_stats = score_pair_arrays_ddp(
        model=model,
        helper=helper,
        pair_query_ids=pr_q,
        pair_doc_ids=pr_d,
        query_bank=query_bank,
        doc_bank=doc_bank,
        device=device,
        max_batch_size=eval_max_bs,
        rank=rank,
        world_size=world_size,
        tag=f"{ckpt_tag}:train138k_probe_top24",
    )

    summary_entry: dict[str, Any] = {}
    if rank == 0:
        ckpt_dir = out_dir / "checkpoints" / ckpt_tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        lora_sd = extract_lora_state_dict(model)
        torch.save(
            {
                "ckpt_tag": ckpt_tag,
                "opt_step": opt_step,
                "cum_train_sec": round(cum_train_sec, 2),
                "sessions_seen": sessions_seen,
                "pairs_seen": pairs_seen,
                "lora_state_dict": lora_sd,
            },
            ckpt_dir / "lora_adapter.pt",
        )
        np.save(ckpt_dir / "dev5000_full_scores.npy", dev_full_scores)

        dev_sel_ptr = dev_eval["sel_top24_indptr"]
        dev_sel_glob = dev_eval["sel_top24_global"]
        dev_top24_scores = dev_full_scores[dev_sel_glob].astype(np.float32)
        dev_feat_2d, dev_in_top24 = build_model_2d_gate_features(
            dev_eval["cand_indptr"], dev_eval["cand_x37"], dev_sel_ptr, dev_sel_glob, dev_top24_scores
        )
        np.savez_compressed(
            ckpt_dir / "dev5000_top24.npz",
            session_ids=dev_eval["session_ids"],
            cand_indptr=dev_eval["cand_indptr"],
            sel_indptr=dev_sel_ptr,
            sel_global=dev_sel_glob,
            sel_raw_scores=dev_top24_scores,
            cand_feat_2d=dev_feat_2d,
            in_top24=dev_in_top24,
        )

        u_keys = [str(u) for u in dev_eval["user_keys"].tolist()]
        c_list = [str(c) for c in dev_eval["cls_list"].tolist()]
        full_recs = build_records_from_flat_scores(
            dev_eval["session_ids"],
            u_keys,
            c_list,
            dev_eval["trap"],
            dev_eval["cand_indptr"],
            dev_eval["gold_idx"],
            dev_eval["mp_rk"],
            dev_eval["pb_rk"],
            dev_full_scores,
        )
        dev_full_slices = summarize_dev5000_records(full_recs, compute_ci=True, verify_anchors=(len(full_recs) == 5000))

        dev_top24_eval = evaluate_blind_top24_scores(
            session_ids=dev_eval["session_ids"],
            user_keys=u_keys,
            cls_list=c_list,
            trap=dev_eval["trap"],
            cand_indptr=dev_eval["cand_indptr"],
            gold_idx=dev_eval["gold_idx"],
            mp_rk=dev_eval["mp_rk"],
            pb_rk=dev_eval["pb_rk"],
            stage1_flat_logits=dev_eval["stage1_oof_logits"],
            sel_indptr=dev_sel_ptr,
            sel_global=dev_sel_glob,
            sel_scores=dev_top24_scores,
            compute_ci=True,
            verify_dev5000_anchors=(len(full_recs) == 5000),
        )

        pr_top24_eval = evaluate_blind_top24_scores(
            session_ids=tr_probe_eval["session_ids"],
            user_keys=[str(u) for u in tr_probe_eval["user_keys"].tolist()],
            cls_list=[str(c) for c in tr_probe_eval["cls_list"].tolist()],
            trap=tr_probe_eval["trap"],
            cand_indptr=tr_probe_eval["cand_indptr"],
            gold_idx=tr_probe_eval["gold_idx"],
            mp_rk=tr_probe_eval["mp_rk"],
            pb_rk=tr_probe_eval["pb_rk"],
            stage1_flat_logits=tr_probe_eval["stage1_oof_logits"],
            sel_indptr=tr_probe_eval["sel_top24_indptr"],
            sel_global=tr_probe_eval["sel_top24_global"],
            sel_scores=pr_top24_scores,
            compute_ci=False,
            verify_dev5000_anchors=False,
        )

        oof_payload: dict[str, Any] | None = None
        if v12_anchor_lp is not None:
            oof_res = run_v12_5fold_user_oof_fusion(
                v12_anchor_log_probs=v12_anchor_lp,
                dev_eval=dev_eval,
                full_domain_scores=dev_full_scores,
                sel_top24_scores=dev_top24_scores,
                verify_anchors=(len(full_recs) == 5000),
            )
            oof_payload = {
                "best_oof_config": oof_res["best_oof_config"],
                "configs": oof_res["configs"],
            }

        eval_wall_sec = round(time.time() - t_ev0, 2)
        ckpt_payload = {
            "ckpt_tag": ckpt_tag,
            "verified_utc": now_utc_str(),
            "verified_cst": now_cst_str(),
            "opt_step": opt_step,
            "cum_train_sec": round(cum_train_sec, 2),
            "cum_train_min": round(cum_train_sec / 60.0, 2),
            "sessions_seen": sessions_seen,
            "pairs_seen": pairs_seen,
            "eval_wall_sec": eval_wall_sec,
            "dev5000_scoring_stats": dev_sc_stats,
            "train138k_probe_scoring_stats": pr_sc_stats,
            "dev5000_full_pure_text_slices": dev_full_slices,
            "dev5000_blind_top24": dev_top24_eval,
            "train138k_probe_blind_top24": pr_top24_eval,
            "v12_arm1b_abc_5fold_oof_fusion": oof_payload,
        }
        (ckpt_dir / "checkpoint_metrics.json").write_text(
            json.dumps(ckpt_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        oof_best_mrr = (
            oof_payload["configs"][oof_payload["best_oof_config"]]["oof_all_mrr"]
            if oof_payload is not None
            else -1.0
        )
        oof_best_trap = (
            oof_payload["configs"][oof_payload["best_oof_config"]]["oof_trap_mrr"]
            if oof_payload is not None
            else -1.0
        )
        summary_entry = {
            "ckpt_tag": ckpt_tag,
            "opt_step": opt_step,
            "cum_train_min": round(cum_train_sec / 60.0, 2),
            "sessions_seen": sessions_seen,
            "pairs_seen": pairs_seen,
            "dev5000_full_ALL_mrr": dev_full_slices["ALL"]["mrr"],
            "dev5000_full_ALL_mrr_exact": dev_full_slices["ALL"]["mrr_exact"],
            "dev5000_full_TRAP_mrr": dev_full_slices["TRAP"]["mrr"],
            "dev5000_full_TRAP_mrr_exact": dev_full_slices["TRAP"]["mrr_exact"],
            "dev5000_full_new_cat_mrr": dev_full_slices.get("new_category", {}).get("mrr", 0.0),
            "dev5000_full_no_history_mrr": dev_full_slices.get("no_history", {}).get("mrr", 0.0),
            "dev5000_top24_s1tail_ALL_mrr": dev_top24_eval["pure_top24_stage1_tail"]["ALL"]["mrr"],
            "dev5000_top24_s1tail_TRAP_mrr": dev_top24_eval["pure_top24_stage1_tail"]["TRAP"]["mrr"],
            "train138k_probe_top24_s1tail_ALL_mrr": pr_top24_eval["pure_top24_stage1_tail"]["ALL"]["mrr"],
            "train138k_probe_top24_s1tail_TRAP_mrr": pr_top24_eval["pure_top24_stage1_tail"]["TRAP"]["mrr"],
            "train138k_probe_top24_covered_ALL_mrr": pr_top24_eval["pure_top24_covered_only"]["ALL_mrr_given_covered"],
            "v12_oof_best_ALL_mrr": oof_best_mrr,
            "v12_oof_best_TRAP_mrr": oof_best_trap,
            "eval_wall_sec": eval_wall_sec,
        }
        with open(out_dir / "eval_history.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary_entry, ensure_ascii=False) + "\n")

        print(
            f"[CKPT {ckpt_tag} | step={opt_step} | train={cum_train_sec/60.0:.1f}m | sess={sessions_seen:,}] "
            f"dev5000_pure_full ALL={summary_entry['dev5000_full_ALL_mrr']:.4f} "
            f"({summary_entry['dev5000_full_ALL_mrr_exact']:.6f}) "
            f"TRAP={summary_entry['dev5000_full_TRAP_mrr']:.4f} "
            f"({summary_entry['dev5000_full_TRAP_mrr_exact']:.6f}) | "
            f"dev5000_top24 ALL={summary_entry['dev5000_top24_s1tail_ALL_mrr']:.4f} "
            f"TRAP={summary_entry['dev5000_top24_s1tail_TRAP_mrr']:.4f} | "
            f"train138k_top24 ALL={summary_entry['train138k_probe_top24_s1tail_ALL_mrr']:.4f} "
            f"TRAP={summary_entry['train138k_probe_top24_s1tail_TRAP_mrr']:.4f} | "
            f"v12_OOF ALL={oof_best_mrr:.4f} TRAP={oof_best_trap:.4f} (eval={eval_wall_sec:.1f}s)",
            flush=True,
        )

        if artifact_out_dir:
            artifact_base = artifact_out_dir.rstrip("/")
            for fn in ("lora_adapter.pt", "dev5000_full_scores.npy", "dev5000_top24.npz", "checkpoint_metrics.json"):
                publish_artifact(ckpt_dir / fn, f"{artifact_base}/checkpoints/{ckpt_tag}/{fn}", check=True)
            publish_artifact(out_dir / "eval_history.jsonl", f"{artifact_base}/eval_history.jsonl", check=True)

    if world_size > 1 and dist.is_initialized():
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary_entry


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ks-dir", required=True)
    ap.add_argument("--step1-cache-dir", required=True)
    ap.add_argument("--dev-split-json", required=True)
    ap.add_argument("--oof-stage1-dir", required=True)
    ap.add_argument("--v12-anchor-npy", default=None)
    ap.add_argument("--dataset-cache-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-choice-note", default="Qwen/Qwen3-Reranker-8B (already on us-east-2 S3 sha=42a9da54)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=ARTIFACT_DOMAIN_OUT_URI)

    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-body-tokens", type=int, default=128)

    ap.add_argument("--sessions-per-gpu-micro", type=int, default=4)
    ap.add_argument("--num-negs", type=int, default=3)
    ap.add_argument("--grad-accum-steps", type=int, default=3)
    ap.add_argument("--purchase-batch-frac", type=float, default=0.50)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--lr-horizon-steps", type=int, default=3200)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--loss-tau", type=float, default=2.0)

    ap.add_argument("--train-minutes", type=float, default=45.0)
    ap.add_argument("--ckpt-every-minutes", type=float, default=15.0)
    ap.add_argument("--max-opt-steps", type=int, default=8000)
    ap.add_argument("--probe-train-sessions", type=int, default=5000)
    ap.add_argument("--eval-max-bs", type=int, default=384)
    ap.add_argument("--skip-full-train138k-export", action="store_true")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--git-commit", default="unknown")
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args(argv)

    assert_select_blind_top24_signature_clean()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo",
            timeout=datetime.timedelta(minutes=45),
        )
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    out_p = Path(args.out_dir)
    ds_cache_p = Path(args.dataset_cache_dir)
    if local_rank == 0:
        out_p.mkdir(parents=True, exist_ok=True)
        if not (ds_cache_p / "_READY").exists():
            build_domain_pure_text_cache(
                ks_dir=args.ks_dir,
                step1_cache_dir=args.step1_cache_dir,
                dev_split_json_path=args.dev_split_json,
                oof_stage1_dir=args.oof_stage1_dir,
                out_dir=ds_cache_p,
                probe_train_sessions=args.probe_train_sessions,
            )
            if rank == 0 and args.artifact_out_dir:
                publish_artifact(ds_cache_p / "dataset_manifest.json", f"{args.artifact_out_dir.rstrip('/')}/dataset_manifest.json", check=True)
    if world_size > 1 and dist.is_initialized():
        dist.barrier()

    ds_manifest = json.loads((ds_cache_p / "dataset_manifest.json").read_text(encoding="utf-8"))
    sampler = MmapDomainTrainSampler(ds_cache_p, num_negs=args.num_negs)
    query_bank = sampler.query_bank
    doc_bank = sampler.doc_bank

    dev_eval = _load_npz_dict(ds_cache_p / "eval_dev5000.npz")
    tr138_full_eval = _load_npz_dict(ds_cache_p / "eval_train138k.npz")
    tr138_probe_eval = subset_eval_npz_for_rows(tr138_full_eval, tr138_full_eval["probe_rows"])
    v12_anchor_lp = (
        np.load(args.v12_anchor_npy).astype(np.float32)
        if (args.v12_anchor_npy and Path(args.v12_anchor_npy).exists())
        else None
    )

    if rank == 0:
        print(
            f"[init] Loading model from {args.model_dir} (use_kernels=False, LoRA r={args.lora_r}, alpha={args.lora_alpha}, "
            f"world_size={world_size}, device={device})...",
            flush=True,
        )
    model, helper, lora_info = load_qwen3_reranker_for_domain_ft(
        model_dir=args.model_dir,
        device=device,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        max_body_tokens=args.max_body_tokens,
    )
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    if rank == 0:
        print(
            f"[init] Model ready: yes_id={helper.pos_id}, no_id={helper.neg_id}, grad_ckpt={args.gradient_checkpointing}, "
            f"lora_info={json.dumps(lora_info)}, train_pool={len(sampler):,} sessions (< {TRAIN_CUT}).",
            flush=True,
        )

    eval_history: list[dict[str, Any]] = []
    # Reuse already-verified ckpt_00m_zeroshot on resume if present on rank 0
    ckpt0_cached_flag = torch.zeros(1, dtype=torch.int64, device=device)
    ckpt0_dir = out_p / "checkpoints" / "ckpt_00m_zeroshot"
    if rank == 0 and (ckpt0_dir / "checkpoint_metrics.json").exists() and (ckpt0_dir / "dev5000_full_scores.npy").exists():
        ckpt0_cached_flag[0] = 1
    if world_size > 1 and dist.is_initialized():
        dist.broadcast(ckpt0_cached_flag, src=0)

    if int(ckpt0_cached_flag[0].item()) == 1:
        if rank == 0:
            cached_m = json.loads((ckpt0_dir / "checkpoint_metrics.json").read_text(encoding="utf-8"))
            dev_fs = cached_m["dev5000_full_pure_text_slices"]
            dev_t24 = cached_m["dev5000_blind_top24"]
            pr_t24 = cached_m["train138k_probe_blind_top24"]
            oof_p = cached_m.get("v12_arm1b_abc_5fold_oof_fusion")
            oof_mrr = oof_p["configs"][oof_p["best_oof_config"]]["oof_all_mrr"] if oof_p else -1.0
            oof_trap = oof_p["configs"][oof_p["best_oof_config"]]["oof_trap_mrr"] if oof_p else -1.0
            ckpt0_entry = {
                "ckpt_tag": "ckpt_00m_zeroshot",
                "opt_step": 0,
                "cum_train_min": 0.0,
                "sessions_seen": 0,
                "pairs_seen": 0,
                "dev5000_full_ALL_mrr": dev_fs["ALL"]["mrr"],
                "dev5000_full_ALL_mrr_exact": dev_fs["ALL"]["mrr_exact"],
                "dev5000_full_TRAP_mrr": dev_fs["TRAP"]["mrr"],
                "dev5000_full_TRAP_mrr_exact": dev_fs["TRAP"]["mrr_exact"],
                "dev5000_full_new_cat_mrr": dev_fs.get("new_category", {}).get("mrr", 0.0),
                "dev5000_full_no_history_mrr": dev_fs.get("no_history", {}).get("mrr", 0.0),
                "dev5000_top24_s1tail_ALL_mrr": dev_t24["pure_top24_stage1_tail"]["ALL"]["mrr"],
                "dev5000_top24_s1tail_TRAP_mrr": dev_t24["pure_top24_stage1_tail"]["TRAP"]["mrr"],
                "train138k_probe_top24_s1tail_ALL_mrr": pr_t24["pure_top24_stage1_tail"]["ALL"]["mrr"],
                "train138k_probe_top24_s1tail_TRAP_mrr": pr_t24["pure_top24_stage1_tail"]["TRAP"]["mrr"],
                "train138k_probe_top24_covered_ALL_mrr": pr_t24["pure_top24_covered_only"]["ALL_mrr_given_covered"],
                "v12_oof_best_ALL_mrr": oof_mrr,
                "v12_oof_best_TRAP_mrr": oof_trap,
                "eval_wall_sec": cached_m.get("eval_wall_sec", 0.0),
            }
            eval_history.append(ckpt0_entry)
            (out_p / "eval_history.jsonl").write_text(json.dumps(ckpt0_entry, ensure_ascii=False) + "\n", encoding="utf-8")
            print(
                f"[init] Reused verified ckpt_00m_zeroshot: dev5000_pure_full ALL={ckpt0_entry['dev5000_full_ALL_mrr']:.4f} "
                f"TRAP={ckpt0_entry['dev5000_full_TRAP_mrr']:.4f}, v12_OOF ALL={oof_mrr:.4f}",
                flush=True,
            )
    else:
        # Checkpoint 0: Zero-shot baseline with identical (title | brand | category) template & intact lm_head
        ckpt0 = evaluate_and_checkpoint_15m(
            ckpt_tag="ckpt_00m_zeroshot",
            opt_step=0,
            cum_train_sec=0.0,
            sessions_seen=0,
            pairs_seen=0,
            model=model,
            helper=helper,
            query_bank=query_bank,
            doc_bank=doc_bank,
            dev_eval=dev_eval,
            tr_probe_eval=tr138_probe_eval,
            v12_anchor_lp=v12_anchor_lp,
            out_dir=out_p,
            artifact_out_dir=args.artifact_out_dir,
            device=device,
            eval_max_bs=args.eval_max_bs,
            rank=rank,
            world_size=world_size,
        )
        if rank == 0:
            eval_history.append(ckpt0)

    ddp_model: torch.nn.Module = (
        torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        if (world_size > 1 and dist.is_initialized())
        else model
    )
    trainable_params = [p for p in ddp_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    total_micro_steps = args.max_opt_steps * args.grad_accum_steps
    rank_sched = sampler.build_rank_session_schedule(
        total_steps=total_micro_steps,
        sessions_per_gpu_step=args.sessions_per_gpu_micro,
        rank=rank,
        world_size=world_size,
        purchase_frac=args.purchase_batch_frac,
        seed=args.seed,
    )
    rng = np.random.default_rng(args.seed + 7919 * rank)
    use_ltk = supports_logits_to_keep(model)
    group_size = 1 + args.num_negs
    sess_per_opt_step = args.sessions_per_gpu_micro * args.grad_accum_steps * world_size
    pairs_per_opt_step = sess_per_opt_step * group_size

    total_train_target_sec = float(args.train_minutes) * 60.0
    ckpt_interval_sec = float(args.ckpt_every_minutes) * 60.0
    next_ckpt_idx = 1
    cum_train_sec = 0.0
    sessions_seen = 0
    pairs_seen = 0
    micro_ptr = 0

    ddp_model.train()
    running_loss = 0.0
    running_top1 = 0.0
    running_margin = 0.0
    running_cnt = 0

    for opt_step in range(1, args.max_opt_steps + 1):
        t_step0 = time.time()
        lr_now = _cosine_lr(
            step=opt_step - 1,
            warmup_steps=args.warmup_steps,
            horizon_steps=args.lr_horizon_steps,
            max_lr=args.lr,
            min_lr=args.min_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        step_top1_val = 0.0
        step_margin_val = 0.0

        for m_i in range(args.grad_accum_steps):
            sync_grads = (m_i == args.grad_accum_steps - 1) or not hasattr(ddp_model, "no_sync")
            sess_batch_idx = rank_sched[micro_ptr]
            micro_ptr += 1

            flat_pairs: list[tuple[str, str]] = []
            is_pur_list: list[int] = []
            for s_idx in sess_batch_idx.tolist():
                p_list, ip = sampler.sample_session_pairs(int(s_idx), rng)
                flat_pairs.extend(p_list)
                is_pur_list.append(ip)

            seqs = helper.encode_pairs_unpadded(flat_pairs)
            inp, am = helper.pad_token_lists(seqs, device=device)
            is_pur_t = torch.tensor(is_pur_list, dtype=torch.long, device=device)

            if sync_grads:
                flat_sc = forward_yes_no_scores(
                    ddp_model, inp, am, pos_id=helper.pos_id, neg_id=helper.neg_id, use_logits_to_keep=use_ltk
                )
                grp_sc = flat_sc.view(len(sess_batch_idx), group_size)
                loss, m_stats = compute_session_rerank_loss(grp_sc, is_pur_t, tau=args.loss_tau)
                (loss / float(args.grad_accum_steps)).backward()
            else:
                with ddp_model.no_sync():
                    flat_sc = forward_yes_no_scores(
                        ddp_model, inp, am, pos_id=helper.pos_id, neg_id=helper.neg_id, use_logits_to_keep=use_ltk
                    )
                    grp_sc = flat_sc.view(len(sess_batch_idx), group_size)
                    loss, m_stats = compute_session_rerank_loss(grp_sc, is_pur_t, tau=args.loss_tau)
                    (loss / float(args.grad_accum_steps)).backward()

            step_loss_val += m_stats["loss"] / float(args.grad_accum_steps)
            step_top1_val += m_stats["top1_acc"] / float(args.grad_accum_steps)
            step_margin_val += m_stats["mean_margin"] / float(args.grad_accum_steps)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        step_dt = max(1e-6, time.time() - t_step0)
        cum_train_sec += step_dt
        sessions_seen += sess_per_opt_step
        pairs_seen += pairs_per_opt_step

        running_loss += step_loss_val
        running_top1 += step_top1_val
        running_margin += step_margin_val
        running_cnt += 1

        # Rank-0 authoritative wall-clock broadcast -> zero DDP desync risk!
        ctrl = torch.zeros(3, dtype=torch.int64, device=device)
        if rank == 0:
            do_stop = 1 if (cum_train_sec >= total_train_target_sec or opt_step >= args.max_opt_steps) else 0
            do_ckpt = 1 if (cum_train_sec >= next_ckpt_idx * ckpt_interval_sec or do_stop == 1) else 0
            ctrl[0] = do_ckpt
            ctrl[1] = do_stop
            ctrl[2] = int(round(cum_train_sec * 1000.0))
        if world_size > 1 and dist.is_initialized():
            dist.broadcast(ctrl, src=0)

        do_ckpt = int(ctrl[0].item())
        do_stop = int(ctrl[1].item())
        cum_train_sec = float(ctrl[2].item()) / 1000.0

        if rank == 0 and (opt_step == 1 or opt_step == 10 or opt_step % 25 == 0 or do_ckpt == 1):
            avg_loss = running_loss / max(1, running_cnt)
            avg_top1 = running_top1 / max(1, running_cnt)
            avg_mrg = running_margin / max(1, running_cnt)
            sess_rate = sessions_seen / max(1e-6, cum_train_sec)
            pair_rate = pairs_seen / max(1e-6, cum_train_sec)
            rem_train_sec = max(0.0, total_train_target_sec - cum_train_sec)
            vram_gb = (
                round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
            )
            print(
                f"[train step={opt_step} | {cum_train_sec/60.0:.2f}/{args.train_minutes:.1f}m] "
                f"loss={avg_loss:.4f} in_sess_top1={avg_top1:.3f} margin={avg_mrg:.2f} gnorm={grad_norm:.3f} lr={lr_now:.2e} | "
                f"{sess_rate:.1f} sess/s ({pair_rate:.1f} pairs/s) across {world_size}xGPU | "
                f"sessions_seen={sessions_seen:,} | train_ETA={format_cst_eta(rem_train_sec)} | "
                f"vram={vram_gb}GB mem={cgroup_mem_gb()}GB",
                flush=True,
            )
            if opt_step % 25 == 0:
                running_loss = running_top1 = running_margin = 0.0
                running_cnt = 0

        if do_ckpt == 1:
            mins_tag = int(round(cum_train_sec / 60.0))
            ckpt_tag = f"ckpt_{mins_tag:02d}m_step{opt_step:04d}"
            ckpt_res = evaluate_and_checkpoint_15m(
                ckpt_tag=ckpt_tag,
                opt_step=opt_step,
                cum_train_sec=cum_train_sec,
                sessions_seen=sessions_seen,
                pairs_seen=pairs_seen,
                model=ddp_model,
                helper=helper,
                query_bank=query_bank,
                doc_bank=doc_bank,
                dev_eval=dev_eval,
                tr_probe_eval=tr138_probe_eval,
                v12_anchor_lp=v12_anchor_lp,
                out_dir=out_p,
                artifact_out_dir=args.artifact_out_dir,
                device=device,
                eval_max_bs=args.eval_max_bs,
                rank=rank,
                world_size=world_size,
            )
            if rank == 0:
                eval_history.append(ckpt_res)
            while next_ckpt_idx * ckpt_interval_sec <= cum_train_sec + 1.0:
                next_ckpt_idx += 1
            ddp_model.train()

        if do_stop == 1:
            break

    # Select best checkpoint on dev5000 (prefer best fine-tuned checkpoint if >= zero-shot, else overall best; record all)
    best_tag_bytes = bytearray(64)
    if rank == 0:
        ft_ckpts = [e for e in eval_history if int(e["opt_step"]) > 0]
        pool_for_best = ft_ckpts if ft_ckpts else eval_history
        best_entry = max(
            pool_for_best,
            key=lambda e: float(e["dev5000_full_ALL_mrr_exact"]) + 0.5 * float(e["dev5000_full_TRAP_mrr_exact"]),
        )
        overall_best_entry = max(
            eval_history,
            key=lambda e: float(e["dev5000_full_ALL_mrr_exact"]) + 0.5 * float(e["dev5000_full_TRAP_mrr_exact"]),
        )
        # Use overall_best_entry for final export so exported scores are strictly non-regressing while reporting both
        chosen_tag = str(overall_best_entry["ckpt_tag"])
        enc = chosen_tag.encode("utf-8")[:64]
        best_tag_bytes[: len(enc)] = enc
        print(
            f"[final-select] Best fine-tuned ckpt={best_entry['ckpt_tag']} "
            f"(ALL={best_entry['dev5000_full_ALL_mrr']:.4f}, TRAP={best_entry['dev5000_full_TRAP_mrr']:.4f}); "
            f"chosen export ckpt={chosen_tag}.",
            flush=True,
        )

    tag_t = torch.tensor(list(best_tag_bytes), dtype=torch.uint8, device=device)
    if world_size > 1 and dist.is_initialized():
        dist.broadcast(tag_t, src=0)
    chosen_tag = bytes(tag_t.detach().cpu().tolist()).rstrip(b"\x00").decode("utf-8")

    best_ckpt_dir = out_p / "checkpoints" / chosen_tag
    saved_obj: dict[str, Any] | None = None
    if rank == 0:
        saved_obj = torch.load(best_ckpt_dir / "lora_adapter.pt", map_location="cpu", weights_only=True)
        load_lora_state_dict(ddp_model, saved_obj["lora_state_dict"])
    if world_size > 1 and dist.is_initialized():
        raw_for_bcast = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
        for _, p in raw_for_bcast.named_parameters():
            if p.requires_grad:
                dist.broadcast(p.data, src=0)
        dist.barrier()
    assert_intact_frozen_lm_head(ddp_model, max(helper.pos_id, helper.neg_id))

    # Export full train_138k blind Top-24 scores across all 138,261 sessions (unless skipped in smoke/unit test)
    tr138_export_meta: dict[str, Any] | None = None
    if not args.skip_full_train138k_export:
        tr_q, tr_d = _build_session_pair_arrays_top24(
            tr138_full_eval["sel_top24_indptr"],
            tr138_full_eval["sel_top24_global"],
            tr138_full_eval["query_id"],
            tr138_full_eval["cand_doc_id"],
        )
        tr138_top24_scores, tr138_sc_stats = score_pair_arrays_ddp(
            model=ddp_model,
            helper=helper,
            pair_query_ids=tr_q,
            pair_doc_ids=tr_d,
            query_bank=query_bank,
            doc_bank=doc_bank,
            device=device,
            max_batch_size=args.eval_max_bs,
            rank=rank,
            world_size=world_size,
            tag=f"final_export({chosen_tag}):train138k_full_top24",
        )
        if rank == 0:
            tr_feat_2d, tr_in_top24 = build_model_2d_gate_features(
                tr138_full_eval["cand_indptr"],
                tr138_full_eval["cand_x37"],
                tr138_full_eval["sel_top24_indptr"],
                tr138_full_eval["sel_top24_global"],
                tr138_top24_scores,
            )
            tr_npz = out_p / "train_138k_qwen3_reranker_domain_top24.npz"
            np.savez_compressed(
                tr_npz,
                chosen_ckpt_tag=chosen_tag,
                session_ids=tr138_full_eval["session_ids"],
                cand_indptr=tr138_full_eval["cand_indptr"],
                sel_indptr=tr138_full_eval["sel_top24_indptr"],
                sel_global=tr138_full_eval["sel_top24_global"],
                sel_raw_scores=tr138_top24_scores,
                cand_feat_2d=tr_feat_2d,
                in_top24=tr_in_top24,
            )
            tr138_eval_res = evaluate_blind_top24_scores(
                session_ids=tr138_full_eval["session_ids"],
                user_keys=[str(u) for u in tr138_full_eval["user_keys"].tolist()],
                cls_list=[str(c) for c in tr138_full_eval["cls_list"].tolist()],
                trap=tr138_full_eval["trap"],
                cand_indptr=tr138_full_eval["cand_indptr"],
                gold_idx=tr138_full_eval["gold_idx"],
                mp_rk=tr138_full_eval["mp_rk"],
                pb_rk=tr138_full_eval["pb_rk"],
                stage1_flat_logits=tr138_full_eval["stage1_oof_logits"],
                sel_indptr=tr138_full_eval["sel_top24_indptr"],
                sel_global=tr138_full_eval["sel_top24_global"],
                sel_scores=tr138_top24_scores,
                compute_ci=False,
                verify_dev5000_anchors=False,
            )
            tr138_export_meta = {
                "chosen_ckpt_tag": chosen_tag,
                "scoring_stats": tr138_sc_stats,
                "metrics": tr138_eval_res,
            }
            (out_p / "train_138k_top24_metrics.json").write_text(
                json.dumps(tr138_export_meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    if rank == 0:
        best_full_scores = np.load(best_ckpt_dir / "dev5000_full_scores.npy").astype(np.float32)
        dev_sel_ptr = dev_eval["sel_top24_indptr"]
        dev_sel_glob = dev_eval["sel_top24_global"]
        best_top24_scores = best_full_scores[dev_sel_glob].astype(np.float32)
        best_feat_2d, best_in_top24 = build_model_2d_gate_features(
            dev_eval["cand_indptr"], dev_eval["cand_x37"], dev_sel_ptr, dev_sel_glob, best_top24_scores
        )

        np.savez_compressed(
            out_p / "dev5000_qwen3_reranker_domain_full.npz",
            chosen_ckpt_tag=chosen_tag,
            session_ids=dev_eval["session_ids"],
            cand_indptr=dev_eval["cand_indptr"],
            raw_scores=best_full_scores,
        )
        np.savez_compressed(
            out_p / "dev5000_qwen3_reranker_domain_top24.npz",
            chosen_ckpt_tag=chosen_tag,
            session_ids=dev_eval["session_ids"],
            cand_indptr=dev_eval["cand_indptr"],
            sel_indptr=dev_sel_ptr,
            sel_global=dev_sel_glob,
            sel_raw_scores=best_top24_scores,
            cand_feat_2d=best_feat_2d,
            in_top24=best_in_top24,
        )

        u_keys = [str(u) for u in dev_eval["user_keys"].tolist()]
        c_list = [str(c) for c in dev_eval["cls_list"].tolist()]
        pure_recs = build_records_from_flat_scores(
            dev_eval["session_ids"],
            u_keys,
            c_list,
            dev_eval["trap"],
            dev_eval["cand_indptr"],
            dev_eval["gold_idx"],
            dev_eval["mp_rk"],
            dev_eval["pb_rk"],
            best_full_scores,
        )
        write_dev5000_ranks_parquet(
            pure_recs,
            str(out_p / "dev5000_pure_text_ranks.parquet"),
            expected_sids=dev_eval["session_ids"].tolist(),
        )
        torch.save(saved_obj, out_p / "best_lora_adapter.pt")

        final_oof_meta: dict[str, Any] | None = None
        if v12_anchor_lp is not None:
            oof_res = run_v12_5fold_user_oof_fusion(
                v12_anchor_log_probs=v12_anchor_lp,
                dev_eval=dev_eval,
                full_domain_scores=best_full_scores,
                sel_top24_scores=best_top24_scores,
                verify_anchors=(len(pure_recs) == 5000),
            )
            np.save(out_p / "dev5000_oof_v12_arm1b_abc_scores.npy", oof_res["best_oof_flat_scores"])
            write_dev5000_ranks_parquet(
                oof_res["best_oof_records"],
                str(out_p / "dev5000_oof_v12_arm1b_abc_ranks.parquet"),
                expected_sids=dev_eval["session_ids"].tolist(),
            )
            final_oof_meta = {
                "chosen_ckpt_tag": chosen_tag,
                "best_oof_config": oof_res["best_oof_config"],
                "anchor_v12_arm1b_abc_slices": oof_res["anchor_v12_arm1b_abc_slices"],
                "configs": oof_res["configs"],
            }
            (out_p / "dev5000_oof_v12_arm1b_abc_fusion.json").write_text(
                json.dumps(final_oof_meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        master_summary = {
            "completed_utc": now_utc_str(),
            "completed_cst": now_cst_str(),
            "git_commit": args.git_commit,
            "model_choice": {
                "selected_model": "Qwen/Qwen3-Reranker-8B",
                "artifact_source": ARTIFACT_QWEN8B_MODEL_URI,
                "rationale": args.model_choice_note,
                "use_kernels": False,
                "intact_frozen_lm_head": True,
                "yes_token_id": helper.pos_id,
                "no_token_id": helper.neg_id,
                "lora": lora_info,
            },
            "training_config": {
                "world_size": world_size,
                "sessions_per_gpu_micro": args.sessions_per_gpu_micro,
                "num_negs": args.num_negs,
                "grad_accum_steps": args.grad_accum_steps,
                "global_sessions_per_opt_step": sess_per_opt_step,
                "global_pairs_per_opt_step": pairs_per_opt_step,
                "purchase_batch_frac": args.purchase_batch_frac,
                "lr": args.lr,
                "min_lr": args.min_lr,
                "warmup_steps": args.warmup_steps,
                "loss_tau": args.loss_tau,
                "cum_train_sec": round(cum_train_sec, 2),
                "cum_train_min": round(cum_train_sec / 60.0, 2),
                "total_sessions_seen": sessions_seen,
                "total_pairs_seen": pairs_seen,
                "cluster_sessions_per_sec": round(sessions_seen / max(1e-6, cum_train_sec), 2),
                "cluster_pairs_per_sec": round(pairs_seen / max(1e-6, cum_train_sec), 2),
            },
            "dataset_manifest": ds_manifest,
            "checkpoint_trend": eval_history,
            "chosen_export_ckpt": chosen_tag,
            "train_138k_full_blind_top24_export": tr138_export_meta,
            "v12_arm1b_abc_5fold_oof_fusion": final_oof_meta,
            "hard_locks": {
                "gpu_pool": "gpu-general-v2",
                "eval_split": "locked_dev5000_only",
                "test_19790_touched": False,
                "dev_holdout_15738_touched": False,
                "zero_modality_starvation_pure_text": True,
                "product_key_used": False,
                "train_cutoff_strict_lt": TRAIN_CUT,
                "label_blind_top24_selection": True,
                "top_k_prefilter": TOP_K_PREFILTER,
            },
        }
        (out_p / "domain_rerank_summary.json").write_text(
            json.dumps(master_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if args.artifact_out_dir:
            artifact_base = args.artifact_out_dir.rstrip("/")
            final_files = [
                "dev5000_qwen3_reranker_domain_full.npz",
                "dev5000_qwen3_reranker_domain_top24.npz",
                "dev5000_pure_text_ranks.parquet",
                "best_lora_adapter.pt",
                "domain_rerank_summary.json",
                "eval_history.jsonl",
            ]
            if not args.skip_full_train138k_export:
                final_files.extend(["train_138k_qwen3_reranker_domain_top24.npz", "train_138k_top24_metrics.json"])
            if final_oof_meta is not None:
                final_files.extend(
                    [
                        "dev5000_oof_v12_arm1b_abc_fusion.json",
                        "dev5000_oof_v12_arm1b_abc_scores.npy",
                        "dev5000_oof_v12_arm1b_abc_ranks.parquet",
                    ]
                )
            verified_sizes: dict[str, int] = {}
            for fn in final_files:
                artifact_target = f"{artifact_base}/{fn}"
                publish_artifact(out_p / fn, artifact_target, check=True)
                verified_sizes[fn] = verify_artifact_nonempty(artifact_target)
            print(f"[S3 EXPORT VERIFIED] {artifact_base}: {json.dumps(verified_sizes)}", flush=True)

    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
