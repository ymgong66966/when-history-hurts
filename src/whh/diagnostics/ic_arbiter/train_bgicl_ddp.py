"""8xL40S DDP Full-Epoch Trainer & 5-Checkpoint Evaluator (`BG-ICL-7B` & `BG-ICL-14B`).

Implements:
  - 100% FULL eligible training sessions (`gold_idx in blind_top12`, ~105k+ sessions, 1x natural prior).
  - Automatic startup VRAM preflight micro-batch auto-tuner preserving exact `global_batch_size` across all 8 ranks.
  - Exact 5 evaluation checkpoints: `step0_zeroshot_2pass`, `pct25`, `pct50`, `pct75`, `pct100`.
  - Unconditional S3 save of `<tag>_top12_llm_scores.npy` + `dev5000_top12_sel_global.npy` + `dev5000_top12_sel_indptr.npy`.
  - Strict `w -> 0+` continuous 5-fold user-disjoint OOF (`eval(w=1e-9) == eval(w=0.0)` hard-asserted) at EVERY checkpoint
    across ALL 3 frontiers: `s_1^{oof}`, `arm_e1_noid_jina_qwen3_8b (0.3716)`, and `Arm 1b (0.3753)` with 1,000x
    user-clustered bootstrap 95% CIs across `ALL`, `TRAP`, `NDCG@10`, `R@1`, `R@10`, `new_category`, `repurchase`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

from . import NO_HISTORY_TRAP_MRR_ANCHOR
from .bgicl_model import (
    BGICLDualReadoutReranker,
    compute_bgicl_loss,
    enable_safe_gradient_checkpointing,
    inject_lora_into_qwen25,
    load_qwen25_causal_lm,
    score_split_uncapped_bgicl_twopass,
)
from .bgicl_prompt import (
    LETTERS_12,
    CausalFunnelQuantiles,
    TokenizedBGICLSession,
    build_and_tokenize_bgicl_session,
    collate_tokenized_bgicl_batch,
    extract_bgicl_session_prompt_inputs,
    verify_single_token_letter_ids,
)
from .compliance import cgroup_mem_gb, format_cst_eta, now_utc_str
from .data import (
    build_eligible_blind_topk_train_rows,
    build_unbiased_full_epoch_schedule,
    load_clean_splits_and_text,
    load_stage1_oof_bundle,
    select_blind_topk_for_split,
)
from .metrics import (
    build_records_from_flat_scores,
    compute_paired_diff_summary,
    compute_trap_vs_no_history_anchor,
    evaluate_strict_5fold_user_oof_on_frontier,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)
from whh import config as whh_config


def default_artifact_upload_file(local_path: Path, artifact_uri: str, retries: int = 3) -> None:
    """Retry-hardened `aws s3 cp` guaranteeing unconditional S3 persistence of score `.npy` and JSON artifacts."""
    last_rc = 0
    for attempt in range(1, retries + 1):
        res = whh_config.publish_artifact(str(local_path), artifact_uri, check=False)
        if res.returncode == 0:
            return
        last_rc = int(res.returncode)
        if attempt < retries:
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to upload {local_path} -> {artifact_uri} after {retries} attempts (rc={last_rc})")


def autotune_micro_batch_vram(
    raw_reranker: BGICLDualReadoutReranker,
    device: torch.device,
    pad_token_id: int,
    per_gpu_batch_size: int,
    grad_accum_steps: int,
    top_k: int = 12,
    probe_seq_len: int = 512,
    max_vram_gb: float = 42.0,
    is_ddp: bool = False,
) -> tuple[int, int, float]:
    """Probes `[per_gpu_bs, probe_seq_len]` forward+backward on GPU before DDP wrap and steps down micro-batch
    while increasing `grad_accum_steps` if peak VRAM exceeds `max_vram_gb` or OOMs (keeping global batch invariant!).
    """
    if device.type != "cuda":
        return per_gpu_batch_size, grad_accum_steps, 0.0

    cur_bs = max(1, int(per_gpu_batch_size))
    cur_acc = max(1, int(grad_accum_steps))
    target_product = cur_bs * cur_acc

    while True:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ok_local = 1
        peak_gb = 0.0
        try:
            raw_reranker.train()
            raw_reranker.zero_grad(set_to_none=True)
            dummy_ids = torch.full((cur_bs, probe_seq_len), int(pad_token_id), dtype=torch.long, device=device)
            dummy_mask = torch.ones((cur_bs, probe_seq_len), dtype=torch.long, device=device)
            dummy_dec = torch.full((cur_bs,), probe_seq_len - 1, dtype=torch.long, device=device)
            span_grid = torch.linspace(48, probe_seq_len - 24, steps=top_k, device=device).long()
            dummy_spans = span_grid.unsqueeze(0).expand(cur_bs, -1).contiguous()
            dummy_valid = torch.ones((cur_bs, top_k), dtype=torch.bool, device=device)
            dummy_old = torch.zeros((cur_bs, top_k), dtype=torch.bool, device=device)
            dummy_old[:, 0] = True
            dummy_inv = torch.arange(top_k, device=device, dtype=torch.long).unsqueeze(0).expand(cur_bs, -1).contiguous()

            out = raw_reranker(
                {
                    "input_ids": dummy_ids,
                    "attention_mask": dummy_mask,
                    "decision_pos": dummy_dec,
                    "span_end_pos": dummy_spans,
                    "cand_valid": dummy_valid,
                    "cand_is_old": dummy_old,
                    "inv_perm": dummy_inv,
                }
            )
            loss_dummy = (out["s_llm"].square().sum() + out["alpha"] * 0.0)
            loss_dummy.backward()
            torch.cuda.synchronize(device)
            peak_gb = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
            if peak_gb > float(max_vram_gb) and cur_bs > 1:
                ok_local = 0
        except torch.cuda.OutOfMemoryError:
            ok_local = 0
            peak_gb = 48.0
        finally:
            raw_reranker.zero_grad(set_to_none=True)
            for p in raw_reranker.parameters():
                p.grad = None
            torch.cuda.empty_cache()

        if is_ddp and dist.is_initialized():
            t_ok = torch.tensor([ok_local], dtype=torch.int32, device=device)
            t_pk = torch.tensor([peak_gb], dtype=torch.float32, device=device)
            dist.all_reduce(t_ok, op=dist.ReduceOp.MIN)
            dist.all_reduce(t_pk, op=dist.ReduceOp.MAX)
            ok_global = int(t_ok.item())
            max_peak_gb = float(t_pk.item())
        else:
            ok_global = ok_local
            max_peak_gb = peak_gb

        if ok_global == 1 or cur_bs <= 1:
            return cur_bs, cur_acc, round(max_peak_gb, 2)

        cur_bs = max(1, cur_bs // 2)
        cur_acc = max(1, math.ceil(float(target_product) / float(cur_bs)))


def run_bgicl_ddp_pipeline(
    arm_name: str,
    cache_dir: str | Path,
    text_cache_dir: str | Path,
    oof_dir: str | Path,
    model_dir: str | Path,
    out_dir: str | Path,
    supplement_dir: str | Path | None = None,
    frontier_03716_npy: str | Path | None = None,
    frontier_03753_npy: str | Path | None = None,
    artifact_out_dir: str | None = None,
    top_k: int = 12,
    max_h: int = 5,
    lora_r: int = 32,
    lora_alpha: int = 64,
    alpha_init: float = 0.20,
    lr_lora: float = 5e-5,
    lr_lora_min: float = 5e-6,
    lr_span: float = 3e-4,
    lr_alpha: float = 5e-3,
    lambda_trap: float = 0.12,
    trap_margin: float = 0.40,
    repeat_anchor_weight: float = 0.30,
    repeat_anchor_beta: float = 0.05,
    max_train_examples: int = 0,
    per_gpu_batch_size: int = 8,
    grad_accum_steps: int = 1,
    eval_batch_size: int = 24,
    seed: int = 0,
    no_grad_ckpt: bool = False,
    skip_vram_autotune: bool = False,
    n_boot_eval: int = 1000,
    custom_tokenizer: Any | None = None,
    custom_causal_lm: torch.nn.Module | None = None,
    artifact_uploader: Callable[[Path, str], None] | None = None,
) -> dict[str, Any]:
    """Trains & evaluates `BG-ICL-7B` or `BG-ICL-14B` on 100% FULL eligible data across 8xL40S DDP."""
    t0 = time.time()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1

    if is_ddp and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
            timeout=datetime.timedelta(minutes=30),
        )

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    op = Path(out_dir)
    if rank == 0:
        op.mkdir(parents=True, exist_ok=True)
        (op / "live.log").write_text("", encoding="utf-8")
    if is_ddp:
        dist.barrier()

    artifact_base = artifact_out_dir.rstrip("/") if artifact_out_dir else None
    upload_fn = artifact_uploader if artifact_uploader is not None else default_artifact_upload_file

    def push_file_if_remote(local_p: Path, remote_name: str | None = None) -> None:
        if rank != 0 or not artifact_base:
            return
        rn = remote_name if remote_name is not None else local_p.name
        upload_fn(local_p, f"{artifact_base}/{rn}")

    def log(msg: str, push: bool = False) -> None:
        if rank != 0:
            return
        line = f"[{now_utc_str()} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(op / "live.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push and artifact_base:
            try:
                upload_fn(op / "live.log", f"{artifact_base}/live.log")
            except Exception:
                pass

    random.seed(4040 + seed + rank)
    np.random.seed(4040 + seed + rank)
    torch.manual_seed(4040 + seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(4040 + seed + rank)

    expect_dev_len = 5000 if custom_causal_lm is None else None
    tr_sp, dv_sp, banks, _ = load_clean_splits_and_text(
        cache_dir=cache_dir,
        text_cache_dir=text_cache_dir,
        supplement_dir=supplement_dir,
        require_strict_w2v=True,
        expect_dev5000_len=expect_dev_len,
    )
    oof = load_stage1_oof_bundle(oof_dir=oof_dir, train_split=tr_sp, dev_split=dv_sp)
    verify_dev_anchors = len(dv_sp) == 5000

    # Fit strictly `< TRAIN_CUT` causal funnel quantiles ONLY on `tr_sp.cand_x37` (ZERO label or dev5000 touch!)
    causal_quantiles = CausalFunnelQuantiles.fit_from_train_split(tr_sp)

    # Load optional orthogonal frontiers (`arm_e1_noid_jina_qwen3_8b == 0.3716` and `Arm 1b == 0.3753`)
    extra_frontiers: list[tuple[str, np.ndarray]] = []
    if frontier_03716_npy is not None and Path(frontier_03716_npy).exists():
        arr_3716 = np.load(frontier_03716_npy).astype(np.float32)
        if arr_3716.shape != oof.dev5000_oof_logits.shape:
            raise AssertionError(f"frontier_03716 shape {arr_3716.shape} != {oof.dev5000_oof_logits.shape}")
        extra_frontiers.append(("arm_e1_noid_jina_qwen3_8b_03716", arr_3716))
    if frontier_03753_npy is not None and Path(frontier_03753_npy).exists():
        arr_3753 = np.load(frontier_03753_npy).astype(np.float32)
        if arr_3753.shape != oof.dev5000_oof_logits.shape:
            raise AssertionError(f"frontier_03753 shape {arr_3753.shape} != {oof.dev5000_oof_logits.shape}")
        extra_frontiers.append(("arm_1b_multitask_03753", arr_3753))

    s1_dev_records = build_records_from_flat_scores(
        session_ids=dv_sp.session_ids,
        user_keys=dv_sp.user_keys,
        cls_list=dv_sp.cls_list,
        trap=dv_sp.trap,
        cand_indptr=dv_sp.cand_indptr,
        gold_idx=dv_sp.gold_idx,
        mp_rk=dv_sp.mp_rk,
        pb_rk=dv_sp.pb_rk,
        flat_scores=oof.dev5000_oof_logits,
        gate_probs=oof.dev5000_oof_gate_probs,
    )
    s1_dev_slices = summarize_dev5000_records(
        s1_dev_records, compute_ci=False, verify_anchors=verify_dev_anchors
    )
    s1_all_exact = float(s1_dev_slices["ALL"]["mrr_exact"])

    # 100% label-blind Top-12 candidate selection on train & locked dev5000
    tr_sel_ptr, tr_sel_glob, tr_elig_rows, tr_gold_sub = build_eligible_blind_topk_train_rows(
        tr_sp.cand_indptr, tr_sp.gold_idx, oof.train_oof_logits, top_k=top_k
    )
    dv_sel_ptr, dv_sel_glob = select_blind_topk_for_split(
        dv_sp.cand_indptr, oof.dev5000_oof_logits, top_k=top_k
    )

    if rank == 0:
        np.save(op / "dev5000_top12_sel_indptr.npy", dv_sel_ptr)
        np.save(op / "dev5000_top12_sel_global.npy", dv_sel_glob)
        push_file_if_remote(op / "dev5000_top12_sel_indptr.npy")
        push_file_if_remote(op / "dev5000_top12_sel_global.npy")

    tr_is_repeat_arr = np.array(
        [c in ("repurchase", "reclick") for c in tr_sp.cls_list],
        dtype=np.bool_,
    )
    log(
        f"BG-ICL [{arm_name} | world_size={world_size}] Stage-1 OOF (arm_e1_noid_jina_qwen3_8b) dev5000 "
        f"ALL={s1_dev_slices['ALL']['mrr']:.4f} ({s1_all_exact:.6f}) "
        f"TRAP={s1_dev_slices.get('TRAP', {}).get('mrr', 0.0):.4f} "
        f"rep={s1_dev_slices.get('repurchase', {}).get('mrr', 0.0):.4f} | "
        f"100% FULL Blind Top-{top_k} eligible_train={len(tr_elig_rows):,}/{len(tr_sp):,} "
        f"lambda_trap={lambda_trap} repeat_anchor_weight={repeat_anchor_weight} "
        f"lora_r={lora_r} lora_alpha={lora_alpha} alpha_init={alpha_init} quantiles={causal_quantiles.to_dict()}",
        push=True,
    )

    if custom_tokenizer is not None:
        tokenizer = custom_tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = int(tokenizer.pad_token_id)
    letter_ids = verify_single_token_letter_ids(tokenizer, max_k=top_k)
    log(f"Verified single-token candidate IDs A..{LETTERS_12[top_k-1]}: {letter_ids}")

    t_m0 = time.time()
    qwen_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if custom_causal_lm is not None:
        qwen_lm = custom_causal_lm
    else:
        qwen_lm = load_qwen25_causal_lm(
            model_dir=model_dir,
            dtype=qwen_dtype,
            local_rank=local_rank,
            world_size=world_size,
        )
    if not no_grad_ckpt:
        enable_safe_gradient_checkpointing(qwen_lm)
    n_lora = inject_lora_into_qwen25(qwen_lm, r=lora_r, alpha=lora_alpha, dropout=0.05)
    raw_reranker = BGICLDualReadoutReranker(
        qwen_causal_lm=qwen_lm,
        letter_token_ids=letter_ids,
        alpha_init=alpha_init,
        beta_init=1.0,
        max_k=top_k,
    ).to(device)

    if not skip_vram_autotune and custom_causal_lm is None:
        tuned_bs, tuned_acc, probe_vram_gb = autotune_micro_batch_vram(
            raw_reranker=raw_reranker,
            device=device,
            pad_token_id=pad_token_id,
            per_gpu_batch_size=per_gpu_batch_size,
            grad_accum_steps=grad_accum_steps,
            top_k=top_k,
            probe_seq_len=512,
            max_vram_gb=42.5,
            is_ddp=is_ddp,
        )
        if (tuned_bs, tuned_acc) != (per_gpu_batch_size, grad_accum_steps):
            log(
                f"[VRAM Autotune] Adjusted (per_gpu_bs, grad_accum) from ({per_gpu_batch_size}, {grad_accum_steps}) "
                f"-> ({tuned_bs}, {tuned_acc}) (probe_vram={probe_vram_gb}GB)",
                push=True,
            )
            per_gpu_batch_size, grad_accum_steps = tuned_bs, tuned_acc
        else:
            log(
                f"[VRAM Autotune] Verified per_gpu_bs={per_gpu_batch_size}, grad_accum={grad_accum_steps} "
                f"(probe_vram={probe_vram_gb}GB <= 42.5GB)",
                push=True,
            )

    lora_params = [p for p in raw_reranker.qwen.parameters() if p.requires_grad]
    span_params = list(raw_reranker.span_head.parameters()) + [raw_reranker.beta]
    alpha_params = [raw_reranker.alpha]
    n_trainable = sum(p.numel() for p in lora_params + span_params + alpha_params)
    log(
        f"Loaded {arm_name} (use_kernels=False) in {time.time()-t_m0:.1f}s | LoRA modules={n_lora} "
        f"trainable_params={n_trainable:,} alpha_init={alpha_init} cgroup_mem={cgroup_mem_gb()}GB",
        push=True,
    )

    reranker: torch.nn.Module = (
        DDP(raw_reranker, device_ids=[local_rank], output_device=local_rank, gradient_as_bucket_view=True)
        if is_ddp
        else raw_reranker
    )

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "peak_lr": lr_lora, "weight_decay": 1e-2},
            {"params": span_params, "lr": lr_span, "peak_lr": lr_span, "weight_decay": 1e-2},
            {"params": alpha_params, "lr": lr_alpha, "peak_lr": lr_alpha, "weight_decay": 0.0},
        ]
    )

    history_checkpoints: list[dict[str, Any]] = []
    best_oof_s1_mrr = -1.0
    best_tag = "init"
    best_oof_s1_flat = oof.dev5000_oof_logits.copy()
    best_raw_llm = np.zeros(int(dv_sel_ptr[-1]), dtype=np.float32)
    best_records = s1_dev_records
    best_slices = s1_dev_slices

    def run_and_record_dev5000_eval(tag: str, seen_examples: int, pct_done: int) -> None:
        nonlocal best_oof_s1_mrr, best_tag, best_oof_s1_flat, best_raw_llm, best_records, best_slices
        t_ev = time.time()
        raw_train_alpha_sc, raw_sel_llm, cur_train_alpha = score_split_uncapped_bgicl_twopass(
            reranker=reranker,
            tokenizer=tokenizer,
            split=dv_sp,
            sel_indptr=dv_sel_ptr,
            sel_global=dv_sel_glob,
            stage1_flat_logits=oof.dev5000_oof_logits,
            banks=banks,
            quantiles=causal_quantiles,
            is_dev=True,
            device=device,
            pad_token_id=pad_token_id,
            eval_batch_size=eval_batch_size,
            max_k=top_k,
            max_h=max_h,
            rank=rank,
            world_size=world_size,
            num_passes=2,
        )
        ev_sec = round(time.time() - t_ev, 2)

        if rank == 0:
            # UNCONDITIONAL SAVE CONTRACT: save `<tag>_top12_llm_scores.npy` + `sel_global` + `sel_indptr` to S3!
            raw_npy_name = f"{tag}_top12_llm_scores.npy"
            raw_npy_path = op / raw_npy_name
            np.save(raw_npy_path, raw_sel_llm)
            push_file_if_remote(raw_npy_path, raw_npy_name)
            push_file_if_remote(op / "dev5000_top12_sel_global.npy")
            push_file_if_remote(op / "dev5000_top12_sel_indptr.npy")

            cur_beta = float(raw_reranker.effective_beta().detach().cpu().item())

            # Evaluate direct train-alpha logits (`s_1^{oof} + alpha * s_llm`)
            uncal_recs = build_records_from_flat_scores(
                dv_sp.session_ids,
                dv_sp.user_keys,
                dv_sp.cls_list,
                dv_sp.trap,
                dv_sp.cand_indptr,
                dv_sp.gold_idx,
                dv_sp.mp_rk,
                dv_sp.pb_rk,
                raw_train_alpha_sc,
                oof.dev5000_oof_gate_probs,
            )
            uncal_sm = summarize_dev5000_records(uncal_recs, compute_ci=False, verify_anchors=verify_dev_anchors)

            # Strict w -> 0+ continuous 5-fold user-disjoint OOF across ALL 3 frontiers!
            all_frontiers = [("stage1_oof_jina_q8b", oof.dev5000_oof_logits), *extra_frontiers]
            oof_by_frontier: dict[str, Any] = {}
            s1_oof_res: dict[str, Any] | None = None
            for f_name, f_scores in all_frontiers:
                res_f = evaluate_strict_5fold_user_oof_on_frontier(
                    frontier_name=f_name,
                    frontier_flat_scores=f_scores,
                    dev_split=dv_sp,
                    sel_indptr=dv_sel_ptr,
                    sel_global=dv_sel_glob,
                    sel_llm_scores=raw_sel_llm,
                    frontier_mode="z_score",
                    unit_std_delta=False,
                    n_boot=n_boot_eval,
                    verify_anchors=verify_dev_anchors,
                )
                if f_name == "stage1_oof_jina_q8b":
                    s1_oof_res = res_f
                oof_by_frontier[f_name] = {
                    k: v for k, v in res_f.items() if k not in ("oof_flat_scores", "oof_records")
                }

            assert s1_oof_res is not None
            cur_oof_mrr = float(s1_oof_res["oof_ALL_mrr_exact"])
            cur_oof_flat = s1_oof_res["oof_flat_scores"]
            cur_oof_recs = s1_oof_res["oof_records"]
            cur_oof_slices = s1_oof_res["oof_slices"]

            entry = {
                "tag": tag,
                "pct_epoch": pct_done,
                "examples_seen": seen_examples,
                "eval_sec": ev_sec,
                "elapsed_sec": round(time.time() - t0, 2),
                "raw_top12_llm_scores_file": raw_npy_name,
                "raw_top12_llm_scores_uri": f"{artifact_base}/{raw_npy_name}" if artifact_base else None,
                "train_alpha_param": round(cur_train_alpha, 5),
                "train_beta_param": round(cur_beta, 5),
                "direct_train_alpha_ALL_mrr": uncal_sm["ALL"]["mrr"],
                "direct_train_alpha_ALL_mrr_exact": uncal_sm["ALL"]["mrr_exact"],
                "direct_train_alpha_TRAP_mrr": uncal_sm.get("TRAP", {}).get("mrr", 0.0),
                "direct_train_alpha_repurchase_mrr": uncal_sm.get("repurchase", {}).get("mrr", 0.0),
                "direct_train_alpha_new_category_mrr": uncal_sm.get("new_category", {}).get("mrr", 0.0),
                "strict_5fold_user_oof_by_frontier": oof_by_frontier,
            }
            history_checkpoints.append(entry)

            if cur_oof_mrr >= best_oof_s1_mrr:
                best_oof_s1_mrr = cur_oof_mrr
                best_tag = tag
                best_oof_s1_flat = cur_oof_flat.copy()
                best_raw_llm = raw_sel_llm.copy()
                best_records = cur_oof_recs
                best_slices = cur_oof_slices

                np.save(op / "best_dev5000_logits.npy", best_oof_s1_flat)
                np.save(op / "best_dev5000_top12_llm_scores.npy", best_raw_llm)
                write_dev5000_ranks_parquet(
                    best_records, str(op / "dev5000_ranks.parquet"), expected_sids=dv_sp.session_ids.tolist()
                )
                trainable_names = {n for n, p in raw_reranker.named_parameters() if p.requires_grad}
                torch.save(
                    {
                        "arm": arm_name,
                        "tag": tag,
                        "pct_epoch": pct_done,
                        "examples_seen": seen_examples,
                        "train_alpha": cur_train_alpha,
                        "train_beta": cur_beta,
                        "causal_quantiles": causal_quantiles.to_dict(),
                        "trainable_state_dict": {
                            k: v.detach().cpu() for k, v in raw_reranker.state_dict().items() if k in trainable_names
                        },
                    },
                    op / "best_checkpoint.pt",
                )

            partial = {
                "arm": arm_name,
                "world_size": world_size,
                "top_k": top_k,
                "max_h": max_h,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "alpha_init": alpha_init,
                "lambda_trap": lambda_trap,
                "repeat_anchor_weight": repeat_anchor_weight,
                "eligible_train_sessions": int(len(tr_elig_rows)),
                "per_gpu_batch_size": per_gpu_batch_size,
                "grad_accum_steps": grad_accum_steps,
                "stage1_oof_dev5000_ALL": s1_dev_slices["ALL"]["mrr"],
                "stage1_oof_dev5000_ALL_exact": s1_all_exact,
                "stage1_oof_dev5000_TRAP": s1_dev_slices.get("TRAP", {}).get("mrr", 0.0),
                "best_tag": best_tag,
                "best_oof_s1_ALL_mrr": best_slices["ALL"]["mrr"],
                "best_oof_s1_ALL_mrr_exact": best_slices["ALL"]["mrr_exact"],
                "best_oof_s1_TRAP_mrr": best_slices.get("TRAP", {}).get("mrr", 0.0),
                "checkpoints": history_checkpoints,
                "updated_utc": now_utc_str(),
            }
            (op / "metrics_partial.json").write_text(
                json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            for fn in (
                "metrics_partial.json",
                "best_dev5000_logits.npy",
                "best_dev5000_top12_llm_scores.npy",
                "dev5000_ranks.parquet",
            ):
                fp = op / fn
                if fp.exists():
                    push_file_if_remote(fp, fn)

            msg_parts = [
                f"[EVAL {tag} ({pct_done}%) | ex={seen_examples:,} | {ev_sec:.1f}s | saved={raw_npy_name}]",
                f"direct(a={cur_train_alpha:.3f},b={cur_beta:.2f}): ALL={uncal_sm['ALL']['mrr']:.4f} TRAP={uncal_sm.get('TRAP',{}).get('mrr',0.0):.4f} rep={uncal_sm.get('repurchase',{}).get('mrr',0.0):.4f}",
            ]
            for fnm, fres in oof_by_frontier.items():
                d_all = fres["paired_1000x_user_bootstrap_vs_frontier"]["ALL"]
                d_trap = fres["paired_1000x_user_bootstrap_vs_frontier"].get("TRAP", {"diff_mrr": 0.0, "ci_95": [0.0, 0.0]})
                msg_parts.append(
                    f"OOF[{fnm}]: {fres['frontier_ALL_mrr']:.4f}->{fres['oof_ALL_mrr']:.4f} ({fres['oof_ALL_mrr_exact']:.6f}, "
                    f"dALL={d_all['diff_mrr']:+.4f} CI={d_all['ci_95']}, TRAP={fres['oof_TRAP_mrr']:.4f} dTRAP={d_trap['diff_mrr']:+.4f})"
                )
            log(" | ".join(msg_parts), push=True)

        if is_ddp:
            dist.barrier()

    # =========================================================================
    # Checkpoint 0: `step0_zeroshot_2pass` (Zero-Shot 2-Pass Forward + Reverse)
    # =========================================================================
    log("=== Running Step-0 Zero-Shot 2-Pass (Forward + Reverse) dev5000 Evaluation ===", push=True)
    run_and_record_dev5000_eval("step0_zeroshot_2pass", 0, 0)

    # =========================================================================
    # Full 100% Unbiased Epoch Schedule (`pct25`, `pct50`, `pct75`, `pct100`)
    # =========================================================================
    global_micro_bs = per_gpu_batch_size * world_size
    examples_per_opt_step = global_micro_bs * grad_accum_steps
    target_examples = int(max_train_examples) if int(max_train_examples) > 0 else int(len(tr_elig_rows))
    quarter_steps = max(1, math.ceil(float(target_examples) / float(4 * examples_per_opt_step)))
    total_opt_steps = 4 * quarter_steps
    planned_total_examples = total_opt_steps * examples_per_opt_step
    warmup_steps = min(50, max(2, total_opt_steps // 16))
    min_lr_ratio = float(lr_lora_min) / max(1e-12, float(lr_lora))

    checkpoint_step_to_tag: dict[int, tuple[str, int]] = {
        1 * quarter_steps: ("pct25", 25),
        2 * quarter_steps: ("pct50", 50),
        3 * quarter_steps: ("pct75", 75),
        4 * quarter_steps: ("pct100", 100),
    }

    sched_rng = np.random.default_rng(8801 + seed * 97)
    perm_rng = np.random.default_rng(9901 + seed * 131 + rank * 17)
    global_schedule = build_unbiased_full_epoch_schedule(tr_elig_rows, sched_rng)
    sched_cursor = 0

    def next_rank_micro_batch_rows() -> list[int]:
        nonlocal global_schedule, sched_cursor
        while sched_cursor + global_micro_bs > len(global_schedule):
            rem = global_schedule[sched_cursor:]
            more = build_unbiased_full_epoch_schedule(tr_elig_rows, sched_rng)
            global_schedule = np.concatenate([rem, more], axis=0)
            sched_cursor = 0
        window = global_schedule[sched_cursor : sched_cursor + global_micro_bs]
        sched_cursor += global_micro_bs
        return [int(x) for x in window[rank::world_size].tolist()]

    log(
        f"=== Starting BG-ICL [{arm_name}] 8xL40S DDP Full-Data Training: "
        f"eligible_sessions={len(tr_elig_rows):,} planned_examples={planned_total_examples:,} "
        f"per_gpu_bs={per_gpu_batch_size} grad_accum={grad_accum_steps} global_bs={examples_per_opt_step} "
        f"total_steps={total_opt_steps} quarter_steps={quarter_steps} lr_cosine={lr_lora}->{lr_lora_min} ===",
        push=True,
    )
    t_tr0 = time.time()
    seen_examples = 0

    for step in range(1, total_opt_steps + 1):
        reranker.train()
        if step <= warmup_steps:
            mult = float(step) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        opt.param_groups[0]["lr"] = opt.param_groups[0]["peak_lr"] * mult
        opt.param_groups[1]["lr"] = opt.param_groups[1]["peak_lr"] * mult
        opt.param_groups[2]["lr"] = opt.param_groups[2]["peak_lr"] * max(0.25, mult)

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_ce = 0.0
        step_trap = 0.0
        step_anchor = 0.0

        for _ in range(grad_accum_steps):
            my_rows = next_rank_micro_batch_rows()
            tok_items: list[TokenizedBGICLSession] = []
            s1_mat = torch.zeros((len(my_rows), top_k), dtype=torch.float32)
            is_old_mat = torch.zeros((len(my_rows), top_k), dtype=torch.bool)
            gold_sub_vec = torch.zeros((len(my_rows),), dtype=torch.long)
            is_trap_vec = torch.zeros((len(my_rows),), dtype=torch.bool)
            is_repeat_vec = torch.zeros((len(my_rows),), dtype=torch.bool)

            for b_i, r_i in enumerate(my_rows):
                inp = extract_bgicl_session_prompt_inputs(
                    split=tr_sp,
                    row_i=r_i,
                    sel_indptr=tr_sel_ptr,
                    sel_global=tr_sel_glob,
                    banks=banks,
                    quantiles=causal_quantiles,
                    is_dev=False,
                    max_h=max_h,
                )
                k_eff = len(inp.cand_titles)
                perm = perm_rng.permutation(k_eff).tolist()
                tok_items.append(
                    build_and_tokenize_bgicl_session(
                        tokenizer=tokenizer,
                        inp=inp,
                        perm_order=perm,
                    )
                )
                ss, se = int(tr_sel_ptr[r_i]), int(tr_sel_ptr[r_i + 1])
                g_idx = tr_sel_glob[ss:se]
                s1_mat[b_i, :k_eff] = torch.from_numpy(oof.train_oof_logits[g_idx].astype(np.float32))
                is_old_mat[b_i, :k_eff] = torch.from_numpy(inp.cand_is_old)
                gold_sub_vec[b_i] = int(tr_gold_sub[r_i])
                is_trap_vec[b_i] = bool(tr_sp.trap[r_i])
                is_repeat_vec[b_i] = bool(tr_is_repeat_arr[r_i])

            batch = collate_tokenized_bgicl_batch(
                tok_items, pad_token_id=pad_token_id, max_k=top_k, device=device
            )
            out = reranker(batch)
            loss, st_d = compute_bgicl_loss(
                s1_top=s1_mat.to(device),
                s_llm=out["s_llm"],
                alpha=out["alpha"],
                cand_valid=batch["cand_valid"],
                gold_sub=gold_sub_vec.to(device),
                is_old_top=is_old_mat.to(device),
                is_trap=is_trap_vec.to(device),
                is_repeat_session=is_repeat_vec.to(device),
                lambda_trap=lambda_trap,
                trap_margin=trap_margin,
                repeat_anchor_weight=repeat_anchor_weight,
                repeat_anchor_beta=repeat_anchor_beta,
            )
            (loss / float(grad_accum_steps)).backward()
            step_loss += st_d["loss"] / float(grad_accum_steps)
            step_ce += st_d["ce"] / float(grad_accum_steps)
            step_trap += st_d["trap_harm"] / float(grad_accum_steps)
            step_anchor += st_d["repeat_anchor"] / float(grad_accum_steps)

        torch.nn.utils.clip_grad_norm_(lora_params + span_params + alpha_params, 1.0)
        opt.step()
        seen_examples += examples_per_opt_step

        if step == 1 or step % 40 == 0 or step in checkpoint_step_to_tag:
            el = max(1e-6, time.time() - t_tr0)
            sess_per_s = seen_examples / el
            rem = max(0, total_opt_steps - step) * (el / step)
            vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
            cur_a = float(raw_reranker.effective_alpha().detach().cpu().item())
            cur_b = float(raw_reranker.effective_beta().detach().cpu().item())
            log(
                f"[{arm_name} step={step}/{total_opt_steps} | ex={seen_examples:,}/{planned_total_examples:,}] "
                f"loss={step_loss:.4f} ce={step_ce:.4f} trap={step_trap:.4f} anchor={step_anchor:.4f} "
                f"alpha={cur_a:.4f} beta={cur_b:.3f} lr={opt.param_groups[0]['lr']:.2e} "
                f"({sess_per_s:.1f} sess/s | vram={vram}GB | ETA={format_cst_eta(rem)})",
                push=True,
            )

        if step in checkpoint_step_to_tag:
            ckpt_tag, ckpt_pct = checkpoint_step_to_tag[step]
            run_and_record_dev5000_eval(ckpt_tag, seen_examples, ckpt_pct)

    summary: dict[str, Any] = {}
    if rank == 0:
        final_slices = summarize_dev5000_records(
            best_records, compute_ci=True, verify_anchors=verify_dev_anchors
        )
        vs_stage1_oof = compute_paired_diff_summary(best_records, s1_dev_records, n_boot=n_boot_eval, seed=0)
        vs_no_hist_trap = compute_trap_vs_no_history_anchor(
            best_records, no_hist_trap_anchor=NO_HISTORY_TRAP_MRR_ANCHOR, n_boot=n_boot_eval, seed=0
        )

        np.save(op / "best_dev5000_logits.npy", best_oof_s1_flat)
        np.save(op / "best_dev5000_top12_llm_scores.npy", best_raw_llm)
        write_dev5000_ranks_parquet(
            best_records, str(op / "dev5000_ranks.parquet"), expected_sids=dv_sp.session_ids.tolist()
        )
        summary = {
            "arm": arm_name,
            "architecture": (
                f"BG-ICL ({arm_name}): Behavior-Grounded Joint Prompt Serialization + "
                "Dual-Readout Permutation-Equivariant Seen-vs-New Contrastive Span Head + "
                "100% FULL Unbiased Eligible Data + V99-T Repeat Teacher-Anchor (0.30) + Calibrated TRAP Hinge (0.12)"
            ),
            "hyperparams": {
                "world_size": world_size,
                "top_k": top_k,
                "max_h": max_h,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "alpha_init": alpha_init,
                "lr_lora": lr_lora,
                "lr_lora_min": lr_lora_min,
                "lr_span": lr_span,
                "lr_alpha": lr_alpha,
                "lambda_trap": lambda_trap,
                "trap_margin": trap_margin,
                "repeat_anchor_weight": repeat_anchor_weight,
                "repeat_anchor_beta": repeat_anchor_beta,
                "eligible_train_sessions": int(len(tr_elig_rows)),
                "planned_total_examples": planned_total_examples,
                "per_gpu_batch_size": per_gpu_batch_size,
                "grad_accum_steps": grad_accum_steps,
                "global_batch_size": examples_per_opt_step,
                "total_opt_steps": total_opt_steps,
                "seed": seed,
            },
            "causal_funnel_quantiles": causal_quantiles.to_dict(),
            "hard_locks": {
                "blind_top12_at_train_and_eval_zero_gold_injection": True,
                "unconditional_top12_llm_scores_npy_dump": True,
                "use_kernels_false_enforced": True,
                "twopass_forward_reverse_eval_averaging": True,
                "w_zero_plus_continuity_verified_at_all_checkpoints": True,
                "test_19790_touched": False,
                "dev_holdout_15738_touched": False,
                "product_key_used": False,
                "dev5000_mem_pop_mrr": final_slices["ALL"]["mem_pop_mrr"],
            },
            "best_checkpoint_tag": best_tag,
            "stage1_oof_anchor_ALL": s1_dev_slices["ALL"],
            "stage1_oof_anchor_TRAP": s1_dev_slices.get("TRAP", {}),
            "stage1_oof_anchor_repurchase": s1_dev_slices.get("repurchase", {}),
            "slices": final_slices,
            "paired_bootstrap_vs_stage1_oof": vs_stage1_oof,
            "trap_bootstrap_vs_no_history_02185": vs_no_hist_trap,
            "checkpoints": history_checkpoints,
            "elapsed_sec": round(time.time() - t0, 2),
            "finished_utc": now_utc_str(),
        }
        (op / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if artifact_base:
            if artifact_uploader is not None:
                for p_f in sorted(op.glob("*")):
                    if p_f.is_file() and not p_f.name.endswith(".tmp") and not p_f.name.endswith(".pt"):
                        push_file_if_remote(p_f, p_f.name)
            else:
                whh_config.sync_artifact_dir(str(op) + "/", artifact_base + "/", excludes=("*.tmp", "*.pt",), check=True)
        log(
            f"=== BG-ICL [{arm_name}] COMPLETE best={best_tag} | "
            f"OOF(s1) ALL={final_slices['ALL']['mrr']:.4f} ({final_slices['ALL']['mrr_exact']:.6f}, "
            f"vs s1_oof {vs_stage1_oof['ALL']['diff_mrr']:+.4f}, CI={vs_stage1_oof['ALL']['ci_95']}) | "
            f"TRAP={final_slices.get('TRAP', {}).get('mrr', 0.0):.4f} | "
            f"repurchase={final_slices.get('repurchase', {}).get('mrr', 0.0):.4f} ===",
            push=True,
        )

    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-name", required=True, help="e.g. bgicl_7b or bgicl_14b")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--supplement-dir", default=None)
    ap.add_argument("--oof-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--frontier-03716-npy", default=None)
    ap.add_argument("--frontier-03753-npy", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--max-h", type=int, default=5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--alpha-init", type=float, default=0.20)
    ap.add_argument("--lr-lora", type=float, default=5e-5)
    ap.add_argument("--lr-lora-min", type=float, default=5e-6)
    ap.add_argument("--lr-span", type=float, default=3e-4)
    ap.add_argument("--lr-alpha", type=float, default=5e-3)
    ap.add_argument("--lambda-trap", type=float, default=0.12)
    ap.add_argument("--trap-margin", type=float, default=0.40)
    ap.add_argument("--repeat-anchor-weight", type=float, default=0.30)
    ap.add_argument("--repeat-anchor-beta", type=float, default=0.05)
    ap.add_argument("--max-train-examples", type=int, default=0)
    ap.add_argument("--per-gpu-batch-size", type=int, default=8)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--eval-batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--skip-vram-autotune", action="store_true")
    args = ap.parse_args(argv)

    run_bgicl_ddp_pipeline(
        arm_name=args.arm_name,
        cache_dir=args.cache_dir,
        text_cache_dir=args.text_cache_dir,
        supplement_dir=args.supplement_dir,
        oof_dir=args.oof_dir,
        model_dir=args.model_dir,
        frontier_03716_npy=args.frontier_03716_npy,
        frontier_03753_npy=args.frontier_03753_npy,
        out_dir=args.out_dir,
        artifact_out_dir=args.artifact_out_dir,
        top_k=args.top_k,
        max_h=args.max_h,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        alpha_init=args.alpha_init,
        lr_lora=args.lr_lora,
        lr_lora_min=args.lr_lora_min,
        lr_span=args.lr_span,
        lr_alpha=args.lr_alpha,
        lambda_trap=args.lambda_trap,
        trap_margin=args.trap_margin,
        repeat_anchor_weight=args.repeat_anchor_weight,
        repeat_anchor_beta=args.repeat_anchor_beta,
        max_train_examples=args.max_train_examples,
        per_gpu_batch_size=args.per_gpu_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        eval_batch_size=args.eval_batch_size,
        seed=args.seed,
        no_grad_ckpt=args.no_grad_ckpt,
        skip_vram_autotune=args.skip_vram_autotune,
    )


if __name__ == "__main__":
    main()
