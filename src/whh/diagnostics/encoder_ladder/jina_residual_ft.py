"""Step A3: Frozen Stage-1 `E1-noID` Prior + End-to-End Residual Listwise Fine-Tuning of `jina-reranker-v3.5` (0.6B)."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pickle
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .data_cache import CleanCSRSplit, load_clean_shared_cache
from .jina_ft_modules import (
    LoRALinear,
    ResidualListwiseCalibrator,
    format_jina_listwise_prompt,
    forward_jina_session_differentiable,
    inject_lora_into_jina_backbone,
    subsample_long_train_session,
)
from .metrics import (
    build_records_from_flat_scores,
    cgroup_mem_gb,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)
from .paths import format_cst_eta
from whh import config as whh_config

__all__ = [
    "LoRALinear",
    "ResidualListwiseCalibrator",
    "format_jina_listwise_prompt",
    "subsample_long_train_session",
    "run_jina_residual_finetune",
]


@torch.inference_mode()
def evaluate_residual_jina_dev5000(
    jina_model: Any,
    calibrator: ResidualListwiseCalibrator,
    tokenizer: Any,
    dev_split: CleanCSRSplit,
    item_titles: list[str],
    query_texts: list[str],
    dev_prior_lp: np.ndarray,
    dev_gate_p: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    jina_model.eval()
    calibrator.eval()
    flat_lp = np.empty(int(dev_split.cand_indptr[-1]), dtype=np.float32)

    for r_i in range(len(dev_split)):
        cs, ce = int(dev_split.cand_indptr[r_i]), int(dev_split.cand_indptr[r_i + 1])
        q_s = query_texts[int(dev_split.query_bank_idx[r_i])]
        c_s = [item_titles[int(lid)] for lid in dev_split.cand_local_item[cs:ce].tolist()]
        j_cos = forward_jina_session_differentiable(jina_model, tokenizer, q_s, c_s, device=device)
        p_lp = torch.from_numpy(dev_prior_lp[cs:ce]).to(device, dtype=torch.float32)
        x37_seg = dev_split.cand_x37[cs:ce]
        is_old_t = torch.from_numpy((x37_seg[:, 0] > 0.5) | (x37_seg[:, 1] > 0.5)).to(device)
        out_lp = calibrator(p_lp, j_cos, is_old_t, float(dev_gate_p[r_i]))
        flat_lp[cs:ce] = out_lp.detach().cpu().numpy().astype(np.float32)

    records = build_records_from_flat_scores(
        session_ids=dev_split.session_ids,
        user_keys=dev_split.user_keys,
        cls_list=dev_split.cls_list,
        trap=dev_split.trap,
        cand_indptr=dev_split.cand_indptr,
        gold_idx=dev_split.gold_idx,
        mp_rk=dev_split.mp_rk,
        pb_rk=dev_split.pb_rk,
        flat_scores=flat_lp,
        gate_probs=dev_gate_p,
        verify_log_prob_sum=True,
    )
    return summarize_dev5000_records(records, compute_ci=False, verify_anchors=True), records, flat_lp


def run_jina_residual_finetune(
    cache_dir: str | Path,
    text_cache_dir: str | Path,
    model_dir: str | Path,
    train_prior_lp_path: str | Path,
    train_gate_p_path: str | Path,
    dev_prior_lp_path: str | Path,
    dev_gate_p_path: str | Path,
    out_dir: str | Path,
    artifact_out_dir: str | None = None,
    seed: int = 0,
    grad_accum_sessions: int = 16,
    max_steps: int = 1500,
    eval_every: int = 300,
    max_train_cands: int = 64,
    lr_lora: float = 3e-5,
    lr_cal: float = 2e-3,
    lora_r: int = 16,
    no_grad_ckpt: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    op = Path(out_dir)
    op.mkdir(parents=True, exist_ok=True)
    live_p = op / "live.log"
    live_p.write_text("", encoding="utf-8")
    artifact_base = artifact_out_dir.rstrip("/") if artifact_out_dir else None

    def log(msg: str, push: bool = False) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(live_p, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push and artifact_base:
            whh_config.publish_artifact(str(live_p), f"{artifact_base}/live.log", check=False)

    random.seed(seed + 100)
    np.random.seed(seed + 100)
    torch.manual_seed(seed + 100)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_sp, dv_sp, _, _, _ = load_clean_shared_cache(cache_dir, use_id=False, use_w2v=False, dense_mode="none")
    with open(Path(text_cache_dir) / "text_banks.pkl", "rb") as fh:
        tb = pickle.load(fh)
    item_titles, query_texts = tb["item_titles"], tb["query_texts"]

    tr_prior_lp, tr_gate_p = np.load(train_prior_lp_path), np.load(train_gate_p_path)
    dv_prior_lp, dv_gate_p = np.load(dev_prior_lp_path), np.load(dev_gate_p_path)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    jina_model = AutoModel.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
        use_kernels=False,
    )
    if (not no_grad_ckpt) and hasattr(jina_model, "gradient_checkpointing_enable"):
        jina_model.gradient_checkpointing_enable()
    n_lora = inject_lora_into_jina_backbone(jina_model, r=lora_r, alpha=lora_r * 2)
    jina_model = jina_model.to(device)
    calibrator = ResidualListwiseCalibrator(init_new_scale=0.05, init_old_scale=0.02).to(device)

    lora_params = [p for p in jina_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "peak_lr": lr_lora, "weight_decay": 1e-2},
            {"params": list(calibrator.parameters()), "lr": lr_cal, "peak_lr": lr_cal, "weight_decay": 0.0},
        ]
    )
    n_trainable = sum(p.numel() for p in lora_params) + sum(p.numel() for p in calibrator.parameters())
    log(
        f"=== Starting Jina-v3.5 Residual FT [seed={seed}] lora={n_lora} trainable={n_trainable:,} "
        f"accum={grad_accum_sessions} max_steps={max_steps} cgroup={cgroup_mem_gb()}GB ===",
        push=True,
    )

    rng = np.random.default_rng(9001 + seed * 37)
    perm = rng.permutation(len(tr_sp))
    cursor = 0
    best_mrr_exact = -1.0
    best_records = best_lp = None
    t_step0 = time.time()
    warmup = min(50, max(3, max_steps // 10))

    for step in range(1, max_steps + 1):
        jina_model.train()
        calibrator.train()
        mult = (
            (step / warmup)
            if step <= warmup
            else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, max_steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = pg["peak_lr"] * mult
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum_sessions):
            if cursor >= len(perm):
                perm = rng.permutation(len(tr_sp))
                cursor = 0
            r_i = int(perm[cursor])
            cursor += 1
            cs, ce = int(tr_sp.cand_indptr[r_i]), int(tr_sp.cand_indptr[r_i + 1])
            sel_local, g_sub, p_lp_np = subsample_long_train_session(
                ce - cs, int(tr_sp.gold_idx[r_i]), tr_prior_lp[cs:ce], max_train_cands, rng
            )
            q_s = query_texts[int(tr_sp.query_bank_idx[r_i])]
            c_s = [item_titles[int(lid)] for lid in tr_sp.cand_local_item[cs:ce][sel_local].tolist()]
            j_cos = forward_jina_session_differentiable(jina_model, tokenizer, q_s, c_s, device=device)
            p_lp = torch.from_numpy(p_lp_np).to(device, dtype=torch.float32)
            x37_sub = tr_sp.cand_x37[cs:ce][sel_local]
            is_old_t = torch.from_numpy((x37_sub[:, 0] > 0.5) | (x37_sub[:, 1] > 0.5)).to(device)
            out_lp = calibrator(p_lp, j_cos, is_old_t, float(tr_gate_p[r_i]))
            loss = -out_lp[g_sub] / float(grad_accum_sessions)
            loss.backward()
            step_loss += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(lora_params + list(calibrator.parameters()), 1.0)
        opt.step()

        if step == 20 or step % eval_every == 0 or step == max_steps:
            el = max(1e-6, time.time() - t_step0)
            vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if device.type == "cuda" else 0.0
            rem = (max_steps - step) * (el / step)
            log(
                f"[step {step}/{max_steps}] nll={step_loss:.4f} ({step/el:.2f} step/s, vram={vram_gb}GB, ETA={format_cst_eta(rem)})",
                push=True,
            )
            sm, recs, lp_arr = evaluate_residual_jina_dev5000(
                jina_model, calibrator, tokenizer, dv_sp, item_titles, query_texts, dv_prior_lp, dv_gate_p, device
            )
            mrr_ex = float(sm["ALL"]["mrr_exact"])
            if mrr_ex > best_mrr_exact:
                best_mrr_exact = mrr_ex
                best_records, best_lp = recs, lp_arr
                torch.save(
                    {
                        "calibrator": calibrator.state_dict(),
                        "trainable_jina": {
                            k: v.cpu() for k, v in jina_model.state_dict().items() if "lora_" in k or "projector" in k
                        },
                        "step": step,
                    },
                    op / "best.pt",
                )
            log(
                f"[eval step={step}] dev5000 ALL={sm['ALL']['mrr']:.4f} ({mrr_ex:.6f}) "
                f"TRAP={sm['TRAP']['mrr']:.4f} new_cat={sm['new_category']['mrr']:.4f}",
                push=True,
            )

    assert best_records is not None and best_lp is not None
    final_slices = summarize_dev5000_records(best_records, compute_ci=True, verify_anchors=True)
    np.save(op / "dev5000_log_probs.npy", best_lp)
    write_dev5000_ranks_parquet(best_records, str(op / "dev5000_ranks.parquet"), expected_sids=dv_sp.session_ids.tolist())
    payload = {
        "arm": "jina_v35_residual_ft",
        "seed": seed,
        "best_mrr_exact": best_mrr_exact,
        "elapsed_sec": round(time.time() - t0, 2),
        "slices": final_slices,
    }
    (op / "dev5000_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if artifact_base:
        whh_config.sync_artifact_dir(str(op) + "/", artifact_base + "/", check=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--train-prior-lp", required=True)
    ap.add_argument("--train-gate-p", required=True)
    ap.add_argument("--dev-prior-lp", required=True)
    ap.add_argument("--dev-gate-p", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-accum-sessions", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--lr-lora", type=float, default=3e-5)
    ap.add_argument("--lr-cal", type=float, default=2e-3)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    args = ap.parse_args(argv)
    run_jina_residual_finetune(
        cache_dir=args.cache_dir, text_cache_dir=args.text_cache_dir, model_dir=args.model_dir,
        train_prior_lp_path=args.train_prior_lp, train_gate_p_path=args.train_gate_p,
        dev_prior_lp_path=args.dev_prior_lp, dev_gate_p_path=args.dev_gate_p,
        out_dir=args.out_dir, artifact_out_dir=args.artifact_out_dir, seed=args.seed,
        grad_accum_sessions=args.grad_accum_sessions, max_steps=args.max_steps,
        eval_every=args.eval_every, lr_lora=args.lr_lora, lr_cal=args.lr_cal,
        no_grad_ckpt=args.no_grad_ckpt,
    )


if __name__ == "__main__":
    main()
