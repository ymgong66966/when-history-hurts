"""V13 Block A+ Trainer (`arm_1b_pretrain` + Closed 4-Arm Matrix + E12c/V99-T + Stage-0 20-Step Micro-Loop)."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import CLOSED_V13_ARMS, assert_strict_train_cut_w2v_manifest, format_cst_eta, publish_artifact, verify_artifact_nonempty
from .collator import V13GPUCollator
from .data import CleanCatalogBanks, CleanCSRSplit, CleanNormStats, load_clean_shared_cache
from .evaluation import (
    build_optimizer,
    evaluate_locked_dev5000,
    make_unbiased_macro_batches,
    precompute_v99t_teacher_on_train,
    set_global_seed,
    verify_global_softmax_outputs,
)
from .loss import compute_v13_moe_loss
from .metrics import (
    build_records_from_flat_scores,
    cgroup_mem_gb,
    compute_paired_diff_summary,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)
from .models import V13_ARM_PRESETS, V13NegSemMoE, build_v13_config


def run_v13_experiment(
    mode: str,
    arm: str,
    seed: int,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    norm: CleanNormStats,
    banks: CleanCatalogBanks,
    cache_manifest: dict[str, Any],
    out_dir: str | Path,
    artifact_out_dir: str | None = None,
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 1e-3,
    pretrained_trunk_ckpt: str | None = None,
    lr_trunk_mult: float = 0.35,
    v99t_kl_weight: float = 0.50,
    disp_weight_override: float | None = None,
    trap_margin_override: float | None = None,
    teacher_ckpt: str | None = None,
    anchor_v12_abc_lp_path: str | None = None,
    anchor_v12_e12c_lp_path: str | None = None,
    max_steps: int | None = None,
    verify_anchors: bool = True,
    device: str | None = None,
    git_commit: str = "unknown",
) -> dict[str, Any]:
    if arm not in CLOSED_V13_ARMS:
        raise ValueError(f"CLOSED MATRIX VIOLATION: arm={arm!r} not in {CLOSED_V13_ARMS}")
    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    live_log = out_p / "live.log"
    live_log.write_text("", encoding="utf-8")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    artifact_base = artifact_out_dir.rstrip("/") if artifact_out_dir else None

    def log(msg: str, push: bool = False) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(live_log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push and artifact_base:
            publish_artifact(live_log, f"{artifact_base}/live.log", check=False)

    assert_strict_train_cut_w2v_manifest(cache_manifest)
    set_global_seed(seed)
    overrides: dict[str, Any] = {}
    if disp_weight_override is not None:
        overrides["disp_weight"] = float(disp_weight_override)
    if trap_margin_override is not None:
        overrides["trap_margin"] = float(trap_margin_override)
    cfg = build_v13_config(arm, **overrides)
    model = V13NegSemMoE(cfg).to(device)
    collator = V13GPUCollator(
        banks=banks, norm=norm, use_w2v=cfg.use_w2v, use_e1=cfg.use_e1, use_jina=cfg.use_jina,
        use_jina_emb=cfg.use_jina_emb, use_block_a=cfg.use_block_a, use_block_b=cfg.use_block_b,
        use_block_c=cfg.use_block_c, use_block_e=cfg.use_block_e,
        use_a1=cfg.use_a1, use_a2=cfg.use_a2, use_a3=cfg.use_a3, device=device,
    )

    teacher_mrr = None
    if v99t_kl_weight > 0.0 and teacher_ckpt and Path(teacher_ckpt).exists():
        teacher_mrr = precompute_v99t_teacher_on_train(
            teacher_ckpt, train_split, dev_split, banks, norm, device, verify_anchors=verify_anchors, log_fn=lambda m: log(m, push=True),
        )

    loaded_trunk_tensors = 0
    if mode == "arm_1b_pretrain":
        if not pretrained_trunk_ckpt or not Path(pretrained_trunk_ckpt).exists():
            raise FileNotFoundError(f"pretrained_trunk_ckpt required for arm_1b_pretrain: {pretrained_trunk_ckpt}")
        ck = torch.load(pretrained_trunk_ckpt, map_location=device, weights_only=False)
        raw_sd = ck["state_dict"] if "state_dict" in ck else ck
        trunk_names = model.shared_trunk_parameter_names()
        filtered = {k: v for k, v in raw_sd.items() if k in trunk_names}
        missing, _ = model.load_state_dict(filtered, strict=False)
        if set(missing) & trunk_names:
            raise AssertionError(f"Missing pretrained trunk keys: {sorted(set(missing) & trunk_names)}")
        loaded_trunk_tensors = len(filtered)
        log(f"[Arm-1b] Loaded pretrained Shared Trunk ({loaded_trunk_tensors} tensors) from {pretrained_trunk_ckpt}", push=True)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg_payload = {
        "mode": mode, "arm": arm, "arm_description": V13_ARM_PRESETS[arm]["description"],
        "jina_mode": cfg.jina_mode, "use_block_a": cfg.use_block_a, "use_block_b": cfg.use_block_b,
        "use_block_c": cfg.use_block_c, "use_block_e": cfg.use_block_e,
        "use_a1": cfg.use_a1, "use_a2": cfg.use_a2, "use_a3": cfg.use_a3,
        "extra_cand_dim": cfg.extra_cand_dim, "extra_gate_dim": cfg.extra_gate_dim, "seed": seed,
        "trainable_params": int(n_params), "purchase_sessions": len(train_split),
        "epochs": epochs, "batch_size": batch_size, "lr": lr,
        "lr_trunk_mult": lr_trunk_mult if mode == "arm_1b_pretrain" else 1.0,
        "loaded_pretrained_trunk_tensors": loaded_trunk_tensors,
        "disp_weight": cfg.disp_weight, "trap_margin": cfg.trap_margin,
        "v99t_kl_weight": v99t_kl_weight if teacher_mrr is not None else 0.0,
        "teacher_dev5000_mrr": teacher_mrr, "max_steps": max_steps,
        "product_key_used": False, "strict_train_cut_w2v_verified": True,
        "eval_split": "STRICTLY locked dev5000 ONLY (test_19790 & dev_holdout_15738 UNTOUCHED)",
        "git_commit": git_commit,
    }
    (out_p / "config.json").write_text(json.dumps(cfg_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(out_p / "config.json", f"{artifact_base}/config.json" if artifact_base else None)
    log(
        f"=== Starting [{mode} | {arm} | A1={int(cfg.use_a1)} A2={int(cfg.use_a2)} A3={int(cfg.use_a3)} "
        f"E={int(cfg.use_block_e)} | seed={seed}] params={n_params:,} pur={len(train_split):,} mem={cgroup_mem_gb()}GB ===",
        push=True,
    )

    epoch_macros = [make_unbiased_macro_batches(train_split, macro_batch_size=batch_size, seed=seed * 100 + ep) for ep in range(1, epochs + 1)]
    total_steps = sum(len(b) for b in epoch_macros)
    planned_steps = min(max_steps, total_steps) if max_steps is not None else total_steps
    warmup_steps = min(90, max(4, planned_steps // 14))
    optimizer = build_optimizer(model, lr=lr, lr_trunk_mult=(lr_trunk_mult if mode == "arm_1b_pretrain" else 1.0))

    best_mrr_exact = -1.0
    best_records: list[dict[str, Any]] | None = None
    best_lp: np.ndarray | None = None
    best_gp: np.ndarray | None = None
    eval_history: list[dict[str, Any]] = []
    global_step, t_tr0, stop_early = 0, time.time(), False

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
                tr_ramp = min(1.0, (global_step + 1) / 60.0) if (mode == "arm_1b_pretrain" and pg.get("is_trunk")) else 1.0
                pg["lr"] = pg["peak_lr"] * mult * tr_ramp

            optimizer.zero_grad(set_to_none=True)
            macro_f = float(max(1, sum(len(mc) for mc in micro_chunks)))
            step_loss = step_disp = step_v99t = 0.0
            for mc_i, mc_idx in enumerate(micro_chunks):
                batch = collator.collate(train_split, mc_idx)
                out = model.forward_purchase(batch)
                if global_step == 0 and mc_i == 0:
                    verify_global_softmax_outputs(out, batch["cand_valid"], atol=1e-4)
                loss_sc, st = compute_v13_moe_loss(
                    out, cand_valid=batch["cand_valid"], gold_idx=batch["gold_idx"], is_trap=batch["trap"],
                    cand_is_pos=batch["cand_is_pos"], cand_raw_x37=batch.get("cand_raw_x37"),
                    cand_raw_block_a=batch.get("cand_raw_block_a"), cand_raw_a2=batch.get("cand_raw_a2"),
                    disp_weight=cfg.disp_weight, trap_margin=cfg.trap_margin,
                    v99t_kl_weight=(v99t_kl_weight if teacher_mrr is not None else 0.0),
                    teacher_log_probs=batch.get("teacher_log_probs"), teacher_gate_probs=batch.get("teacher_gate_probs"),
                    is_repeat_sess=batch.get("is_repeat_sess"), macro_denom=macro_f,
                )
                loss_sc.backward()
                w_mc = float(len(mc_idx)) / macro_f
                step_loss += st["loss"] * w_mc
                step_disp += st["disp"] * w_mc
                step_v99t += st["v99t_kl"] * w_mc

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            global_step += 1

            if global_step in (20, 200):
                el = max(1e-6, time.time() - t_tr0)
                rem_s = (planned_steps - global_step) * (el / global_step)
                log(
                    f"[progress step={global_step}/{planned_steps}] loss={step_loss:.4f} disp={step_disp:.4f} "
                    f"v99t={step_v99t:.4f} ({global_step/el:.2f} it/s | ETA={format_cst_eta(rem_s)} | mem={cgroup_mem_gb()}GB)",
                    push=True,
                )

            hit_max = max_steps is not None and global_step >= max_steps
            if m_i == mid_m or m_i == len(macros) or hit_max:
                el = max(1e-6, time.time() - t_tr0)
                rem_s = (planned_steps - global_step) * (el / max(1, global_step))
                sm, recs, lp_arr, gp_arr = evaluate_locked_dev5000(model, collator, dev_split, verify_anchors=verify_anchors)
                tag, mrr_ex = f"ep{ep}_step{global_step}", float(sm["ALL"]["mrr_exact"])
                eval_history.append({"tag": tag, "step": global_step, "ALL": sm["ALL"], "TRAP": sm.get("TRAP", {}), "new_category": sm.get("new_category", {})})
                is_best = mrr_ex > best_mrr_exact
                if is_best:
                    best_mrr_exact, best_records, best_lp, best_gp = mrr_ex, recs, lp_arr, gp_arr
                    torch.save({"state_dict": model.state_dict(), "cfg": cfg.__dict__, "step": global_step}, out_p / "best.pt")
                log(
                    f"[{tag}] loss={step_loss:.4f} disp={step_disp:.4f} v99t={step_v99t:.4f} | "
                    f"dev5000 ALL={sm['ALL']['mrr']:.4f} ({mrr_ex:.6f}) TRAP={sm.get('TRAP', {}).get('mrr', 0.0):.4f} "
                    f"new_cat={sm.get('new_category', {}).get('mrr', 0.0):.4f} rep={sm.get('repurchase', {}).get('mrr', 0.0):.4f} "
                    f"no_hist={sm.get('no_history', {}).get('mrr', 0.0):.4f} {'*BEST*' if is_best else ''} | ETA={format_cst_eta(rem_s)}",
                    push=True,
                )
                model.train()
            if hit_max:
                stop_early = True
                break
        if stop_early:
            break

    train_steps_per_sec = round(float(global_step) / max(1e-6, time.time() - t_tr0), 3)
    gpu_max_gb = round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3) if (device.startswith("cuda") and torch.cuda.is_available()) else 0.0
    assert best_records is not None and best_lp is not None and best_gp is not None
    best_summary = summarize_dev5000_records(best_records, compute_ci=True, verify_anchors=verify_anchors)

    paired_vs_v12: dict[str, Any] = {}
    for anc_tag, anc_p in (("vs_v12_arm1b_abc", anchor_v12_abc_lp_path), ("vs_v12_e12c_arm1b_abce", anchor_v12_e12c_lp_path)):
        if anc_p and Path(anc_p).exists():
            anc_recs = build_records_from_flat_scores(
                dev_split.session_ids, dev_split.user_keys, dev_split.cls_list, dev_split.trap,
                dev_split.cand_indptr, dev_split.gold_idx, dev_split.mp_rk, dev_split.pb_rk, np.load(anc_p).astype(np.float32),
            )
            paired_vs_v12[anc_tag] = compute_paired_diff_summary(best_records, anc_recs, n_boot=1000, seed=0)

    np.save(out_p / "dev5000_log_probs.npy", best_lp)
    np.save(out_p / "dev5000_gate_probs.npy", best_gp)
    write_dev5000_ranks_parquet(best_records, str(out_p / "dev5000_ranks.parquet"), expected_sids=dev_split.session_ids.tolist())

    payload = {
        "mode": mode, "arm": arm, "use_a1": cfg.use_a1, "use_a2": cfg.use_a2, "use_a3": cfg.use_a3,
        "use_block_e": cfg.use_block_e, "seed": seed, "best_mrr_exact": best_mrr_exact,
        "steps_run": global_step, "steps_per_sec": train_steps_per_sec,
        "gpu_peak_mem_gb": gpu_max_gb, "cgroup_mem_gb": cgroup_mem_gb(),
        "elapsed_sec": round(time.time() - t0, 2), "slices": best_summary,
        "paired_1000x_user_bootstrap": paired_vs_v12, "eval_history": eval_history,
    }
    (out_p / "dev5000_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if artifact_base:
        for fn in ("best.pt", "dev5000_log_probs.npy", "dev5000_gate_probs.npy", "dev5000_ranks.parquet", "dev5000_metrics.json", "live.log"):
            if (out_p / fn).exists():
                publish_artifact(out_p / fn, f"{artifact_base}/{fn}", check=True)
                verify_artifact_nonempty(f"{artifact_base}/{fn}")
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="arm_1b_pretrain", choices=["purchase_only", "arm_1b_pretrain"])
    ap.add_argument("--arm", required=True, choices=list(CLOSED_V13_ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--supplement-dir", required=True)
    ap.add_argument("--dense-cache-dir", required=True)
    ap.add_argument("--jina-cache-dir", required=True)
    ap.add_argument("--track1-dir", required=True)
    ap.add_argument("--track2-dir", default=None)
    ap.add_argument("--aplus-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pretrained-trunk-ckpt", default=None)
    ap.add_argument("--lr-trunk-mult", type=float, default=0.35)
    ap.add_argument("--v99t-kl-weight", type=float, default=0.50)
    ap.add_argument("--disp-weight", type=float, default=None)
    ap.add_argument("--trap-margin", type=float, default=None)
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--anchor-v12-abc-lp", default=None)
    ap.add_argument("--anchor-v12-e12c-lp", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stage0-micro20-out", default=None)
    ap.add_argument("--git-commit", default="unknown")
    args = ap.parse_args(argv)

    cfg = build_v13_config(args.arm)
    tr_sp, dv_sp, norm, banks, manifest = load_clean_shared_cache(
        cache_dir=args.cache_dir, dense_tier="qwen3_8b", dense_cache_dir=args.dense_cache_dir,
        supplement_dir=args.supplement_dir, use_e1=cfg.use_e1, jina_cache_dir=args.jina_cache_dir,
        use_jina=cfg.use_jina, use_jina_emb=cfg.use_jina_emb, use_w2v=cfg.use_w2v,
        track1_dir=args.track1_dir, track2_dir=args.track2_dir, aplus_dir=args.aplus_dir,
        use_block_a=cfg.use_block_a, use_block_b=cfg.use_block_b, use_block_c=cfg.use_block_c,
        use_block_e=cfg.use_block_e, use_a1=cfg.use_a1, use_a2=cfg.use_a2, use_a3=cfg.use_a3,
    )
    res = run_v13_experiment(
        mode=args.mode, arm=args.arm, seed=args.seed, train_split=tr_sp, dev_split=dv_sp, norm=norm, banks=banks,
        cache_manifest=manifest, out_dir=args.out_dir, artifact_out_dir=args.artifact_out_dir, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, pretrained_trunk_ckpt=args.pretrained_trunk_ckpt,
        lr_trunk_mult=args.lr_trunk_mult, v99t_kl_weight=args.v99t_kl_weight, disp_weight_override=args.disp_weight,
        trap_margin_override=args.trap_margin, teacher_ckpt=args.teacher_ckpt,
        anchor_v12_abc_lp_path=args.anchor_v12_abc_lp, anchor_v12_e12c_lp_path=args.anchor_v12_e12c_lp,
        max_steps=args.max_steps, git_commit=args.git_commit,
    )
    if args.stage0_micro20_out:
        assert abs(float(res["slices"]["ALL"]["mem_pop_mrr"]) - 0.3424) < 1e-4, "mem+pop anchor != 0.3424!"
        s0_payload = {
            "arm": args.arm, "mode": args.mode, "steps_run": res["steps_run"], "steps_per_sec": res["steps_per_sec"],
            "gpu_peak_mem_gb": res["gpu_peak_mem_gb"], "cgroup_mem_gb": res["cgroup_mem_gb"],
            "dev5000_mem_pop_anchor_mrr": res["slices"]["ALL"]["mem_pop_mrr"],
            "dev5000_pop_bm25_anchor_mrr": res["slices"]["ALL"]["pop_bm25_mrr"],
            "micro20_dev5000_all_mrr": res["slices"]["ALL"]["mrr"],
        }
        Path(args.stage0_micro20_out).write_text(json.dumps(s0_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.artifact_out_dir:
            publish_artifact(args.stage0_micro20_out, f"{args.artifact_out_dir.rstrip('/')}/stage0_micro20.json", check=True)


if __name__ == "__main__":
    main()
