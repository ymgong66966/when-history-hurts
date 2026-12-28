"""3-seed dev-selected training & 1-shot locked test evaluation CLI for JDsearch 39d arms."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from . import ARM_NAMES
from .data import GPUListwiseSplit, compute_train_zscore_stats, load_jd39_npz
from .metrics import (
    aggregate_seed_slice_tables,
    compute_first_positive_ranks,
    ensemble_flat_scores,
    evaluate_split_ranks,
    write_ranks_parquet,
)
from .models import JD39ListwiseModel, JD39ModelConfig, compute_jd39_loss, verify_prob_simplex
from .runtime import (
    eta_cst_str,
    now_cst_str,
    predict_flat_scores,
    read_cgroup_and_gpu_mem,
    run_micro_20_steps,
    set_deterministic_seed,
)


def run_full_arm_3seed(
    arm: str,
    npz_path: str | Path,
    out_dir: str | Path,
    v6_test_ranks_jsonl: str | Path | None = None,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    git_commit: str = "unknown",
) -> dict[str, Any]:
    if arm not in ARM_NAMES:
        raise ValueError(f"Invalid arm {arm!r}")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    packs = load_jd39_npz(npz_path, splits=("train", "dev", "test"))
    tr, dv, te = packs["train"], packs["dev"], packs["test"]
    mean39, std39 = compute_train_zscore_stats(tr.X)

    v6_cls_te: np.ndarray | None = None
    if v6_test_ranks_jsonl and os.path.exists(v6_test_ranks_jsonl):
        v6_rows = [
            json.loads(line)
            for line in Path(v6_test_ranks_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(v6_rows) == te.n_sessions:
            v6_cls_te = np.array([str(r["cls"]) for r in v6_rows])

    tr_gpu = GPUListwiseSplit(tr, mean39, std39, device=device)
    dv_gpu = GPUListwiseSplit(dv, mean39, std39, device=device)
    te_gpu = GPUListwiseSplit(te, mean39, std39, device=device)

    steps_per_ep = math.ceil(tr.n_sessions / batch_size)
    total_3seed_steps = 3 * epochs * steps_per_ep

    config_payload = {
        "arm": arm,
        "dataset": "JDsearch_v1_exact_mem24",
        "feature_dim": 39,
        "rank_ruler": "first_positive_rank",
        "selection_split": "dev (17,335 unseen users; zero test touches during training/selection)",
        "test_split": "test (17,033 unseen users; single locked forward pass per seed)",
        "seeds": [0, 1, 2],
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "git_commit": git_commit,
        "started_cst": now_cst_str(),
    }
    (out_p / "config.json").write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")

    dev_scores_seeds: list[np.ndarray] = []
    test_scores_seeds: list[np.ndarray] = []
    dev_tables_seeds: list[dict[str, Any]] = []
    test_tables_seeds: list[dict[str, Any]] = []
    seed_histories: dict[str, Any] = {}
    parquet_verifs: dict[str, Any] = {}
    scores_archive: dict[str, np.ndarray] = {}

    global_step = 0
    t_train_clock = time.perf_counter()

    for seed in (0, 1, 2):
        actual_seed = set_deterministic_seed(seed)
        cfg = JD39ModelConfig(arm=arm)
        model = JD39ListwiseModel(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        total_seed_steps = epochs * steps_per_ep
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_seed_steps, eta_min=lr * 0.05)

        best_dev_mrr = -1.0
        best_ep = -1
        ckpt_path = out_p / f"best_s{seed}.pt"
        ep_logs: list[dict[str, Any]] = []

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(tr_gpu.n_sessions, device=device)
            ep_loss_sum = 0.0
            ep_steps = 0
            t_ep0 = time.perf_counter()

            for st in range(0, tr_gpu.n_sessions, batch_size):
                b_sids = perm[st : min(tr_gpu.n_sessions, st + batch_size)]
                batch = tr_gpu.gather_batch(b_sids)
                opt.zero_grad(set_to_none=True)
                out = model(batch)
                if global_step == 0:
                    verify_prob_simplex(out, batch["cand_valid"])
                loss, stats = compute_jd39_loss(model, out, batch)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

                global_step += 1
                ep_steps += 1
                ep_loss_sum += stats["loss"]

                if global_step == 1 or global_step % 200 == 0:
                    elapsed = time.perf_counter() - t_train_clock
                    it_s = global_step / max(elapsed, 1e-6)
                    rem_steps = total_3seed_steps - global_step
                    rem_evals = (3 - seed) * epochs - (ep - 1) + (3 - seed) * 2
                    rem_sec = (rem_steps / max(it_s, 1e-6)) + rem_evals * 1.2
                    mem = read_cgroup_and_gpu_mem()
                    print(
                        f"[{now_cst_str()} | arm={arm} s={seed} ep={ep:02d}/{epochs} "
                        f"step={global_step}/{total_3seed_steps}] "
                        f"loss={stats['loss']:.4f} ce={stats['ce']:.4f} gate={stats['gate_bce']:.4f} "
                        f"it/s={it_s:.2f} sess/s={it_s*batch_size:.0f} "
                        f"gpu={mem['cuda_max_alloc_gib']:.2f}GiB "
                        f"cgroup={mem['cgroup_current_gib']:.2f}/{mem['cgroup_max_gib']:.1f}GiB "
                        f"ETA={eta_cst_str(rem_sec)}",
                        flush=True,
                    )

            dv_sc = predict_flat_scores(model, dv_gpu, batch_size=512, verify_simplex=(ep == 1))
            dv_rks, _, dv_ties = compute_first_positive_ranks(dv_sc, dv.labels, dv.offsets, dv.lengths)
            dv_mrr = float(np.mean(1.0 / dv_rks.astype(np.float64)))
            dv_trap_mrr = float(np.mean(1.0 / dv_rks[dv.trap].astype(np.float64)))
            ep_sec = time.perf_counter() - t_ep0
            is_best = dv_mrr > best_dev_mrr
            if is_best:
                best_dev_mrr = dv_mrr
                best_ep = ep
                torch.save({"model": model.state_dict(), "epoch": ep, "dev_mrr": dv_mrr}, ckpt_path)
            ep_logs.append(
                {
                    "epoch": ep,
                    "train_loss": round(ep_loss_sum / max(1, ep_steps), 5),
                    "dev_all_mrr": round(dv_mrr, 5),
                    "dev_trap_mrr": round(dv_trap_mrr, 5),
                    "dev_ties": int(dv_ties),
                    "is_best": is_best,
                    "epoch_sec": round(ep_sec, 2),
                }
            )
            print(
                f"[{now_cst_str()} | arm={arm} s={seed}] ep={ep:02d}/{epochs} "
                f"train_loss={ep_loss_sum/max(1,ep_steps):.4f} dev_ALL={dv_mrr:.4f} "
                f"dev_TRAP={dv_trap_mrr:.4f} best_ep={best_ep} ({best_dev_mrr:.4f}) [{ep_sec:.1f}s]",
                flush=True,
            )

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        model.eval()

        dv_best_sc = predict_flat_scores(model, dv_gpu, batch_size=512, verify_simplex=True)
        te_best_sc = predict_flat_scores(model, te_gpu, batch_size=512, verify_simplex=True)

        dv_rks, dv_pur_rks, dv_ties = compute_first_positive_ranks(dv_best_sc, dv.labels, dv.offsets, dv.lengths)
        te_rks, te_pur_rks, te_ties = compute_first_positive_ranks(te_best_sc, te.labels, te.offsets, te.lengths)

        parquet_verifs[f"dev_ranks_s{seed}.parquet"] = write_ranks_parquet(dv, dv_rks, out_p / f"dev_ranks_s{seed}.parquet")
        parquet_verifs[f"ranks_s{seed}.parquet"] = write_ranks_parquet(te, te_rks, out_p / f"ranks_s{seed}.parquet")

        dv_tbl = evaluate_split_ranks(dv, dv_rks, dv_pur_rks, compute_ci=False)
        te_tbl = evaluate_split_ranks(te, te_rks, te_pur_rks, compute_ci=True, v6_cls_override=v6_cls_te)

        dev_scores_seeds.append(dv_best_sc)
        test_scores_seeds.append(te_best_sc)
        dev_tables_seeds.append(dv_tbl)
        test_tables_seeds.append(te_tbl)
        scores_archive[f"dev_scores_s{seed}"] = dv_best_sc
        scores_archive[f"test_scores_s{seed}"] = te_best_sc
        scores_archive[f"test_rks_all_s{seed}"] = te_rks
        scores_archive[f"test_rks_pur_s{seed}"] = te_pur_rks

        seed_histories[f"s{seed}"] = {
            "actual_rng_seed": actual_seed,
            "n_parameters": int(n_params),
            "selected_epoch": best_ep,
            "selected_dev_all_mrr": round(best_dev_mrr, 5),
            "dev_ties": int(dv_ties),
            "test_ties": int(te_ties),
            "epochs": ep_logs,
        }
        print(
            f"[{now_cst_str()} | arm={arm} s={seed} LOCKED TEST] best_ep={best_ep} "
            f"dev_ALL={dv_tbl['ALL']['mrr']:.4f} | test_ALL={te_tbl['ALL']['mrr']:.4f} "
            f"TRAP={te_tbl['TRAP']['mrr']:.4f} PURCH={te_tbl['PURCH']['mrr']:.4f}",
            flush=True,
        )

    dv_ens_sc = ensemble_flat_scores(dev_scores_seeds, dv.offsets, dv.lengths)
    te_ens_sc = ensemble_flat_scores(test_scores_seeds, te.offsets, te.lengths)
    dv_ens_rks, dv_ens_pur, dv_ens_ties = compute_first_positive_ranks(dv_ens_sc, dv.labels, dv.offsets, dv.lengths)
    te_ens_rks, te_ens_pur, te_ens_ties = compute_first_positive_ranks(te_ens_sc, te.labels, te.offsets, te.lengths)

    parquet_verifs["dev_ranks_ens3.parquet"] = write_ranks_parquet(dv, dv_ens_rks, out_p / "dev_ranks_ens3.parquet")
    parquet_verifs["ranks_ens3.parquet"] = write_ranks_parquet(te, te_ens_rks, out_p / "ranks_ens3.parquet")

    scores_archive["dev_scores_ens3"] = dv_ens_sc
    scores_archive["test_scores_ens3"] = te_ens_sc
    scores_archive["test_rks_all_ens3"] = te_ens_rks
    scores_archive["test_rks_pur_ens3"] = te_ens_pur
    np.savez(out_p / "scores_3seed.npz", **scores_archive)

    dv_ens_tbl = evaluate_split_ranks(dv, dv_ens_rks, dv_ens_pur, compute_ci=True)
    te_ens_tbl = evaluate_split_ranks(te, te_ens_rks, te_ens_pur, compute_ci=True, v6_cls_override=v6_cls_te)
    dv_agg = aggregate_seed_slice_tables(dev_tables_seeds)
    te_agg = aggregate_seed_slice_tables(test_tables_seeds)

    summary = {
        "arm": arm,
        "dataset": "JDsearch_v1_exact_mem24",
        "rank_convention": "first_positive_rank",
        "test_touched_for_selection": False,
        "git_commit": git_commit,
        "finished_cst": now_cst_str(),
        "wall_sec": round(time.time() - t_start, 2),
        "memory_telemetry": read_cgroup_and_gpu_mem(),
        "seed_training_metadata": seed_histories,
        "ens3_ties": {"dev_17335": int(dv_ens_ties), "test_17033": int(te_ens_ties)},
        "dev_17335": {
            "n_sessions": dv.n_sessions,
            "per_seed": {f"s{i}": dev_tables_seeds[i] for i in range(3)},
            "mean_3seed": dv_agg["mean"],
            "std_3seed": dv_agg["std"],
            "ens3": dv_ens_tbl,
        },
        "test_17033": {
            "n_sessions": te.n_sessions,
            "per_seed": {f"s{i}": test_tables_seeds[i] for i in range(3)},
            "mean_3seed": te_agg["mean"],
            "std_3seed": te_agg["std"],
            "ens3": te_ens_tbl,
        },
        "parquet_verifications": parquet_verifs,
    }
    (out_p / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{now_cst_str()} | arm={arm} COMPLETE in {summary['wall_sec']}s] "
        f"3seed_mean ALL={te_agg['mean']['ALL']['mrr']:.4f}±{te_agg['std']['ALL']['mrr']:.4f} "
        f"TRAP={te_agg['mean']['TRAP']['mrr']:.4f} PURCH={te_agg['mean']['PURCH']['mrr']:.4f} | "
        f"ens3 ALL={te_ens_tbl['ALL']['mrr']:.4f} TRAP={te_ens_tbl['TRAP']['mrr']:.4f} "
        f"PURCH={te_ens_tbl['PURCH']['mrr']:.4f}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("micro20", "full_arm"), required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--arm", default="logit_space_moe")
    ap.add_argument("--out-dir", default="/tmp/jd39_out")
    ap.add_argument("--out-json", default="/tmp/jd39_out/micro_20steps_report.json")
    ap.add_argument("--v6-test-ranks-jsonl", default=None)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--git-commit", default="unknown")
    args = ap.parse_args()

    if args.mode == "micro20":
        run_micro_20_steps(
            npz_path=args.npz,
            out_json_path=args.out_json,
            batch_size=args.batch_size,
            planned_epochs=args.epochs,
            lr=args.lr,
        )
    else:
        run_full_arm_3seed(
            arm=args.arm,
            npz_path=args.npz,
            out_dir=args.out_dir,
            v6_test_ranks_jsonl=args.v6_test_ranks_jsonl,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            git_commit=args.git_commit,
        )


if __name__ == "__main__":
    main()
