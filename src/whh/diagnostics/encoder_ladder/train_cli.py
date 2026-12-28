"""CLI entry point for `train_eval.py` (single-seed training, 20-step micro-loop, and 3-seed aggregation)."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from .data_cache import load_clean_shared_cache
from .models import ARM_SPECS
from .train_eval import aggregate_3seed_arm_dir, run_single_arm_seed
from whh import config as whh_config


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=sorted(ARM_SPECS))
    ap.add_argument("--dense-tier", default="e5_small", choices=["e5_small", "qwen3_4b", "qwen3_8b"])
    ap.add_argument("--dense-cache-dir", default=None)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--supplement-dir", default=None)
    ap.add_argument("--jina-cache-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--export-train-logp", action="store_true")
    ap.add_argument("--aggregate-3seed", action="store_true")
    ap.add_argument("--git-commit", default="unknown")
    args = ap.parse_args(argv)

    if args.aggregate_3seed:
        _, dv_sp, _, _, _ = load_clean_shared_cache(
            cache_dir=args.cache_dir, use_id=False, use_w2v=False, dense_mode="none"
        )
        aggregate_3seed_arm_dir(args.out_dir, dv_sp)
        if args.artifact_out_dir:
            base = args.artifact_out_dir.rstrip("/")
            for fn in (
                "summary_3seed.json",
                "dev5000_log_probs_ens3_prob.npy",
                "dev5000_log_probs_ens3_logit.npy",
                "dev5000_gate_probs_ens3.npy",
                "dev5000_ranks_ens3.parquet",
            ):
                whh_config.publish_artifact(str(Path(args.out_dir) / fn), f"{base}/{fn}", check=True)
        return

    spec = ARM_SPECS[args.arm]
    tr_sp, dv_sp, norm, banks, manifest = load_clean_shared_cache(
        cache_dir=args.cache_dir,
        use_id=bool(spec["use_id"]),
        use_w2v=bool(spec["use_w2v"]),
        dense_mode=str(spec["dense_mode"]),
        dense_tier=args.dense_tier,
        dense_cache_dir=args.dense_cache_dir,
        supplement_dir=args.supplement_dir,
        use_e1=bool(spec["use_e1"]),
        jina_cache_dir=args.jina_cache_dir,
        use_jina=bool(spec["use_jina"]),
        use_jina_emb=bool(spec["use_jina_emb"]),
    )

    run_single_arm_seed(
        arm=args.arm,
        seed=args.seed,
        train_split=tr_sp,
        dev_split=dv_sp,
        norm=norm,
        banks=banks,
        cache_manifest=manifest,
        out_dir=args.out_dir,
        artifact_out_dir=args.artifact_out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_steps=args.max_steps,
        export_train_logp=args.export_train_logp,
        git_commit=args.git_commit,
    )


if __name__ == "__main__":
    main()
