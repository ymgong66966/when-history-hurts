"""CLI runner for TIFU-KNN on KuaiSearch build/v1.1.

Modes:
  - `--smoke`: runs end-to-end on the v1.1 synthetic fixture locally (tagged
    `"synthetic": true`).
  - `--mode micro`: runs on real `kuaisearch/build/v1.1` (e.g. 500 dev sessions)
    to verify Parquet schemas, 19,790 test sid/cls/trap alignment against
    `v7_alwayson_test_ranks.jsonl`, zero-leakage assertions, and runtime —
    WITHOUT scoring a single test session (preserving the TEST lock).
  - `--mode full` (default): runs full dev-only `(m, r_g, r_b, k, alpha)`
    hyperparameter selection, freezes `config.json`, exports
    `tifu_knn_dev_ranks.parquet`, performs a SINGLE frozen evaluation on the
    19,790 out-of-time purchase test sessions with 1,000x `user_key`-clustered
    bootstrap 95% CIs, and writes `tifu_knn_test_ranks.parquet` +
    `tifu_knn_results.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

from .data import generate_synthetic_fixture, load_real
from .pipeline import (
    assert_strict_dev_test_isolation,
    build_purchase_baskets,
    build_v11_eval_sessions,
    evaluate_frozen_config_on_sessions,
    probe_v7_alignment_rules,
    select_best_config_on_dev,
)
from .schema import (
    BOOTSTRAP_SEED,
    DEV,
    EXPECTED_DEV_PURCHASE_SESSIONS,
    EXPECTED_TEST_PURCHASE_SESSIONS,
    N_BOOTSTRAP,
    TEST,
    TRAIN_CUTOFF,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_V11_DIR,
    DEFAULT_V7_TEST_RANKS,
)
from .tifu_knn import (
    DEFAULT_DEV_ALPHA_GRID,
    DEFAULT_DEV_K_GRID,
    DEFAULT_DEV_M_GRID,
    DEFAULT_DEV_RB_GRID,
    DEFAULT_DEV_RG_GRID,
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _load_v7_reference(path: Path | None) -> list[dict] | None:
    if path is None or not Path(path).exists():
        return None
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _log(msg: str, log_path: Path | None = None) -> None:
    stamp = _utc_now_iso()
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()


def run_v11_experiment(
    mode: str,
    data_dir: Path | None,
    output_dir: Path,
    v7_reference_path: Path | None = None,
    smoke: bool = False,
    micro_dev_limit: int = 500,
    n_bootstrap: int = N_BOOTSTRAP,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    single_output_json: Path | None = None,
    strict_v11_checks: bool | None = None,
    on_file_written=None,
) -> dict:
    t0 = time.time()
    started_utc = _utc_now_iso()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / ("progress_micro.log" if mode == "micro" else "progress.log")

    def _sync(p: Path) -> None:
        if on_file_written is not None and p.exists():
            on_file_written(p)

    _log(f"Starting TIFU-KNN v1.1 runner: mode={mode} smoke={smoke} output_dir={output_dir}", log_path)
    _sync(log_path)

    if smoke:
        data = generate_synthetic_fixture(include_click_only=True)
        v7_rows = None
        strict_real = False if strict_v11_checks is None else strict_v11_checks
    else:
        if data_dir is None:
            raise ValueError("--data-dir is required when --smoke is not set")
        _log(f"Loading KuaiSearch build/v1.1 from {data_dir} ...", log_path)
        t_load = time.time()
        # Load history.parquet only during micro probe to compare ue vs hist200 TRAP rules
        data = load_real(data_dir, load_history=(mode == "micro"), load_items=False)
        _log(
            f"Loaded v1.1 tables in {time.time() - t_load:.2f}s: "
            f"sessions={len(data.sessions)}, labels={len(data.labels)}, "
            f"user_events={len(data.user_events) if data.user_events is not None else 0}",
            log_path,
        )
        v7_rows = _load_v7_reference(v7_reference_path)
        if v7_rows is not None:
            _log(f"Loaded v7 reference ranks ({len(v7_rows)} rows) from {v7_reference_path}", log_path)
        strict_real = True if strict_v11_checks is None else strict_v11_checks

    baskets = build_purchase_baskets(data)
    _log(f"Built {len(baskets)} chronological purchase baskets across all parts", log_path)

    cls_rule = "first"
    trap_rule = "ue_all_pos"
    alignment_probe = None
    if v7_rows is not None:
        _log("Probing deterministic (cls_rule, trap_rule) alignment against v7_alwayson_test_ranks.jsonl ...", log_path)
        alignment_probe = probe_v7_alignment_rules(data, v7_rows)
        cls_rule = alignment_probe["best_cls_rule"]
        trap_rule = alignment_probe["best_trap_rule"]
        _log(
            f"Alignment probe complete: best_cls_rule={cls_rule} "
            f"({alignment_probe['cls_rules'][cls_rule]['matches_out_of_n']}/{alignment_probe['n_v7_sessions']}), "
            f"best_trap_rule={trap_rule} "
            f"({alignment_probe['trap_rules'][trap_rule]['matches_out_of_n']}/{alignment_probe['n_v7_sessions']})",
            log_path,
        )

    dev_sessions, dev_diag = build_v11_eval_sessions(
        data=data,
        part=DEV,
        cls_rule=cls_rule,
        trap_rule=trap_rule if not trap_rule.startswith("hist200_") or data.history is not None else "ue_all_pos",
        strict_v11_checks=False,
    )
    test_sessions, test_diag = build_v11_eval_sessions(
        data=data,
        part=TEST,
        cls_rule=cls_rule,
        trap_rule=trap_rule if not trap_rule.startswith("hist200_") or data.history is not None else "ue_all_pos",
        v7_reference_rows=v7_rows,
        strict_v11_checks=strict_real,
        align_v7_slices=(v7_rows is not None),
    )

    if strict_real and len(dev_sessions) != EXPECTED_DEV_PURCHASE_SESSIONS:
        raise AssertionError(
            f"Expected {EXPECTED_DEV_PURCHASE_SESSIONS} dev purchase sessions, got {len(dev_sessions)}"
        )
    if strict_real and len(test_sessions) != EXPECTED_TEST_PURCHASE_SESSIONS:
        raise AssertionError(
            f"Expected {EXPECTED_TEST_PURCHASE_SESSIONS} test purchase sessions, got {len(test_sessions)}"
        )

    assert_strict_dev_test_isolation(dev_sessions, test_sessions, strict_cutoffs=strict_real)
    _log(
        f"Verified dev/test isolation: dev_sessions={len(dev_sessions)}, "
        f"test_sessions={len(test_sessions)}, test_trap={test_diag['trap_count']}",
        log_path,
    )

    if mode == "micro":
        sub_dev = dev_sessions[: min(micro_dev_limit, len(dev_sessions))]
        _log(
            f"Running micro-loop on {len(sub_dev)} dev sessions (TEST lock preserved: 0 test sessions scored) ...",
            log_path,
        )
        t_micro = time.time()
        best_micro_cfg, micro_trials = select_best_config_on_dev(
            dev_sessions=sub_dev,
            baskets=baskets,
            m_grid=(3, 7),
            rg_grid=(0.5, 0.9),
            rb_grid=(1.0,),
            k_grid=(10, 50),
            alpha_grid=(0.5, 0.9),
            fit_windows=("causal_lt_t",),
            train_cutoff=TRAIN_CUTOFF if strict_real else None,
        )
        micro_eval, micro_ranks_df = evaluate_frozen_config_on_sessions(
            sessions=sub_dev,
            baskets=baskets,
            config=best_micro_cfg,
            train_cutoff=TRAIN_CUTOFF if strict_real else min(s.time_index for s in sub_dev),
            n_bootstrap=100,
            bootstrap_seed=bootstrap_seed,
        )
        micro_parquet = output_dir / "micro_dev_500_ranks.parquet"
        micro_ranks_df.to_parquet(micro_parquet, compression="zstd", index=False)
        finished_utc = _utc_now_iso()
        micro_report = {
            "mode": "micro",
            "synthetic": data.synthetic,
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "elapsed_sec": round(time.time() - t0, 3),
            "micro_grid_eval_sec": round(time.time() - t_micro, 3),
            "cpu_count": os.cpu_count(),
            "test_scored": False,
            "dev_diagnostics": dev_diag,
            "test_diagnostics": test_diag,
            "v7_alignment_probe": alignment_probe,
            "micro_dev_n": len(sub_dev),
            "best_micro_config": best_micro_cfg.to_dict(),
            "micro_trials_top5": micro_trials[:5],
            "micro_dev_eval_all": micro_eval["slices"]["ALL"],
            "micro_parquet_bytes": micro_parquet.stat().st_size,
        }
        micro_json_path = single_output_json or (output_dir / "micro_check.json")
        micro_json_path.write_text(json.dumps(micro_report, indent=2, default=str), encoding="utf-8")
        _log(f"Micro-loop succeeded! Wrote {micro_json_path}", log_path)
        _sync(micro_parquet)
        _sync(micro_json_path)
        _sync(log_path)
        return micro_report

    # --- FULL MODE: Dev-only selection -> freeze config.json -> single frozen test run ---
    m_grid = (3, 5) if smoke else DEFAULT_DEV_M_GRID
    rg_grid = (0.5, 0.9) if smoke else DEFAULT_DEV_RG_GRID
    rb_grid = (0.7, 1.0) if smoke else DEFAULT_DEV_RB_GRID
    k_grid = (10, 30) if smoke else DEFAULT_DEV_K_GRID
    alpha_grid = (0.5, 0.9, 1.0) if smoke else DEFAULT_DEV_ALPHA_GRID
    fit_windows = ("causal_lt_t", "train_only")

    eff_train_cutoff = TRAIN_CUTOFF if strict_real else min(s.time_index for s in dev_sessions)
    progress_json_path = output_dir / "dev_grid_progress.json"

    def _on_dev_shape_done(done_idx: int, total_shapes: int, best_trial: dict) -> None:
        _log(
            f"Dev grid shape {done_idx}/{total_shapes} complete | "
            f"best_so_far={best_trial['config']['name']} dev_mrr={best_trial['dev_mrr']:.5f}",
            log_path,
        )
        progress_json_path.write_text(
            json.dumps(
                {
                    "updated_utc": _utc_now_iso(),
                    "completed_shapes": done_idx,
                    "total_shapes": total_shapes,
                    "best_so_far": {k: v for k, v in best_trial.items() if k != "_cfg_obj"},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _sync(progress_json_path)
        _sync(log_path)

    _log(
        f"Starting dev-only hyperparameter selection across {len(dev_sessions)} dev purchase sessions ...",
        log_path,
    )
    t_dev_grid = time.time()
    best_config, dev_trials = select_best_config_on_dev(
        dev_sessions=dev_sessions,
        baskets=baskets,
        m_grid=m_grid,
        rg_grid=rg_grid,
        rb_grid=rb_grid,
        k_grid=k_grid,
        alpha_grid=alpha_grid,
        fit_windows=fit_windows,
        train_cutoff=eff_train_cutoff,
        progress_callback=_on_dev_shape_done,
    )
    dev_grid_sec = round(time.time() - t_dev_grid, 3)

    # Freeze config.json immediately BEFORE touching test_sessions!
    frozen_utc = _utc_now_iso()
    config_payload = {
        "method": "TIFU-KNN (Hu et al., SIGIR 2020)",
        "dataset": "kuaisearch/build/v1.1",
        "synthetic": data.synthetic,
        "selection_split": "part == 'dev' & row_type == 'purchase'",
        "selection_metric": "dev ALL MRR (exact analytic tie expectation)",
        "test_touched_during_selection": False,
        "frozen_at_utc": frozen_utc,
        "selected_config": best_config.to_dict(),
        "selected_dev_trial": dev_trials[0],
        "n_dev_configs_evaluated": len(dev_trials),
        "dev_grid_search_space": {
            "m_grid": list(m_grid),
            "r_g_grid": list(rg_grid),
            "r_b_grid": list(rb_grid),
            "k_grid": list(k_grid),
            "alpha_grid": list(alpha_grid),
            "fit_windows": list(fit_windows),
        },
        "cls_rule": cls_rule,
        "trap_rule": trap_rule,
        "n_bootstrap": n_bootstrap,
        "bootstrap_seed": bootstrap_seed,
    }
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    _log(
        f"FROZEN dev-selected config -> {config_path}: {best_config.to_dict()} "
        f"(dev_mrr={dev_trials[0]['dev_mrr']:.5f}, grid_sec={dev_grid_sec}s)",
        log_path,
    )
    _sync(config_path)
    _sync(log_path)

    # Evaluate frozen config on dev and write tifu_knn_dev_ranks.parquet
    _log(f"Evaluating frozen config on dev ({len(dev_sessions)} sessions) and exporting ranks ...", log_path)
    dev_eval_summary, dev_ranks_df = evaluate_frozen_config_on_sessions(
        sessions=dev_sessions,
        baskets=baskets,
        config=best_config,
        train_cutoff=eff_train_cutoff,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        v7_reference_rows=None,
    )
    dev_ranks_path = output_dir / "tifu_knn_dev_ranks.parquet"
    dev_ranks_df.to_parquet(dev_ranks_path, compression="zstd", index=False)
    _log(f"Wrote {dev_ranks_path} ({len(dev_ranks_df)} rows, {dev_ranks_path.stat().st_size} bytes)", log_path)
    _sync(dev_ranks_path)
    _sync(log_path)

    # Single-shot frozen evaluation on test (19,790 sessions)
    _log(
        f"Running SINGLE-SHOT frozen evaluation on test ({len(test_sessions)} sessions) ...",
        log_path,
    )
    test_started_utc = _utc_now_iso()
    test_eval_summary, test_ranks_df = evaluate_frozen_config_on_sessions(
        sessions=test_sessions,
        baskets=baskets,
        config=best_config,
        train_cutoff=eff_train_cutoff,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        v7_reference_rows=v7_rows,
    )
    test_finished_utc = _utc_now_iso()
    test_ranks_path = output_dir / "tifu_knn_test_ranks.parquet"
    test_ranks_df.to_parquet(test_ranks_path, compression="zstd", index=False)
    _log(f"Wrote {test_ranks_path} ({len(test_ranks_df)} rows, {test_ranks_path.stat().st_size} bytes)", log_path)
    _sync(test_ranks_path)
    _sync(log_path)

    finished_utc = _utc_now_iso()
    results_payload = {
        "method": "TIFU-KNN",
        "dataset": "kuaisearch/build/v1.1",
        "synthetic": data.synthetic,
        "started_utc": started_utc,
        "frozen_config_utc": frozen_utc,
        "test_eval_started_utc": test_started_utc,
        "test_eval_finished_utc": test_finished_utc,
        "finished_utc": finished_utc,
        "total_elapsed_sec": round(time.time() - t0, 3),
        "dev_grid_elapsed_sec": dev_grid_sec,
        "cpu_count": os.cpu_count(),
        "test_evaluation_count": 1,
        "selected_config": best_config.to_dict(),
        "dev_diagnostics": dev_diag,
        "test_diagnostics": test_diag,
        "v7_alignment_probe": alignment_probe,
        "dev_grid_top15": dev_trials[:15],
        "dev_grid_best_train_only": next(
            (t for t in dev_trials if t["config"]["fit_window"] == "train_only"), None
        ),
        "dev_grid_best_causal_lt_t": next(
            (t for t in dev_trials if t["config"]["fit_window"] == "causal_lt_t"), None
        ),
        "dev": dev_eval_summary,
        "test_19790": test_eval_summary,
        "artifacts": {
            "config_json": str(config_path),
            "dev_ranks_parquet": str(dev_ranks_path),
            "dev_ranks_rows": len(dev_ranks_df),
            "dev_ranks_bytes": dev_ranks_path.stat().st_size,
            "test_ranks_parquet": str(test_ranks_path),
            "test_ranks_rows": len(test_ranks_df),
            "test_ranks_bytes": test_ranks_path.stat().st_size,
        },
    }

    results_path = single_output_json or (output_dir / "tifu_knn_results.json")
    results_path.write_text(json.dumps(results_payload, indent=2, default=str), encoding="utf-8")
    if single_output_json is not None and single_output_json != (output_dir / "tifu_knn_results.json"):
        (output_dir / "tifu_knn_results.json").write_text(
            json.dumps(results_payload, indent=2, default=str), encoding="utf-8"
        )
    _log(f"ALL DONE! Wrote {results_path} ({results_path.stat().st_size} bytes)", log_path)
    _sync(results_path)
    _sync(log_path)
    return results_payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="run on v1.1 synthetic fixture only")
    ap.add_argument("--mode", choices=("micro", "full"), default="full")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=f"KuaiSearch build/v1.1 directory (defaults to {DEFAULT_V11_DIR} if present)",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Directory for config.json, tifu_knn_results.json, and *_ranks.parquet (defaults to {DEFAULT_OUTPUT_DIR} under $WHH_OUTPUT_DIR)",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit JSON path (backward-compatible with `--smoke --output /tmp/out.json`)",
    )
    ap.add_argument(
        "--v7-reference",
        type=Path,
        default=None,
        help=f"Path to v7_alwayson_test_ranks.jsonl for 19,790 sid/cls/trap exact alignment check",
    )
    ap.add_argument("--micro-dev-limit", type=int, default=500)
    ap.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    ap.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = ap.parse_args(argv)

    data_dir = args.data_dir
    if not args.smoke and data_dir is None:
        if Path(DEFAULT_V11_DIR).exists():
            data_dir = Path(DEFAULT_V11_DIR)
        else:
            print("error: --data-dir is required without --smoke when UC Volume is not mounted locally", file=sys.stderr)
            return 2

    v7_ref = args.v7_reference
    if not args.smoke and v7_ref is None and Path(DEFAULT_V7_TEST_RANKS).exists():
        v7_ref = Path(DEFAULT_V7_TEST_RANKS)

    if args.output_dir is not None:
        output_dir = args.output_dir
    elif args.output is not None:
        output_dir = args.output.parent
    elif not args.smoke and Path(DEFAULT_V11_DIR).exists():
        output_dir = Path(DEFAULT_OUTPUT_DIR)
    else:
        output_dir = Path("/tmp/tifu_knn_v11_out")

    run_v11_experiment(
        mode=args.mode,
        data_dir=data_dir,
        output_dir=output_dir,
        v7_reference_path=v7_ref,
        smoke=args.smoke,
        micro_dev_limit=args.micro_dev_limit,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
        single_output_json=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
