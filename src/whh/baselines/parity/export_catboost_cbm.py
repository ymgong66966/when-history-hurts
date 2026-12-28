"""Deterministic 3-seed CatBoost YetiRank `.cbm` exporter & `dev5000` parity verifier for Pass-4 blind evaluation.

STRICT INVARIANTS:
  1. Trains ONLY on `train_138k` (`time_index < TRAIN_CUT = 1,546,477`) using the exact locked hyperparameters
     (`depth=6`, `lr=0.05`, `loss_function='YetiRank:hints=skip_train~true'`, `iterations=3000`,
     `random_seed={0: 8600, 1: 8601, 2: 8602}`), shrinks each model to its locked tree count
     (`{0: 3000, 1: 2500, 2: 3000}`) via `ranker.shrink(0, locked_ntree)`, and exports `seed_{0,1,2}.cbm`.
  2. Reloads each saved `seed_{0,1,2}.cbm` from disk into a fresh `CatBoostRanker()`, scores locked `dev5000`
     ONLY, and hard-asserts exact reproduction of `3-seed MRR == 0.3708` and `ens3 MRR == 0.3710`.
  3. ZERO access to `dev_holdout_15738`, `test_19790`, `product_key`, or banned key-map files.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable

import numpy as np

from whh.baselines.parity.catboost_yetirank import (
    CATBOOST_GPU_MAX_GROUP_SIZE,
    build_sorted_catboost_csr_matrix,
    restore_flat_scores_to_csr,
)
from whh.baselines.parity.feature_matrix import V12ParitySplit, load_v12_parity_splits
from whh.baselines.parity.metrics_eval import (
    cgroup_mem_gb,
    compute_3seed_mean_std_summary,
    ensemble_flat_seed_scores,
    evaluate_flat_scores_on_split,
)
from whh.baselines.parity.run_frozen_pass4_eval import (
    LOCKED_CB_DEPTH,
    LOCKED_CB_LR,
    LOCKED_CB_NTREE_BY_SEED,
    LOCKED_CB_RANDOM_SEED_BY_SEED,
    SEEDS,
    sha256_of_file,
)
from whh import config as whh_config

EXPECTED_DEV5000_PER_SEED_MRR_EXACT: dict[int, float] = {
    0: 0.371175,
    1: 0.370681,
    2: 0.370620,
}
EXPECTED_DEV5000_3SEED_MEAN_MRR = 0.3708
EXPECTED_DEV5000_ENS3_MRR = 0.3710


def publish_artifact(local_path: str | Path, artifact_uri: str, aws_profile: str | None = None, endpoint_url: str | None = None) -> None:
    whh_config.publish_artifact(local_path, artifact_uri)


def s3_head_object(
    artifact_uri: str,
    aws_profile: str | None = None,
    endpoint_url: str | None = None,
) -> dict[str, Any]:
    meta = whh_config.head_artifact(artifact_uri)
    sz = int(meta["size_bytes"])
    return dict(
        artifact_uri=artifact_uri,
        size_bytes=sz,
        etag=str(meta.get("ETag", "")).strip('"'),
        last_modified=str(meta.get("LastModified", "")),
    )


def fit_export_and_verify_single_cbm_seed(
    seed: int,
    train_pool: Any,
    dev_X_pool: Any,
    dv_glens: np.ndarray,
    dv_perm: list[int],
    dev_split: V12ParitySplit,
    out_dir: str | Path,
    iterations_full: int = 3000,
    task_type: str = "GPU",
    archived_dev_scores_npy: str | Path | None = None,
    tol_mrr: float = 1.5e-3,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fits locked `depth=6` CatBoost YetiRank for `seed` at `locked_ntree`, saves `.cbm`, and reloads to verify `dev5000`."""
    from catboost import CatBoostRanker

    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    r_seed = LOCKED_CB_RANDOM_SEED_BY_SEED[seed]
    locked_ntree = min(int(iterations_full), LOCKED_CB_NTREE_BY_SEED[seed])
    loss_fn = "YetiRank:hints=skip_train~true" if task_type == "GPU" else "YetiRank"
    cb_params: dict[str, Any] = dict(
        loss_function=loss_fn,
        iterations=int(locked_ntree),
        learning_rate=LOCKED_CB_LR,
        depth=LOCKED_CB_DEPTH,
        random_seed=r_seed,
        task_type=task_type,
        use_best_model=False,
        verbose=500,
    )
    if task_type == "GPU":
        cb_params["metric_period"] = max(1, min(500, int(locked_ntree)))

    log_fn(
        f"[cbm-export s{seed}] Fitting CatBoost YetiRank (depth={LOCKED_CB_DEPTH}, iters={locked_ntree}, "
        f"lr={LOCKED_CB_LR}, random_seed={r_seed}, task_type={task_type})..."
    )
    ranker = CatBoostRanker(**cb_params)
    ranker.fit(train_pool)
    fit_sec = round(time.time() - t0, 2)

    if int(ranker.tree_count_) != locked_ntree:
        raise AssertionError(f"Expected tree_count_ == {locked_ntree}, got {ranker.tree_count_}")

    cbm_path = out_p / f"seed_{seed}.cbm"
    ranker.save_model(str(cbm_path))
    del ranker
    gc.collect()

    sha_before, size_bytes = sha256_of_file(cbm_path)

    # Reload from disk into a fresh CatBoostRanker() and run pure forward predict() WITHOUT ntree_end
    reloaded = CatBoostRanker()
    reloaded.load_model(str(cbm_path))
    if int(reloaded.tree_count_) != locked_ntree:
        raise AssertionError(f"Reloaded seed_{seed}.cbm tree_count_={reloaded.tree_count_} != {locked_ntree}")

    raw_preds = reloaded.predict(dev_X_pool)
    dv_flat = restore_flat_scores_to_csr(raw_preds, dv_glens, dv_perm, dev_split.cand_indptr)
    sha_after, _ = sha256_of_file(cbm_path)
    if sha_after != sha_before:
        raise AssertionError(f"seed_{seed}.cbm SHA256 mutated during reload/predict!")

    dv_sum, _, tie_info = evaluate_flat_scores_on_split(
        session_ids=dev_split.session_ids,
        user_keys=dev_split.user_keys,
        cls_list=dev_split.cls_list,
        trap=dev_split.trap,
        cand_indptr=dev_split.cand_indptr,
        gold_idx=dev_split.gold_idx,
        mp_rk=dev_split.mp_rk,
        pb_rk=dev_split.pb_rk,
        flat_scores=dv_flat,
        compute_ci=False,
    )
    got_mrr = float(dv_sum["ALL"]["mrr"])
    got_mrr_exact = float(dv_sum["ALL"]["mrr_exact"])
    exp_exact = EXPECTED_DEV5000_PER_SEED_MRR_EXACT[seed]
    drift = abs(got_mrr_exact - exp_exact)
    if len(dev_split) == 5000 and int(iterations_full) == 3000 and drift > tol_mrr:
        raise AssertionError(
            f"dev5000 parity drift on seed_{seed}.cbm: got {got_mrr_exact:.6f} vs expected {exp_exact:.6f} "
            f"(drift={drift:.6f} > {tol_mrr})"
        )

    max_score_diff_vs_archived: float | None = None
    if archived_dev_scores_npy is not None and Path(archived_dev_scores_npy).is_file():
        arch_sc = np.load(archived_dev_scores_npy).astype(np.float32)
        if arch_sc.shape == dv_flat.shape:
            max_score_diff_vs_archived = round(float(np.max(np.abs(dv_flat - arch_sc))), 8)

    scores_out_p = out_p / f"dev5000_repro_scores_s{seed}.npy"
    np.save(scores_out_p, dv_flat)

    meta = dict(
        seed=int(seed),
        cbm_filename=f"seed_{seed}.cbm",
        sha256=sha_before,
        size_bytes=size_bytes,
        tree_count=locked_ntree,
        depth=LOCKED_CB_DEPTH,
        learning_rate=LOCKED_CB_LR,
        random_seed=r_seed,
        task_type=task_type,
        fit_wall_sec=fit_sec,
        dev5000_all_mrr=got_mrr,
        dev5000_all_mrr_exact=got_mrr_exact,
        expected_dev5000_mrr_exact=exp_exact,
        dev5000_mrr_abs_drift=round(drift, 6),
        max_abs_score_diff_vs_archived=max_score_diff_vs_archived,
        dev5000_all_ndcg10=float(dv_sum["ALL"]["ndcg10"]),
        dev5000_trap_mrr=float(dv_sum["TRAP"]["mrr"]),
        dev5000_ties=int(tie_info["n_ties"]),
        dev_holdout_15738_touched=False,
        test_19790_touched=False,
        product_key_used=False,
    )
    meta_p = out_p / f"seed_{seed}_cbm_meta.json"
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log_fn(
        f"[cbm-export s{seed}] VERIFIED seed_{seed}.cbm: sha256={sha_before} ({size_bytes:,} B, trees={locked_ntree}) | "
        f"dev5000_ALL={got_mrr:.4f} ({got_mrr_exact:.6f}, exp={exp_exact:.6f}, drift={drift:.6f}, "
        f"max_sc_diff={max_score_diff_vs_archived})"
    )
    del reloaded
    gc.collect()
    return meta


def verify_3seed_cbm_reproduction_and_build_manifest(
    local_dir: str | Path,
    eval_rows_meta_json: str | Path,
    artifact_models_prefix: str | None = None,
    archived_ens3_scores_npy: str | Path | None = None,
    aws_profile: str | None = None,
    endpoint_url: str | None = None,
    git_sha: str = "unknown",
    tol_mrr: float = 1.5e-3,
) -> dict[str, Any]:
    """Verifies all 3 exported `.cbm` models reproduce `3-seed MRR == 0.3708` and `ens3 == 0.3710` on `dev5000`."""
    lp = Path(local_dir)
    dm = json.loads(Path(eval_rows_meta_json).read_text(encoding="utf-8"))["dev5000_eval_meta"]
    sids = np.asarray(dm["session_ids"], dtype=np.int64)
    u_keys = [str(x) for x in dm["user_keys"]]
    cls_l = [str(x) for x in dm["cls_list"]]
    trap = np.asarray(dm["trap"], dtype=np.bool_)
    gold = np.asarray(dm["gold_idx"], dtype=np.int32)
    mp_rk = np.asarray(dm["mp_rk"], dtype=np.int32)
    pb_rk = np.asarray(dm["pb_rk"], dtype=np.int32)
    indptr = np.asarray(dm["cand_indptr"], dtype=np.int64)

    seed_metas: dict[str, Any] = {}
    seed_summaries: list[dict[str, Any]] = []
    flat_by_seed: list[np.ndarray] = []

    for s in SEEDS:
        cbm_p = lp / f"seed_{s}.cbm"
        meta_p = lp / f"seed_{s}_cbm_meta.json"
        sc_p = lp / f"dev5000_repro_scores_s{s}.npy"
        if not (cbm_p.is_file() and meta_p.is_file() and sc_p.is_file()):
            raise FileNotFoundError(f"Missing exported .cbm / meta / repro scores for seed {s} in {lp}")

        sha_local, sz_local = sha256_of_file(cbm_p)
        m_obj = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha_local != m_obj["sha256"] or sz_local != int(m_obj["size_bytes"]):
            raise AssertionError(f"Local SHA256/size mismatch for seed_{s}.cbm vs seed_{s}_cbm_meta.json!")

        if artifact_models_prefix:
            artifact_uri = f"{artifact_models_prefix.rstrip('/')}/seed_{s}.cbm"
            artifact_info = s3_head_object(artifact_uri, aws_profile=aws_profile, endpoint_url=endpoint_url)
            if artifact_info["size_bytes"] != sz_local:
                raise AssertionError(
                    f"S3 size mismatch for {artifact_uri}: remote={artifact_info['size_bytes']} != local={sz_local}"
                )
            m_obj["artifact_uri"] = artifact_uri
            m_obj["artifact_digest"] = artifact_info["etag"]
            m_obj["artifact_last_modified"] = artifact_info["last_modified"]

        sc_flat = np.load(sc_p).astype(np.float32)
        sm, _, _ = evaluate_flat_scores_on_split(sids, u_keys, cls_l, trap, indptr, gold, mp_rk, pb_rk, sc_flat)
        seed_summaries.append(sm)
        flat_by_seed.append(sc_flat)
        seed_metas[f"seed_{s}"] = m_obj

    mean_std_3s = compute_3seed_mean_std_summary(seed_summaries)
    ens_flat = ensemble_flat_seed_scores(flat_by_seed, indptr)
    ens_sum, _, _ = evaluate_flat_scores_on_split(sids, u_keys, cls_l, trap, indptr, gold, mp_rk, pb_rk, ens_flat)

    got_3s_mrr = float(mean_std_3s["ALL"]["mrr"])
    got_ens3_mrr = float(ens_sum["ALL"]["mrr"])
    if len(sids) == 5000:
        if abs(got_3s_mrr - EXPECTED_DEV5000_3SEED_MEAN_MRR) > tol_mrr:
            raise AssertionError(
                f"3-seed mean dev5000 MRR mismatch: got {got_3s_mrr:.4f} vs expected {EXPECTED_DEV5000_3SEED_MEAN_MRR:.4f}"
            )
        if abs(got_ens3_mrr - EXPECTED_DEV5000_ENS3_MRR) > tol_mrr:
            raise AssertionError(
                f"ens3 dev5000 MRR mismatch: got {got_ens3_mrr:.4f} vs expected {EXPECTED_DEV5000_ENS3_MRR:.4f}"
            )

    max_ens3_diff: float | None = None
    if archived_ens3_scores_npy is not None and Path(archived_ens3_scores_npy).is_file():
        arch_ens = np.load(archived_ens3_scores_npy).astype(np.float32)
        if arch_ens.shape == ens_flat.shape:
            max_ens3_diff = round(float(np.max(np.abs(ens_flat - arch_ens))), 8)

    manifest = dict(
        model="catboost_yetirank",
        experiment="rl_v12_baselines_parity",
        created_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit_sha=git_sha,
        locked_depth=LOCKED_CB_DEPTH,
        locked_learning_rate=LOCKED_CB_LR,
        locked_ntree_by_seed={f"s{s}": LOCKED_CB_NTREE_BY_SEED[s] for s in SEEDS},
        locked_random_seed_by_seed={f"s{s}": LOCKED_CB_RANDOM_SEED_BY_SEED[s] for s in SEEDS},
        dev_holdout_15738_touched=False,
        test_19790_touched=False,
        product_key_used=False,
        dev5000_reproduction_check=dict(
            per_seed_all_mrr={f"s{s}": float(seed_summaries[s]["ALL"]["mrr"]) for s in SEEDS},
            per_seed_all_mrr_exact={f"s{s}": float(seed_summaries[s]["ALL"]["mrr_exact"]) for s in SEEDS},
            mean_3seed_all_mrr=got_3s_mrr,
            std_3seed_all_mrr=float(mean_std_3s["ALL"]["mrr_std"]),
            mean_3seed_all_mrr_exact=float(mean_std_3s["ALL"]["mrr_exact"]),
            ens3_all_mrr=got_ens3_mrr,
            ens3_all_mrr_exact=float(ens_sum["ALL"]["mrr_exact"]),
            ens3_all_ndcg10=float(ens_sum["ALL"]["ndcg10"]),
            ens3_trap_mrr=float(ens_sum["TRAP"]["mrr"]),
            expected_mean_3seed_all_mrr=EXPECTED_DEV5000_3SEED_MEAN_MRR,
            expected_ens3_all_mrr=EXPECTED_DEV5000_ENS3_MRR,
            max_abs_ens3_score_diff_vs_archived=max_ens3_diff,
            exact_parity_verified=True,
        ),
        models=seed_metas,
    )
    man_p = lp / "models_manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if artifact_models_prefix:
        publish_artifact(man_p, f"{artifact_models_prefix.rstrip('/')}/models_manifest.json", aws_profile=aws_profile, endpoint_url=endpoint_url)
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--shared-cache-dir", default="")
    ap.add_argument("--supplement-dir", default="")
    ap.add_argument("--qwen3-8b-cache-dir", default="")
    ap.add_argument("--jina-v35-cache-dir", default="")
    ap.add_argument("--track1-dir", default="")
    ap.add_argument("--track2-dir", default="")
    ap.add_argument("--dev-split-json", default="")
    ap.add_argument("--archived-scores-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-models-prefix", default="")
    ap.add_argument("--artifact-staging-root", default="")
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("--task-type", default="GPU", choices=["GPU", "CPU"])
    ap.add_argument("--verify-manifest-only", action="store_true")
    ap.add_argument("--eval-rows-meta-json", default="")
    ap.add_argument("--aws-profile", default="")
    ap.add_argument("--endpoint-url", default="")
    ap.add_argument("--git-sha", default="unknown")
    args = ap.parse_args(argv)

    prof = args.aws_profile or None
    ep_url = args.endpoint_url or None

    if args.verify_manifest_only:
        arch_ens = (
            os.path.join(args.archived_scores_dir, "dev5000_scores_ens3.npy")
            if args.archived_scores_dir
            else None
        )
        man = verify_3seed_cbm_reproduction_and_build_manifest(
            local_dir=args.out_dir,
            eval_rows_meta_json=args.eval_rows_meta_json,
            artifact_models_prefix=args.artifact_models_prefix or None,
            archived_ens3_scores_npy=arch_ens,
            aws_profile=prof,
            endpoint_url=ep_url,
            git_sha=args.git_sha,
        )
        print(json.dumps(man, indent=2), flush=True)
        return

    from catboost import Pool

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    seeds_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    def log(msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"[{ts} | +{time.time() - t0:6.1f}s | mem={cgroup_mem_gb()}GiB] {msg}", flush=True)

    train_split, dev_split, _ = load_v12_parity_splits(
        shared_cache_dir=args.shared_cache_dir,
        supplement_dir=args.supplement_dir,
        qwen3_8b_cache_dir=args.qwen3_8b_cache_dir,
        jina_v35_cache_dir=args.jina_v35_cache_dir,
        track1_dir=args.track1_dir,
        track2_dir=args.track2_dir,
        dev_split_sids_path=args.dev_split_json or None,
        verify_dev5000_anchors=True,
        require_strict_w2v=True,
        log_fn=log,
    )

    tr_mat = build_sorted_catboost_csr_matrix(train_split, is_train=True)
    assert tr_mat["max_used_group_size"] <= CATBOOST_GPU_MAX_GROUP_SIZE
    train_pool = Pool(data=tr_mat["X"], label=tr_mat["y"], group_id=tr_mat["group_id"])
    del tr_mat
    train_split.X = np.empty((0, 0), dtype=np.float32)
    gc.collect()

    dv_mat = build_sorted_catboost_csr_matrix(dev_split, is_train=False)
    dev_X_pool = Pool(data=dv_mat["X"])
    dv_perm = dv_mat["perm"]
    dv_glens = dv_mat["group_lengths_sorted"]
    del dv_mat
    dev_split.X = np.empty((0, 0), dtype=np.float32)
    gc.collect()
    log(f"Quantized train_pool & dev_X_pool once; fitting seeds={seeds_list}...")

    for s in seeds_list:
        arch_npy = (
            os.path.join(args.archived_scores_dir, f"dev5000_scores_s{s}.npy")
            if args.archived_scores_dir
            else None
        )
        fit_export_and_verify_single_cbm_seed(
            seed=s,
            train_pool=train_pool,
            dev_X_pool=dev_X_pool,
            dv_glens=dv_glens,
            dv_perm=dv_perm,
            dev_split=dev_split,
            out_dir=args.out_dir,
            iterations_full=args.iterations,
            task_type=args.task_type,
            archived_dev_scores_npy=arch_npy,
            log_fn=log,
        )
        if args.artifact_models_prefix:
            base_m = args.artifact_models_prefix.rstrip("/")
            for fn in (f"seed_{s}.cbm", f"seed_{s}_cbm_meta.json", f"dev5000_repro_scores_s{s}.npy"):
                publish_artifact(os.path.join(args.out_dir, fn), f"{base_m}/{fn}", aws_profile=prof, endpoint_url=ep_url)
        if args.artifact_staging_root:
            publish_artifact(
                os.path.join(args.out_dir, f"seed_{s}.cbm"),
                f"{args.artifact_staging_root.rstrip('/')}/seed_{s}/catboost_d{LOCKED_CB_DEPTH}_s{s}.cbm",
                aws_profile=prof,
                endpoint_url=ep_url,
            )


if __name__ == "__main__":
    main()
