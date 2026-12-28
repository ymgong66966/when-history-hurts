"""Unit tests for the Pass-4 frozen forward-evaluation entry point (`run_frozen_pass4_eval.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np
import pytest
import torch

from whh.baselines.parity import JINA_EMB_DIM, STRUCTURED_DIM, TOTAL_FEATURE_DIM
from whh.baselines.parity.dcn_v2 import (
    DCNv2ParityRanker,
    PackedCSRListwiseSplit,
    predict_dcn_v2_flat_scores,
)
from whh.baselines.parity.feature_matrix import (
    compute_train_zscore_stats_matrix,
    load_v12_parity_splits,
    standardize_matrix_inplace,
)
from whh.baselines.parity.run_frozen_pass4_eval import (
    LOCKED_DCN_CONFIG_NAME,
    LOCKED_DCN_VARIANT,
    REQUIRED_SPLIT_PARQUETS,
    SEEDS,
    main as frozen_eval_cli_main,
    run_frozen_pass4_pipeline,
    verify_pass4_prereg_lock,
)
from whh.baselines.parity.tests.test_v12_parity import _build_synthetic_v12_caches


def _build_synthetic_frozen_staging_and_modular_eval(tmp_path: Path) -> dict[str, Path]:
    paths = _build_synthetic_v12_caches(tmp_path, n_tr=10, n_dv=8)
    tr_sp, dv_sp, _ = load_v12_parity_splits(
        shared_cache_dir=paths["shared"],
        supplement_dir=paths["supp"],
        qwen3_8b_cache_dir=paths["q8b"],
        jina_v35_cache_dir=paths["jina"],
        track1_dir=paths["t1"],
        track2_dir=paths["t2"],
        verify_dev5000_anchors=False,
    )
    mean_660, std_660 = compute_train_zscore_stats_matrix(tr_sp.X)
    dv_x_std = dv_sp.X.copy()
    standardize_matrix_inplace(dv_x_std, mean_660, std_660)
    packed_dv = PackedCSRListwiseSplit(dv_x_std, dv_sp.cand_bp, dv_sp.cand_indptr, dv_sp.gold_idx, device="cpu")

    staging_dir = tmp_path / "staging"
    for s in SEEDS:
        sd = staging_dir / f"seed_{s}"
        sd.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(8700 + s)
        model = DCNv2ParityRanker(
            in_features=TOTAL_FEATURE_DIM,
            structured_dim=STRUCTURED_DIM,
            variant=LOCKED_DCN_VARIANT,
        )
        model.eval()
        dv_flat = predict_dcn_v2_flat_scores(model, packed_dv)
        ckpt_obj = {
            LOCKED_DCN_CONFIG_NAME: {
                "best_epoch": 1,
                "best_dev5000_mrr": 0.4,
                "best_dev5000_mrr_exact": 0.4,
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
        }
        torch.save(ckpt_obj, sd / f"dcn_v2_ckpts_s{s}.pt")
        np.savez(
            sd / f"dcn_v2_scores_s{s}.npz",
            train_mean_660=mean_660,
            train_std_660=std_660,
            **{f"{LOCKED_DCN_CONFIG_NAME}_dev_flat_scores": dv_flat},
        )

    # Also build synthetic modular Pass-4 eval dirs (`holdout_15738` & `test_19790`)
    rng = np.random.default_rng(99)
    eval_prep = tmp_path / "eval_prep"
    eval_w2v = tmp_path / "eval_w2v"
    eval_q8b = tmp_path / "eval_q8b"
    eval_jina = tmp_path / "eval_jina"
    eval_t1 = tmp_path / "eval_t1"
    eval_t2 = tmp_path / "eval_t2"
    for p in (eval_prep, eval_w2v, eval_q8b, eval_jina, eval_t1, eval_t2):
        p.mkdir(parents=True, exist_ok=True)

    classes = ["new_category", "new_in_bought_category", "new_in_clicked_category", "no_history", "reclick", "repurchase"]
    prep_dict = {}
    w2v_dict, q8b_dict, jina_dict = {}, {}, {}
    t1_dicts = {"neg_fatigue": {}, "temp_velocity": {}, "q_reform": {}}
    t2_dict = {}

    for sp_key, short, base_sid, n_s in (("holdout_15738", "holdout", 20000, 6), ("test_19790", "test", 30000, 7)):
        sids = np.arange(base_sid, base_sid + n_s, dtype=np.int64)
        lens = rng.integers(3, 7, size=n_s)
        indptr = np.zeros(n_s + 1, dtype=np.int64)
        np.cumsum(lens, out=indptr[1:])
        c_tot = int(indptr[-1])
        prep_dict[sp_key] = {
            "name": sp_key,
            "session_ids": sids,
            "user_keys": [f"u_{short}_{i % 3}" for i in range(n_s)],
            "cls_list": [classes[i % len(classes)] for i in range(n_s)],
            "trap": np.array([i % 2 == 0 for i in range(n_s)], dtype=np.bool_),
            "gold_idx": np.array([int(rng.integers(0, l)) for l in lens], dtype=np.int32),
            "mp_rk": np.ones(n_s, dtype=np.int32) * 2,
            "pb_rk": np.ones(n_s, dtype=np.int32) * 3,
            "cand_indptr": indptr,
            "cand_bp": rng.normal(0, 1, size=c_tot).astype(np.float32),
            "cand_x37": rng.normal(0, 1, size=(c_tot, 37)).astype(np.float16),
            "sess_persona12": rng.normal(0, 1, size=(n_s, 12)).astype(np.float32),
        }
        w2v_dict[f"{short}_session_ids"] = sids
        w2v_dict[f"{short}_w2v8"] = rng.normal(0, 1, size=(c_tot, 8)).astype(np.float16)
        q8b_dict[f"{short}_session_ids"] = sids
        q8b_dict[f"{short}_dense7"] = rng.normal(0, 1, size=(c_tot, 7)).astype(np.float16)
        jina_dict[f"{short}_session_ids"] = sids
        jina_dict[f"{short}_jina8"] = rng.normal(0, 1, size=(c_tot, 8)).astype(np.float16)

        jemb = rng.normal(0, 1, size=(c_tot, JINA_EMB_DIM)).astype(np.float32)
        jemb /= np.linalg.norm(jemb, axis=1, keepdims=True)
        np.save(eval_jina / f"{sp_key}_jina_cand_embs.npy", jemb.astype(np.float16))

        for b_fn, dim in (("neg_fatigue", 16), ("temp_velocity", 18), ("q_reform", 12)):
            t1_dicts[b_fn][f"{short}_session_ids"] = sids
            t1_dicts[b_fn][f"{short}_feat"] = rng.normal(0, 1, size=(c_tot, dim)).astype(np.float16)

        t2_dict[f"{short}_session_ids"] = sids
        t2_dict[f"{short}_demo"] = rng.normal(0, 1, size=(c_tot, 18)).astype(np.float16)
        t2_dict[f"{short}_sess_demo"] = rng.uniform(0, 1, size=(n_s, 12)).astype(np.float16)

    with open(eval_prep / "eval_splits_prep.pkl", "wb") as fh:
        pickle.dump(prep_dict, fh)
    np.savez(eval_w2v / "w2v8_eval.npz", **w2v_dict)
    np.savez(eval_q8b / "qwen3_8b_7d_eval.npz", **q8b_dict)
    np.savez(eval_jina / "jina8_eval.npz", **jina_dict)
    for b_fn, d_b in t1_dicts.items():
        np.savez(eval_t1 / f"{b_fn}_eval.npz", **d_b)
    np.savez(eval_t2 / "user_demo_eval.npz", **t2_dict)

    return {
        **paths,
        "staging": staging_dir,
        "eval_prep": eval_prep,
        "eval_w2v": eval_w2v,
        "eval_q8b": eval_q8b,
        "eval_jina": eval_jina,
        "eval_t1": eval_t1,
        "eval_t2": eval_t2,
    }


def test_pass4_prereg_lock_gate_blocks_unapproved_holdout_and_test(tmp_path: Path) -> None:
    # dev5000 dry-run is always permitted without prereg_lock_pass4.json
    assert verify_pass4_prereg_lock(["dev5000"], None) is None

    for sealed in (["holdout_15738"], ["test_19790"], ["holdout_15738", "test_19790"]):
        with pytest.raises(PermissionError, match="HARD PASS-4 SEAL LOCK"):
            verify_pass4_prereg_lock(sealed, None)

    unapproved = tmp_path / "prereg_unapproved.json"
    unapproved.write_text(json.dumps({"approved": False, "locked_at_utc": "2026-12-23T23:00:00Z"}), encoding="utf-8")
    with pytest.raises(PermissionError, match="approved=False"):
        verify_pass4_prereg_lock(["holdout_15738"], unapproved)

    approved = tmp_path / "prereg_lock_pass4.json"
    approved.write_text(json.dumps({"approved": True, "locked_at_utc": "2026-12-23T23:00:00Z"}), encoding="utf-8")
    lock_obj = verify_pass4_prereg_lock(["holdout_15738", "test_19790"], approved)
    assert lock_obj is not None and lock_obj["approved"] is True


def test_frozen_forward_dev5000_dryrun_and_modular_eval_splits(tmp_path: Path) -> None:
    env = _build_synthetic_frozen_staging_and_modular_eval(tmp_path)

    # 1. Dry-run on dev5000 via CLI (no prereg_lock_pass4.json needed; zero holdout/test touch)
    out_dev = tmp_path / "out_dev_dryrun"
    frozen_eval_cli_main(
        [
            "--staging-dir", str(env["staging"]),
            "--out-dir", str(out_dev),
            "--eval-splits", "dev5000",
            "--models", "dcn_v2",
            "--shared-cache-dir", str(env["shared"]),
            "--supplement-dir", str(env["supp"]),
            "--qwen3-8b-cache-dir", str(env["q8b"]),
            "--jina-v35-cache-dir", str(env["jina"]),
            "--track1-dir", str(env["t1"]),
            "--track2-dir", str(env["t2"]),
            "--max-sessions", "5",
            "--skip-prereg-sha256-check",
            "--git-sha", "testsha",
        ]
    )
    dev_sum = json.loads((out_dev / "dev5000" / "dcn_v2" / "summary.json").read_text(encoding="utf-8"))
    assert dev_sum["n_sessions"] == 5
    assert dev_sum["frozen_forward_only"] is True
    for s in SEEDS:
        assert dev_sum["dev5000_parity_gate"][f"s{s}"]["mrr_abs_drift"] == 0.0
        assert dev_sum["checkpoint_immutability_audit"][f"s{s}"]["weights_immutable"] is True
    for fn in REQUIRED_SPLIT_PARQUETS:
        assert (out_dev / "dev5000" / "dcn_v2" / fn).is_file()

    # 2. Attempting holdout_15738 via CLI without prereg_lock_pass4.json must fail immediately
    with pytest.raises(PermissionError, match="HARD PASS-4 SEAL LOCK"):
        frozen_eval_cli_main(
            [
                "--staging-dir", str(env["staging"]),
                "--out-dir", str(tmp_path / "out_blocked"),
                "--eval-splits", "holdout_15738,test_19790",
                "--models", "dcn_v2",
            ]
        )

    # 3. With approved synthetic prereg_lock_pass4.json, modular holdout & test caches produce symmetric outputs
    lock_p = tmp_path / "prereg_lock_pass4.json"
    lock_p.write_text(json.dumps({"approved": True, "locked_at_utc": "2026-12-23T23:05:00Z"}), encoding="utf-8")
    out_pass4 = tmp_path / "out_pass4_synth"
    manifest = run_frozen_pass4_pipeline(
        staging_dir=env["staging"],
        out_dir=out_pass4,
        eval_splits=("holdout_15738", "test_19790"),
        models_to_run=("dcn_v2",),
        prereg_lock_json=lock_p,
        shared_cache_dir=env["shared"],
        supplement_dir=env["supp"],
        qwen3_8b_cache_dir=env["q8b"],
        jina_v35_cache_dir=env["jina"],
        track1_dir=env["t1"],
        track2_dir=env["t2"],
        eval_prep_dir=env["eval_prep"],
        eval_w2v_dir=env["eval_w2v"],
        eval_qwen3_8b_dir=env["eval_q8b"],
        eval_jina_v35_dir=env["eval_jina"],
        eval_track1_dir=env["eval_t1"],
        eval_track2_dir=env["eval_t2"],
        verify_prereg_sha256=False,
        dev5000_tol=1.0,  # synthetic 8-row dev split skips 5000-row anchor assertion via max_sessions=8
        max_sessions=8,
        git_sha="testsha",
    )
    for sp_name, exp_n in (("holdout_15738", 6), ("test_19790", 7)):
        s_obj = manifest["results_by_split"][sp_name]["dcn_v2"]
        assert s_obj["n_sessions"] == exp_n
        assert "mean_std_3seed" in s_obj["metrics"]
        assert "ens3" in s_obj["metrics"]
        for fn in REQUIRED_SPLIT_PARQUETS:
            assert (out_pass4 / sp_name / "dcn_v2" / fn).is_file()


def test_cbm_manifest_verifier_and_locked_sha256_constants(tmp_path: Path) -> None:
    from whh.baselines.parity.export_catboost_cbm import verify_3seed_cbm_reproduction_and_build_manifest
    from whh.baselines.parity.run_frozen_pass4_eval import (
        LOCKED_CB_CBM_SHA256,
        LOCKED_CB_CBM_SIZE_BYTES,
        sha256_of_file,
    )
    from whh.baselines.parity.run_seed_pod import export_dev5000_eval_meta

    assert set(LOCKED_CB_CBM_SHA256.keys()) == {0, 1, 2}
    assert all(len(v) == 64 for v in LOCKED_CB_CBM_SHA256.values())
    assert all(sz > 2_000_000 for sz in LOCKED_CB_CBM_SIZE_BYTES.values())

    paths = _build_synthetic_v12_caches(tmp_path, n_tr=6, n_dv=5)
    _, dv_sp, _ = load_v12_parity_splits(
        shared_cache_dir=paths["shared"],
        supplement_dir=paths["supp"],
        qwen3_8b_cache_dir=paths["q8b"],
        jina_v35_cache_dir=paths["jina"],
        track1_dir=paths["t1"],
        track2_dir=paths["t2"],
        verify_dev5000_anchors=False,
    )
    eval_meta_p = tmp_path / "eval_rows_meta_s0.json"
    eval_meta_p.write_text(json.dumps({"dev5000_eval_meta": export_dev5000_eval_meta(dv_sp)}), encoding="utf-8")

    cbm_dir = tmp_path / "cbm_models"
    cbm_dir.mkdir()
    rng = np.random.default_rng(7)
    for s in SEEDS:
        cbm_f = cbm_dir / f"seed_{s}.cbm"
        cbm_f.write_bytes(f"dummy-cbm-{s}".encode("utf-8"))
        sha, sz = sha256_of_file(cbm_f)
        np.save(cbm_dir / f"dev5000_repro_scores_s{s}.npy", rng.normal(0, 1, size=dv_sp.total_candidates).astype(np.float32))
        (cbm_dir / f"seed_{s}_cbm_meta.json").write_text(
            json.dumps({"seed": s, "sha256": sha, "size_bytes": sz}),
            encoding="utf-8",
        )

    man = verify_3seed_cbm_reproduction_and_build_manifest(
        local_dir=cbm_dir,
        eval_rows_meta_json=eval_meta_p,
        git_sha="cbmtest",
    )
    assert man["dev5000_reproduction_check"]["exact_parity_verified"] is True
    assert set(man["models"].keys()) == {"seed_0", "seed_1", "seed_2"}

