"""Unit tests for V12 Feature-Parity Baselines (`baselines.v12_parity`)."""
from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np
import pytest
import torch

from whh.baselines.parity import JINA_EMB_DIM, STRUCTURED_DIM, TOTAL_FEATURE_DIM, TRAIN_CUT
from whh.baselines.parity.aggregate_v12_parity import (
    REQUIRED_PARQUETS_DEV5000,
    aggregate_v12_parity_results,
)
from whh.baselines.parity.catboost_yetirank import (
    build_sorted_catboost_csr_matrix,
    restore_flat_scores_to_csr,
    summarize_block_feature_importance,
)
from whh.baselines.parity.dcn_v2 import (
    DCNv2ParityRanker,
    PackedCSRListwiseSplit,
    predict_dcn_v2_flat_scores,
    train_and_select_dcn_v2_parity,
)
from whh.baselines.parity.feature_matrix import (
    FEATURE_NAMES_660,
    assert_clean_feature_names,
    assert_clean_path,
    compute_train_zscore_stats_matrix,
    load_v12_parity_splits,
    standardize_matrix_inplace,
)
from whh.baselines.parity.metrics_eval import (
    ensemble_flat_seed_scores,
    evaluate_flat_scores_on_split,
)
from whh.baselines.parity.run_seed_pod import export_dev5000_eval_meta


def _build_synthetic_v12_caches(tmp_path: Path, n_tr: int = 12, n_dv: int = 8) -> dict[str, Path]:
    rng = np.random.default_rng(42)
    shared = tmp_path / "shared_cache"
    supp = tmp_path / "supplement"
    q8b = tmp_path / "qwen3_8b"
    jina = tmp_path / "jina_v35"
    t1 = tmp_path / "track1"
    t2 = tmp_path / "track2"
    for p in (shared, supp, q8b, jina, t1, t2):
        p.mkdir(parents=True, exist_ok=True)

    # Deliberately unsorted session_ids (ordered by time_index rather than sid)
    tr_sids = np.array([1050 - i * 7 for i in range(n_tr)], dtype=np.int64)
    dv_sids = np.array([5000 + (i * 13) % 97 for i in range(n_dv)], dtype=np.int64)
    holdout_sids = [9000 + i for i in range(5)]

    tr_lens = rng.integers(3, 9, size=n_tr)
    tr_lens[0] = 15  # test max_group_size truncation in unit test
    dv_lens = rng.integers(3, 8, size=n_dv)

    tr_indptr = np.zeros(n_tr + 1, dtype=np.int64)
    np.cumsum(tr_lens, out=tr_indptr[1:])
    dv_indptr = np.zeros(n_dv + 1, dtype=np.int64)
    np.cumsum(dv_lens, out=dv_indptr[1:])
    c_tr, c_dv = int(tr_indptr[-1]), int(dv_indptr[-1])

    classes = [
        "new_category",
        "new_in_bought_category",
        "new_in_clicked_category",
        "no_history",
        "reclick",
        "repurchase",
    ]
    tr_gold = np.array([int(rng.integers(0, l)) for l in tr_lens], dtype=np.int32)
    dv_gold = np.array([int(rng.integers(0, l)) for l in dv_lens], dtype=np.int32)

    raw_core = {
        "item_prod_key": np.arange(50, dtype=np.int64),  # must be stripped!
        "train": {
            "name": "train",
            "session_ids": tr_sids,
            "user_keys": [f"u_tr_{i % 5}" for i in range(n_tr)],
            "cls_list": [classes[i % len(classes)] for i in range(n_tr)],
            "trap": np.array([i % 3 == 0 for i in range(n_tr)], dtype=np.bool_),
            "gold_idx": tr_gold,
            "mp_rk": np.ones(n_tr, dtype=np.int32) * 2,
            "pb_rk": np.ones(n_tr, dtype=np.int32) * 3,
            "cand_indptr": tr_indptr,
            "cand_bp": rng.normal(0, 1, size=c_tr).astype(np.float32),
            "cand_x37": rng.normal(0, 1, size=(c_tr, 37)).astype(np.float16),
            "cand_feat_w2v8": rng.normal(0, 1, size=(c_tr, 8)).astype(np.float16),
            "cand_feat_id13": rng.normal(0, 1, size=(c_tr, 13)).astype(np.float16),
        },
        "dev5000": {
            "name": "dev5000",
            "session_ids": dv_sids,
            "user_keys": [f"u_dv_{i % 4}" for i in range(n_dv)],
            "cls_list": [classes[i % len(classes)] for i in range(n_dv)],
            "trap": np.array([i % 2 == 0 for i in range(n_dv)], dtype=np.bool_),
            "gold_idx": dv_gold,
            "mp_rk": np.ones(n_dv, dtype=np.int32) * 2,
            "pb_rk": np.ones(n_dv, dtype=np.int32) * 3,
            "cand_indptr": dv_indptr,
            "cand_bp": rng.normal(0, 1, size=c_dv).astype(np.float32),
            "cand_x37": rng.normal(0, 1, size=(c_dv, 37)).astype(np.float16),
            "cand_feat_w2v8": rng.normal(0, 1, size=(c_dv, 8)).astype(np.float16),
            "cand_feat_id13": rng.normal(0, 1, size=(c_dv, 13)).astype(np.float16),
        },
    }
    with open(shared / "splits_core.pkl", "wb") as fh:
        pickle.dump(raw_core, fh)

    manifest = {
        "strict_train_cut_w2v": True,
        "hard_locks": {
            "test_19790_touched": False,
            "dev_holdout_15738_touched": False,
            "product_key_used": False,
            "train_cut": TRAIN_CUT,
        },
    }
    (shared / "cache_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    dev_split_path = tmp_path / "dev_split_sids.json"
    dev_split_path.write_text(
        json.dumps({"dev5000": dv_sids.tolist(), "dev_holdout": holdout_sids}),
        encoding="utf-8",
    )

    np.savez(
        supp / "e1_e3_arrays.npz",
        train_session_ids=tr_sids,
        dev_session_ids=dv_sids,
        train_persona12=rng.normal(0, 1, size=(n_tr, 12)).astype(np.float32),
        dev_persona12=rng.normal(0, 1, size=(n_dv, 12)).astype(np.float32),
    )
    np.savez(
        q8b / "qwen3_8b_7d_features.npz",
        train_session_ids=tr_sids,
        dev_session_ids=dv_sids,
        train_dense7=rng.normal(0, 1, size=(c_tr, 7)).astype(np.float16),
        dev_dense7=rng.normal(0, 1, size=(c_dv, 7)).astype(np.float16),
    )
    np.savez(
        jina / "jina_8d_features.npz",
        train_session_ids=tr_sids,
        dev_session_ids=dv_sids,
        train_jina8=rng.normal(0, 1, size=(c_tr, 8)).astype(np.float16),
        dev_jina8=rng.normal(0, 1, size=(c_dv, 8)).astype(np.float16),
    )

    tr_jemb = rng.normal(0, 1, size=(c_tr, JINA_EMB_DIM)).astype(np.float32)
    tr_jemb /= np.linalg.norm(tr_jemb, axis=1, keepdims=True)
    dv_jemb = rng.normal(0, 1, size=(c_dv, JINA_EMB_DIM)).astype(np.float32)
    dv_jemb /= np.linalg.norm(dv_jemb, axis=1, keepdims=True)
    np.save(jina / "train_jina_cand_embs.npy", tr_jemb.astype(np.float16))
    np.save(jina / "dev5000_jina_cand_embs.npy", dv_jemb.astype(np.float16))

    for fn, dim in (("neg_fatigue.npz", 16), ("temp_velocity.npz", 18), ("q_reform.npz", 12)):
        np.savez(
            t1 / fn,
            train_session_ids=tr_sids,
            dev_session_ids=dv_sids,
            train_feat=rng.normal(0, 1, size=(c_tr, dim)).astype(np.float16),
            dev_feat=rng.normal(0, 1, size=(c_dv, dim)).astype(np.float16),
        )
    (t1 / "stats.json").write_text(
        json.dumps(
            {
                "hard_locks_and_assertions": {
                    "train_cut": TRAIN_CUT,
                    "dev_holdout_15738_touched": False,
                    "test_19790_touched": False,
                    "product_key_used": False,
                }
            }
        ),
        encoding="utf-8",
    )

    np.savez(
        t2 / "user_demo.npz",
        train_session_ids=tr_sids,
        dev_session_ids=dv_sids,
        train_demo=rng.normal(0, 1, size=(c_tr, 18)).astype(np.float16),
        dev_demo=rng.normal(0, 1, size=(c_dv, 18)).astype(np.float16),
        train_sess_demo=rng.uniform(0, 1, size=(n_tr, 12)).astype(np.float16),
        dev_sess_demo=rng.uniform(0, 1, size=(n_dv, 12)).astype(np.float16),
    )
    (t2 / "stats.json").write_text(
        json.dumps(
            {
                "hard_locks": {
                    "train_cut": TRAIN_CUT,
                    "dev_holdout_15738_touched": False,
                    "test_19790_touched": False,
                    "product_key_used": False,
                }
            }
        ),
        encoding="utf-8",
    )

    return dict(
        shared=shared,
        supp=supp,
        q8b=q8b,
        jina=jina,
        t1=t1,
        t2=t2,
        dev_split=dev_split_path,
    )


def test_feature_matrix_load_and_alignment_guards(tmp_path: Path) -> None:
    paths = _build_synthetic_v12_caches(tmp_path)
    tr_sp, dv_sp, audit = load_v12_parity_splits(
        shared_cache_dir=paths["shared"],
        supplement_dir=paths["supp"],
        qwen3_8b_cache_dir=paths["q8b"],
        jina_v35_cache_dir=paths["jina"],
        track1_dir=paths["t1"],
        track2_dir=paths["t2"],
        dev_split_sids_path=paths["dev_split"],
        verify_dev5000_anchors=False,
    )
    assert tr_sp.X.shape == (tr_sp.total_candidates, TOTAL_FEATURE_DIM)
    assert dv_sp.X.shape == (dv_sp.total_candidates, TOTAL_FEATURE_DIM)
    assert audit["all_cache_join_keys_aligned"] is True
    assert audit["product_key_used"] is False
    assert audit["dev_holdout_15738_touched"] is False
    assert audit["test_19790_touched"] is False
    assert len(FEATURE_NAMES_660) == 660

    # Verify session-level persona12 & sess_demo broadcast is constant within each session
    for i in range(len(dv_sp)):
        cs, ce = int(dv_sp.cand_indptr[i]), int(dv_sp.cand_indptr[i + 1])
        assert np.allclose(dv_sp.X[cs:ce, 45:57], dv_sp.X[cs : cs + 1, 45:57])
        assert np.allclose(dv_sp.X[cs:ce, 136:148], dv_sp.X[cs : cs + 1, 136:148])

    # Corrupting join key order must raise AssertionError immediately
    bad_q8b = tmp_path / "bad_q8b"
    bad_q8b.mkdir()
    with np.load(paths["q8b"] / "qwen3_8b_7d_features.npz") as z:
        np.savez(
            bad_q8b / "qwen3_8b_7d_features.npz",
            train_session_ids=z["train_session_ids"],
            dev_session_ids=z["dev_session_ids"][::-1],
            train_dense7=z["train_dense7"],
            dev_dense7=z["dev_dense7"],
        )
    with pytest.raises(AssertionError, match="dev_session_ids mismatch"):
        load_v12_parity_splits(
            shared_cache_dir=paths["shared"],
            supplement_dir=paths["supp"],
            qwen3_8b_cache_dir=bad_q8b,
            jina_v35_cache_dir=paths["jina"],
            track1_dir=paths["t1"],
            track2_dir=paths["t2"],
            verify_dev5000_anchors=False,
        )


def test_banned_file_and_feature_guards() -> None:
    with pytest.raises(PermissionError):
        assert_clean_path("/tmp/item_key_map.parquet")
    with pytest.raises(PermissionError):
        assert_clean_path("/tmp/seller_key_map.parquet")
    with pytest.raises(AssertionError):
        assert_clean_feature_names(["ok_feat", "cand_product_key_lift"])


def test_catboost_csr_sorting_truncation_and_restoration(tmp_path: Path) -> None:
    paths = _build_synthetic_v12_caches(tmp_path)
    tr_sp, dv_sp, _ = load_v12_parity_splits(
        shared_cache_dir=paths["shared"],
        supplement_dir=paths["supp"],
        qwen3_8b_cache_dir=paths["q8b"],
        jina_v35_cache_dir=paths["jina"],
        track1_dir=paths["t1"],
        track2_dir=paths["t2"],
        verify_dev5000_anchors=False,
    )
    # Test train truncation to max_group_size=10 (session 0 had 15 candidates)
    tr_mat = build_sorted_catboost_csr_matrix(tr_sp, is_train=True, max_group_size=10)
    assert tr_mat["max_used_group_size"] == 10
    assert tr_mat["n_truncated_train_groups"] == 1
    assert np.all(np.diff(tr_mat["group_id"]) >= 0)
    # Every group must retain exactly one positive gold label == 1.0
    assert int(tr_mat["y"].sum()) == len(tr_sp)

    # Test exact inverse restoration on dev split
    dv_mat = build_sorted_catboost_csr_matrix(dv_sp, is_train=False)
    # Assign unique score = X[:, 0] + sid so we can verify exact candidate-for-candidate restoration
    true_flat = dv_sp.X[:, 0].copy()
    sorted_preds = dv_mat["X"][:, 0].copy()
    restored = restore_flat_scores_to_csr(
        sorted_preds, dv_mat["group_lengths_sorted"], dv_mat["perm"], dv_sp.cand_indptr
    )
    assert np.allclose(restored, true_flat)

    imp_pct = summarize_block_feature_importance([1.0] * TOTAL_FEATURE_DIM)
    assert abs(sum(imp_pct.values()) - 100.0) < 0.05


def test_dcn_v2_660d_variants_and_inplace_zscore(tmp_path: Path) -> None:
    paths = _build_synthetic_v12_caches(tmp_path)
    tr_sp, dv_sp, _ = load_v12_parity_splits(
        shared_cache_dir=paths["shared"],
        supplement_dir=paths["supp"],
        qwen3_8b_cache_dir=paths["q8b"],
        jina_v35_cache_dir=paths["jina"],
        track1_dir=paths["t1"],
        track2_dir=paths["t2"],
        verify_dev5000_anchors=False,
    )
    mean_660, std_660 = compute_train_zscore_stats_matrix(tr_sp.X, chunk_rows=17)
    ref_std = (tr_sp.X - mean_660) / std_660
    standardize_matrix_inplace(tr_sp.X, mean_660, std_660, chunk_rows=17)
    standardize_matrix_inplace(dv_sp.X, mean_660, std_660, chunk_rows=17)
    assert np.allclose(tr_sp.X, ref_std, atol=1e-5)

    p_tr = PackedCSRListwiseSplit(tr_sp.X, tr_sp.cand_bp, tr_sp.cand_indptr, tr_sp.gold_idx, device="cpu")
    p_dv = PackedCSRListwiseSplit(dv_sp.X, dv_sp.cand_bp, dv_sp.cand_indptr, dv_sp.gold_idx, device="cpu")

    for variant in DCNv2ParityRanker.VALID_VARIANTS:
        res = train_and_select_dcn_v2_parity(
            packed_train=p_tr,
            packed_dev=p_dv,
            dev_split=dv_sp,
            seed=0,
            variant=variant,
            structured_dim=STRUCTURED_DIM,
            epochs=2,
            batch_size=4,
        )
        assert res["dev_flat_scores"].shape == (dv_sp.total_candidates,)
        assert np.all(np.isfinite(res["dev_flat_scores"]))
        pred_chk = predict_dcn_v2_flat_scores(res["model"], p_dv, chunk_cands=11)
        assert np.allclose(pred_chk, res["dev_flat_scores"], atol=1e-5)


def test_metrics_and_3seed_aggregation_end_to_end(tmp_path: Path) -> None:
    paths = _build_synthetic_v12_caches(tmp_path)
    _, dv_sp, audit = load_v12_parity_splits(
        shared_cache_dir=paths["shared"],
        supplement_dir=paths["supp"],
        qwen3_8b_cache_dir=paths["q8b"],
        jina_v35_cache_dir=paths["jina"],
        track1_dir=paths["t1"],
        track2_dir=paths["t2"],
        verify_dev5000_anchors=False,
    )

    staging_dir = tmp_path / "staging"
    out_root = tmp_path / "out_final"
    rng = np.random.default_rng(123)

    for s in (0, 1, 2):
        sd = staging_dir / f"seed_{s}"
        sd.mkdir(parents=True, exist_ok=True)
        (sd / f"live_s{s}.log").write_text(f"log seed {s}\n", encoding="utf-8")
        with open(sd / f"eval_rows_meta_s{s}.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "seed": s,
                    "git_sha": "abc1234",
                    "feature_load_wall_sec": 1.0,
                    "feature_audit": {k: v for k, v in audit.items() if k != "feature_names"},
                    "feature_names": audit["feature_names"],
                    "dev5000_eval_meta": export_dev5000_eval_meta(dv_sp),
                },
                fh,
            )

        cb_sc6 = rng.normal(0, 1, size=dv_sp.total_candidates).astype(np.float32)
        cb_sc8 = rng.normal(0, 1, size=dv_sp.total_candidates).astype(np.float32)
        sum6, _, tie6 = evaluate_flat_scores_on_split(
            dv_sp.session_ids, dv_sp.user_keys, dv_sp.cls_list, dv_sp.trap,
            dv_sp.cand_indptr, dv_sp.gold_idx, dv_sp.mp_rk, dv_sp.pb_rk, cb_sc6,
        )
        sum8, _, tie8 = evaluate_flat_scores_on_split(
            dv_sp.session_ids, dv_sp.user_keys, dv_sp.cls_list, dv_sp.trap,
            dv_sp.cand_indptr, dv_sp.gold_idx, dv_sp.mp_rk, dv_sp.pb_rk, cb_sc8,
        )
        np.savez(sd / f"catboost_scores_s{s}.npz", d6_dev_flat_scores=cb_sc6, d8_dev_flat_scores=cb_sc8)
        with open(sd / f"catboost_meta_s{s}.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "seed": s,
                    "random_seed_used": 8600 + s,
                    "group_size_audit": {"catboost_gpu_limit": 1023},
                    "by_depth": {
                        "6": {
                            "best_ntree_on_dev5000": 1500,
                            "best_dev5000_mrr": sum6["ALL"]["mrr"],
                            "best_dev5000_mrr_exact": sum6["ALL"]["mrr_exact"],
                            "checkpoint_curve": [],
                            "block_importance_pct": {"x37_causal": 40.0, "v12_block_a_neg_fatigue_16d": 60.0},
                        },
                        "8": {
                            "best_ntree_on_dev5000": 1000,
                            "best_dev5000_mrr": sum8["ALL"]["mrr"],
                            "best_dev5000_mrr_exact": sum8["ALL"]["mrr_exact"],
                            "checkpoint_curve": [],
                            "block_importance_pct": {"x37_causal": 35.0, "v12_block_a_neg_fatigue_16d": 65.0},
                        },
                    },
                },
                fh,
            )

        dcn_sc = rng.normal(0, 1, size=dv_sp.total_candidates).astype(np.float32)
        d_sum, _, _ = evaluate_flat_scores_on_split(
            dv_sp.session_ids, dv_sp.user_keys, dv_sp.cls_list, dv_sp.trap,
            dv_sp.cand_indptr, dv_sp.gold_idx, dv_sp.mp_rk, dv_sp.pb_rk, dcn_sc,
        )
        np.savez(sd / f"dcn_v2_scores_s{s}.npz", raw660_crossmix_parallel_ce_dev_flat_scores=dcn_sc)
        with open(sd / f"dcn_v2_meta_s{s}.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "seed": s,
                    "by_config": {
                        "raw660_crossmix_parallel_ce": {
                            "variant": "raw660_crossmix_parallel",
                            "hn_weight": 0.0,
                            "n_params": 1800000,
                            "best_epoch_on_dev5000": 7,
                            "best_dev5000_mrr": d_sum["ALL"]["mrr"],
                            "best_dev5000_mrr_exact": d_sum["ALL"]["mrr_exact"],
                            "random_seed_used": 8700 + s,
                            "lr": 1e-3,
                            "weight_decay": 1e-2,
                            "batch_size": 128,
                            "epochs_trained": 18,
                            "epoch_history": [],
                        }
                    },
                },
                fh,
            )
        with open(sd / f"seed_done_s{s}.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "seed": s,
                    "feature_load_wall_sec": 1.0,
                    "catboost_wall_sec": 2.0,
                    "dcn_v2_wall_sec": 3.0,
                    "total_wall_sec": 6.0,
                },
                fh,
            )

    res = aggregate_v12_parity_results(
        staging_dir=str(staging_dir),
        out_root_dir=str(out_root),
        git_sha="abc1234",
        dev_split_json_path=str(paths["dev_split"]),
    )
    for slug in ("catboost_yetirank", "dcn_v2"):
        assert res[slug]["dev_holdout_15738_touched"] is False
        assert res[slug]["test_19790_touched"] is False
        assert res[slug]["product_key_used"] is False
        assert "TRAP" in res[slug]["dev5000"]["ens3"]
        assert "NON_TRAP" in res[slug]["dev5000"]["ens3"]
        for fn in REQUIRED_PARQUETS_DEV5000:
            assert (out_root / slug / fn).exists()
        assert (out_root / slug / "summary.json").exists()
        assert (out_root / slug / "config.json").exists()

    ens_chk = ensemble_flat_seed_scores(
        [np.ones(dv_sp.total_candidates, dtype=np.float32) * (k + 1) for k in range(3)],
        dv_sp.cand_indptr,
    )
    assert np.allclose(ens_chk, 0.0)

