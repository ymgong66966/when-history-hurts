from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from whh.baselines.tabular.aggregate_results import (
    REQUIRED_PARQUETS_DEV,
    REQUIRED_PARQUETS_TEST,
    aggregate_all,
)
from whh.baselines.tabular.metrics import (
    RANKS_PARQUET_SCHEMA,
    compute_multi_metrics,
    ensemble_seed_scores,
    pack_flat_scores,
    rank_of_gold,
    verify_ranks_parquet,
    write_ranks_parquet,
)


def test_rank_of_gold_distinct_and_unbiased_tie_breaking() -> None:
    # Distinct scores: exact match to 1 + sum(sc > sc[gold])
    sc = np.array([0.1, 0.9, 0.5, 0.3], dtype=np.float32)
    rk, had_tie = rank_of_gold(sc, 2)
    assert rk == 2 and had_tie is False

    # Constant scores (all 0.0): gold at index 0 -> rank 1, gold at index 3 -> rank 4 (average = 2.5, NOT 1.0!)
    zeros = np.zeros(4, dtype=np.float32)
    ranks = [rank_of_gold(zeros, g)[0] for g in range(4)]
    ties = [rank_of_gold(zeros, g)[1] for g in range(4)]
    assert ranks == [1, 2, 3, 4]
    assert all(ties)


def test_multi_metrics_and_ranks_parquet_schema(tmp_path: Path) -> None:
    m = compute_multi_metrics([1, 2, 5, 20])
    assert m["mrr"] == round((1.0 + 0.5 + 0.2 + 0.05) / 4.0, 4)
    assert m["r1"] == 0.25
    assert m["r3"] == 0.5
    assert m["r5"] == 0.75
    assert m["r10"] == 0.75

    recs = [
        dict(session_id=828561, user_key="u1", best_positive_rank=1, missing=False, rr=1.0, cls="new_category", trap=False),
        dict(session_id=779321, user_key="u2", best_positive_rank=4, missing=False, rr=0.25, cls="reclick", trap=True),
    ]
    out_pq = tmp_path / "ranks.parquet"
    write_ranks_parquet(recs, str(out_pq), expected_sids=[828561, 779321])
    info = verify_ranks_parquet(str(out_pq), expected_sids=[828561, 779321])
    assert info["num_rows"] == 2
    assert info["mrr"] == 0.625

    with pytest.raises(AssertionError, match="ordering mismatch"):
        verify_ranks_parquet(str(out_pq), expected_sids=[779321, 828561])


def test_ensemble_seed_scores_scale_invariance() -> None:
    s0 = [np.array([1.0, 2.0, 3.0], dtype=np.float32)]
    s1 = [np.array([100.0, 200.0, 300.0], dtype=np.float32)]
    s2 = [np.array([-10.0, -5.0, 0.0], dtype=np.float32)]
    ens = ensemble_seed_scores([s0, s1, s2])
    assert len(ens) == 1
    assert int(np.argmax(ens[0])) == 2
    assert int(np.argmin(ens[0])) == 0


def test_k8s_pod_manifests_satisfy_cluster_contract() -> None:
    k8s_dir = Path(__file__).resolve().parents[1] / "k8s"
    for seed in (0, 1, 2):
        p = k8s_dir / f"pod_bl-tab-s{seed}.yaml"
        txt = p.read_text(encoding="utf-8")
        assert f"name: bl-tab-s{seed}" in txt
        assert "owner: baseline-modeling" in txt
        assert 'karpenter.sh/do-not-disrupt: "true"' in txt
        assert "karpenter.k8s.aws/instance-family: g6e" in txt
        assert "serviceAccountName: default-editor" in txt
        assert "restartPolicy: Never" in txt
        assert txt.count('memory: "64Gi"') == 2  # exact requests.memory == limits.memory == 64Gi
        assert txt.count('ephemeral-storage: "150Gi"') == 2
        assert txt.count('nvidia.com/gpu: "1"') == 2
        assert "/tmp/_POD_RELEASE" in txt and "14400" in txt


def test_aggregate_all_synthetic_3seed_pipeline(tmp_path: Path) -> None:
    """Verify 3-seed dev5000 locking + parquet/summary generation on mocked 5,000 dev & 19,790 test rows."""
    rng = np.random.default_rng(2026)
    classes = [
        "new_category",
        "new_in_bought_category",
        "new_in_clicked_category",
        "no_history",
        "reclick",
        "repurchase",
    ]
    dev_sids = list(range(10000, 15000))
    holdout_sids = list(range(30000, 45738))
    test_sids = list(range(60000, 79790))

    dev_split_path = tmp_path / "dev_split_sids.json"
    dev_split_path.write_text(json.dumps({"dev5000": dev_sids, "dev_holdout": holdout_sids}), encoding="utf-8")

    v7_path = tmp_path / "v7_alwayson_test_ranks.jsonl"
    with open(v7_path, "w", encoding="utf-8") as fh:
        for i, sid in enumerate(test_sids):
            rk = (i % 5) + 1
            fh.write(
                json.dumps(
                    {
                        "sid": sid,
                        "user": f"u_{i % 200}",
                        "cls": classes[i % 6],
                        "trap": bool(i % 5 == 0),
                        "rk": rk,
                        "rr": 1.0 / rk,
                        "mp_rk": 3,
                        "mp_rr": 1.0 / 3.0,
                        "pb_rk": 3,
                        "pb_rr": 1.0 / 3.0,
                    }
                )
                + "\n"
            )

    dev_rows_meta = [
        dict(
            sid=sid,
            user=f"du_{i % 100}",
            cls=classes[i % 6],
            trap=bool(i % 5 == 0),
            gold_idx=0,
            n_cands=4,
            rk_mp_full=3,
            rk_pb_full=3,
        )
        for i, sid in enumerate(dev_sids)
    ]
    test_rows_meta = [
        dict(
            sid=sid,
            user=f"u_{i % 200}",
            cls=classes[i % 6],
            trap=bool(i % 5 == 0),
            gold_idx=0,
            n_cands=4,
            rk_mp_full=3,
            rk_pb_full=3,
        )
        for i, sid in enumerate(test_sids)
    ]

    staging = tmp_path / "staging"
    for s in (0, 1, 2):
        sdir = staging / f"seed_{s}"
        sdir.mkdir(parents=True)
        (sdir / f"live_s{s}.log").write_text(f"log seed {s}\n", encoding="utf-8")
        (sdir / f"eval_rows_meta_s{s}.json").write_text(
            json.dumps(
                {
                    "seed": s,
                    "git_sha": "deadbeef",
                    "feature_build_wall_sec": 10.0,
                    "feature_meta": {
                        "dev_holdout_touched": False,
                        "feature_names": [f"f{k}" for k in range(37)],
                    },
                    "dev5000_rows": dev_rows_meta,
                    "test_19790_rows": test_rows_meta,
                }
            ),
            encoding="utf-8",
        )
        # Depth 8 beats depth 6 on dev5000 -> aggregator MUST lock depth 8!
        d6_dv = [rng.normal(0.0, 1.0, size=(4,)).astype(np.float32) for _ in range(5000)]
        d8_dv = [np.array([2.0, 0.0, -1.0, -2.0], dtype=np.float32) + rng.normal(0, 0.1, 4).astype(np.float32) for _ in range(5000)]
        d6_te = [rng.normal(0.0, 1.0, size=(4,)).astype(np.float32) for _ in range(19790)]
        d8_te = [np.array([1.5, 0.5, -0.5, -1.5], dtype=np.float32) + rng.normal(0, 0.2, 4).astype(np.float32) for _ in range(19790)]
        np.savez_compressed(
            sdir / f"catboost_scores_s{s}.npz",
            d6_dev_scores=pack_flat_scores(d6_dv)[0],
            d6_dev_lengths=pack_flat_scores(d6_dv)[1],
            d6_test_scores=pack_flat_scores(d6_te)[0],
            d6_test_lengths=pack_flat_scores(d6_te)[1],
            d8_dev_scores=pack_flat_scores(d8_dv)[0],
            d8_dev_lengths=pack_flat_scores(d8_dv)[1],
            d8_test_scores=pack_flat_scores(d8_te)[0],
            d8_test_lengths=pack_flat_scores(d8_te)[1],
        )
        (sdir / f"catboost_meta_s{s}.json").write_text(
            json.dumps(
                {
                    "seed": s,
                    "random_seed_used": 8600 + s,
                    "group_size_audit": {"train_max_orig": 100, "catboost_gpu_limit": 1024},
                    "by_depth": {
                        "6": {"best_ntree_on_dev5000": 1500, "best_dev5000_mrr": 0.52, "feature_importance": [1.0] * 37, "checkpoint_curve": []},
                        "8": {"best_ntree_on_dev5000": 2000, "best_dev5000_mrr": 0.98, "feature_importance": [1.0] * 37, "checkpoint_curve": []},
                    },
                }
            ),
            encoding="utf-8",
        )

        # proj128_dual_cross_ce beats raw37_parallel_ce on dev5000 -> aggregator MUST lock proj128_dual_cross_ce!
        raw_dv = [rng.normal(0.0, 1.0, size=(4,)).astype(np.float32) for _ in range(5000)]
        prj_dv = [np.array([2.0, 0.0, -1.0, -2.0], dtype=np.float32) + rng.normal(0, 0.1, 4).astype(np.float32) for _ in range(5000)]
        raw_te = [rng.normal(0.0, 1.0, size=(4,)).astype(np.float32) for _ in range(19790)]
        prj_te = [np.array([1.8, 0.2, -0.5, -1.5], dtype=np.float32) + rng.normal(0, 0.2, 4).astype(np.float32) for _ in range(19790)]
        np.savez_compressed(
            sdir / f"dcn_v2_scores_s{s}.npz",
            raw37_parallel_ce_dev_scores=pack_flat_scores(raw_dv)[0],
            raw37_parallel_ce_dev_lengths=pack_flat_scores(raw_dv)[1],
            raw37_parallel_ce_test_scores=pack_flat_scores(raw_te)[0],
            raw37_parallel_ce_test_lengths=pack_flat_scores(raw_te)[1],
            proj128_dual_cross_ce_dev_scores=pack_flat_scores(prj_dv)[0],
            proj128_dual_cross_ce_dev_lengths=pack_flat_scores(prj_dv)[1],
            proj128_dual_cross_ce_test_scores=pack_flat_scores(prj_te)[0],
            proj128_dual_cross_ce_test_lengths=pack_flat_scores(prj_te)[1],
        )
        (sdir / f"dcn_v2_meta_s{s}.json").write_text(
            json.dumps(
                {
                    "seed": s,
                    "train_mean_37": [0.0] * 37,
                    "train_std_37": [1.0] * 37,
                    "by_config": {
                        "raw37_parallel_ce": {
                            "variant": "raw37_parallel",
                            "hn_weight": 0.0,
                            "n_params": 100000,
                            "best_epoch_on_dev5000": 5,
                            "best_dev5000_mrr": 0.51,
                            "random_seed_used": 8700 + s,
                            "lr": 1e-3,
                            "weight_decay": 1e-2,
                            "batch_size": 128,
                            "epochs_trained": 18,
                            "epoch_history": [],
                        },
                        "proj128_dual_cross_ce": {
                            "variant": "proj128_dual_cross",
                            "hn_weight": 0.0,
                            "n_params": 250000,
                            "best_epoch_on_dev5000": 8,
                            "best_dev5000_mrr": 0.99,
                            "random_seed_used": 8700 + s,
                            "lr": 1e-3,
                            "weight_decay": 1e-2,
                            "batch_size": 128,
                            "epochs_trained": 18,
                            "epoch_history": [],
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        (sdir / f"seed_done_s{s}.json").write_text(
            json.dumps(
                {
                    "seed": s,
                    "feature_build_wall_sec": 380.0,
                    "catboost_wall_sec": 300.0,
                    "dcn_v2_wall_sec": 60.0,
                    "total_wall_sec": 740.0,
                }
            ),
            encoding="utf-8",
        )

    out_root = tmp_path / "final_out"
    res = aggregate_all(
        staging_dir=str(staging),
        dev_split_json_path=str(dev_split_path),
        v7_alwayson_test_ranks_path=str(v7_path),
        out_root_dir=str(out_root),
        git_sha="deadbeef",
    )
    assert res["catboost_yetirank"]["locked_hyperparameters"]["selected_depth"] == 8
    assert res["dcn_v2"]["locked_hyperparameters"]["selected_config"] == "proj128_dual_cross_ce"
    assert res["dcn_v2"]["dev_holdout_touched"] is False
    assert res["catboost_yetirank"]["dev_holdout_touched"] is False

    for slug in ("dcn_v2", "catboost_yetirank"):
        mdir = out_root / slug
        for fn in REQUIRED_PARQUETS_TEST:
            verify_ranks_parquet(str(mdir / fn), test_sids)
        for fn in REQUIRED_PARQUETS_DEV:
            verify_ranks_parquet(str(mdir / fn), dev_sids)
        assert (mdir / "summary.json").stat().st_size > 0
        assert (mdir / "config.json").stat().st_size > 0
        for s in (0, 1, 2):
            assert (mdir / f"driver_s{s}_final.log").stat().st_size > 0
