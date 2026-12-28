from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from whh.baselines.tabular.catboost_yetirank import (
    build_sorted_catboost_matrix,
    restore_session_scores,
)
from whh.baselines.tabular.dcn_v2 import (
    DCNv2Ranker,
    PackedListwiseSplit,
    predict_dcn_v2_scores,
)
from whh.baselines.tabular.features import (
    FEATURE_NAMES_37,
    build_v7_causal_datasets,
    build_v7_causal_datasets_with_holdout,
    compute_train_zscore_stats,
)
from whh.baselines.tabular.metrics import (
    CANONICAL_SLICES,
    evaluate_scores_on_rows,
    pack_flat_scores,
    verify_ranks_parquet,
)
from whh.baselines.tabular.run_holdout_15738 import (
    REQUIRED_HOLDOUT_PARQUETS,
    run_one_time_holdout_inference,
)


def _write_synthetic_ks_parquets(
    ks_dir: Path,
    dev_window_extra_impressions: int = 0,
    future_holdout_user_event: bool = False,
) -> tuple[list[int], list[int], list[int]]:
    """Create a synthetic KuaiSearch v1.1 dataset with >5,000-style dev5000 + dev_holdout split."""
    ks_dir.mkdir(parents=True, exist_ok=True)

    # Items 1..20 appear in train/dev5000/test; items 21..25 ONLY appear in dev_holdout (with shared & new sellers)
    pq.write_table(
        pa.table(
            {
                "item_key": list(range(1, 26)),
                "title": [f"工业钻头工具型号{k}" for k in range(1, 26)],
                "brand_name": [f"brand_{k % 4}" for k in range(1, 26)],
                "category_l3": [f"cat_{k % 3}" for k in range(1, 26)],
                "seller_key": [100 + (k % 5) if k <= 23 else 999 for k in range(1, 26)],
            }
        ),
        ks_dir / "items.parquet",
    )

    classes = [
        "new_category",
        "new_in_bought_category",
        "new_in_clicked_category",
        "no_history",
        "reclick",
        "repurchase",
    ]
    labels_rows = []
    sessions_rows = []
    events_rows = []

    # 30 train sessions (t = 10..300)
    for i in range(30):
        sid = 1000 + i
        t = 10 * (i + 1)
        u = f"u_{i % 6}"
        cands = [1, 2, 3, 4, 5, (i % 15) + 6]
        gold = cands[i % len(cands)]
        labels_rows.append(
            {
                "session_id": sid,
                "part": "train",
                "row_type": "purchase",
                "purchase_item_key": gold,
                "target_class_item": classes[i % 6],
            }
        )
        sessions_rows.append(
            {
                "session_id": sid,
                "user_key": u,
                "time_index": t,
                "query": "工业钻头",
                "candidates": cands,
                "clicked": [gold],
                "purchased": [gold],
            }
        )
        events_rows.append({"user_key": u, "time_index": t, "type": "purchase", "item_key": gold})

    # Note: build_v7_causal_datasets uses random.Random(42).sample(valid_by['dev'], min(5000, len(valid_by['dev'])))
    # To test both build_v7_causal_datasets and build_v7_causal_datasets_with_holdout when len(dev) < 5000,
    # Wait: if len(valid_by['dev']) <= 5000, sample() picks ALL valid_by['dev'] into sel_dv!
    # Let's check! If len(valid_by['dev']) == 5012, random.Random(42).sample(valid_by['dev'], 5000) picks 5,000 dev5000
    # and leaves 12 dev_holdout sessions!
    all_dev_sids = []
    for i in range(5012):
        sid = 10000 + i
        all_dev_sids.append(sid)
        t = 400 + i
        u = f"u_{i % 6}"
        if i >= 5000:
            # Include holdout-only items 21..25 in some dev sessions
            cands = [1, 2, 3, 21 + (i % 5)]
        else:
            cands = [1, 2, 3, 4 + (i % 10)]
        gold = cands[i % len(cands)]
        labels_rows.append(
            {
                "session_id": sid,
                "part": "dev",
                "row_type": "purchase",
                "purchase_item_key": gold,
                "target_class_item": classes[i % 6],
            }
        )
        purs = [gold] * (1 + dev_window_extra_impressions)
        sessions_rows.append(
            {
                "session_id": sid,
                "user_key": u,
                "time_index": t,
                "query": "钻头",
                "candidates": cands,
                "clicked": purs,
                "purchased": purs,
            }
        )
        if future_holdout_user_event and i >= 5000:
            # Event strictly AFTER session time t (at t + 1) MUST NOT leak into session at time t!
            events_rows.append({"user_key": u, "time_index": t + 1, "type": "purchase", "item_key": cands[-1]})

    # Compute exact locked dev5000 and unsorted dev_holdout (12 sessions)
    dev5000_sids = sorted(random.Random(42).sample(all_dev_sids, 5000))
    dev5000_set = set(dev5000_sids)
    holdout_sids = [sid for sid in reversed(all_dev_sids) if sid not in dev5000_set]
    assert len(holdout_sids) == 12

    test_sids = []
    for i in range(8):
        sid = 50000 + i
        test_sids.append(sid)
        t = 10000 + 10 * i
        u = f"u_{i % 6}"
        cands = [1, 2, 3, 4, 5]
        gold = cands[i % len(cands)]
        labels_rows.append(
            {
                "session_id": sid,
                "part": "test",
                "row_type": "purchase",
                "purchase_item_key": gold,
                "target_class_item": classes[i % 6],
            }
        )
        sessions_rows.append(
            {
                "session_id": sid,
                "user_key": u,
                "time_index": t,
                "query": "工具",
                "candidates": cands,
                "clicked": [gold],
                "purchased": [gold],
            }
        )

    pq.write_table(pa.Table.from_pylist(labels_rows), ks_dir / "labels.parquet")
    pq.write_table(pa.Table.from_pylist(sessions_rows), ks_dir / "sessions.parquet")
    pq.write_table(pa.Table.from_pylist(events_rows), ks_dir / "user_events.parquet")
    return dev5000_sids, holdout_sids, test_sids


def test_holdout_feature_builder_bit_exact_base_parity_and_strict_train_cut_causality(tmp_path: Path) -> None:
    ks_dir_1 = tmp_path / "ks1"
    dev5000_sids, holdout_sids, test_sids = _write_synthetic_ks_parquets(
        ks_dir_1, dev_window_extra_impressions=0, future_holdout_user_event=False
    )
    dev_split_path = tmp_path / "dev_split_sids.json"
    dev_split_path.write_text(
        json.dumps({"dev5000": dev5000_sids, "dev_holdout": holdout_sids}),
        encoding="utf-8",
    )

    tr_orig, dv_orig, te_orig, _ = build_v7_causal_datasets(
        ks_dir=str(ks_dir_1),
        dev_split_sids_path=str(dev_split_path),
        log_fn=lambda _: None,
        expected_dev5000_mem_pop_mrr=None,
        expected_test_mem_pop_mrr=None,
    )
    tr_new, dv_new, ho_new, ho_bv_new, te_new, meta_new = build_v7_causal_datasets_with_holdout(
        ks_dir=str(ks_dir_1),
        dev_split_sids_path=str(dev_split_path),
        log_fn=lambda _: None,
        expected_dev5000_mem_pop_mrr=None,
        expected_holdout_mem_pop_mrr=None,
        expected_test_mem_pop_mrr=None,
    )

    # 1. Prove 100% bit-for-bit equality on train, dev5000, and test_19790 (zero dev_holdout contamination!)
    for rows_a, rows_b in [(tr_orig, tr_new), (dv_orig, dv_new), (te_orig, te_new)]:
        assert len(rows_a) == len(rows_b)
        for ra, rb in zip(rows_a, rows_b):
            assert ra["sid"] == rb["sid"]
            assert ra["gold_idx"] == rb["gold_idx"]
            np.testing.assert_array_equal(ra["x37"], rb["x37"])
            np.testing.assert_array_equal(ra["base_prior"], rb["base_prior"])

    # 2. Prove dev_holdout preserves exact unsorted session_id order from dev_split_sids.json['dev_holdout']
    assert [r["sid"] for r in ho_new] == holdout_sids
    assert [r["sid"] for r in ho_bv_new] == holdout_sids
    assert meta_new["n_dev_holdout_sessions"] == 12

    # 3. Perturb dev-window funnel purchases & future (>= T) user events: holdout_rows MUST NOT CHANGE AT ALL!
    ks_dir_2 = tmp_path / "ks2"
    _write_synthetic_ks_parquets(
        ks_dir_2, dev_window_extra_impressions=50, future_holdout_user_event=True
    )
    _, _, ho_perturbed, _, _, _ = build_v7_causal_datasets_with_holdout(
        ks_dir=str(ks_dir_2),
        dev_split_sids_path=str(dev_split_path),
        log_fn=lambda _: None,
        expected_dev5000_mem_pop_mrr=None,
        expected_holdout_mem_pop_mrr=None,
        expected_test_mem_pop_mrr=None,
    )
    for r1, r2 in zip(ho_new, ho_perturbed):
        assert r1["sid"] == r2["sid"]
        np.testing.assert_array_equal(r1["x37"], r2["x37"])
        assert r1["rk_mp_full"] == r2["rk_mp_full"]
        assert r1["rk_pb_full"] == r2["rk_pb_full"]


class _FakePool:
    def __init__(self, data: np.ndarray, label: Any = None, group_id: Any = None) -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.label = label
        self.group_id = group_id


class _FakeCatBoostRanker:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.weights: np.ndarray | None = None

    def fit(self, pool: _FakePool) -> "_FakeCatBoostRanker":
        rseed = int(self.kwargs.get("random_seed", 8600))
        depth = int(self.kwargs.get("depth", 6))
        rng = np.random.default_rng(rseed * 10 + depth)
        self.weights = rng.normal(0.0, 0.2, size=(2500, 37)).astype(np.float32)
        return self

    def predict(self, pool: _FakePool, ntree_end: int = 2500) -> np.ndarray:
        assert self.weights is not None
        w = self.weights[: int(ntree_end)].mean(axis=0)
        return (pool.data @ w).astype(np.float64)

    def save_model(self, path: str) -> None:
        assert self.weights is not None
        with open(path, "wb") as fh:
            np.save(fh, self.weights, allow_pickle=False)

    def load_model(self, path: str) -> "_FakeCatBoostRanker":
        with open(path, "rb") as fh:
            self.weights = np.load(fh, allow_pickle=False)
        return self


class _FakeCatBoostModule:
    Pool = _FakePool
    CatBoostRanker = _FakeCatBoostRanker


def test_one_time_holdout_inference_end_to_end_frozen_weights_and_schema(tmp_path: Path) -> None:
    rng = np.random.default_rng(202612)
    classes = [
        "new_category",
        "new_in_bought_category",
        "new_in_clicked_category",
        "no_history",
        "reclick",
        "repurchase",
    ]

    def make_split(n_sess: int, sid_start: int) -> list[dict[str, Any]]:
        out = []
        for i in range(n_sess):
            n_c = 5 + (i % 4)
            x37 = rng.normal(0.0, 1.0, size=(n_c, 37)).astype(np.float32)
            bp = rng.normal(0.0, 0.5, size=(n_c,)).astype(np.float32)
            out.append(
                dict(
                    sid=sid_start + (n_sess - i) * 3,  # deliberately unsorted
                    user=f"u_{i % 15}",
                    cls=classes[i % 6],
                    trap=bool(i % 3 == 0),
                    gold_idx=i % n_c,
                    base_prior=bp,
                    x37=x37,
                    rk_mp_full=2,
                    rk_pb_full=3,
                )
            )
        return out

    train_rows = make_split(40, 1000)
    dev_rows = make_split(24, 5000)
    holdout_rows = make_split(30, 9000)
    test_rows = make_split(24, 20000)
    feat_meta = dict(feature_dim=37, feature_names=list(FEATURE_NAMES_37))

    mean_37, std_37 = compute_train_zscore_stats(train_rows)
    tr_cb_mat = build_sorted_catboost_matrix(train_rows, is_train=True)
    dv_cb_mat = build_sorted_catboost_matrix(dev_rows, is_train=False)
    te_cb_mat = build_sorted_catboost_matrix(test_rows, is_train=False)

    staging_dir = tmp_path / "staging"
    locked_ntrees = {0: 2500, 1: 2000, 2: 2500}
    locked_epochs = {0: 8, 1: 4, 2: 4}

    dcn_test_sums = []
    cb_test_sums = []

    for s in (0, 1, 2):
        sdir = staging_dir / f"seed_{s}"
        sdir.mkdir(parents=True)

        # Build frozen DCN-v2 checkpoint & reference scores
        torch.manual_seed(8700 + s)
        dcn_model = DCNv2Ranker(in_features=37, variant="proj128_dual_cross").eval()
        with torch.no_grad():
            dcn_model.head.weight.normal_(0.0, 0.05)
        state_dict = {k: v.detach().cpu().clone() for k, v in dcn_model.state_dict().items()}
        torch.save(
            {
                "proj128_dual_cross_ce": {
                    "best_epoch": locked_epochs[s],
                    "best_dev5000_mrr": 0.5,
                    "state_dict": state_dict,
                }
            },
            sdir / f"dcn_v2_ckpts_s{s}.pt",
        )
        p_dv = PackedListwiseSplit(dev_rows, mean_37, std_37, device="cpu")
        p_te = PackedListwiseSplit(test_rows, mean_37, std_37, device="cpu")
        dcn_dv_sc = predict_dcn_v2_scores(dcn_model, p_dv)
        dcn_te_sc = predict_dcn_v2_scores(dcn_model, p_te)
        dcn_test_sums.append(evaluate_scores_on_rows(test_rows, dcn_te_sc)[0])
        np.savez_compressed(
            sdir / f"dcn_v2_scores_s{s}.npz",
            train_mean_37=mean_37,
            train_std_37=std_37,
            proj128_dual_cross_ce_dev_scores=pack_flat_scores(dcn_dv_sc)[0],
            proj128_dual_cross_ce_dev_lengths=pack_flat_scores(dcn_dv_sc)[1],
            proj128_dual_cross_ce_test_scores=pack_flat_scores(dcn_te_sc)[0],
            proj128_dual_cross_ce_test_lengths=pack_flat_scores(dcn_te_sc)[1],
        )

        # Build frozen CatBoost reference scores
        cb_model = _FakeCatBoostRanker(depth=6, random_seed=8600 + s, iterations=2500, learning_rate=0.05)
        cb_model.fit(_FakePool(tr_cb_mat["X"], tr_cb_mat["y"], tr_cb_mat["group_id"]))
        cb_dv_sc = restore_session_scores(
            cb_model.predict(_FakePool(dv_cb_mat["X"]), ntree_end=locked_ntrees[s]),
            dv_cb_mat["group_lengths_sorted"],
            dv_cb_mat["perm"],
        )
        cb_te_sc = restore_session_scores(
            cb_model.predict(_FakePool(te_cb_mat["X"]), ntree_end=locked_ntrees[s]),
            te_cb_mat["group_lengths_sorted"],
            te_cb_mat["perm"],
        )
        cb_test_sums.append(evaluate_scores_on_rows(test_rows, cb_te_sc)[0])
        np.savez_compressed(
            sdir / f"catboost_scores_s{s}.npz",
            d6_dev_scores=pack_flat_scores(cb_dv_sc)[0],
            d6_dev_lengths=pack_flat_scores(cb_dv_sc)[1],
            d6_test_scores=pack_flat_scores(cb_te_sc)[0],
            d6_test_lengths=pack_flat_scores(cb_te_sc)[1],
        )

    exp_dcn_te = round(float(np.mean([x["ALL"]["mrr"] for x in dcn_test_sums])), 4)
    exp_cb_te = round(float(np.mean([x["ALL"]["mrr"] for x in cb_test_sums])), 4)

    cb_cfg_path = tmp_path / "cb_config.json"
    cb_cfg_path.write_text(
        json.dumps(
            {
                "git_commit_sha": "1a9ead9f77024fb15271a7065553efe8761ca3c2",
                "locked_depth": 6,
                "iterations_max": 2500,
                "learning_rate": 0.05,
                "loss_function": "YetiRank",
                "random_seeds": [8600, 8601, 8602],
                "locked_ntree_by_seed": {"s0": 2500, "s1": 2000, "s2": 2500},
            }
        ),
        encoding="utf-8",
    )
    dcn_cfg_path = tmp_path / "dcn_config.json"
    dcn_cfg_path.write_text(
        json.dumps(
            {
                "git_commit_sha": "1a9ead9f77024fb15271a7065553efe8761ca3c2",
                "locked_config": "proj128_dual_cross_ce",
                "variant": "proj128_dual_cross",
                "random_seeds": [8700, 8701, 8702],
                "locked_epoch_by_seed": {"s0": 8, "s1": 4, "s2": 4},
            }
        ),
        encoding="utf-8",
    )

    out_root = tmp_path / "clean_out"
    res = run_one_time_holdout_inference(
        train_rows=train_rows,
        dev_rows=dev_rows,
        holdout_rows=holdout_rows,
        holdout_rows_base_vocab=holdout_rows,
        test_rows=test_rows,
        feat_meta=feat_meta,
        staging_dir=str(staging_dir),
        locked_cb_config_path=str(cb_cfg_path),
        locked_dcn_config_path=str(dcn_cfg_path),
        out_root_dir=str(out_root),
        git_sha="1a9ead9",
        catboost_task_type="CPU",
        device_str="cpu",
        expected_dcn_test_3seed_mrr=exp_dcn_te,
        expected_cb_test_3seed_mrr=exp_cb_te,
        catboost_module=_FakeCatBoostModule,
        log_fn=lambda _: None,
    )

    expected_holdout_sids = [int(r["sid"]) for r in holdout_rows]
    for slug, folder in (
        ("catboost_yetirank", "catboost_yetirank_holdout15738"),
        ("dcn_v2", "dcn_v2_holdout15738"),
    ):
        mdir = out_root / folder
        for fn in REQUIRED_HOLDOUT_PARQUETS:
            verify_ranks_parquet(str(mdir / fn), expected_holdout_sids)
        assert (mdir / "summary.json").stat().st_size > 0
        assert (mdir / "config.json").stat().st_size > 0

        s_obj = res[slug]
        att = s_obj["blind_evaluation_attestation"]
        assert att["model_weights_modified"] is False
        assert att["hyperparameters_retuned_or_reselected"] is False
        assert att["selection_decision_made_on_dev_holdout_15738"] is False

        ho_block = s_obj["dev_holdout_15738"]
        assert ho_block["n_sessions"] == 30
        for sl in CANONICAL_SLICES:
            assert sl in ho_block["ens3"]
            assert sl in ho_block["mean_std_3seed"]
            for s in (0, 1, 2):
                assert sl in ho_block["per_seed"][f"s{s}"]

        for s in (0, 1, 2):
            p_info = s_obj["locked_model_provenance_and_parity"]["per_seed_parity"][f"s{s}"]
            assert p_info["weights_identical_before_and_after"] is True
            assert p_info["test_19790_parity"]["exact_rank_matches"] == len(test_rows)


def test_holdout_pod_manifest_satisfies_cluster_job_protocol() -> None:
    p = Path(__file__).resolve().parents[1] / "k8s" / "pod_bl-tab-holdout.yaml"
    txt = p.read_text(encoding="utf-8")
    assert "name: bl-tab-holdout" in txt
    assert "owner: baseline-modeling" in txt
    assert 'karpenter.sh/do-not-disrupt: "true"' in txt
    assert "karpenter.k8s.aws/instance-family: g6e" in txt
    assert "serviceAccountName: default-editor" in txt
    assert "restartPolicy: Never" in txt
    assert txt.count('memory: "64Gi"') == 2
    assert txt.count('ephemeral-storage: "150Gi"') == 2
    assert txt.count('nvidia.com/gpu: "1"') == 2
    assert "/tmp/_POD_RELEASE" in txt
