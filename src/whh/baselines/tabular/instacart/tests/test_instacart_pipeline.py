"""Comprehensive unit & synthetic end-to-end tests for Instacart Tabular-v2 baselines + benchmark-audit guardrails (a, b, c)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from whh.baselines.tabular.dcn_v2 import (
    DCNv2Ranker,
    PackedListwiseSplit,
    masked_listwise_ce_loss,
)
from whh.baselines.tabular.features import compute_train_zscore_stats
from whh.baselines.tabular.instacart.features import (
    FEATURE_DOCUMENTATION_INSTACART_37,
    FEATURE_NAMES_INSTACART_37,
    CompactInstacartSplit,
    build_locked_test_split,
    build_stage0_train_and_dev5000,
    compute_train_zscore_stats_compact,
    safe_instacart_parquet_path,
)
from whh.baselines.tabular.instacart.metrics import (
    INSTACART_SLICES,
    METRIC_KEYS_7,
    SIX_CLASSES,
    cluster_bootstrap_matrix,
    compute_session_ranks_and_analytic_matrices,
    ensemble_instacart_seed_scores,
    eval_single_session_first_positive,
    evaluate_instacart_scores,
    verify_ranks_parquet,
)
from whh.baselines.tabular.instacart.models import (
    DenseInstacartTensorSplit,
    build_catboost_pool_arrays_instacart,
    first_positive_listwise_ce_loss,
    restore_catboost_scores_instacart,
    train_and_select_dcn_v2_instacart,
)
from whh.baselines.tabular.instacart.run_instacart import (
    REQUIRED_PARQUETS_DEV,
    REQUIRED_PARQUETS_TEST,
    evaluate_and_export_locked_models,
    freeze_dev5000_selection_lock,
)
from whh.baselines.tabular.metrics import user_clustered_bootstrap_ci


def _write_synthetic_instacart_fixture(
    data_dir: Path,
    poison_holdout: bool = False,
    poison_eval_only_item_titles: bool = False,
) -> tuple[Path, list[int], list[int]]:
    """Create a synthetic K=8 Instacart parquet suite with train, dev5000, dev_holdout, and test.

    Items 1..20 appear in train/dev/test; items 21..24 appear ONLY in dev5000/dev_holdout/test so
    `poison_eval_only_item_titles=True` proves Guardrail (c): eval-only item titles NEVER affect
    train-fitted BM25 vocabulary, DF, or `avgdl`!
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    n_train_items = 20
    n_total_items = 24
    aisles = ["cream", "milk", "fresh fruits", "crackers"]
    depts = ["dairy eggs", "dairy eggs", "produce", "snacks"]
    titles = []
    for k in range(1, n_total_items + 1):
        base_title = f"{'Organic ' if k % 2 == 0 else ''}Product {k} {'Milk' if k % 4 == 1 else ('Cream' if k % 4 == 0 else 'Snack')}"
        if k > n_train_items and poison_eval_only_item_titles:
            # Append OOV tokens to eval-only items 21..24: with train-only vocab & IDF (Guardrail c),
            # OOV tokens must be completely ignored and MUST NOT shift train IDF, train avgdl, or x37!
            titles.append(f"{base_title} ZzzqwxEvalOnlyLeak{k} XxxvbnHoldoutToken{k}")
        else:
            titles.append(base_title)

    pq.write_table(
        pa.table(
            {
                "item_key": pa.array(list(range(1, n_total_items + 1)), type=pa.int64()),
                "product_key": pa.array([9999] * n_total_items, type=pa.int64()),  # Guardrail b: ignored!
                "title": pa.array(titles, type=pa.string()),
                "category_l1": pa.array([depts[k % 4] for k in range(1, n_total_items + 1)], type=pa.string()),
                "category_l3": pa.array([aisles[k % 4] for k in range(1, n_total_items + 1)], type=pa.string()),
            }
        ),
        data_dir / "items.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "item_key": pa.array(list(range(1, n_total_items + 1)), type=pa.int64()),
                "train_prior_pop": pa.array(
                    [100 + 15 * k if k <= n_train_items else 0 for k in range(1, n_total_items + 1)],
                    type=pa.int64(),
                ),
            }
        ),
        data_dir / "train_prior_pop.parquet",
    )

    sess_rows = []
    label_rows = []
    ue_rows = []
    rng = np.random.default_rng(20261221)
    k_cands = 8

    def add_split(rsplit: str, part: str, u_prefix: str, n_users: int, sid_start: int) -> list[int]:
        sids_out = []
        sid = sid_start
        pool_max = n_train_items if rsplit == "train" else n_total_items
        for u_i in range(n_users):
            uk = f"{u_prefix}_{u_i:03d}"
            target_ti = 6
            for ord_num in range(1, 5):
                oid = sid_start * 100 + u_i * 10 + ord_num
                bought = [int(x) for x in rng.choice(np.arange(1, pool_max + 1), size=3, replace=False)]
                for cart_pos, ik in enumerate(bought, start=1):
                    reps = 25 if (poison_holdout and rsplit == "dev_holdout") else 1
                    for _ in range(reps):
                        ue_rows.append(
                            {
                                "user_key": uk,
                                "order_id": oid,
                                "time_index": ord_num,
                                "add_to_cart_order": cart_pos,
                                "part": part,
                                "type": "purchase",
                                "item_key": ik,
                            }
                        )
            for s_j in range(2 if u_i % 2 == 0 else 1):
                cands = [int(x) for x in rng.choice(np.arange(1, n_train_items + 1), size=k_cands, replace=False)]
                # Multi-purchase session: purchased = [cands[3], cands[0]] -> first_gold_idx MUST be 3, NOT 0!
                pos = [cands[3], cands[0]] if (sid % 2 == 0) else [cands[2]]
                cls_name = ["repurchase", "new_in_bought_category", "new_category"][sid % 3]
                trap_flag = cls_name != "repurchase" and (sid % 2 == 1)
                sess_rows.append(
                    {
                        "session_id": sid,
                        "user_key": uk,
                        "time_index": target_ti,
                        "query": aisles[(sid + s_j) % 4],
                        "candidates": cands,
                        "purchased": pos,
                        "part": part,
                        "release_split": rsplit,
                        "cls": cls_name,
                        "trap": trap_flag,
                    }
                )
                for p_ik in pos:
                    label_rows.append(
                        {
                            "session_id": sid,
                            "part": part,
                            "release_split": rsplit,
                            "row_type": "purchase",
                            "purchase_item_key": p_ik,
                            "target_class_item": cls_name,
                        }
                    )
                sids_out.append(sid)
                sid += 1
        return sids_out

    add_split("train", "train", "tr_u", 16, 100)
    dev5000_sids = add_split("dev5000", "dev", "dv5k_u", 8, 500)
    add_split("dev_holdout", "dev", "dvhold_u", 6, 700)
    test_sids = add_split("test", "test", "te_u", 10, 900)

    pq.write_table(pa.Table.from_pylist(sess_rows), data_dir / "sessions.parquet")
    pq.write_table(pa.Table.from_pylist(label_rows), data_dir / "labels.parquet")
    pq.write_table(pa.Table.from_pylist(ue_rows), data_dir / "user_events.parquet")

    dev5000_json = data_dir / "dev5000_session_ids.json"
    dev5000_json.write_text(json.dumps({"session_ids": dev5000_sids}), encoding="utf-8")
    return dev5000_json, dev5000_sids, test_sids


def test_instacart_37_feature_spec_and_banned_files(tmp_path: Path) -> None:
    assert len(FEATURE_NAMES_INSTACART_37) == 37
    assert len(set(FEATURE_NAMES_INSTACART_37)) == 37
    assert len(FEATURE_DOCUMENTATION_INSTACART_37) == 37
    assert [d["name"] for d in FEATURE_DOCUMENTATION_INSTACART_37] == list(FEATURE_NAMES_INSTACART_37)

    with pytest.raises(PermissionError):
        safe_instacart_parquet_path(str(tmp_path), "item_key_map.parquet")
    with pytest.raises(PermissionError):
        safe_instacart_parquet_path(str(tmp_path), "seller_key_map.parquet")

    (tmp_path / "item_key_map.parquet").write_bytes(b"banned")
    with pytest.raises(PermissionError, match="must NOT exist"):
        safe_instacart_parquet_path(str(tmp_path), "items.parquet", enforce_no_banned_on_disk=True)


def test_guardrail_a_multi_purchase_uses_first_positive_rank_exclusively() -> None:
    """Guardrail (a): secondary positive at rank 1 (score=99) MUST NOT mask first_gold_idx at rank 4 (score=1)."""
    cands = np.array([101, 102, 103, 104, 105], dtype=np.int32)
    # Suppose session purchased [104, 102]: first_gold_idx = 3 (item 104), secondary positive = idx 1 (item 102).
    # Scores put item 102 at rank 1 (99.0), item 101 at rank 2 (50.0), item 105 at rank 3 (20.0), item 104 at rank 4 (1.0).
    scores = np.array([[50.0, 99.0, -5.0, 1.0, 20.0]], dtype=np.float64)
    split = CompactInstacartSplit(
        split_name="test",
        sids=np.array([777], dtype=np.int64),
        users=np.array(["u_test"]),
        clss=np.array(["repurchase"]),
        traps=np.array([False]),
        cands=cands.reshape(1, 5),
        first_gold_idx=np.array([3], dtype=np.int32),
        x37=np.zeros((1, 5, 37), dtype=np.float32),
        base_prior=np.zeros((1, 5), dtype=np.float32),
        pop_scores=np.zeros((1, 5)),
        bm25_scores=np.zeros((1, 5)),
        mem_pop_scores=np.zeros((1, 5)),
        mem_cnt_pop_scores=np.zeros((1, 5)),
    )
    ev = evaluate_instacart_scores(split, scores, compute_ci=False)
    # first_positive_rank MUST be 4 (rr = 0.25), NEVER 1!
    assert ev["records"][0]["best_positive_rank"] == 4
    assert ev["records"][0]["rr"] == pytest.approx(0.25)
    assert ev["summary"]["ALL"]["mrr"] == 0.25
    assert ev["summary"]["ALL"]["r1"] == 0.0
    assert ev["summary"]["ALL"]["r5"] == 1.0


def test_guardrail_b_and_c_zero_holdout_and_strictly_train_only_bm25_idf(tmp_path: Path) -> None:
    """Guardrail (b) & (c): poisoning dev_holdout OR poisoning eval-only item titles has ZERO effect on train IDF/features!"""
    dir_clean = tmp_path / "clean"
    dir_poison = tmp_path / "poison_holdout_and_eval_titles"
    dv_json_c, dv_sids, te_sids = _write_synthetic_instacart_fixture(
        dir_clean, poison_holdout=False, poison_eval_only_item_titles=False
    )
    dv_json_p, _, _ = _write_synthetic_instacart_fixture(
        dir_poison, poison_holdout=True, poison_eval_only_item_titles=True
    )

    tr_c, dv_c, gs_c, meta_c = build_stage0_train_and_dev5000(
        str(dir_clean), str(dv_json_c), log_fn=lambda _: None
    )
    tr_p, dv_p, gs_p, _ = build_stage0_train_and_dev5000(
        str(dir_poison), str(dv_json_p), log_fn=lambda _: None
    )

    assert meta_c["dev_holdout_touched"] is False
    assert meta_c["test_loaded_during_stage0_or_training"] is False
    assert meta_c["rank_convention"] == "first_positive_rank"
    assert meta_c["second_pi_guardrails"]["a_first_positive_rank_exclusively"] is True
    assert meta_c["second_pi_guardrails"]["b_raw_item_key_only_no_cross_split_clustering"] is True
    assert meta_c["second_pi_guardrails"]["c_train_only_vocabulary_and_bm25_idf"] is True
    assert list(dv_c.sids) == dv_sids

    # Guardrail (c) proof: evalonlyleaktoken* MUST NOT appear in train vocabulary, and train_avgdl / IDFs / x37 are identical!
    assert not any("evalonlyleaktoken" in w for w in gs_p.train_vocab_words.tolist())
    assert gs_c.train_avgdl == pytest.approx(gs_p.train_avgdl, abs=1e-12)
    np.testing.assert_array_equal(gs_c.train_vocab_words, gs_p.train_vocab_words)
    np.testing.assert_allclose(gs_c.train_vocab_idfs, gs_p.train_vocab_idfs, atol=1e-12)
    np.testing.assert_array_equal(tr_c.x37, tr_p.x37)
    np.testing.assert_array_equal(dv_c.x37, dv_p.x37)

    te_c, _ = build_locked_test_split(str(dir_clean), gs_c, log_fn=lambda _: None)
    te_p, _ = build_locked_test_split(str(dir_poison), gs_p, log_fn=lambda _: None)
    assert list(te_c.sids) == te_sids
    np.testing.assert_array_equal(te_c.x37, te_p.x37)


def test_vectorized_first_positive_metrics_match_exact_tie_expectation_and_bootstrap_ci(tmp_path: Path) -> None:
    dv_json, _, _ = _write_synthetic_instacart_fixture(tmp_path / "d")
    _, dv_split, _, _ = build_stage0_train_and_dev5000(str(tmp_path / "d"), str(dv_json), log_fn=lambda _: None)

    rng = np.random.default_rng(123)
    for sc in (
        rng.normal(0.0, 1.0, size=dv_split.cands.shape),
        dv_split.pop_scores,
        np.zeros(dv_split.cands.shape, dtype=np.float64),
    ):
        comp = compute_session_ranks_and_analytic_matrices(dv_split, sc)
        for i in range(dv_split.n_sessions):
            f_rk, _, ana_vec = eval_single_session_first_positive(
                int(dv_split.sids[i]), dv_split.cands[i], sc[i], int(dv_split.first_gold_idx[i])
            )
            assert int(comp["first_positive_ranks"][i]) == f_rk
            np.testing.assert_allclose(comp["analytic_mat"][i], ana_vec, atol=1e-12)

    rand_mat = rng.normal(0.3, 0.2, size=(dv_split.n_sessions, 2))
    _, lo, hi, _, _ = cluster_bootstrap_matrix(dv_split.users, rand_mat, n_boot=1000, seed=0)
    ref_ci_col0 = user_clustered_bootstrap_ci(
        [(str(u), float(v)) for u, v in zip(dv_split.users, rand_mat[:, 0])], B=1000, seed=0
    )
    assert [round(float(lo[0]), 4), round(float(hi[0]), 4)] == ref_ci_col0


@pytest.mark.parametrize("hn_weight", [0.0, 0.25])
def test_first_positive_dcn_v2_loss_matches_kuaisearch_masked_listwise_ce(hn_weight: float) -> None:
    rng = np.random.default_rng(77)
    n_sess, k_cands = 6, 8
    rows = []
    x37_arr = np.empty((n_sess, k_cands, 37), dtype=np.float32)
    bp_arr = np.empty((n_sess, k_cands), dtype=np.float32)
    golds_arr = np.empty(n_sess, dtype=np.int32)
    for i in range(n_sess):
        x = rng.normal(0.0, 1.0, size=(k_cands, 37)).astype(np.float32)
        bp = rng.normal(0.0, 1.0, size=(k_cands,)).astype(np.float32)
        g = int(rng.integers(0, k_cands))
        x37_arr[i] = x
        bp_arr[i] = bp
        golds_arr[i] = g
        rows.append(
            dict(
                sid=100 + i,
                user=f"u{i}",
                cls="repurchase",
                trap=False,
                gold_idx=g,
                base_prior=bp,
                x37=x,
                rk_mp_full=1,
            )
        )

    split = CompactInstacartSplit(
        split_name="train",
        sids=np.arange(100, 100 + n_sess, dtype=np.int64),
        users=np.array([f"u{i}" for i in range(n_sess)]),
        clss=np.array(["repurchase"] * n_sess),
        traps=np.zeros(n_sess, dtype=bool),
        cands=np.tile(np.arange(1, k_cands + 1, dtype=np.int32), (n_sess, 1)),
        first_gold_idx=golds_arr,
        x37=x37_arr,
        base_prior=bp_arr,
        pop_scores=np.zeros((n_sess, k_cands)),
        bm25_scores=np.zeros((n_sess, k_cands)),
        mem_pop_scores=np.zeros((n_sess, k_cands)),
        mem_cnt_pop_scores=np.zeros((n_sess, k_cands)),
    )
    mean_r, std_r = compute_train_zscore_stats(rows)
    mean_c, std_c = compute_train_zscore_stats_compact(split)
    np.testing.assert_allclose(mean_c, mean_r, atol=1e-6)
    np.testing.assert_allclose(std_c, std_r, atol=1e-6)

    p_ref = PackedListwiseSplit(rows, mean_r, std_r, device="cpu")
    p_ic = DenseInstacartTensorSplit(split, mean_c, std_c, device="cpu")

    torch.manual_seed(99)
    m1 = DCNv2Ranker(in_features=37, variant="proj128_dual_cross", dropout=0.0)
    m2 = DCNv2Ranker(in_features=37, variant="proj128_dual_cross", dropout=0.0)
    with torch.no_grad():
        m1.head.weight.copy_(torch.randn_like(m1.head.weight) * 0.1)
    m2.load_state_dict(m1.state_dict())

    b_sids = torch.arange(n_sess, dtype=torch.long)
    xf1, bpf1, vmask, lens, golds = p_ref.gather_padded_batch(b_sids)
    lg1, dl1 = m1(xf1, bpf1)
    loss1 = masked_listwise_ce_loss(lg1, dl1, vmask, lens, golds, hn_weight=hn_weight, l2_delta_weight=1e-4)
    loss1.backward()

    lg2, dl2 = m2(p_ic.x_std.reshape(-1, 37), p_ic.bp.reshape(-1))
    loss2 = first_positive_listwise_ce_loss(
        lg2.reshape(n_sess, k_cands),
        dl2.reshape(n_sess, k_cands),
        p_ic.first_gold_idx,
        hn_weight=hn_weight,
        l2_delta_weight=1e-4,
    )
    loss2.backward()

    torch.testing.assert_close(loss1, loss2, rtol=1e-6, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-6)


def test_catboost_single_first_positive_pool_and_unsorted_restoration() -> None:
    rng = np.random.default_rng(42)
    unsorted_sids = np.array([905, 102, 555, 301], dtype=np.int64)
    n_s, k_c = 4, 6
    x37 = rng.normal(0.0, 1.0, size=(n_s, k_c, 37)).astype(np.float32)
    golds = np.array([3, 1, 5, 0], dtype=np.int32)
    for i in range(n_s):
        x37[i, :, 0] = unsorted_sids[i] * 10 + np.arange(k_c, dtype=np.float32)

    split = CompactInstacartSplit(
        split_name="custom",
        sids=unsorted_sids,
        users=np.array([f"u{i}" for i in range(n_s)]),
        clss=np.array(["repurchase"] * n_s),
        traps=np.zeros(n_s, dtype=bool),
        cands=np.tile(np.arange(1, k_c + 1, dtype=np.int32), (n_s, 1)),
        first_gold_idx=golds,
        x37=x37,
        base_prior=np.zeros((n_s, k_c), dtype=np.float32),
        pop_scores=np.zeros((n_s, k_c)),
        bm25_scores=np.zeros((n_s, k_c)),
        mem_pop_scores=np.zeros((n_s, k_c)),
        mem_cnt_pop_scores=np.zeros((n_s, k_c)),
    )
    mat = build_catboost_pool_arrays_instacart(split)
    assert np.all(np.diff(mat["group_id"]) >= 0)
    assert float(mat["y"].sum()) == float(n_s)  # Strictly 1 first_positive_rank target per session!

    restored = restore_catboost_scores_instacart(mat["X"][:, 0], n_s, k_c, mat["perm"])
    np.testing.assert_array_equal(restored, x37[:, :, 0])


def test_end_to_end_3seed_dev5000_lock_and_test_export(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    dv_json, dv_sids, te_sids = _write_synthetic_instacart_fixture(data_dir)
    tr_split, dv_split, gs, stage0_meta = build_stage0_train_and_dev5000(
        str(data_dir), str(dv_json), log_fn=lambda _: None
    )

    p_tr = DenseInstacartTensorSplit(tr_split, gs.train_mean_37, gs.train_std_37, device="cpu")
    p_dv = DenseInstacartTensorSplit(dv_split, gs.train_mean_37, gs.train_std_37, device="cpu")

    staging_dir = tmp_path / "staging"
    for s in (0, 1, 2):
        sdir = staging_dir / f"seed_{s}"
        sdir.mkdir(parents=True)
        (sdir / f"live_s{s}.log").write_text(f"seed {s} log\n", encoding="utf-8")

        res_raw = train_and_select_dcn_v2_instacart(
            p_tr, p_dv, dv_split, seed=s, variant="raw37_parallel", epochs=2, batch_size=8, log_fn=lambda _: None
        )
        res_prj = train_and_select_dcn_v2_instacart(
            p_tr, p_dv, dv_split, seed=s, variant="proj128_dual_cross", epochs=2, batch_size=8, log_fn=lambda _: None
        )
        np.savez_compressed(
            sdir / f"dcn_v2_dev5000_s{s}.npz",
            raw37_parallel_ce_dev_scores=res_raw["dev_scores"],
            proj128_dual_cross_ce_dev_scores=res_prj["dev_scores"],
        )
        torch.save(
            {
                "raw37_parallel_ce": {"best_epoch": res_raw["best_epoch"], "state_dict": res_raw["best_state"]},
                "proj128_dual_cross_ce": {"best_epoch": res_prj["best_epoch"], "state_dict": res_prj["best_state"]},
            },
            sdir / f"dcn_v2_ckpts_s{s}.pt",
        )
        (sdir / f"dcn_v2_meta_s{s}.json").write_text(
            json.dumps(
                {
                    "seed": s,
                    "by_config": {
                        "raw37_parallel_ce": {
                            "variant": "raw37_parallel",
                            "hn_weight": 0.0,
                            "n_params": res_raw["n_params"],
                            "best_epoch_on_dev5000": res_raw["best_epoch"],
                            "best_dev5000_mrr": 0.40,
                            "best_dev5000_summary": res_raw["best_dev5000_summary"],
                            "random_seed_used": res_raw["random_seed_used"],
                            "lr": 1e-3,
                            "weight_decay": 1e-2,
                            "batch_size": 8,
                            "epochs_trained": 2,
                            "epoch_history": res_raw["epoch_history"],
                        },
                        "proj128_dual_cross_ce": {
                            "variant": "proj128_dual_cross",
                            "hn_weight": 0.0,
                            "n_params": res_prj["n_params"],
                            "best_epoch_on_dev5000": res_prj["best_epoch"],
                            "best_dev5000_mrr": 0.75,
                            "best_dev5000_summary": res_prj["best_dev5000_summary"],
                            "random_seed_used": res_prj["random_seed_used"],
                            "lr": 1e-3,
                            "weight_decay": 1e-2,
                            "batch_size": 8,
                            "epochs_trained": 2,
                            "epoch_history": res_prj["epoch_history"],
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

        cb_d6_dv = dv_split.mem_cnt_pop_scores.astype(np.float32) + 0.01 * s
        cb_d8_dv = dv_split.pop_scores.astype(np.float32)
        ev_d6 = evaluate_instacart_scores(dv_split, cb_d6_dv, compute_ci=False)["summary"]
        ev_d8 = evaluate_instacart_scores(dv_split, cb_d8_dv, compute_ci=False)["summary"]
        np.savez_compressed(
            sdir / f"catboost_dev5000_s{s}.npz",
            d6_dev_scores=cb_d6_dv,
            d8_dev_scores=cb_d8_dv,
        )
        (sdir / f"catboost_meta_s{s}.json").write_text(
            json.dumps(
                {
                    "seed": s,
                    "random_seed_used": 8600 + s,
                    "group_size_audit": {"catboost_gpu_limit": 1023, "train_group_size": 8},
                    "by_depth": {
                        "6": {
                            "iterations_trained": 500,
                            "best_ntree_on_dev5000": 500,
                            "best_dev5000_mrr": 0.85,
                            "best_dev5000_summary": ev_d6,
                            "feature_importance": [1.0] * 37,
                            "checkpoint_curve": [],
                        },
                        "8": {
                            "iterations_trained": 500,
                            "best_ntree_on_dev5000": 500,
                            "best_dev5000_mrr": 0.45,
                            "best_dev5000_summary": ev_d8,
                            "feature_importance": [1.0] * 37,
                            "checkpoint_curve": [],
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        (sdir / f"seed_done_s{s}.json").write_text(
            json.dumps({"seed": s, "catboost_wall_sec": 10.0, "dcn_v2_wall_sec": 12.0, "total_wall_sec": 22.0}),
            encoding="utf-8",
        )

    out_root = tmp_path / "out_final"
    lock_file = out_root / "dev5000_selection_lock.json"
    lock_payload = freeze_dev5000_selection_lock(str(staging_dir), str(lock_file), git_sha="abc1234")
    assert lock_payload["test_split_loaded_before_lock"] is False
    assert lock_payload["rank_convention"] == "first_positive_rank"
    assert lock_payload["catboost_yetirank"]["selected_depth"] == 6
    assert lock_payload["dcn_v2"]["selected_config"] == "proj128_dual_cross_ce"

    te_split, te_meta = build_locked_test_split(str(data_dir), gs, log_fn=lambda _: None)
    out = evaluate_and_export_locked_models(
        staging_dir=str(staging_dir),
        stage0_meta=stage0_meta,
        global_stats=gs,
        dev_split=dv_split,
        test_split=te_split,
        test_meta=te_meta,
        lock_payload=lock_payload,
        lock_file_path=str(lock_file),
        out_root_dir=str(out_root),
        git_sha="abc1234",
        cb_test_scorer_override=lambda seed, depth, ntree, sp: sp.mem_cnt_pop_scores.astype(np.float32) + 0.01 * seed,
        log_fn=lambda _: None,
    )

    for slug in ("dcn_v2", "catboost_yetirank"):
        s_obj = out[slug]
        assert s_obj["rank_convention"] == "first_positive_rank"
        assert s_obj["dev_holdout_touched"] is False
        assert s_obj["dev5000_selection_frozen_before_test"] is True
        for sl in INSTACART_SLICES:
            assert sl in s_obj["test"]["ens3"]
        for mk in METRIC_KEYS_7:
            assert mk in s_obj["test"]["ens3"]["ALL"]
            assert f"{mk}_ci95" in s_obj["test"]["ens3"]["ALL"]
        for cl in SIX_CLASSES:
            assert cl in s_obj["test"]["ens3"]

        mdir = out_root / slug
        for fn in REQUIRED_PARQUETS_TEST:
            verify_ranks_parquet(str(mdir / fn), te_sids)
        for fn in REQUIRED_PARQUETS_DEV:
            verify_ranks_parquet(str(mdir / fn), dv_sids)
        assert (mdir / "summary.json").stat().st_size > 0
        assert (mdir / "config.json").stat().st_size > 0
        assert (mdir / "dev5000_selection_lock.json").stat().st_size > 0


def test_instacart_k8s_manifests_and_driver_protocol() -> None:
    k8s_dir = Path(__file__).resolve().parents[1] / "k8s_instacart"
    for seed in (0, 1, 2):
        txt = (k8s_dir / f"pod_bl-tab-ic-s{seed}.yaml").read_text(encoding="utf-8")
        assert f"name: bl-tab-ic-s{seed}" in txt
        assert 'karpenter.sh/do-not-disrupt: "true"' in txt
        assert "karpenter.k8s.aws/instance-family: g6e" in txt
        assert "restartPolicy: Never" in txt
        assert txt.count('memory: "64Gi"') == 2
        assert txt.count('nvidia.com/gpu: "1"') == 2
        assert "/tmp/_POD_RELEASE" in txt

    drv = (k8s_dir / "pod_driver_instacart.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in drv
    assert "sleep 120" in drv
    assert "trap cleanup_on_exit EXIT" in drv
    assert "item_key_map.parquet" in drv
    assert 'BENCH_VER="${5:-v2}"' in drv
    assert "touch /tmp/_POD_RELEASE" in drv
    cleanup_block = drv.split("cleanup_on_exit()")[1].split("trap cleanup_on_exit EXIT")[0]
    assert "_POD_RELEASE" not in cleanup_block


def test_ensemble_outer_znorm_unit_variance() -> None:
    s0 = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]], dtype=np.float32)
    s1 = np.array([[2.0, 1.0, 4.0, 3.0], [-5.0, 0.0, 5.0, 10.0]], dtype=np.float32)
    ens = ensemble_instacart_seed_scores([s0, s1])
    assert ens.shape == (2, 4)
    np.testing.assert_allclose(ens.mean(axis=1), np.zeros(2), atol=1e-5)
    np.testing.assert_allclose(ens.std(axis=1), np.ones(2), atol=1e-4)
