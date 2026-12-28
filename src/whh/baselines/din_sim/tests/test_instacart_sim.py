"""Unit and end-to-end benchmark-audit guardrail tests for SIM (CIKM 2020) on Instacart English Benchmark v1."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from whh.baselines.din_sim.evaluate import METRIC_KEYS
from whh.baselines.din_sim.instacart_data import (
    load_instacart_purchase_dataset,
    write_synthetic_instacart_v1_fixture,
)
from whh.baselines.din_sim.instacart_eval import (
    INSTACART_RANKS_ARROW_SCHEMA,
    SIX_CLASSES_ORDERED,
    evaluate_instacart_logits,
)
from whh.baselines.din_sim.instacart_runner import main as cli_main, run_instacart_pipeline


def test_quarantined_build_v1_hard_rejected(tmp_path: Path) -> None:
    paths = write_synthetic_instacart_v1_fixture(tmp_path / "inst_v2")
    # Force v1 in config.json -> must raise PermissionError
    (paths["data_dir"] / "config.json").write_text(
        json.dumps({"benchmark_name": "english_bench_instacart_v1", "version": "v1"}),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="Quarantined"):
        load_instacart_purchase_dataset(paths["data_dir"])


def test_guardrail_a_multi_purchase_uses_first_positive_rank_exclusively() -> None:
    """(a) Multi-purchase session where 2nd positive is ranked #1 and 1st positive (`first_gold_idx`)
    is ranked #4 MUST record `first_positive_rank == 4` (`rr=0.25`), NEVER rank=1 (`rr=1.0`),
    and exported Parquet table MUST have `first_positive_rank` column (zero `best_positive_rank`).
    """
    logits = [np.array([1.0, 9.0, 5.0, 4.0, 2.0, 0.5], dtype=np.float32)]
    meta = [
        {
            "sid": 42,
            "user_key": "u_test_1",
            "cls": "repurchase",
            "trap": False,
            "first_gold_idx": 4,
            "mp_rr": 0.25,
            "pop_rr": 0.2,
            "bm25_rr": 0.2,
            "n_old": 2,
            "n_cand": 6,
            "first_pos_in_aisle_top25": True,
        }
    ]
    summary, tbl, _, ties = evaluate_instacart_logits(logits, meta, compute_ci=False)
    assert ties["n_sessions_with_gold_ties"] == 0
    assert tbl.schema == INSTACART_RANKS_ARROW_SCHEMA
    assert "best_positive_rank" not in tbl.column_names
    assert tbl["first_positive_rank"].to_pylist() == [4]
    assert np.allclose(tbl["rr"].to_numpy(), [0.25])
    assert summary["ALL"]["mrr"] == 0.25
    assert summary["ALL"]["r1"] == 0.0
    assert summary["ALL"]["r5"] == 1.0


def test_guardrail_b_and_c_zero_product_key_and_strict_train_only_text_vocab_idf_invariance(tmp_path: Path) -> None:
    """Verifies:
      - `dev_holdout` and `item_key_map.parquet` are strictly untouched.
      - (b) Poisoning `product_key`, `purchase_product_key`, and `target_class_product` into an
        oracle cluster ID across all parquets changes ZERO bytes of features or embeddings.
      - (c) Corrupting `title`, `category_key`, `category_l1` of non-train-referenced items AND
        corrupting `query`, `user_events`, and `labels` of all `dev5000`, `dev_holdout`, and `test`
        rows changes ZERO bytes of `train_split.cand_feats` (including BM25!), `vocab_manifest`,
        or `item_w2v` on train-referenced items!
    """
    paths_a = write_synthetic_instacart_v1_fixture(tmp_path / "inst_a")
    ds_a = load_instacart_purchase_dataset(
        data_dir=paths_a["data_dir"],
        dev5000_json_path=paths_a["dev5000_json"],
        cache_dir=tmp_path / "cache_a",
        log_fn=lambda _: None,
    )

    assert ds_a.dev_holdout_touched is False
    assert ds_a.raw_id_maps_loaded is False
    assert ds_a.product_key_used is False
    assert ds_a.vocab_manifest["non_train_rows_scanned_during_fit"] == 0
    assert ds_a.n_dev_holdout_quarantined > 0

    raw_sess = pq.read_table(paths_a["data_dir"] / "sessions.parquet").to_pylist()
    holdout_sids = {int(r["session_id"]) for r in raw_sess if r["release_split"] == "dev_holdout"}
    holdout_users = {str(r["user_key"]) for r in raw_sess if r["release_split"] == "dev_holdout"}
    train_users = {str(r["user_key"]) for r in raw_sess if r["release_split"] == "train"}

    loaded_sids = (
        set(ds_a.train_split.sess_sid.tolist())
        | set(ds_a.dev5000_split.sess_sid.tolist())
        | set(ds_a.test_split.sess_sid.tolist())
    )
    assert not (loaded_sids & holdout_sids)
    assert not (set(ds_a.user_events.user_spans.keys()) & holdout_users)

    # Identify all items referenced in `train` (`train` candidates + `train` users' `< N_u` user_events)
    train_ref_iks: set[int] = set()
    for r in raw_sess:
        if r["release_split"] == "train":
            train_ref_iks.update(int(x) for x in r["candidates"])
    raw_ue = pq.read_table(paths_a["data_dir"] / "user_events.parquet").to_pylist()
    for r in raw_ue:
        if str(r["user_key"]) in train_users:
            train_ref_iks.add(int(r["item_key"]))

    # Create adversarial dataset B:
    # 1) Poison `product_key` across ALL items, labels, and user_events with future oracle leak IDs!
    # 2) Inject extra non-train-only items with novel vocabulary words ("zzznontrainleaktoken alpha beta")
    #    and corrupt non-train `sessions.query` and `user_events`!
    dir_b = tmp_path / "inst_b"
    shutil.copytree(paths_a["data_dir"], dir_b)

    items_b = pq.read_table(dir_b / "items.parquet").to_pylist()
    for r in items_b:
        r["product_key"] = 777777  # collapse all items into one poisoned product_key cluster!
        if int(r["item_key"]) not in train_ref_iks:
            r["title"] = "zzznontrainleaktoken xylophone quantum"
            r["category_key"] = "non_train_secret_aisle"
            r["category_l1"] = "non_train_secret_dept"
    # Also append a brand-new item 9999 referenced only in test/dev_holdout
    items_b.append(
        {
            "item_key": 9999,
            "product_key": 777777,
            "title": "zzznontrainleaktoken organic cream milk",
            "category_l1": "non_train_secret_dept",
            "category_l2": "non_train_secret_aisle",
            "category_l3": "non_train_secret_aisle",
            "category_key": "non_train_secret_aisle",
            "brand_name": "",
            "brand_is_null": True,
            "seller_key": -1,
            "is_non_product": False,
        }
    )
    pq.write_table(pa.Table.from_pylist(items_b), dir_b / "items.parquet")

    ue_b = pq.read_table(dir_b / "user_events.parquet").to_pylist()
    for r in ue_b:
        r["product_key"] = 777777
        if str(r["user_key"]) not in train_users:
            r["item_key"] = 9999
    pq.write_table(pa.Table.from_pylist(ue_b), dir_b / "user_events.parquet")

    sess_b = pq.read_table(dir_b / "sessions.parquet").to_pylist()
    for r in sess_b:
        # Poison all 4 ground-truth evaluation columns on EVERY split (including train!) to prove 0 feature leakage!
        r["cls"] = "new_category" if r["cls"] == "repurchase" else "repurchase"
        r["trap"] = not bool(r["trap"])
        r["n_positives_in_memory"] = 999
        r["n_old_in_candidates"] = 49
        if r["release_split"] != "train":
            r["query"] = "zzznontrainleaktoken secret query"
    pq.write_table(pa.Table.from_pylist(sess_b), dir_b / "sessions.parquet")

    lab_b = pq.read_table(dir_b / "labels.parquet").to_pylist()
    for r in lab_b:
        r["purchase_product_key"] = 777777
        r["target_class_product"] = "repurchase"
    pq.write_table(pa.Table.from_pylist(lab_b), dir_b / "labels.parquet")

    ds_b = load_instacart_purchase_dataset(
        data_dir=dir_b,
        dev5000_json_path=dir_b / "dev5000_session_ids.json",
        cache_dir=tmp_path / "cache_b",
        log_fn=lambda _: None,
    )

    assert ds_a.vocab_manifest == ds_b.vocab_manifest
    assert np.allclose(ds_a.train_split.cand_feats, ds_b.train_split.cand_feats, atol=1e-6)
    # Train candidate embeddings must be 100% bit-identical
    vecs_a = ds_a.item_w2v[ds_a.train_split.cand_item_id]
    vecs_b = ds_b.item_w2v[ds_b.train_split.cand_item_id]
    assert np.array_equal(vecs_a, vecs_b)


def test_instacart_sim_end_to_end_3seed_and_ens3_deliverables(tmp_path: Path) -> None:
    paths = write_synthetic_instacart_v1_fixture(tmp_path / "data")
    out_dir = tmp_path / "out_sim"

    summary = run_instacart_pipeline(
        data_dir=paths["data_dir"],
        out_dir=out_dir,
        model_name="sim",
        dev5000_json=paths["dev5000_json"],
        cache_dir=tmp_path / "cache",
        seeds=(0, 1, 2),
        epochs=2,
        max_batch_size=16,
        cand_budget=800,
        hist_token_budget=8192,
        max_steps_per_epoch=4,
        bootstrap_reps=100,
    )

    assert summary["model"] == "sim"
    assert summary["rank_convention"] == "first_positive_rank"
    assert summary["product_key_used"] is False
    assert summary["dev_holdout_touched"] is False
    assert summary["raw_id_maps_loaded"] is False
    assert summary["second_pi_guardrail_audit"]["check_a_first_positive_rank_exclusively"]["passed"] is True
    assert summary["second_pi_guardrail_audit"]["check_b_zero_product_key_clustering"]["passed"] is True
    assert summary["second_pi_guardrail_audit"]["check_c_train_split_only_text_vocab_w2v_idf"]["passed"] is True

    dev_sids = [int(x) for x in json.loads(paths["dev5000_json"].read_text(encoding="utf-8"))["session_ids"]]
    raw_sess = pq.read_table(paths["data_dir"] / "sessions.parquet").to_pylist()
    exp_test_sids = sorted(int(r["session_id"]) for r in raw_sess if r["release_split"] == "test")

    for fn in ("ranks.parquet", "ranks_s0.parquet", "ranks_s1.parquet", "ranks_s2.parquet", "ranks_ens3.parquet"):
        tbl = pq.read_table(out_dir / fn)
        assert tbl.schema == INSTACART_RANKS_ARROW_SCHEMA
        assert "best_positive_rank" not in tbl.column_names
        assert tbl.num_rows == len(exp_test_sids)
        assert tbl["session_id"].to_pylist() == exp_test_sids
        assert not any(tbl["missing"].to_pylist())

    for fn in (
        "dev5000_ranks_s0.parquet",
        "dev5000_ranks_s1.parquet",
        "dev5000_ranks_s2.parquet",
        "dev5000_ranks_ens3.parquet",
    ):
        tbl = pq.read_table(out_dir / fn)
        assert tbl.schema == INSTACART_RANKS_ARROW_SCHEMA
        assert "best_positive_rank" not in tbl.column_names
        assert tbl.num_rows == len(dev_sids)
        assert tbl["session_id"].to_pylist() == dev_sids
        assert not any(tbl["missing"].to_pylist())

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(saved["per_seed"].keys()) == {"s0", "s1", "s2"}
    for split_key in ("dev5000", "test"):
        ens_split = saved["ens3"][split_key]
        assert "ALL" in ens_split and "TRAP" in ens_split and "non_trap_explore" in ens_split
        for mk in METRIC_KEYS:
            assert mk in ens_split["ALL"]
            assert f"{mk}_ci" in ens_split["ALL"]
        assert "mem_cnt_pop_mrr" in ens_split["ALL"]
        assert "vs_mem_cnt_pop" in ens_split["ALL"]
        assert "vs_mem_cnt_pop_ci" in ens_split["ALL"]
        assert "vs_mem_pop_ci" in ens_split["ALL"]
        assert "vs_mem_cnt_pop_ci" in ens_split["TRAP"]
        assert "vs_pop_ci" in ens_split["TRAP"]
        assert "vs_bm25_ci" in ens_split["TRAP"]
    assert set(saved["ens3"]["test_six_class_decomposition"].keys()) == set(SIX_CLASSES_ORDERED)


def test_instacart_cli_smoke_and_k8s_contract() -> None:
    res = cli_main(["--model", "sim", "--smoke", "--seeds", "0"])
    assert res["dev_holdout_touched"] is False
    assert res["product_key_used"] is False
    assert res["rank_convention"] == "first_positive_rank"
    assert res["ens3"]["test"]["ALL"]["mrr"] > 0.0

    k8s_dir = Path(__file__).resolve().parents[1] / "k8s"
    yaml_txt = (k8s_dir / "bl-sim-instacart.yaml").read_text(encoding="utf-8")
    assert 'karpenter.sh/do-not-disrupt: "true"' in yaml_txt
    assert yaml_txt.count('memory: "64Gi"') == 2
    assert "/tmp/_POD_RELEASE" in yaml_txt

    drv_txt = (k8s_dir / "pod_driver_instacart.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in drv_txt
    assert "trap cleanup_on_exit EXIT" in drv_txt
    assert "english_bench/build/v2" in drv_txt
    assert "baselines_v2_instacart_v2/sim" in drv_txt
    assert "first_positive_rank" in drv_txt
    assert "instacart_train_only_sppmi_w2v_128d_clean_v2.npz" in drv_txt
