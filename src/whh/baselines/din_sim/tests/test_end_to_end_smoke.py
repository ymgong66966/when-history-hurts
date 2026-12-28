"""End-to-end smoke tests for leak-free DIN and SIM 3-seed pipelines, Parquet schemas, and config/summary."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from whh.baselines.din_sim.data import TRAIN_CUT, write_synthetic_kuaisearch_v11_fixture
from whh.baselines.din_sim.evaluate import ALL_SLICES, METRIC_KEYS, RANKS_ARROW_SCHEMA
from whh.baselines.din_sim.train_runner import run_pipeline


@pytest.mark.parametrize("model_name", ["din", "sim"])
def test_full_3seed_pipeline_and_deliverables(tmp_path: Path, model_name: str) -> None:
    paths = write_synthetic_kuaisearch_v11_fixture(tmp_path / f"data_{model_name}")
    out_dir = tmp_path / f"out_{model_name}"
    cache_dir = tmp_path / f"clean_cache_{model_name}"

    summary = run_pipeline(
        model_name=model_name,
        data_dir=paths["data_dir"],
        dev_split_json=paths["dev_split_json"],
        out_dir=out_dir,
        v7_test_ranks_jsonl=paths["v7_test_ranks_jsonl"],
        cache_dir=cache_dir,
        seeds=(0, 1, 2),
        epochs=2,
        max_batch_size=16,
        cand_budget=512,
        max_steps_per_epoch=4,
        w2v_workers=1,
    )

    assert summary["model"] == model_name
    assert summary["dev_holdout_touched"] is False
    assert summary["raw_id_maps_loaded"] is False
    assert summary["product_key_used"] is False
    assert summary["rank_convention"] == "first_positive_rank"
    assert summary["vocab_and_w2v_manifest"]["max_observed_train_time"] < TRAIN_CUT
    assert summary["vocab_and_w2v_manifest"]["dev_or_test_rows_scanned"] == 0
    if model_name == "din":
        assert summary["ablation_loss_dev5000"] is not None
        assert set(summary["ablation_loss_dev5000"].keys()) >= {"bce", "listwise_ce", "selected_loss"}
        assert summary["alternative_loss_seed0_caveat"] is not None

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["product_key_used"] is False
    assert cfg["rank_convention"] == "first_positive_rank"
    assert cfg["dev_holdout_touched"] is False
    assert cfg["integrity_remediation"]["fix_1_product_key_removed"]["applied"] is True
    assert cfg["integrity_remediation"]["fix_2_first_positive_rank_convention"]["applied"] is True
    assert cfg["integrity_remediation"]["fix_3_train_only_lt_1546477_vocab_and_embeddings"]["applied"] is True

    v7_sids = [
        int(json.loads(line)["sid"])
        for line in paths["v7_test_ranks_jsonl"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dev_sids = [int(x) for x in json.loads(paths["dev_split_json"].read_text(encoding="utf-8"))["dev5000"]]

    for fn in ("ranks.parquet", "ranks_s0.parquet", "ranks_s1.parquet", "ranks_s2.parquet", "ranks_ens3.parquet"):
        tbl = pq.read_table(out_dir / fn)
        assert tbl.schema == RANKS_ARROW_SCHEMA
        assert tbl.num_rows == len(v7_sids)
        assert tbl["session_id"].to_pylist() == v7_sids
        assert not any(tbl["missing"].to_pylist())

    for fn in (
        "dev5000_ranks_s0.parquet",
        "dev5000_ranks_s1.parquet",
        "dev5000_ranks_s2.parquet",
        "dev5000_ranks_ens3.parquet",
    ):
        tbl = pq.read_table(out_dir / fn)
        assert tbl.schema == RANKS_ARROW_SCHEMA
        assert tbl.num_rows == len(dev_sids)
        assert tbl["session_id"].to_pylist() == dev_sids
        assert not any(tbl["missing"].to_pylist())

    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(saved["per_seed"].keys()) == {"s0", "s1", "s2"}
    for split_key in ("dev5000", "test_19790"):
        ens_split = saved["ens3"][split_key]
        assert "ALL" in ens_split and "TRAP" in ens_split
        for mk in METRIC_KEYS:
            assert mk in ens_split["ALL"]
        assert "mem_pop_mrr" in ens_split["ALL"]
        assert "vs_mem_pop" in ens_split["ALL"]
        assert "vs_mem_pop_ci" in ens_split["ALL"]
    assert "v7_alwayson_mrr" in saved["ens3"]["test_19790"]["ALL"]
    assert "vs_v7_alwayson_ci" in saved["ens3"]["test_19790"]["ALL"]
    assert set(saved["ens3"]["test_19790"].keys()).issubset(set(ALL_SLICES))
