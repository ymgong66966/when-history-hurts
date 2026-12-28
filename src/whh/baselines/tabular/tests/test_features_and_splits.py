from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from whh.baselines.tabular.features import (
    FEATURE_NAMES_37,
    _safe_parquet_path,
    augment_row_37,
    build_v7_causal_datasets,
    compute_train_zscore_stats,
    standardize_37,
    verify_split_disjointness,
)


def test_feature_names_count_is_37() -> None:
    assert len(FEATURE_NAMES_37) == 37
    assert len(set(FEATURE_NAMES_37)) == 37


def test_banned_key_maps_rejected() -> None:
    with pytest.raises(PermissionError):
        _safe_parquet_path("/tmp/ks_v11", "item_key_map.parquet")
    with pytest.raises(PermissionError):
        _safe_parquet_path("/tmp/ks_v11", "seller_key_map.parquet")


def test_augment_row_37_matches_v8_reference() -> None:
    rng = np.random.default_rng(123)
    feats = rng.normal(0.0, 1.0, size=(12, 34)).astype(np.float32)
    feats[:, 0] = 0.0
    feats[:, 1] = 0.0
    feats[2, 0] = 1.0  # bought in history
    feats[7, 1] = 1.0  # clicked in history
    bp = rng.normal(0.0, 2.0, size=(12,)).astype(np.float32)

    x37 = augment_row_37(feats, bp)
    assert x37.shape == (12, 37)
    assert x37.dtype == np.float32
    np.testing.assert_allclose(x37[:, :34], feats, atol=1e-7)
    np.testing.assert_allclose(x37[:, 34], bp - bp.mean(), atol=1e-6)
    np.testing.assert_allclose(x37[:, 35], bp - bp.max(), atol=1e-6)
    old_max = max(bp[2], bp[7])
    np.testing.assert_allclose(x37[:, 36], bp - old_max, atol=1e-6)

    # Also check when no candidate is in history (is_old all False -> col 36 is all zeros)
    feats_no_old = feats.copy()
    feats_no_old[:, 0] = 0.0
    feats_no_old[:, 1] = 0.0
    x37_no_old = augment_row_37(feats_no_old, bp)
    np.testing.assert_allclose(x37_no_old[:, 36], np.zeros(12, dtype=np.float32), atol=1e-7)


def test_train_only_zscore_stats_no_eval_leakage() -> None:
    rng = np.random.default_rng(42)
    r1 = rng.normal(2.0, 3.0, size=(15, 37)).astype(np.float32)
    r2 = rng.normal(-1.0, 0.5, size=(25, 37)).astype(np.float32)
    # Constant feature column 20 to verify eps clamping prevents division by zero
    r1[:, 20] = 1.0
    r2[:, 20] = 1.0
    train_rows = [{"x37": r1}, {"x37": r2}]

    mean_37, std_37 = compute_train_zscore_stats(train_rows, eps=1e-6)
    stacked = np.vstack([r1, r2]).astype(np.float64)
    expected_mean = stacked.mean(axis=0).astype(np.float32)
    expected_std = np.maximum(stacked.std(axis=0, ddof=0), 1e-6).astype(np.float32)
    np.testing.assert_allclose(mean_37, expected_mean, atol=1e-6)
    np.testing.assert_allclose(std_37, expected_std, atol=1e-6)
    assert float(std_37[20]) == pytest.approx(1e-6)

    z = standardize_37(stacked.astype(np.float32), mean_37, std_37)
    assert not np.isnan(z).any() and not np.isinf(z).any()
    non_const = [i for i in range(37) if i != 20]
    np.testing.assert_allclose(z[:, non_const].mean(axis=0), np.zeros(len(non_const)), atol=1e-5)
    np.testing.assert_allclose(z[:, non_const].std(axis=0), np.ones(len(non_const)), atol=1e-5)


def test_split_disjointness_guard() -> None:
    verify_split_disjointness([1, 2, 3], [4, 5], [6, 7], [8, 9])
    with pytest.raises(AssertionError, match="Split leakage"):
        verify_split_disjointness([1, 2, 3], [4, 5], [5, 7], [8, 9])
    with pytest.raises(AssertionError, match="Duplicate"):
        verify_split_disjointness([1, 1, 3], [4, 5], [6, 7], [8, 9])


def test_synthetic_end_to_end_causal_feature_builder(tmp_path: Path) -> None:
    """End-to-end synthetic parquet fixture verifying causal cutoffs and zero dev_holdout touch."""
    ks_dir = tmp_path / "ks_v11"
    ks_dir.mkdir()

    # Build 20 items
    pq.write_table(
        pa.table(
            {
                "item_key": list(range(1, 21)),
                "title": [f"电动工具钻头型号{k}" for k in range(1, 21)],
                "brand_name": [f"brand_{k % 4}" for k in range(1, 21)],
                "category_l3": [f"cat_{k % 3}" for k in range(1, 21)],
                "seller_key": [100 + (k % 5) for k in range(1, 21)],
            }
        ),
        ks_dir / "items.parquet",
    )

    labels_rows = []
    sessions_rows = []
    events_rows = []
    # 30 train (t=10..300), 6 dev (t=400..450), 4 test (t=500..530)
    sid_counter = 1000
    for i in range(30):
        sid = sid_counter + i
        t = 10 * (i + 1)
        u = f"u_{i % 5}"
        cands = [1, 2, 3, 4, 5, (i % 15) + 6]
        gold = cands[i % len(cands)]
        labels_rows.append(
            {"session_id": sid, "part": "train", "row_type": "purchase", "purchase_item_key": gold, "target_class_item": "new_category"}
        )
        sessions_rows.append(
            {"session_id": sid, "user_key": u, "time_index": t, "query": "钻头工具", "candidates": cands, "clicked": [gold], "purchased": [gold]}
        )
        events_rows.append({"user_key": u, "time_index": t, "type": "purchase", "item_key": gold})

    dev_sids = []
    for i in range(6):
        sid = 2000 + i
        dev_sids.append(sid)
        t = 400 + 10 * i
        u = f"u_{i % 5}"
        cands = [1, 2, 3, 4, 5, 10 + i]
        gold = cands[-1]
        labels_rows.append(
            {"session_id": sid, "part": "dev", "row_type": "purchase", "purchase_item_key": gold, "target_class_item": "new_category"}
        )
        sessions_rows.append(
            {"session_id": sid, "user_key": u, "time_index": t, "query": "钻头", "candidates": cands, "clicked": [gold], "purchased": [gold]}
        )

    test_sids = []
    for i in range(4):
        sid = 3000 + i
        test_sids.append(sid)
        t = 500 + 10 * i
        u = f"u_{i % 5}"
        cands = [1, 2, 3, 4, 5, 16 + i]
        gold = cands[0]
        labels_rows.append(
            {"session_id": sid, "part": "test", "row_type": "purchase", "purchase_item_key": gold, "target_class_item": "repurchase"}
        )
        sessions_rows.append(
            {"session_id": sid, "user_key": u, "time_index": t, "query": "工具", "candidates": cands, "clicked": [gold], "purchased": [gold]}
        )
        # Future event at t + 5 (MUST NOT leak into session at time t!)
        events_rows.append({"user_key": u, "time_index": t + 5, "type": "purchase", "item_key": cands[-1]})

    pq.write_table(pa.Table.from_pylist(labels_rows), ks_dir / "labels.parquet")
    pq.write_table(pa.Table.from_pylist(sessions_rows), ks_dir / "sessions.parquet")
    pq.write_table(pa.Table.from_pylist(events_rows), ks_dir / "user_events.parquet")

    # In build_v7_causal_datasets, sel_dv samples min(5000, len(valid_by['dev'])) -> all 6 dev sids here;
    # put non-overlapping holdout sids [9001, 9002] to verify disjointness check.
    dev_split_path = tmp_path / "dev_split_sids.json"
    with open(dev_split_path, "w", encoding="utf-8") as fh:
        json.dump({"dev5000": dev_sids, "dev_holdout": [9001, 9002]}, fh)

    tr, dv, te, meta = build_v7_causal_datasets(
        ks_dir=str(ks_dir),
        dev_split_sids_path=str(dev_split_path),
        v7_test_ranks_jsonl_path=None,
        log_fn=lambda _: None,
        expected_dev5000_mem_pop_mrr=None,
        expected_test_mem_pop_mrr=None,
    )
    assert len(tr) == 24  # buckets 2..9 out of 10 buckets of 30 train sessions = 24
    assert [r["sid"] for r in dv] == dev_sids
    assert [r["sid"] for r in te] == test_sids
    assert meta["dev_holdout_touched"] is False
    for r in tr + dv + te:
        assert r["x37"].shape == (6, 37)
        assert r["x37"].dtype == np.float32
        assert not np.isnan(r["x37"]).any()
