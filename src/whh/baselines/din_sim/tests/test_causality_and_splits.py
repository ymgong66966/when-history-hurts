"""Unit tests for strict `< T` bisect slicing, split disjointness, and benchmark-audit Item 37 audit guards."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from whh.baselines.din_sim.data import (
    TRAIN_CUT,
    UserEventsIndex,
    assert_safe_cache_path,
    assert_safe_parquet_path,
    assert_zero_split_overlap,
    load_kuaisearch_purchase_dataset,
    write_synthetic_kuaisearch_v11_fixture,
)
from whh.baselines.din_sim.evaluate import evaluate_session_logits, first_positive_rank_of_gold


def test_banned_raw_key_maps_and_contaminated_w2v_caches_rejected() -> None:
    with pytest.raises(PermissionError):
        assert_safe_parquet_path("/tmp/ks_v11/item_key_map.parquet")
    with pytest.raises(PermissionError):
        assert_safe_parquet_path("/tmp/ks_v11/seller_key_map.parquet")
    assert assert_safe_parquet_path("/tmp/ks_v11/items.parquet").name == "items.parquet"

    for bad_cache in (
        "/tmp/prodsearch_v2",
        "/tmp/kuaisearch/cache/prodsearch_v1/w2v.npy",
        "/tmp/kuai_w2v_v2_v420888_dim128_mc5_seed0.npy",
        "/tmp/kuaisearch_csr_v420887_mf5.npz",
    ):
        with pytest.raises(PermissionError):
            assert_safe_cache_path(bad_cache)
    assert assert_safe_cache_path("/tmp/ks_clean_w2v_lt1546477").name == "ks_clean_w2v_lt1546477"


def test_strict_lt_T_bisect_and_same_session_exclusion_and_uncapped_depth() -> None:
    n_catalog = 400
    needed_keys = np.arange(1, n_catalog + 1, dtype=np.int64)
    item_cat = np.full(n_catalog + 1, 2, dtype=np.int32)
    item_brand = np.full(n_catalog + 1, 2, dtype=np.int32)
    item_raw_seller = np.ones(n_catalog + 1, dtype=np.int64)

    users, sids, times, types, iks = [], [], [], [], []
    for step in reversed(range(320)):
        users.append("u1")
        sids.append(step + 1)
        times.append(1000 + step)
        types.append("purchase" if step % 5 == 0 else "click")
        iks.append((step % n_catalog) + 1)

    target_sid = 9999
    target_T = 1500
    users.append("u1"); sids.append(target_sid); times.append(1400); types.append("click"); iks.append(77)
    users.append("u1"); sids.append(target_sid); times.append(target_T); types.append("purchase"); iks.append(88)
    users.append("u1"); sids.append(8888); times.append(target_T); types.append("click"); iks.append(89)
    users.append("u1"); sids.append(10001); times.append(1600); types.append("purchase"); iks.append(99)

    ue = UserEventsIndex.from_raw_events(
        users=users,
        sids=sids,
        times=times,
        types=types,
        item_keys=iks,
        needed_item_keys_sorted=needed_keys,
        item_cat=item_cat,
        item_brand=item_brand,
        item_raw_seller=item_raw_seller,
    )

    sliced = ue.slice_indices_strictly_before("u1", T=target_T, session_id=target_sid)
    assert len(sliced) == 320
    assert np.all(ue.ev_time[sliced] < target_T)
    assert np.all(ue.ev_sid[sliced] != target_sid)
    assert np.all(np.diff(ue.ev_time[sliced]) >= 0)

    assert len(ue.slice_indices_strictly_before("u_unknown", T=target_T, session_id=1)) == 0
    assert len(ue.slice_indices_strictly_before("u1", T=1000, session_id=1)) == 0


def test_zero_split_overlap_guard(tmp_path: Path) -> None:
    assert_zero_split_overlap([1, 2], [3, 4], [5, 6], [7, 8])
    with pytest.raises(AssertionError, match="Split leakage detected between dev5000 and dev_holdout"):
        assert_zero_split_overlap([1, 2], [3, 5], [5, 6], [7, 8])
    with pytest.raises(AssertionError, match="Split leakage detected between train and test_19790"):
        assert_zero_split_overlap([1, 8], [3, 4], [5, 6], [7, 8])

    paths = write_synthetic_kuaisearch_v11_fixture(tmp_path / "syn")
    ds = load_kuaisearch_purchase_dataset(
        data_dir=paths["data_dir"],
        dev_split_json_path=paths["dev_split_json"],
        v7_test_ranks_jsonl_path=paths["v7_test_ranks_jsonl"],
        w2v_workers=1,
        log_fn=lambda _: None,
    )
    dev_obj = json.loads(paths["dev_split_json"].read_text(encoding="utf-8"))
    holdout_set = set(dev_obj["dev_holdout"])
    assert ds.dev_holdout_touched is False
    assert ds.raw_id_maps_loaded is False
    assert ds.product_key_used is False
    assert ds.vocab_manifest["max_observed_train_time"] < TRAIN_CUT
    assert ds.vocab_manifest["dev_or_test_rows_scanned"] == 0
    assert_zero_split_overlap(
        ds.train_split.sess_sid.tolist(),
        ds.dev5000_split.sess_sid.tolist(),
        holdout_set,
        ds.test_split.sess_sid.tolist(),
    )
    assert int(ds.item_cat.max()) < ds.n_cats
    assert int(ds.item_brand.max()) < ds.n_brands


def test_product_key_future_oracle_completely_ignored(tmp_path: Path) -> None:
    """Adversarial Audit 1 regression test: planting a future-label `product_key` oracle
    in `items.parquet` vs dropping `product_key` completely produces bit-identical datasets.
    """
    p_oracle = write_synthetic_kuaisearch_v11_fixture(tmp_path / "with_oracle")
    d_clean = tmp_path / "no_product_key"
    shutil.copytree(p_oracle["data_dir"], d_clean)

    # Corrupt `with_oracle/items.parquet` so all test purchased items share `product_key=777777` with hot train items
    test_pos_iks = {
        int(r["purchase_item_key"])
        for r in pq.read_table(p_oracle["data_dir"] / "labels.parquet").to_pylist()
        if r["part"] == "test"
    }
    oracle_items = pq.read_table(p_oracle["data_dir"] / "items.parquet").to_pylist()
    for idx, row in enumerate(oracle_items):
        row["product_key"] = 777777 if (row["item_key"] in test_pos_iks or idx < 10) else (900_000 + idx)
    pq.write_table(pa.Table.from_pylist(oracle_items), p_oracle["data_dir"] / "items.parquet")

    # Strip `product_key` / `purchase_product_key` / `target_class_product` columns completely from `d_clean`
    for fn, drop_cols in (
        ("items.parquet", ["product_key"]),
        ("labels.parquet", ["purchase_product_key", "target_class_product"]),
        ("user_events.parquet", ["product_key"]),
    ):
        tbl = pq.read_table(d_clean / fn)
        keep = [c for c in tbl.column_names if c not in drop_cols]
        pq.write_table(tbl.select(keep), d_clean / fn)

    ds_oracle = load_kuaisearch_purchase_dataset(
        data_dir=p_oracle["data_dir"],
        dev_split_json_path=p_oracle["dev_split_json"],
        v7_test_ranks_jsonl_path=p_oracle["v7_test_ranks_jsonl"],
        w2v_workers=1,
        log_fn=lambda _: None,
    )
    ds_no_pk = load_kuaisearch_purchase_dataset(
        data_dir=d_clean,
        dev_split_json_path=d_clean / "dev_split_sids.json",
        v7_test_ranks_jsonl_path=d_clean / "v7_alwayson_test_ranks.jsonl",
        w2v_workers=1,
        log_fn=lambda _: None,
    )

    assert np.array_equal(ds_oracle.train_split.cand_feats, ds_no_pk.train_split.cand_feats)
    assert np.array_equal(ds_oracle.dev5000_split.cand_feats, ds_no_pk.dev5000_split.cand_feats)
    assert np.array_equal(ds_oracle.test_split.cand_feats, ds_no_pk.test_split.cand_feats)
    assert np.array_equal(ds_oracle.item_w2v, ds_no_pk.item_w2v)


def test_strict_lt_train_cut_vocab_and_w2v_invariance_to_dev_test_tokens(tmp_path: Path) -> None:
    """Adversarial Audit 3 regression test: high-frequency tokens/categories/brands that
    appear ONLY in `time_index >= 1,546,477` (cold dev/test items and dev/test queries)
    never enter Jieba `word_to_id`, Word2Vec, BM25 IDF, or categorical ID vocabularies.
    """
    base_paths = write_synthetic_kuaisearch_v11_fixture(tmp_path / "base")
    mut_dir = tmp_path / "mutated_dev_test"
    shutil.copytree(base_paths["data_dir"], mut_dir)

    # Add 12 brand-new cold items (9000..9011) that NEVER appear in `< TRAIN_CUT`, with repeated token >= 5x
    leaked_tok = "超导未来独有词"
    items_rows = pq.read_table(mut_dir / "items.parquet").to_pylist()
    cold_iks = list(range(9000, 9012))
    for ik in cold_iks:
        items_rows.append(
            {
                "item_key": ik,
                "product_key": ik,
                "title": f"{leaked_tok} {leaked_tok} 专款{ik}",
                "category_l1": leaked_tok,
                "category_l2": leaked_tok,
                "category_l3": "未来专属新类目",
                "category_key": "未来专属新类目",
                "brand_name": "未来专属新品牌",
                "brand_is_null": "False",
                "seller_key": 999999,
                "is_non_product": False,
            }
        )
    pq.write_table(pa.Table.from_pylist(items_rows), mut_dir / "items.parquet")

    # Inject these cold items and `leaked_tok` query into EVERY dev & test session (`time_index >= TRAIN_CUT`)
    sess_rows = pq.read_table(mut_dir / "sessions.parquet").to_pylist()
    for sr in sess_rows:
        if int(sr["time_index"]) >= TRAIN_CUT:
            sr["query"] = f"{leaked_tok} {leaked_tok}"
            # Keep existing purchased positive in candidates while appending cold items
            sr["candidates"] = list(sr["candidates"]) + cold_iks[:6]
    pq.write_table(pa.Table.from_pylist(sess_rows), mut_dir / "sessions.parquet")

    # Recompute v7 trap reference for `mut_dir` test sessions
    labels_rows = pq.read_table(mut_dir / "labels.parquet").to_pylist()
    ue_rows = pq.read_table(mut_dir / "user_events.parquet").to_pylist()
    first_te = {}
    for r in labels_rows:
        if r["part"] == "test":
            first_te.setdefault(r["session_id"], r)
    ue_by_u: dict[str, list[tuple[int, int]]] = {}
    for r in ue_rows:
        ue_by_u.setdefault(r["user_key"], []).append((r["time_index"], r["item_key"]))
    ses_te = sorted([r for r in sess_rows if r["part"] == "test"], key=lambda r: (r["time_index"], r["session_id"]))
    with open(mut_dir / "v7_alwayson_test_ranks.jsonl", "w", encoding="utf-8") as fh:
        for idx_r, sr in enumerate(ses_te):
            sid = sr["session_id"]
            hu = ue_by_u.get(sr["user_key"], [])
            hk = {ik for ti, ik in hu if ti < sr["time_index"]}
            g0 = first_te[sid]["purchase_item_key"]
            trap = any(c in hk for c in sr["candidates"]) and (g0 not in hk)
            rk_ref = 1 + (idx_r % 4)
            fh.write(
                json.dumps(
                    {
                        "sid": sid,
                        "user": sr["user_key"],
                        "cls": first_te[sid]["target_class_item"],
                        "trap": trap,
                        "rk": rk_ref,
                        "rr": 1.0 / rk_ref,
                        "mp_rk": rk_ref + 1,
                        "mp_rr": 1.0 / (rk_ref + 1),
                    }
                )
                + "\n"
            )

    cache_base = tmp_path / "cache_base"
    cache_mut = tmp_path / "cache_mut"
    ds_base = load_kuaisearch_purchase_dataset(
        data_dir=base_paths["data_dir"],
        dev_split_json_path=base_paths["dev_split_json"],
        v7_test_ranks_jsonl_path=base_paths["v7_test_ranks_jsonl"],
        cache_dir=cache_base,
        w2v_workers=1,
        log_fn=lambda _: None,
    )
    ds_mut = load_kuaisearch_purchase_dataset(
        data_dir=mut_dir,
        dev_split_json_path=mut_dir / "dev_split_sids.json",
        v7_test_ranks_jsonl_path=mut_dir / "v7_alwayson_test_ranks.jsonl",
        cache_dir=cache_mut,
        w2v_workers=1,
        log_fn=lambda _: None,
    )

    vocab_base = json.loads((cache_base / f"train_vocab_lt{TRAIN_CUT}_mf5.json").read_text(encoding="utf-8"))
    vocab_mut = json.loads((cache_mut / f"train_vocab_lt{TRAIN_CUT}_mf5.json").read_text(encoding="utf-8"))
    w2v_base = np.load(cache_base / f"train_w2v_lt{TRAIN_CUT}_dim128_mc5_ep3_seed0.npy")
    w2v_mut = np.load(cache_mut / f"train_w2v_lt{TRAIN_CUT}_dim128_mc5_ep3_seed0.npy")

    # 100% bit-for-bit invariance of train vocab, W2V weights, category/brand/seller counts, and train features!
    assert vocab_base["word_to_id"] == vocab_mut["word_to_id"]
    for tok in ("超导", "未来", "独有", leaked_tok):
        assert tok not in vocab_mut["word_to_id"]
    assert np.array_equal(w2v_base, w2v_mut)
    assert ds_base.n_cats == ds_mut.n_cats
    assert ds_base.n_brands == ds_mut.n_brands
    assert ds_base.n_sellers == ds_mut.n_sellers
    assert np.array_equal(ds_base.train_split.cand_feats, ds_mut.train_split.cand_feats)


def test_multi_purchase_uses_first_positive_rank_not_best_positive_rank() -> None:
    """Adversarial Audit 2 regression test: when a multi-purchase session has a secondary
    positive scored at rank 1 (`score=10.0`) while `first_gold_idx` is scored at rank 4
    (`score=1.0`), `evaluate_session_logits` and `ranks_table` MUST report rank 4 (`rr=0.25`),
    NEVER rank 1 (`rr=1.0`).
    """
    # Candidate scores: idx 1 (secondary purchase) has top score 10.0 (rank 1);
    # idx 3 (`first_gold_idx`) has score 1.0 (3 candidates strictly higher -> rank 4).
    scores = np.array([5.0, 10.0, 3.0, 1.0, -2.0], dtype=np.float32)
    rk, had_tie = first_positive_rank_of_gold(scores, first_gold_idx=3)
    assert rk == 4 and had_tie is False

    # Exact float tie break: all 5 scores equal -> position 3 gets deterministic rank 1 + 0 + 3 = 4 (NOT rank 1!)
    rk_tie, had_tie2 = first_positive_rank_of_gold(np.zeros(5, dtype=np.float32), first_gold_idx=3)
    assert rk_tie == 4 and had_tie2 is True

    meta = [
        {
            "sid": 42,
            "user_key": "u_multi",
            "cls": "repurchase",
            "trap": False,
            "first_gold_idx": 3,
            "mp_rr": 0.25,
            "v7_alwayson_rr": 0.5,
        }
    ]
    summary, ranks_tbl, _, tie_diag = evaluate_session_logits([scores], meta, compute_ci=False, include_v7_ref=True)
    assert summary["ALL"]["mrr"] == 0.25
    assert summary["ALL"]["r1"] == 0.0
    assert summary["ALL"]["r5"] == 1.0
    assert ranks_tbl["best_positive_rank"].to_pylist() == [4]
    assert ranks_tbl["rr"].to_pylist() == [0.25]
    assert tie_diag["n_sessions_with_gold_ties"] == 0


def test_singleton_brand_vocab_bounds_regression(tmp_path: Path) -> None:
    paths = write_synthetic_kuaisearch_v11_fixture(tmp_path / "syn_singleton")
    items_tbl = pq.read_table(paths["data_dir"] / "items.parquet").to_pylist()
    for idx in range(5):
        items_tbl[idx]["brand_name"] = f"AAA_Singleton_{idx}"
    pq.write_table(pa.Table.from_pylist(items_tbl), paths["data_dir"] / "items.parquet")

    ds = load_kuaisearch_purchase_dataset(
        data_dir=paths["data_dir"],
        dev_split_json_path=paths["dev_split_json"],
        v7_test_ranks_jsonl_path=paths["v7_test_ranks_jsonl"],
        w2v_workers=1,
        log_fn=lambda _: None,
    )
    assert int(ds.item_brand.min()) >= 0
    assert int(ds.item_brand.max()) < ds.n_brands


def test_pod_yamls_contract() -> None:
    k8s_dir = Path(__file__).resolve().parents[1] / "k8s"
    for pod_name in ("bl-din-ks", "bl-sim-ks"):
        txt = (k8s_dir / f"{pod_name}.yaml").read_text(encoding="utf-8")
        assert f"name: {pod_name}" in txt
        assert "namespace: datascience" in txt
        assert "owner: baseline-modeling" in txt
        assert 'karpenter.sh/do-not-disrupt: "true"' in txt
        assert "karpenter.k8s.aws/instance-family: g6e" in txt
        assert "serviceAccountName: default-editor" in txt
        assert "restartPolicy: Never" in txt
        assert 'memory: "64Gi"' in txt
        assert txt.count('memory: "64Gi"') == 2
        assert txt.count('ephemeral-storage: "150Gi"') == 2
        assert "/tmp/_POD_RELEASE" in txt
        assert "14400" in txt
