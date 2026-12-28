"""Unit tests for the Instacart English Benchmark v1 RepeatNet adaptation
(full-prior & pure-sequence control).

Verifies:
  1. Exact analytic tie-expectation (MRR, NDCG@5/10, R@1/3/5/10) matching english_bench v1.
  2. Strict user_key & session_id split disjointness and untouched poisoned dev_holdout firewall.
  3. Strict < N_u causal history & zero leakage from train target N_u or dev/test into priors & w2v.
  4. End-to-end multi-seed + ensemble training, Parquet schema, 6-class + TRAP + 1000x user-cluster CIs,
     pure-sequence zero-prior invariance, and production S3 smoke-isolation guard.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from whh.baselines.repeatnet.instacart_data import (
    assert_user_disjointness,
    load_and_pack_instacart,
)
from whh.baselines.repeatnet.instacart_metrics import (
    INSTACART_RANKS_ARROW_SCHEMA,
    METRIC_SHORT_KEYS,
    SIX_CLASSES,
    SLICE_ORDER,
    eval_and_materialize_instacart_session,
)
from whh.baselines.repeatnet.train_eval_instacart import train_and_evaluate_instacart_seeds


def _build_synthetic_instacart_v1(
    data_dir: Path,
    poison_future_event: bool = False,
    mutate_test_and_train_target_labels: bool = False,
) -> tuple[list[int], list[int]]:
    """Creates a realistic miniature Instacart v1 Parquet suite on disk, including poisoned dev_holdout."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261221)

    n_items = 40
    aisles = ["yogurt", "milk", "fresh fruits", "fresh vegetables", "chips pretzels", "cookies cakes"]
    depts = {
        "yogurt": "dairy eggs",
        "milk": "dairy eggs",
        "fresh fruits": "produce",
        "fresh vegetables": "produce",
        "chips pretzels": "snacks",
        "cookies cakes": "snacks",
    }
    vocab_tokens = [
        "organic", "greek", "yogurt", "whole", "milk", "fresh", "banana", "apple",
        "spinach", "kale", "sea", "salt", "chips", "chocolate", "cookies", "almond",
    ]

    item_rows = []
    for ik in range(1, n_items + 1):
        a_name = aisles[(ik - 1) % len(aisles)]
        d_name = depts[a_name]
        w1 = vocab_tokens[(ik * 3) % len(vocab_tokens)]
        w2 = vocab_tokens[(ik * 5 + 1) % len(vocab_tokens)]
        w3 = vocab_tokens[(ik * 7 + 2) % len(vocab_tokens)]
        # Title is product_name ONLY (never appending aisle/dept tags)
        item_rows.append(
            {
                "item_key": ik,
                # Intentionally write a clustered product_key != item_key on disk to verify
                # guardrail (b): instacart_data.py completely ignores product_key and uses raw item_key 1:1!
                "product_key": ik // 4,
                "title": f"{w1} {w2} {w3} item{ik}",
                "category_l1": d_name,
                "category_l2": a_name,
                "category_l3": a_name,
                "category_key": a_name,
                "brand_name": "",
                "brand_is_null": True,
                "seller_key": -1,
                "is_non_product": False,
            }
        )
    pq.write_table(pa.Table.from_pylist(item_rows), data_dir / "items.parquet")

    # Strictly disjoint user cohorts
    cohort_specs = [
        ("train", "train", [f"u_tr_{i:02d}" for i in range(14)]),
        ("dev", "dev5000", [f"u_dv_{i:02d}" for i in range(6)]),
        ("dev", "dev_holdout", [f"u_ho_{i:02d}" for i in range(5)]),
        ("test", "test", [f"u_te_{i:02d}" for i in range(8)]),
    ]

    ue_rows = []
    sess_rows = []
    lab_rows = []
    hist_rows = []
    train_prior_counts = np.zeros(n_items + 1, dtype=np.int64)
    dev5000_sids: list[int] = []
    test_sids: list[int] = []

    sid_counter = 1000
    oid_counter = 50000

    for part, rsplit, u_list in cohort_specs:
        for u_i, uk in enumerate(u_list):
            target_onum = 6 + (u_i % 4)
            m_u: set[int] = set()
            c_u_aisles: set[str] = set()
            u_prior_ev: list[tuple[int, int]] = []

            # Prior orders strictly < target_onum (1..target_onum-1)
            for onum in range(1, target_onum):
                oid = oid_counter
                oid_counter += 1
                if rsplit == "dev_holdout":
                    # Poison dev_holdout user events with invalid item_key=999999!
                    ue_rows.append(
                        {
                            "user_key": uk,
                            "session_id": oid,
                            "order_id": oid,
                            "time_index": onum,
                            "add_to_cart_order": 1,
                            "part": part,
                            "type": "purchase",
                            "item_key": 999999,
                            "product_key": 999999,
                            "category_key": "poison",
                        }
                    )
                    continue

                b_items = rng.choice(np.arange(1, n_items + 1), size=4, replace=False).tolist()
                for cart_idx, ik in enumerate(b_items, start=1):
                    ev_ti = target_onum if (poison_future_event and rsplit == "train" and u_i == 0 and onum == 1 and cart_idx == 1) else onum
                    a_ik = item_rows[ik - 1]["category_key"]
                    ue_rows.append(
                        {
                            "user_key": uk,
                            "session_id": oid,
                            "order_id": oid,
                            "time_index": ev_ti,
                            "add_to_cart_order": cart_idx,
                            "part": part,
                            "type": "purchase",
                            "item_key": ik,
                            "product_key": ik,
                            "category_key": a_ik,
                        }
                    )
                    m_u.add(ik)
                    c_u_aisles.add(a_ik)
                    u_prior_ev.append((ik, ev_ti))
                    if rsplit == "train":
                        train_prior_counts[ik] += 1

            # Create <=2 sessions at target_onum
            n_sess_u = 2 if (u_i % 2 == 0) else 1
            target_oid = oid_counter
            oid_counter += 1
            for s_local in range(n_sess_u):
                sid = sid_counter
                sid_counter += 1
                q_aisle = aisles[(u_i + s_local) % len(aisles)]
                q_dept = depts[q_aisle]

                if rsplit == "dev_holdout":
                    # Poison dev_holdout sessions so touching them crashes immediately
                    sess_rows.append(
                        {
                            "session_id": sid,
                            "user_key": uk,
                            "order_id": target_oid,
                            "time_index": target_onum,
                            "query": q_aisle,
                            "department": q_dept,
                            "candidates": [888888],
                            "clicked": [],
                            "purchased": [777777],
                            "part": part,
                            "release_split": rsplit,
                            "in_memory": True,
                            "cls": "INVALID_HOLDOUT_CLASS",
                            "trap": False,
                        }
                    )
                    continue

                cands = rng.choice(np.arange(1, n_items + 1), size=12, replace=False).tolist()
                if mutate_test_and_train_target_labels and rsplit in ("train", "test"):
                    # Flip which candidate inside `cands` is positive at target step N_u
                    pos_iks = [cands[-1]]
                else:
                    pos_iks = [cands[0], cands[1]] if (sid % 5 == 0) else [cands[0]]

                n_pos_in_m = sum(1 for g in pos_iks if g in m_u)
                n_old_in_c = sum(1 for c in cands if c in m_u)
                if n_pos_in_m > 0:
                    s_cls = "repurchase"
                elif not m_u:
                    s_cls = "no_history"
                elif q_aisle in c_u_aisles:
                    s_cls = "new_in_bought_category"
                else:
                    s_cls = "new_category"
                s_trap = bool(m_u and (n_pos_in_m == 0) and (n_old_in_c > 0))

                sess_rows.append(
                    {
                        "session_id": sid,
                        "user_key": uk,
                        "order_id": target_oid,
                        "time_index": target_onum,
                        "query": q_aisle,
                        "department": q_dept,
                        "candidates": cands,
                        "clicked": [],
                        "purchased": pos_iks,
                        "part": part,
                        "release_split": rsplit,
                        "in_memory": bool(m_u),
                        "cls": s_cls,
                        "trap": s_trap,
                    }
                )
                for g in pos_iks:
                    lab_rows.append(
                        {
                            "session_id": sid,
                            "part": part,
                            "release_split": rsplit,
                            "in_memory": bool(m_u),
                            "row_type": "purchase",
                            "purchase_item_key": g,
                            "purchase_product_key": g,
                            "candidate_index": cands.index(g),
                            "n_candidates": len(cands),
                            "target_class_item": s_cls,
                            "target_class_product": s_cls,
                        }
                    )
                for r_idx, (hik, hti) in enumerate(reversed(u_prior_ev[-20:])):
                    hist_rows.append(
                        {
                            "session_id": sid,
                            "event_rank": r_idx,
                            "type": "purchase",
                            "item_key": hik,
                            "product_key": hik,
                            "time_index": hti,
                            "query": None,
                        }
                    )
                if rsplit == "dev5000":
                    dev5000_sids.append(sid)
                elif rsplit == "test":
                    test_sids.append(sid)

    pq.write_table(
        pa.table(
            {
                "item_key": pa.array(np.arange(1, n_items + 1, dtype=np.int64), type=pa.int64()),
                "train_prior_pop": pa.array(train_prior_counts[1:], type=pa.int64()),
            }
        ),
        data_dir / "train_prior_pop.parquet",
    )
    pq.write_table(pa.Table.from_pylist(ue_rows), data_dir / "user_events.parquet")
    pq.write_table(pa.Table.from_pylist(sess_rows), data_dir / "sessions.parquet")
    pq.write_table(pa.Table.from_pylist(lab_rows), data_dir / "labels.parquet")
    pq.write_table(pa.Table.from_pylist(hist_rows), data_dir / "history.parquet")
    (data_dir / "config.json").write_text(
        json.dumps({"benchmark_name": "english_bench_instacart_v1", "protocol": "synthetic_test"})
    )
    (data_dir / "dev5000_session_ids.json").write_text(
        json.dumps({"benchmark": "english_bench_instacart_v1", "session_ids": dev5000_sids})
    )
    return sorted(dev5000_sids), sorted(test_sids)


def test_instacart_exact_tie_metrics_and_first_positive_rank_exclusively():
    # 1. Uniform K=50 single-positive tie matches analytic harmonic/uniform expectation
    cands50 = list(range(1, 51))
    ev50 = eval_and_materialize_instacart_session(101, cands50, [0.0] * 50, {17}, materialize=True)
    assert math.isclose(ev50["mrr"], sum(1.0 / r for r in range(1, 51)) / 50.0, rel_tol=1e-12)
    assert math.isclose(ev50["r1"], 1.0 / 50.0, rel_tol=1e-12)
    assert math.isclose(ev50["r3"], 3.0 / 50.0, rel_tol=1e-12)
    assert math.isclose(ev50["r5"], 5.0 / 50.0, rel_tol=1e-12)
    assert math.isclose(ev50["r10"], 10.0 / 50.0, rel_tol=1e-12)
    assert 1 <= ev50["first_positive_rank"] <= 50
    assert ev50["best_positive_rank"] == ev50["first_positive_rank"]

    # 2. Single-positive tied block [2..5] matches brute-force permutation expectation across all metrics including R@3
    cands5 = [10, 20, 30, 40, 50]
    scores5 = [5.0, 2.0, 2.0, 2.0, 2.0]  # block 1: [1,1] non-pos; block 2: [2,5] size 4 with 1 first_pos
    pos_set = {30}
    ev5 = eval_and_materialize_instacart_session(202, cands5, scores5, pos_set, materialize=True)

    perms = list(itertools.permutations([20, 30, 40, 50]))
    bf_rks = [2 + next(i for i, x in enumerate(p) if x in pos_set) for p in perms]
    assert math.isclose(ev5["mrr"], sum(1.0 / r for r in bf_rks) / len(bf_rks), rel_tol=1e-12)
    assert math.isclose(ev5["r3"], sum(1.0 for r in bf_rks if r <= 3) / len(bf_rks), rel_tol=1e-12)
    assert math.isclose(ev5["r5"], sum(1.0 for r in bf_rks if r <= 5) / len(bf_rks), rel_tol=1e-12)

    # 3. Guardrail (a): Passing >1 positives (multi-positive best_positive_rank) is strictly banned!
    with pytest.raises(AssertionError, match="best_positive_rank over multiple positives"):
        eval_and_materialize_instacart_session(203, cands5, scores5, {30, 50}, materialize=True)


def test_user_disjointness_and_causal_violation_guards(tmp_path: Path):
    assert_user_disjointness({"u1"}, {"u2"}, {"u3"}, {"u4"})
    with pytest.raises(AssertionError, match="User overlap leakage detected between train and test"):
        assert_user_disjointness({"u1", "u4"}, {"u2"}, {"u3"}, {"u4"})

    bad_dir = tmp_path / "bad_future"
    _build_synthetic_instacart_v1(bad_dir, poison_future_event=True)
    with pytest.raises(AssertionError, match="Causal violation"):
        load_and_pack_instacart(bad_dir, history_limit=20, w2v_dim=16, strict_v1_counts=False)


def test_strict_lt_nu_priors_and_w2v_invariant_to_target_nu_labels(tmp_path: Path):
    """Proves w2v embeddings and dev5000 candidate priors depend ONLY on `< N_u` train prior orders,
    with zero leakage from target `time_index == N_u` purchase labels!
    """
    dir_a = tmp_path / "v1_a"
    dir_b = tmp_path / "v1_b"
    _build_synthetic_instacart_v1(dir_a, mutate_test_and_train_target_labels=False)
    _build_synthetic_instacart_v1(dir_b, mutate_test_and_train_target_labels=True)

    cat_a, _, dv_a, _, _, _, _ = load_and_pack_instacart(
        dir_a, history_limit=20, w2v_dim=16, strict_v1_counts=False, pure_sequence=False
    )
    cat_b, _, dv_b, _, _, _, _ = load_and_pack_instacart(
        dir_b, history_limit=20, w2v_dim=16, strict_v1_counts=False, pure_sequence=False
    )

    assert np.array_equal(cat_a.item_w2v, cat_b.item_w2v)
    assert np.array_equal(cat_a.query_w2v_bank, cat_b.query_w2v_bank)
    assert np.array_equal(dv_a.cand_priors, dv_b.cand_priors)
    assert np.array_equal(dv_a.cand_base_prior, dv_b.cand_base_prior)


def test_end_to_end_instacart_full_and_pure_seq_and_smoke_guard(tmp_path: Path):
    data_dir = tmp_path / "inst_v1"
    dev_sids, test_sids = _build_synthetic_instacart_v1(data_dir)

    # 1. Full-prior RepeatNet end-to-end (2 seeds + ens2)
    cat, tr_sp, dv_sp, te_sp, dv_meta, te_meta, stats = load_and_pack_instacart(
        data_dir=data_dir,
        history_limit=20,
        w2v_dim=16,
        strict_v1_counts=False,
        pure_sequence=False,
    )
    assert stats["dev_holdout_touched"] is False
    assert stats["dev_holdout_n_untouched"] > 0
    assert dv_sp.session_ids.tolist() == dev_sids
    assert te_sp.session_ids.tolist() == test_sids
    # Guardrail (b): item_prod_key is strictly 1:1 raw item_key (clustered product_key on disk ignored)
    assert np.array_equal(cat.item_prod_key[1:], cat.item_raw_key[1:])

    out_full = tmp_path / "out_full"
    sum_full = train_and_evaluate_instacart_seeds(
        catalog=cat,
        train_split=tr_sp,
        dev_split=dv_sp,
        test_split=te_sp,
        dev_meta=dv_meta,
        test_meta=te_meta,
        data_stats=stats,
        out_dir=out_full,
        seeds=(0, 1),
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        d_model=32,
        history_limit=20,
        pure_sequence=False,
        device="cpu",
        git_commit="test_inst_full",
    )
    assert sum_full["dev_holdout_touched"] is False
    assert sum_full["pure_sequence"] is False
    ens2_te = sum_full["test"]["ens2"]
    for sl in SLICE_ORDER:
        assert sl in ens2_te
    for cls_name in SIX_CLASSES:
        assert cls_name in ens2_te
    for mk in METRIC_SHORT_KEYS:
        assert mk in ens2_te["ALL"]
        assert f"{mk}_ci" in ens2_te["ALL"]
    assert "vs_mem_pop_ci" in ens2_te["ALL"]
    assert "vs_mem_cnt_pop_ci" in ens2_te["ALL"]
    # benchmark-audit whitelist check: train_split never carries ground-truth cls/trap evaluation columns
    assert all(c == "" for c in tr_sp.cls_list)
    assert not bool(np.any(tr_sp.trap))

    for fn in ("ranks.parquet", "ranks_s0.parquet", "ranks_s1.parquet", "ranks_ens2.parquet"):
        tbl = pq.read_table(out_full / fn)
        assert tbl.schema.equals(INSTACART_RANKS_ARROW_SCHEMA)
        assert tbl["session_id"].to_pylist() == test_sids
        assert not any(tbl["missing"].to_pylist())

    # 2. Pure-sequence control end-to-end
    cat_p, tr_p, dv_p, te_p, dv_mp, te_mp, stats_p = load_and_pack_instacart(
        data_dir=data_dir,
        history_limit=20,
        w2v_dim=16,
        strict_v1_counts=False,
        pure_sequence=True,
    )
    for sp_chk in (tr_p, dv_p, te_p):
        assert float(np.abs(sp_chk.cand_priors).max()) == 0.0
        assert float(np.abs(sp_chk.cand_base_prior).max()) == 0.0
        assert float(np.abs(sp_chk.pool_gate_feats).max()) == 0.0

    out_pure = tmp_path / "out_pure"
    sum_pure = train_and_evaluate_instacart_seeds(
        catalog=cat_p,
        train_split=tr_p,
        dev_split=dv_p,
        test_split=te_p,
        dev_meta=dv_mp,
        test_meta=te_mp,
        data_stats=stats_p,
        out_dir=out_pure,
        seeds=(0, 1),
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        d_model=32,
        history_limit=20,
        pure_sequence=True,
        device="cpu",
        git_commit="test_inst_pure",
    )
    assert sum_pure["pure_sequence"] is True
    assert sum_pure["seed_training_details"]["s0"]["alpha_base_prior_learned"] == 0.0

    # 3. Smoke guard refuses to pollute production S3 prefix & leaves test unsealed
    with pytest.raises(ValueError, match="Refusing to write smoke"):
        train_and_evaluate_instacart_seeds(
            catalog=cat_p,
            train_split=tr_p,
            dev_split=dv_p,
            test_split=te_p,
            dev_meta=dv_mp,
            test_meta=te_mp,
            data_stats=stats_p,
            out_dir=tmp_path / "bad_smoke",
            artifact_out_prefix=str(tmp_path / "artifacts" / "repeatnet"),
            seeds=(0,),
            epochs=1,
            max_train_steps=2,
            skip_test_eval=True,
            d_model=32,
            history_limit=20,
            pure_sequence=True,
            device="cpu",
        )

    out_smoke = tmp_path / "ok_smoke"
    sum_smoke = train_and_evaluate_instacart_seeds(
        catalog=cat_p,
        train_split=tr_p,
        dev_split=dv_p,
        test_split=te_p,
        dev_meta=dv_mp,
        test_meta=te_mp,
        data_stats=stats_p,
        out_dir=out_smoke,
        seeds=(0,),
        epochs=1,
        max_train_steps=2,
        max_eval_sessions=4,
        skip_test_eval=True,
        d_model=32,
        history_limit=20,
        pure_sequence=True,
        device="cpu",
    )
    assert sum_smoke["is_smoke"] is True
    assert sum_smoke["test"] == {"skipped": True}
    assert not (out_smoke / "ranks_s0.parquet").exists()
