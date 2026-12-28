"""Unit & integration tests verifying RepeatNet benchmark-audit audit remediation:
  1. Zero `product_key` usage anywhere (exact `item_key` copy pointer & priors only).
  2. Canonical `first_positive_rank` used exclusively across multi-purchase sessions and `ranks*.parquet`.
  3. Jieba word vocabulary, 128d skip-gram Word2Vec, categorical ID vocabs, and BM25 IDF fit strictly
     on `time_index < train_cut` (bit-identical under adversarial dev/test corpus mutation).
  4. Strict variant naming: "RepeatNet (AAAI 2019)" (pure-sequence) and "RepeatNet + Causal Priors".
  5. Probability normalization, disjoint copy/explore support, `< T` causality, and `dev_holdout` untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from whh.baselines.repeatnet.data import (
    POOL_GATE_DIM,
    PRIOR_DIM,
    assert_not_banned_file,
    assert_split_disjointness,
    assert_strict_causal_history,
    fit_or_load_train_only_w2v,
    load_and_pack_kuaisearch,
)
from whh.baselines.repeatnet.metrics import (
    RANKS_ARROW_SCHEMA,
    TARGET_CLASSES,
    first_positive_rank_from_scores,
)
from whh.baselines.repeatnet.model import RepeatNetConfig, RepeatNetReranker, first_positive_nll_loss
from whh.baselines.repeatnet.train_eval import canonical_variant_names, parse_args, train_and_evaluate_seeds


def _make_dummy_batch(
    bsz: int = 4,
    seq_len: int = 6,
    max_cands: int = 8,
    cfg: RepeatNetConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Creates a batch covering all 4 candidate-pool repeat regimes (strictly `item_key` only):
      row 0: mixed exact-item repeat + non-repeat candidates
      row 1: non-empty history, ZERO matching repeat candidates in C (all-non-repeat)
      row 2: empty history (n_h = 0, all-non-repeat)
      row 3: ALL valid candidates in C are in C_repeat (C_repeat == C)
    """
    cfg = cfg or RepeatNetConfig(
        w2v_dim=16,
        num_categories=16,
        num_brands=16,
        num_sellers=16,
        d_model=32,
        prior_dim=PRIOR_DIM,
        pool_gate_dim=POOL_GATE_DIM,
    )
    g = torch.Generator().manual_seed(42)

    hist_w2v = torch.randn(bsz, seq_len, cfg.w2v_dim, generator=g)
    hist_cat_id = torch.randint(1, 8, (bsz, seq_len), generator=g)
    hist_brand_id = torch.randint(1, 8, (bsz, seq_len), generator=g)
    hist_seller_id = torch.randint(1, 8, (bsz, seq_len), generator=g)
    hist_type_id = torch.tensor(
        [
            [1, 2, 3, 1, 0, 0],
            [1, 2, 3, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 2, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    hist_valid = hist_type_id > 0
    hist_lengths = hist_valid.sum(dim=1)
    hist_recency = torch.rand(bsz, seq_len, generator=g) * hist_valid.float()

    hist_item_key = torch.tensor(
        [
            [100, 200, -1, 300, -1, -1],
            [500, 501, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1, -1],
            [700, 701, -1, -1, -1, -1],
        ],
        dtype=torch.long,
    )

    cand_valid = torch.tensor(
        [
            [True, True, True, True, True, True, False, False],
            [True, True, True, True, True, False, False, False],
            [True, True, True, True, False, False, False, False],
            [True, True, False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    # Row 0: cand 0 (item 200 -> exact match), cand 1 (item 205 -> NOT in hist_item_key, so NON-repeat!),
    #        cand 2 (item 300 -> exact match), cands 3..5 -> non-repeat
    cand_item_key = torch.tensor(
        [
            [200, 205, 300, 401, 402, 403, -3, -3],
            [600, 601, 602, 603, 604, -3, -3, -3],
            [800, 801, 802, 803, -3, -3, -3, -3],
            [700, 701, -3, -3, -3, -3, -3, -3],
        ],
        dtype=torch.long,
    )

    cand_w2v = torch.randn(bsz, max_cands, cfg.w2v_dim, generator=g)
    cand_cat_id = torch.randint(1, 8, (bsz, max_cands), generator=g)
    cand_brand_id = torch.randint(1, 8, (bsz, max_cands), generator=g)
    cand_seller_id = torch.randint(1, 8, (bsz, max_cands), generator=g)
    cand_priors = torch.randn(bsz, max_cands, cfg.prior_dim, generator=g)
    cand_base_prior = torch.randn(bsz, max_cands, generator=g)
    first_pos_idx = torch.tensor([0, 2, 1, 0], dtype=torch.long)

    return {
        "hist_w2v": hist_w2v,
        "hist_cat_id": hist_cat_id,
        "hist_brand_id": hist_brand_id,
        "hist_seller_id": hist_seller_id,
        "hist_type_id": hist_type_id,
        "hist_recency": hist_recency,
        "hist_valid": hist_valid,
        "hist_lengths": hist_lengths,
        "hist_item_key": hist_item_key,
        "query_w2v": torch.randn(bsz, cfg.w2v_dim, generator=g),
        "pool_gate_feats": torch.randn(bsz, cfg.pool_gate_dim, generator=g),
        "cand_w2v": cand_w2v,
        "cand_cat_id": cand_cat_id,
        "cand_brand_id": cand_brand_id,
        "cand_seller_id": cand_seller_id,
        "cand_priors": cand_priors,
        "cand_base_prior": cand_base_prior,
        "cand_valid": cand_valid,
        "cand_item_key": cand_item_key,
        "first_pos_idx": first_pos_idx,
    }


def test_repeatnet_probability_normalization_exact_item_copy_and_product_key_ban():
    torch.manual_seed(7)
    cfg = RepeatNetConfig(
        w2v_dim=16,
        num_categories=16,
        num_brands=16,
        num_sellers=16,
        d_model=32,
        prior_dim=PRIOR_DIM,
        pool_gate_dim=POOL_GATE_DIM,
    )
    model = RepeatNetReranker(cfg)
    model.eval()
    batch = _make_dummy_batch(cfg=cfg)

    # Hard rejection if any caller attempts to pass `hist_prod_key` or `cand_prod_key`
    bad_batch = dict(batch)
    bad_batch["cand_prod_key"] = batch["cand_item_key"]
    with pytest.raises(ValueError, match="product_key is banned"):
        model(bad_batch)

    with torch.no_grad():
        out = model(batch)

    probs = out["probs"]
    log_probs = out["log_probs"]
    cand_valid = batch["cand_valid"]

    assert torch.all(torch.isfinite(probs))
    assert torch.all(probs >= 0.0)
    assert torch.all(probs[~cand_valid] == 0.0)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)

    exp_lp = torch.where(cand_valid, torch.exp(log_probs), torch.zeros_like(probs))
    assert torch.allclose(exp_lp, probs, atol=1e-5)

    # Row 0: ONLY exact item_key matches (cand 0 = item 200, cand 2 = item 300) are repeat candidates!
    # Cand 1 (item 205) is strictly non-repeat.
    assert bool(out["has_repeat_support"][0]) and bool(out["has_non_repeat_support"][0])
    rep_mask_0 = out["is_repeat_cand"][0]
    assert rep_mask_0.tolist() == [True, False, True, False, False, False, False, False]
    assert abs(float(out["p_repeat_cands"][0, rep_mask_0].sum()) - 1.0) < 1e-5
    assert float(out["p_repeat_cands"][0, ~rep_mask_0].sum()) == 0.0

    nonrep_mask_0 = cand_valid[0] & (~rep_mask_0)
    assert abs(float(out["p_explore_cands"][0, nonrep_mask_0].sum()) - 1.0) < 1e-5
    assert float(out["p_explore_cands"][0, rep_mask_0].sum()) == 0.0

    for r in (1, 2):
        assert not bool(out["has_repeat_support"][r])
        assert float(out["p_repeat_gate"][r]) == 0.0
        assert float(out["p_explore_gate"][r]) == 1.0
        assert abs(float(out["p_explore_cands"][r, cand_valid[r]].sum()) - 1.0) < 1e-5

    model.train()
    out_tr = model(batch)
    loss = first_positive_nll_loss(out_tr["log_probs_finite"], batch["first_pos_idx"])
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.all(torch.isfinite(p.grad)), f"Non-finite gradient on {name}"


def test_first_positive_rank_ignores_second_purchase_and_breaks_ties_uniformly():
    # Multi-purchase session: candidate 3 is second purchase (score 10.0, rank 1),
    # candidate 1 is canonical first_positive (score 1.0, rank 4 behind indices 3, 0, 2).
    scores = np.array([5.0, 1.0, 3.0, 10.0, -2.0])
    rk, had_tie = first_positive_rank_from_scores(scores, first_pos_idx=1)
    assert rk == 4
    assert had_tie is False

    # Exact float tie: uniform tie-break counts ties strictly before `first_pos_idx`
    tied_scores = np.array([2.0, 2.0, 2.0, 0.5])
    assert first_positive_rank_from_scores(tied_scores, first_pos_idx=0) == (1, True)
    assert first_positive_rank_from_scores(tied_scores, first_pos_idx=2) == (3, True)

    assert "first_positive_rank" in RANKS_ARROW_SCHEMA.names
    assert "best_positive_rank" in RANKS_ARROW_SCHEMA.names


def test_canonical_variant_naming():
    assert canonical_variant_names(pure_sequence=True) == ("RepeatNet (AAAI 2019)", "repeatnet_pure_seq")
    assert canonical_variant_names(pure_sequence=False) == (
        "RepeatNet + Causal Priors",
        "repeatnet_with_priors",
    )


def test_strict_causal_history_and_split_disjointness_guards():
    assert_strict_causal_history(
        session_id=500,
        session_time_index=1000,
        events=[
            (100, 10, 1, 42, ""),
            (350, -1, 3, -1, "运动鞋"),
            (999, 12, 2, 42, ""),
        ],
    )

    with pytest.raises(AssertionError, match="Causal violation"):
        assert_strict_causal_history(
            session_id=500,
            session_time_index=1000,
            events=[(1000, 11, 1, 42, "")],
        )

    with pytest.raises(AssertionError, match="Same-session leakage"):
        assert_strict_causal_history(
            session_id=500,
            session_time_index=1000,
            events=[(900, 500, 1, 42, "")],
        )

    with pytest.raises(AssertionError, match="Non-chronological"):
        assert_strict_causal_history(
            session_id=500,
            session_time_index=1000,
            events=[(500, 11, 1, 42, ""), (400, 10, 1, 43, "")],
        )

    assert_split_disjointness({1, 2}, {3, 4}, {5, 6}, {7, 8})
    with pytest.raises(AssertionError, match="Split leakage detected between dev5000 and dev_holdout"):
        assert_split_disjointness({1, 2}, {3, 5}, {5, 6}, {7, 8})

    with pytest.raises(PermissionError, match="banned key-map"):
        assert_not_banned_file("/tmp/ks_v11/item_key_map.parquet")
    with pytest.raises(PermissionError, match="banned key-map"):
        assert_not_banned_file("/tmp/ks_v11/seller_key_map.parquet")


def _write_synthetic_kuaisearch_fixture(
    data_dir: Path,
    dev_json: Path,
    v7_jsonl: Path,
    poison_product_key_oracle: bool = False,
    poison_dev_test_corpus: bool = False,
) -> tuple[int, int, list[dict]]:
    """Writes a synthetic KuaiSearch v1.1 fixture including train-only items (0..23) and
    strictly dev/test-only cold items (24..35) to verify zero `product_key` sensitivity
    and zero dev/test leakage into `< train_cut` vocabularies & Word2Vec.
    """
    rng = np.random.default_rng(123)
    data_dir.mkdir(parents=True, exist_ok=True)

    n_train_items = 24
    n_total_items = 36  # items 24..35 appear ONLY in dev/test (>= train_cut)!
    train_cut = 5000
    test_cut = 8000

    titles, cat_l1, cat_keys, brands, sellers, prod_keys = [], [], [], [], [], []
    for i in range(n_total_items):
        is_future_only = i >= n_train_items
        if is_future_only and poison_dev_test_corpus:
            titles.append(f"未来测试专属泄漏词神谕耳机型号{i} 未来测试专属泄漏词")
            cat_l1.append("未来测试专属大类")
            cat_keys.append(f"future_leak_cat_{i}")
            brands.append("未来泄漏品牌")
            sellers.append(9000 + i)
        else:
            titles.append(f"无线蓝牙运动耳机型号{i % 6}新款耳机{i}")
            cat_l1.append("数码影音")
            cat_keys.append(f"cat_{i % 4}")
            brands.append("小米" if i % 2 == 0 else "无品牌")
            sellers.append(i % 5)

        if poison_product_key_oracle:
            # Oracle product_key clustering future purchased items with top train items!
            prod_keys.append(0 if (i % 2 == 0) else 999999 + i)
        else:
            prod_keys.append(i)

    items_tbl = pa.table(
        {
            "item_key": pa.array(list(range(n_total_items)), type=pa.int64()),
            "product_key": pa.array(prod_keys, type=pa.int64()),
            "title": pa.array(titles, type=pa.string()),
            "category_l1": pa.array(cat_l1, type=pa.string()),
            "category_key": pa.array(cat_keys, type=pa.string()),
            "brand_name": pa.array(brands, type=pa.string()),
            "brand_is_null": pa.array(["false" if i % 2 == 0 else "true" for i in range(n_total_items)], type=pa.string()),
            "seller_key": pa.array(sellers, type=pa.int64()),
        }
    )
    pq.write_table(items_tbl, data_dir / "items.parquet")

    sess_rows, lab_rows, ue_rows, hist_rows = [], [], [], []
    dev5000_sids, dev_holdout_sids, v7_ref_rows = [], [], []
    users = [f"u{u:03d}" for u in range(10)]
    user_past: dict[str, list[tuple[int, int, str, int]]] = {u: [] for u in users}
    sid_counter = 100

    def add_session(t_val: int, part: str, is_holdout: bool = False):
        nonlocal sid_counter
        sid = sid_counter
        sid_counter += 1
        u = users[sid % len(users)]
        if part == "train":
            cands = rng.choice(n_train_items, size=8, replace=False).tolist()
            q_str = f"无线蓝牙运动耳机查询{sid % 3}"
        else:
            # Include dev/test-only cold items (24..35) in dev & test candidate pools
            cands = (
                rng.choice(n_train_items, size=5, replace=False).tolist()
                + rng.choice(np.arange(n_train_items, n_total_items), size=3, replace=False).tolist()
            )
            q_str = "未来测试专属泄漏词查询" if poison_dev_test_corpus else f"无线蓝牙运动耳机查询{sid % 3}"

        p_item = int(cands[0])
        p_item2 = int(cands[1]) if (sid % 4 == 0) else None  # multi-purchase sessions
        p_list = [p_item] if p_item2 is None else [p_item, p_item2]
        c_list = [int(cands[2])]

        prior = [ev for ev in user_past[u] if ev[0] < t_val]
        hk = {ev[3] for ev in prior}
        hb = {ev[3] for ev in prior if ev[2] == "purchase"}
        hc = hk - hb
        if p_item in hb:
            cls_name = "repurchase"
        elif p_item in hc:
            cls_name = "reclick"
        elif not prior:
            cls_name = "no_history"
        else:
            cls_name = TARGET_CLASSES[sid % 3]
        trap_flag = any(c in hk for c in cands) and (p_item not in hk)

        stored_cands = [999999] if is_holdout else cands

        sess_rows.append(
            {
                "session_id": sid,
                "user_key": u,
                "time_index": t_val,
                "query": q_str,
                "candidates": stored_cands,
                "clicked": c_list if not is_holdout else [],
                "purchased": p_list if not is_holdout else [],
                "part": part,
            }
        )
        if prior:
            hist_rows.append(
                {
                    "session_id": sid,
                    "event_rank": 0,
                    "type": "query",
                    "item_key": None,
                    "product_key": None,
                    "time_index": prior[-1][0],
                    "query": "无线蓝牙耳机",
                }
            )

        for pk_item in p_list:
            lab_rows.append(
                {
                    "session_id": sid,
                    "part": part,
                    "row_type": "purchase",
                    "purchase_item_key": pk_item,
                    "target_class_item": cls_name,
                }
            )

        if not is_holdout:
            for pk_item in p_list:
                user_past[u].append((t_val, sid, "purchase", pk_item))
                ue_rows.append(
                    {
                        "user_key": u,
                        "session_id": sid,
                        "time_index": t_val,
                        "part": part,
                        "type": "purchase",
                        "item_key": pk_item,
                        "product_key": 0 if poison_product_key_oracle else pk_item,
                    }
                )
            for ck_item in c_list:
                user_past[u].append((t_val, sid, "click", ck_item))
                ue_rows.append(
                    {
                        "user_key": u,
                        "session_id": sid,
                        "time_index": t_val,
                        "part": part,
                        "type": "click",
                        "item_key": ck_item,
                        "product_key": 0 if poison_product_key_oracle else ck_item,
                    }
                )

        if part == "dev":
            if is_holdout:
                dev_holdout_sids.append(sid)
            else:
                dev5000_sids.append(sid)
        elif part == "test":
            v7_ref_rows.append(
                {
                    "sid": sid,
                    "user": u,
                    "cls": cls_name,
                    "trap": trap_flag,
                    "rk": 2,
                    "rr": 0.5,
                    "mp_rk": 3,
                    "mp_rr": 1.0 / 3.0,
                }
            )

    for i in range(40):
        add_session(100 + i * 100, "train")
    for i in range(12):
        add_session(train_cut + 50 + i * 50, "dev", is_holdout=False)
    for i in range(8):
        add_session(train_cut + 1000 + i * 50, "dev", is_holdout=True)
    for i in range(16):
        add_session(test_cut + 50 + i * 50, "test")

    pq.write_table(pa.Table.from_pylist(sess_rows), data_dir / "sessions.parquet")
    pq.write_table(pa.Table.from_pylist(lab_rows), data_dir / "labels.parquet")
    pq.write_table(pa.Table.from_pylist(ue_rows), data_dir / "user_events.parquet")
    pq.write_table(pa.Table.from_pylist(hist_rows), data_dir / "history.parquet")

    dev_json.write_text(json.dumps({"dev5000": dev5000_sids, "dev_holdout": dev_holdout_sids}))
    v7_ref_rows_rev = list(reversed(v7_ref_rows))
    v7_jsonl.write_text("\n".join(json.dumps(r) for r in v7_ref_rows_rev) + "\n")
    return train_cut, test_cut, v7_ref_rows_rev


def test_end_to_end_zero_product_key_zero_dev_test_w2v_leakage_and_exports(tmp_path: Path):
    """Proves:
      1. Mutating `product_key` into a future-label oracle has ZERO effect on all packed tensors & models.
      2. Injecting sentinel tokens/categories/brands/sellers into dev/test (`time_index >= train_cut`)
         has ZERO effect on `< train_cut` `word_to_id`, `w2v_mat`, ID vocabularies, or train features.
      3. Both "RepeatNet + Causal Priors" and "RepeatNet (AAAI 2019)" export valid `first_positive_rank`
         Parquet tables while leaving `dev_holdout` untouched.
    """
    dir_clean = tmp_path / "clean"
    tr_cut, te_cut, v7_rev = _write_synthetic_kuaisearch_fixture(
        dir_clean / "ks",
        dir_clean / "dev_split.json",
        dir_clean / "v7.jsonl",
        poison_product_key_oracle=False,
        poison_dev_test_corpus=False,
    )

    dir_poison_pk = tmp_path / "poison_pk"
    _write_synthetic_kuaisearch_fixture(
        dir_poison_pk / "ks",
        dir_poison_pk / "dev_split.json",
        dir_poison_pk / "v7.jsonl",
        poison_product_key_oracle=True,
        poison_dev_test_corpus=False,
    )

    dir_poison_txt = tmp_path / "poison_txt"
    _write_synthetic_kuaisearch_fixture(
        dir_poison_txt / "ks",
        dir_poison_txt / "dev_split.json",
        dir_poison_txt / "v7.jsonl",
        poison_product_key_oracle=False,
        poison_dev_test_corpus=True,
    )

    # 1. Verify train-only w2v & vocab are 100% immune to dev/test text & item poisoning
    w2id_a, w2v_a, man_a = fit_or_load_train_only_w2v(
        dir_clean / "ks",
        train_cut=tr_cut,
        w2v_dim=16,
        vocab_min_freq=2,
        w2v_min_count=2,
        w2v_epochs=2,
        workers=1,
        cache_dir=dir_clean / "w2v_cache",
    )
    w2id_b, w2v_b, _ = fit_or_load_train_only_w2v(
        dir_poison_txt / "ks",
        train_cut=tr_cut,
        w2v_dim=16,
        vocab_min_freq=2,
        w2v_min_count=2,
        w2v_epochs=2,
        workers=1,
    )
    assert man_a["strict_train_only"] is True
    assert w2id_a == w2id_b, "Dev/test text leaked into train-only jieba vocabulary!"
    assert not any("泄漏" in tok or "未来" in tok for tok in w2id_b), "Future-only token entered word_to_id!"
    assert np.array_equal(w2v_a, w2v_b), "Dev/test text changed train-only Word2Vec weights!"

    # 2. Verify oracle `product_key` has ZERO effect on packed tensors
    cat_c, tr_c, dv_c, te_c, stats_c = load_and_pack_kuaisearch(
        data_dir=dir_clean / "ks",
        dev_split_json_path=dir_clean / "dev_split.json",
        v7_test_ranks_jsonl_path=dir_clean / "v7.jsonl",
        train_w2v_cache_dir=dir_clean / "w2v_cache",
        w2v_dim=16,
        vocab_min_freq=2,
        w2v_min_count=2,
        w2v_epochs=2,
        w2v_workers=1,
        history_limit=15,
        train_cut=tr_cut,
        test_cut=te_cut,
        strict_v11_counts=False,
    )
    cat_pk, tr_pk, dv_pk, te_pk, _ = load_and_pack_kuaisearch(
        data_dir=dir_poison_pk / "ks",
        dev_split_json_path=dir_poison_pk / "dev_split.json",
        v7_test_ranks_jsonl_path=dir_poison_pk / "v7.jsonl",
        train_w2v_cache_dir=dir_clean / "w2v_cache",
        w2v_dim=16,
        vocab_min_freq=2,
        w2v_min_count=2,
        w2v_epochs=2,
        w2v_workers=1,
        history_limit=15,
        train_cut=tr_cut,
        test_cut=te_cut,
        strict_v11_counts=False,
    )
    assert np.array_equal(tr_c.cand_priors, tr_pk.cand_priors)
    assert np.array_equal(dv_c.cand_priors, dv_pk.cand_priors)
    assert np.array_equal(te_c.cand_priors, te_pk.cand_priors)
    assert np.array_equal(te_c.pool_gate_feats, te_pk.pool_gate_feats)
    assert not hasattr(cat_c, "item_prod_key")

    # Also verify categorical vocabs & train priors are identical under dev/test corpus poisoning
    cat_tx, tr_tx, _, _, _ = load_and_pack_kuaisearch(
        data_dir=dir_poison_txt / "ks",
        dev_split_json_path=dir_poison_txt / "dev_split.json",
        v7_test_ranks_jsonl_path=dir_poison_txt / "v7.jsonl",
        w2v_dim=16,
        vocab_min_freq=2,
        w2v_min_count=2,
        w2v_epochs=2,
        w2v_workers=1,
        history_limit=15,
        train_cut=tr_cut,
        test_cut=te_cut,
        strict_v11_counts=False,
    )
    assert cat_c.num_categories == cat_tx.num_categories
    assert cat_c.num_brands == cat_tx.num_brands
    assert cat_c.num_sellers == cat_tx.num_sellers
    assert np.array_equal(tr_c.cand_priors, tr_tx.cand_priors)

    # 3. End-to-end training & export for "RepeatNet + Causal Priors"
    assert stats_c["dev_holdout_touched"] is False
    assert stats_c["product_key_removed"] is True
    out_priors = tmp_path / "out_with_priors"
    sum_priors = train_and_evaluate_seeds(
        catalog=cat_c,
        train_split=tr_c,
        dev_split=dv_c,
        test_split=te_c,
        data_stats=stats_c,
        out_dir=out_priors,
        seeds=(0, 1),
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        d_model=32,
        history_limit=15,
        pure_sequence=False,
        device="cpu",
        git_commit="testsha_priors",
    )
    assert sum_priors["method"] == "RepeatNet + Causal Priors"
    assert sum_priors["variant"] == "repeatnet_with_priors"
    assert sum_priors["dev_holdout_touched"] is False
    assert sum_priors["audit_remediation"]["product_key_used"] is False
    assert sum_priors["audit_remediation"]["rank_metric_definition"] == "first_positive_rank"

    ranks_tbl = pq.read_table(out_priors / "ranks_ens2.parquet")
    assert ranks_tbl.schema.equals(RANKS_ARROW_SCHEMA)
    assert "first_positive_rank" in ranks_tbl.column_names
    assert ranks_tbl["first_positive_rank"].to_pylist() == ranks_tbl["best_positive_rank"].to_pylist()
    assert len(ranks_tbl) == 16
    assert ranks_tbl["session_id"].to_pylist() == [r["sid"] for r in v7_rev]
    assert not any(ranks_tbl["missing"].to_pylist())

    # 4. End-to-end training & export for "RepeatNet (AAAI 2019)" (pure-sequence)
    cat_p, tr_p, dv_p, te_p, stats_p = load_and_pack_kuaisearch(
        data_dir=dir_clean / "ks",
        dev_split_json_path=dir_clean / "dev_split.json",
        v7_test_ranks_jsonl_path=dir_clean / "v7.jsonl",
        train_w2v_cache_dir=dir_clean / "w2v_cache",
        w2v_dim=16,
        vocab_min_freq=2,
        w2v_min_count=2,
        w2v_epochs=2,
        w2v_workers=1,
        history_limit=15,
        train_cut=tr_cut,
        test_cut=te_cut,
        strict_v11_counts=False,
        pure_sequence=True,
    )
    for sp_chk in (tr_p, dv_p, te_p):
        assert float(np.abs(sp_chk.cand_priors).max()) == 0.0
        assert float(np.abs(sp_chk.cand_base_prior).max()) == 0.0
        assert float(np.abs(sp_chk.pool_gate_feats).max()) == 0.0

    out_pure = tmp_path / "out_pure_seq"
    sum_pure = train_and_evaluate_seeds(
        catalog=cat_p,
        train_split=tr_p,
        dev_split=dv_p,
        test_split=te_p,
        data_stats=stats_p,
        out_dir=out_pure,
        seeds=(0,),
        epochs=1,
        batch_size=8,
        eval_batch_size=8,
        d_model=32,
        history_limit=15,
        pure_sequence=True,
        device="cpu",
        git_commit="testsha_pure",
    )
    assert sum_pure["method"] == "RepeatNet (AAAI 2019)"
    assert sum_pure["variant"] == "repeatnet_pure_seq"
    assert sum_pure["pure_sequence"] is True
    assert sum_pure["handcrafted_priors_enabled"] is False
    assert sum_pure["seed_training_details"]["s0"]["alpha_base_prior_learned"] == 0.0


def test_random_stress_probability_sum_including_single_candidate():
    """Verifies |sum_{c in C} P(c) - 1.0| < 1e-5 across 64 randomized sessions including |C|=1."""
    g = torch.Generator().manual_seed(2026)
    cfg = RepeatNetConfig(
        w2v_dim=16,
        num_categories=12,
        num_brands=12,
        num_sellers=12,
        d_model=32,
        prior_dim=PRIOR_DIM,
        pool_gate_dim=POOL_GATE_DIM,
    )
    model = RepeatNetReranker(cfg)
    model.eval()

    bsz, L, M = 64, 50, 120
    h_lens = torch.randint(0, L + 1, (bsz,), generator=g)
    h_lens[0] = 0
    h_lens[1] = 10
    c_lens = torch.randint(1, M + 1, (bsz,), generator=g)
    c_lens[2] = 1
    c_lens[3] = 1

    pos_L = torch.arange(L).unsqueeze(0)
    h_valid = pos_L < h_lens.unsqueeze(1)
    h_type = torch.where(h_valid, torch.randint(1, 4, (bsz, L), generator=g), torch.zeros(bsz, L, dtype=torch.long))
    h_type[1, :10] = 3

    pos_M = torch.arange(M).unsqueeze(0)
    c_valid = pos_M < c_lens.unsqueeze(1)

    h_ik = torch.where(h_valid & (h_type != 3), torch.randint(0, 80, (bsz, L), generator=g), torch.full((bsz, L), -1))
    c_ik = torch.where(c_valid, torch.randint(0, 120, (bsz, M), generator=g), torch.full((bsz, M), -3))

    h_lens[3] = 5
    h_valid[3, :5] = True
    h_type[3, :5] = 2
    h_ik[3, 0] = 42
    c_ik[3, 0] = 42

    batch = {
        "hist_w2v": torch.randn(bsz, L, 16, generator=g),
        "hist_cat_id": torch.where(h_valid & (h_type != 3), torch.randint(1, 10, (bsz, L), generator=g), torch.zeros(bsz, L, dtype=torch.long)),
        "hist_brand_id": torch.where(h_valid & (h_type != 3), torch.randint(1, 10, (bsz, L), generator=g), torch.zeros(bsz, L, dtype=torch.long)),
        "hist_seller_id": torch.where(h_valid & (h_type != 3), torch.randint(1, 10, (bsz, L), generator=g), torch.zeros(bsz, L, dtype=torch.long)),
        "hist_type_id": h_type,
        "hist_recency": torch.rand(bsz, L, generator=g) * h_valid.float(),
        "hist_valid": h_valid,
        "hist_lengths": h_lens,
        "hist_item_key": h_ik,
        "query_w2v": torch.randn(bsz, 16, generator=g),
        "pool_gate_feats": torch.randn(bsz, POOL_GATE_DIM, generator=g),
        "cand_w2v": torch.randn(bsz, M, 16, generator=g),
        "cand_cat_id": torch.where(c_valid, torch.randint(1, 10, (bsz, M), generator=g), torch.zeros(bsz, M, dtype=torch.long)),
        "cand_brand_id": torch.where(c_valid, torch.randint(1, 10, (bsz, M), generator=g), torch.zeros(bsz, M, dtype=torch.long)),
        "cand_seller_id": torch.where(c_valid, torch.randint(1, 10, (bsz, M), generator=g), torch.zeros(bsz, M, dtype=torch.long)),
        "cand_priors": torch.randn(bsz, M, PRIOR_DIM, generator=g),
        "cand_base_prior": torch.randn(bsz, M, generator=g),
        "cand_valid": c_valid,
        "cand_item_key": c_ik,
    }
    with torch.no_grad():
        out = model(batch)
    assert torch.all(torch.isfinite(out["probs"]))
    max_err = float((out["probs"].sum(dim=-1) - 1.0).abs().max())
    assert max_err < 1e-5, f"Probability sum error {max_err} >= 1e-5"


def test_pure_sequence_mode_excludes_handcrafted_priors_and_zero_grad():
    base_cli = [
        "--data_dir", "/tmp/d",
        "--dev_split_json", "/tmp/s.json",
        "--v7_test_ranks_jsonl", "/tmp/v.jsonl",
        "--out_dir", "/tmp/o",
    ]
    assert parse_args(base_cli).pure_sequence is False
    assert parse_args(base_cli + ["--pure-sequence"]).pure_sequence is True
    assert parse_args(base_cli + ["--disable-handcrafted-priors"]).pure_sequence is True

    torch.manual_seed(99)
    cfg = RepeatNetConfig(
        w2v_dim=16,
        num_categories=16,
        num_brands=16,
        num_sellers=16,
        d_model=32,
        prior_dim=PRIOR_DIM,
        pool_gate_dim=POOL_GATE_DIM,
        pure_sequence=True,
    )
    model = RepeatNetReranker(cfg)
    assert model.pure_sequence is True
    assert model.exp_prior_linear is None
    assert float(model.alpha_base_prior.item()) == 0.0
    assert model.alpha_base_prior.requires_grad is False

    model.eval()
    batch1 = _make_dummy_batch(cfg=cfg)
    batch2 = {k: v.clone() for k, v in batch1.items()}
    batch2["cand_priors"] = batch1["cand_priors"] + 1e5 * torch.randn_like(batch1["cand_priors"])
    batch2["cand_base_prior"] = batch1["cand_base_prior"] - 1e5 * torch.randn_like(batch1["cand_base_prior"])
    batch2["pool_gate_feats"] = batch1["pool_gate_feats"] + 1e5 * torch.randn_like(batch1["pool_gate_feats"])

    with torch.no_grad():
        out1 = model(batch1)
        out2 = model(batch2)

    assert torch.allclose(out1["probs"].sum(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.equal(out1["probs"], out2["probs"])
    assert torch.equal(out1["log_probs"], out2["log_probs"])
    assert torch.equal(out1["p_repeat_gate"], out2["p_repeat_gate"])

    model.train()
    batch_g = _make_dummy_batch(cfg=cfg)
    batch_g["cand_priors"] = batch_g["cand_priors"].detach().clone().requires_grad_(True)
    batch_g["cand_base_prior"] = batch_g["cand_base_prior"].detach().clone().requires_grad_(True)
    batch_g["pool_gate_feats"] = batch_g["pool_gate_feats"].detach().clone().requires_grad_(True)

    out_tr = model(batch_g)
    loss = first_positive_nll_loss(out_tr["log_probs_finite"], batch_g["first_pos_idx"])
    loss.backward()

    assert batch_g["cand_priors"].grad is None
    assert batch_g["cand_base_prior"].grad is None
    assert batch_g["pool_gate_feats"].grad is None
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.all(torch.isfinite(p.grad)), f"Non-finite gradient on {name}"
