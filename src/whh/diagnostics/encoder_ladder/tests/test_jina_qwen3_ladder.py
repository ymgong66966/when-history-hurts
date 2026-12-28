"""Comprehensive pytest suite for `jina_qwen3_ladder` compliance, models, Jina-v3.5, Qwen3-Embedding, and OOF fusion."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from whh.diagnostics.encoder_ladder.collator import LadderMoEGPUCollator
from whh.diagnostics.encoder_ladder.data_cache import (
    CleanCatalogBanks,
    CleanCSRSplit,
    CleanNormStats,
    compute_dense_sim_features_7d,
    compute_train_matrix_zscore,
)
from whh.diagnostics.encoder_ladder.fusion_oof import FusionModelInput, assign_user_key_folds, run_5fold_user_oof_fusion
from whh.diagnostics.encoder_ladder.jina_inject_train import compute_split_jina8_features
from whh.diagnostics.encoder_ladder.jina_probe import merge_jina_shards, rerank_session_jina_v35
from whh.diagnostics.encoder_ladder.jina_residual_ft import (
    LoRALinear,
    ResidualListwiseCalibrator,
    format_jina_listwise_prompt,
    subsample_long_train_session,
)
from whh.diagnostics.encoder_ladder.losses import compute_trap_moe_loss
from whh.diagnostics.encoder_ladder.metrics import first_positive_rank_from_scores
from whh.diagnostics.encoder_ladder.models import LadderLogitSpaceMoE, build_model_config
from whh.diagnostics.encoder_ladder.paths import (
    assert_not_banned_file,
    assert_permitted_parquet_columns,
    assert_strict_train_cut_w2v_manifest,
    format_cst_eta,
    verify_model_folder_objects,
)
from whh.diagnostics.encoder_ladder.qwen3_encode import format_qwen3_query, last_token_pool
from whh.diagnostics.encoder_ladder.text_cache import CausalHistoryItemsCSR
from whh.diagnostics.encoder_ladder.train_eval import verify_global_softmax_outputs


def _make_synthetic_split(name: str = "dev5000", n_sess: int = 24) -> tuple[CleanCSRSplit, CleanNormStats, CleanCatalogBanks]:
    rng = np.random.default_rng(7)
    lens = rng.integers(5, 14, size=n_sess)
    c_indptr = np.zeros(n_sess + 1, dtype=np.int64)
    np.cumsum(lens, out=c_indptr[1:])
    c_tot = int(c_indptr[-1])

    h_lens = rng.integers(0, 8, size=n_sess)
    h_indptr = np.zeros(n_sess + 1, dtype=np.int64)
    np.cumsum(h_lens, out=h_indptr[1:])
    h_tot = int(h_indptr[-1])

    n_items = 60
    n_queries = 20
    gold_idx = np.array([int(rng.integers(0, l)) for l in lens], dtype=np.int32)
    cand_is_pos = np.zeros(c_tot, dtype=np.bool_)
    for i in range(n_sess):
        cand_is_pos[int(c_indptr[i]) + int(gold_idx[i])] = True

    x37 = rng.normal(0.0, 1.0, size=(c_tot, 37)).astype(np.float32)
    x37[:, 0] = (rng.random(c_tot) < 0.15).astype(np.float32)
    x37[:, 1] = (rng.random(c_tot) < 0.20).astype(np.float32)

    split = CleanCSRSplit(
        name=name,
        session_ids=np.arange(1000, 1000 + n_sess, dtype=np.int64),
        user_keys=[f"u_{i // 3}" for i in range(n_sess)],
        cls_list=["repurchase" if i % 4 == 0 else "new_category" for i in range(n_sess)],
        trap=(rng.random(n_sess) < 0.25),
        gold_idx=gold_idx,
        mp_rk=rng.integers(1, 6, size=n_sess, dtype=np.int32),
        pb_rk=rng.integers(1, 8, size=n_sess, dtype=np.int32),
        query_bank_idx=rng.integers(1, n_queries, size=n_sess, dtype=np.int32),
        query_cat_id=np.zeros(n_sess, dtype=np.int32),
        hist_indptr=h_indptr,
        hist_local_item=rng.integers(1, n_items + 1, size=h_tot, dtype=np.int32),
        hist_query_idx=rng.integers(0, n_queries, size=h_tot, dtype=np.int32),
        hist_type_id=rng.integers(1, 4, size=h_tot, dtype=np.uint8),
        hist_recency=rng.uniform(0.05, 0.9, size=h_tot).astype(np.float16),
        cand_indptr=c_indptr,
        cand_local_item=rng.integers(1, n_items + 1, size=c_tot, dtype=np.int32),
        cand_is_pos=cand_is_pos,
        cand_bp=rng.normal(0.0, 1.0, size=c_tot).astype(np.float32),
        cand_x37=x37.astype(np.float16),
        cand_feat_id=np.zeros((c_tot, 12), dtype=np.float16),
        cand_feat_w2v8=rng.normal(0.0, 1.0, size=(c_tot, 8)).astype(np.float16),
        cand_feat_dense7=rng.normal(0.0, 1.0, size=(c_tot, 7)).astype(np.float16),
        sess_persona12=rng.normal(0.0, 1.0, size=(n_sess, 12)).astype(np.float32),
        cand_feat_jina8=rng.normal(0.0, 1.0, size=(c_tot, 8)).astype(np.float16),
        cand_jina_emb=rng.normal(0.0, 0.2, size=(c_tot, 512)).astype(np.float16),
    )

    m37, s37 = compute_train_matrix_zscore(split.cand_x37)
    mw, sw = compute_train_matrix_zscore(split.cand_feat_w2v8)
    md, sd = compute_train_matrix_zscore(split.cand_feat_dense7)
    mp12, sp12 = compute_train_matrix_zscore(split.sess_persona12)
    mj, sj = compute_train_matrix_zscore(split.cand_feat_jina8)
    norm = CleanNormStats(
        mean_37=m37, std_37=s37,
        mean_id=np.zeros(12, dtype=np.float32), std_id=np.ones(12, dtype=np.float32),
        mean_w2v8=mw, std_w2v8=sw,
        mean_dense7=md, std_dense7=sd,
        mean_persona12=mp12, std_persona12=sp12,
        mean_jina8=mj, std_jina8=sj,
    )
    item_rk = np.arange(-1, n_items, dtype=np.int64)
    item_rk[1:] = np.arange(10_001, 10_001 + n_items, dtype=np.int64)
    banks = CleanCatalogBanks(
        vocab_sizes={"cat_l1": 10, "cat_l2": 10, "cat_l3": 10, "cat_key": 10, "brand": 10, "seller": 10},
        item_raw_key=item_rk,
        dense_tier="qwen3_4b",
        dense_emb_dim=256,
        item_w2v=rng.normal(0.0, 0.3, size=(n_items + 1, 128)).astype(np.float16),
        query_w2v=rng.normal(0.0, 0.3, size=(n_queries, 128)).astype(np.float16),
        item_dense=rng.normal(0.0, 0.3, size=(n_items + 1, 256)).astype(np.float16),
        query_dense=rng.normal(0.0, 0.3, size=(n_queries, 256)).astype(np.float16),
    )
    return split, norm, banks


def test_hard_compliance_guards() -> None:
    with pytest.raises(PermissionError):
        assert_not_banned_file("/tmp/item_key_map.parquet")
    with pytest.raises(PermissionError):
        assert_not_banned_file("/tmp/seller_key_map.parquet")
    with pytest.raises(PermissionError):
        assert_permitted_parquet_columns("/tmp/items.parquet", None)
    with pytest.raises(PermissionError):
        assert_permitted_parquet_columns("/tmp/items.parquet", ["item_key", "title", "product_key"])
    assert assert_permitted_parquet_columns("/tmp/items.parquet", ["item_key", "title"]) == ["item_key", "title"]

    with pytest.raises(RuntimeError):
        assert_strict_train_cut_w2v_manifest({"strict_train_cut_w2v": False})
    assert_strict_train_cut_w2v_manifest({"w2v_128d_audit": {"strict_train_cut_w2v": True}})
    assert "CST" in format_cst_eta(120.0)


def test_s3_model_weight_completeness_checker() -> None:
    ok, tot, nf, reason = verify_model_folder_objects(
        {"config.json": 800, "tokenizer.json": 5000, "modeling.py": 4500, "model.safetensors": 1_200_000_000},
        require_modeling_py=True,
    )
    assert ok and nf == 1 and tot == 1_200_000_000 and reason == "ok_single"

    # Missing modeling.py on Jina must fail
    ok_no_py, _, _, r_no_py = verify_model_folder_objects(
        {"config.json": 800, "tokenizer.json": 5000, "model.safetensors": 1_200_000_000},
        require_modeling_py=True,
    )
    assert not ok_no_py and r_no_py == "missing_custom_modeling_py"

    # Sharded Qwen3-Embedding missing shard 2 must fail
    idx_json = {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
    ok_part, _, _, r_part = verify_model_folder_objects(
        {
            "config.json": 700,
            "tokenizer.json": 7_000_000,
            "model.safetensors.index.json": 25_000,
            "model-00001-of-00002.safetensors": 4_000_000_000,
        },
        index_json_payload=idx_json,
    )
    assert not ok_part and "missing_or_incomplete_shard" in r_part


def test_first_positive_rank_and_qwen3_pooling() -> None:
    scores = np.array([0.2, 0.9, 0.5, 0.9], dtype=np.float32)
    assert first_positive_rank_from_scores(scores, gold_idx=1) == 1
    assert first_positive_rank_from_scores(scores, gold_idx=2) == 3

    hs = torch.arange(2 * 4 * 3, dtype=torch.float32).view(2, 4, 3)
    am_left = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
    pooled_l = last_token_pool(hs, am_left)
    assert torch.equal(pooled_l[0], hs[0, 3]) and torch.equal(pooled_l[1], hs[1, 3])

    am_right = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
    pooled_r = last_token_pool(hs, am_right)
    assert torch.equal(pooled_r[0], hs[0, 1]) and torch.equal(pooled_r[1], hs[1, 2])
    assert format_qwen3_query("连衣裙").startswith("Instruct: Given a web search query")


def test_jina_rerank_scatter_and_shard_merge(tmp_path: Path) -> None:
    class _DummyJina:
        def rerank(self, query: str, documents: list[str], top_n: int | None = None, return_embeddings: bool = True):
            # Intentionally return sorted descending (reverse of input order!) just like official JinaForRanking.rerank
            out = []
            for idx in reversed(range(len(documents))):
                out.append(
                    {
                        "document": documents[idx],
                        "index": idx,
                        "relevance_score": float(idx) * 0.1,
                        "embedding": np.full(8, float(idx + 1), dtype=np.float32) if return_embeddings else None,
                    }
                )
            return out

    sc, em = rerank_session_jina_v35(_DummyJina(), "女装", ["a", "b", "c", "d"], return_embeddings=True)
    assert np.allclose(sc, [0.0, 0.1, 0.2, 0.3])
    assert em is not None and em.shape == (4, 8)
    assert np.allclose(np.linalg.norm(em.astype(np.float32), axis=1), 1.0, atol=1e-3)

    split, _, banks = _make_synthetic_split(n_sess=10)
    # Test shard save & merge
    for sh in range(2):
        rows = np.arange(sh, len(split), 2, dtype=np.int64)
        lens = split.cand_indptr[rows + 1] - split.cand_indptr[rows]
        ptr = np.zeros(len(rows) + 1, dtype=np.int64)
        np.cumsum(lens, out=ptr[1:])
        c_sh = int(ptr[-1])
        np.savez_compressed(tmp_path / f"dev5000_shard_{sh}_of_2_meta.npz", row_indices=rows, sh_indptr=ptr)
        np.save(tmp_path / f"dev5000_shard_{sh}_of_2_jina_scores.npy", np.full(c_sh, float(sh + 1), dtype=np.float32))
        np.save(tmp_path / f"dev5000_shard_{sh}_of_2_jina_cand_embs.npy", np.ones((c_sh, 8), dtype=np.float16))

    merged_sc, merged_em = merge_jina_shards(split, tmp_path, num_shards=2, out_dir=tmp_path, has_embeddings=True)
    assert merged_sc.shape == (int(split.cand_indptr[-1]),)
    assert merged_em is not None and merged_em.shape == (int(split.cand_indptr[-1]), 8)

    hist_csr = CausalHistoryItemsCSR(
        session_ids=split.session_ids,
        buy_indptr=np.zeros(len(split) + 1, dtype=np.int64),
        buy_local_item=np.zeros(0, dtype=np.int32),
        buy_raw_key=np.zeros(0, dtype=np.int64),
        clk_indptr=np.zeros(len(split) + 1, dtype=np.int64),
        clk_local_item=np.zeros(0, dtype=np.int32),
    )
    j8 = compute_split_jina8_features(split, banks.item_raw_key, merged_sc, np.asarray(merged_em), None, hist_csr)
    assert j8.shape == (int(split.cand_indptr[-1]), 8) and np.all(np.isfinite(j8))


@pytest.mark.parametrize("arm", ["arm_d1_noid", "arm_e1_noid", "arm_e12c_noid", "arm_e1_noid_proj", "arm_e1_noid_jina"])
def test_ladder_moe_arms_forward_backward(arm: str) -> None:
    split, norm, banks = _make_synthetic_split(n_sess=12)
    cfg = build_model_config(arm, vocab_sizes=banks.vocab_sizes, dense_emb_dim=banks.dense_emb_dim, id_feat_dim=12)
    model = LadderLogitSpaceMoE(cfg)
    collator = LadderMoEGPUCollator(
        banks=banks,
        norm=norm,
        use_id=cfg.use_id,
        use_w2v=cfg.use_w2v,
        dense_mode=cfg.dense_mode,
        use_e1=cfg.use_e1,
        use_jina=cfg.use_jina,
        use_jina_emb=cfg.use_jina_emb,
    )
    batch = collator.collate(split, np.arange(8, dtype=np.int64), cf_aug_prob=(0.3 if cfg.use_e2 else 0.0))
    out = model(batch)
    verify_global_softmax_outputs(out, batch["cand_valid"])
    loss, stats = compute_trap_moe_loss(
        out,
        cand_valid=batch["cand_valid"],
        gold_idx=batch["gold_idx"],
        is_trap=batch["trap"],
        cand_is_pos=batch["cand_is_pos"],
        is_cf_aug=batch["is_cf_aug"],
        disp_weight=(cfg.disp_weight if cfg.use_e2 else 0.0),
    )
    loss.backward()
    assert np.isfinite(stats["loss"])


def test_residual_ft_calibrator_lora_and_oof_fusion() -> None:
    lin = torch.nn.Linear(16, 16)
    lora = LoRALinear(lin, r=4, alpha=8)
    x = torch.randn(3, 16, requires_grad=True)
    # At init lora_b == 0 -> exact identity with base linear!
    assert torch.allclose(lora(x), lin(x), atol=1e-6)
    lora(x).sum().backward()
    assert lora.lora_b.grad is not None and not lin.weight.requires_grad

    cal = ResidualListwiseCalibrator(init_new_scale=0.0, init_old_scale=0.0)
    prior_lp = torch.log_softmax(torch.tensor([1.0, 2.0, -0.5]), dim=0)
    out_lp = cal(prior_lp, torch.tensor([0.8, 0.1, 0.4]), torch.tensor([True, False, False]), 0.4)
    assert torch.allclose(torch.exp(out_lp).sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(out_lp, prior_lp, atol=1e-5)

    prompt = format_jina_listwise_prompt("蓝牙耳机", ["苹果耳机", "华为耳机"])
    assert "<|embed_token|>" in prompt and "<|rerank_token|>" in prompt

    sel, new_g, adj_lp = subsample_long_train_session(
        100, gold_idx=42, prior_lp=np.linspace(-1.0, -5.0, 100), max_k=32, rng=np.random.default_rng(0)
    )
    assert len(sel) == 32 and sel[new_g] == 42 and len(adj_lp) == 32

    # 5-fold user_key OOF fusion test (verify_anchors=False on synthetic split)
    split, _, _ = _make_synthetic_split(n_sess=30)
    folds = assign_user_key_folds(split.user_keys, n_folds=5)
    assert len(set(folds.tolist())) == 5
    c_tot = int(split.cand_indptr[-1])
    rng = np.random.default_rng(3)
    m1 = FusionModelInput("m1", rng.normal(size=c_tot), is_log_prob=False)
    m2 = FusionModelInput("m2", rng.normal(size=c_tot), is_log_prob=False)
    res = run_5fold_user_oof_fusion([m1, m2], split, verify_anchors=False)
    assert 0.0 < res["best_oof_all_mrr"] <= 1.0
    assert compute_dense_sim_features_7d(
        np.ones(4, dtype=np.float32) / 2.0,
        np.ones((3, 4), dtype=np.float32) / 2.0,
        np.array([1, 2, 3]),
        np.array([True, False, False]),
        None, None, None, True,
    ).shape == (3, 7)
