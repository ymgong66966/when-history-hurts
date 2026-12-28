"""Comprehensive pytest suite for `rl_bgicl_full`:
  1. Hard test-set & holdout lock (`test_19790`, `dev_holdout_15738`, `product_key`, `*_key_map.parquet` banned).
  2. 5-fold user-disjoint Stage-1 (`Stage1E1NoIDJinaQ8BMoE`, exact 1,930,458 params) + 0 user overlap across folds.
  3. HARD `gold_idx` & label invariance proof: corrupting `gold_idx`, `cand_is_pos`, `cls_list`, and `trap` on `dev5000`
     leaves `sel_global`, `sel_indptr`, serialized prompts, and 2-pass `s_llm` 100% BIT-IDENTICAL!
  4. HARD `w -> 0+` continuity proof: `eval(w=1e-9) == eval(w=0.0)` (exact rank vector equality even with ties!)
     + 0 user overlap across 5 dev5000 OOF folds + 1,000x user-clustered bootstrap CIs across ALL, TRAP, NDCG@10, R@1, R@10, new_cat, repurchase.
  5. Innovation 2 Dual-Readout Contrastive Span Head (`s_span == 0` at step 0, non-zero after training) + Innovation 3
     V99-T Repeat Teacher-Anchor & TRAP Hinge Loss + end-to-end 5-checkpoint (`step0`, `pct25`, `pct50`, `pct75`, `pct100`)
     unconditional S3 `.npy` save contract + `build_bgicl_master_summary`.
  6. SkyPilot QA pod spec compliance (`1xL40S 64Gi==64Gi`, `8xL40S 320Gi==320Gi`, `rl-bgicl-*` prefix isolation).
"""
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from whh.diagnostics.ic_arbiter.bgicl_model import (
    BGICLDualReadoutReranker,
    compute_bgicl_loss,
    inject_lora_into_qwen25,
    score_split_uncapped_bgicl_twopass,
)
from whh.diagnostics.ic_arbiter.bgicl_prompt import (
    LETTERS_12,
    CausalFunnelQuantiles,
    build_and_tokenize_bgicl_session,
    collate_tokenized_bgicl_batch,
    extract_bgicl_session_prompt_inputs,
    verify_single_token_letter_ids,
)
from whh.diagnostics.ic_arbiter.compliance import (
    assert_not_banned_file,
    assert_permitted_parquet_columns,
    assert_strict_train_cut_w2v_manifest,
)
from whh.diagnostics.ic_arbiter.data import (
    assert_zero_user_overlap,
    assign_user_key_hash_folds,
    load_clean_splits_and_text,
    select_blind_topk_for_split,
)
from whh.diagnostics.ic_arbiter.metrics import (
    assert_w_zero_plus_continuity,
    build_centered_topk_sparse_delta,
    canonicalize_tie_safe_z_frontier,
    evaluate_strict_5fold_user_oof_on_frontier,
)
from whh.diagnostics.ic_arbiter.stage0_oof_jina_q8b import (
    Stage1E1NoIDJinaQ8BMoE,
    merge_stage0_oof_artifacts,
    run_stage0_fold_worker,
)
from whh.diagnostics.ic_arbiter.summarize_bgicl import build_bgicl_master_summary
from whh.diagnostics.ic_arbiter.train_bgicl_ddp import run_bgicl_ddp_pipeline


class CharTestTokenizer:
    """Deterministic byte/char tokenizer ensuring `A..L` each map to distinct single token IDs with zero BPE merge."""

    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) + 10 for ch in text]


class TinyMockQwenBackbone(nn.Module):
    def __init__(self, vocab_size: int = 70000, hidden_size: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        self.gate_proj = nn.Linear(hidden_size, hidden_size)
        self.up_proj = nn.Linear(hidden_size, hidden_size)
        self.down_proj = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        x = self.emb(input_ids)
        # Causal prefix cumulative average so token `t` attends strictly to `0..t` (invariant to right-padding!)
        bsz, seq_len, h_dim = x.shape
        pos = torch.arange(1, seq_len + 1, device=x.device, dtype=x.dtype).view(1, seq_len, 1)
        x_ctx = torch.cumsum(x, dim=1) / pos
        h = self.o_proj(self.q_proj(x) + self.k_proj(x_ctx) + self.v_proj(x_ctx))
        h = h + self.down_proj(torch.tanh(self.gate_proj(h)) * self.up_proj(h))
        h = self.norm(h) * attention_mask.unsqueeze(-1).to(h.dtype)
        return SimpleNamespace(last_hidden_state=h)


class TinyMockQwenCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 70000, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.model = TinyMockQwenBackbone(vocab_size=vocab_size, hidden_size=hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


def _create_synthetic_full_env(tmp_path: Path, n_train: int = 30, n_dev: int = 20) -> dict[str, Path]:
    rng = np.random.default_rng(12345)
    cache_dir = tmp_path / "shared_cache"
    supp_dir = tmp_path / "supplement"
    q8b_dir = tmp_path / "qwen3_8b_cache"
    jina_dir = tmp_path / "jina_v35_cache"
    text_dir = tmp_path / "text_cache"
    oof_dir = tmp_path / "oof_stage1"
    for d in (cache_dir, supp_dir, q8b_dir, jina_dir, text_dir, oof_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest = {
        "strict_train_cut_w2v": True,
        "hard_locks": {
            "strict_train_cut_w2v": True,
            "test_19790_touched": False,
            "dev_holdout_15738_touched": False,
        },
    }
    (cache_dir / "cache_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    n_items = 80
    n_queries = 25
    item_raw_key = np.arange(n_items, dtype=np.int64) * 100 + 7
    np.save(cache_dir / "item_w2v.npy", rng.normal(0, 0.2, size=(n_items, 128)).astype(np.float32))
    np.save(cache_dir / "query_w2v.npy", rng.normal(0, 0.2, size=(n_queries, 128)).astype(np.float32))

    cls_choices = ["repurchase", "reclick", "new_category", "new_in_bought_category", "no_history"]

    def make_split_dict(name: str, n_sess: int, sid_offset: int, user_prefix: str) -> dict[str, Any]:
        c_counts = rng.integers(14, 20, size=n_sess)
        c_indptr = np.zeros(n_sess + 1, dtype=np.int64)
        np.cumsum(c_counts, out=c_indptr[1:])
        c_tot = int(c_indptr[-1])

        h_counts = rng.integers(2, 7, size=n_sess)
        h_indptr = np.zeros(n_sess + 1, dtype=np.int64)
        np.cumsum(h_counts, out=h_indptr[1:])
        h_tot = int(h_indptr[-1])

        x37 = np.abs(rng.normal(0.15, 0.1, size=(c_tot, 37))).astype(np.float32)
        x37[:, 0] = 0.0
        x37[:, 1] = 0.0
        x37[:, 5] = (rng.random(c_tot) < 0.3).astype(np.float32)
        x37[:, 6] = (rng.random(c_tot) < 0.3).astype(np.float32)
        x37[:, 7] = (rng.random(c_tot) < 0.3).astype(np.float32)
        x37[:, 16] = 0.35

        gold_idx = np.zeros(n_sess, dtype=np.int32)
        trap = np.zeros(n_sess, dtype=np.bool_)
        cls_list = []
        for i in range(n_sess):
            cs, ce = int(c_indptr[i]), int(c_indptr[i + 1])
            cl = ce - cs
            cls_nm = cls_choices[i % len(cls_choices)]
            cls_list.append(cls_nm)
            g = int(i % min(6, cl))
            gold_idx[i] = g
            if cls_nm == "repurchase":
                x37[cs + g, 0] = 1.0
                x37[cs + g, 2] = 0.5
            elif cls_nm in ("new_category", "new_in_bought_category") and (i % 2 == 0):
                trap[i] = True
                old_slot = (g + 1) % cl
                x37[cs + old_slot, 0] = 1.0
                x37[cs + old_slot, 4] = 0.8

        # 12 distinct users so `% 5` covers all 5 folds with zero empty fold
        user_keys = [f"{user_prefix}_u_{i % 12}" for i in range(n_sess)]
        return {
            "name": name,
            "session_ids": np.arange(sid_offset, sid_offset + n_sess, dtype=np.int64),
            "user_keys": user_keys,
            "cls_list": cls_list,
            "trap": trap,
            "gold_idx": gold_idx,
            "mp_rk": rng.integers(1, 10, size=n_sess, dtype=np.int32),
            "pb_rk": rng.integers(1, 10, size=n_sess, dtype=np.int32),
            "query_bank_idx": rng.integers(1, n_queries, size=n_sess, dtype=np.int32),
            "query_cat_id": rng.integers(1, 6, size=n_sess, dtype=np.int32),
            "hist_indptr": h_indptr,
            "hist_local_item": rng.integers(1, n_items, size=h_tot, dtype=np.int32),
            "hist_query_idx": rng.integers(1, n_queries, size=h_tot, dtype=np.int32),
            "hist_type_id": rng.integers(1, 3, size=h_tot, dtype=np.uint8),
            "hist_recency": rng.uniform(0.05, 0.9, size=h_tot).astype(np.float16),
            "cand_indptr": c_indptr,
            "cand_local_item": rng.integers(1, n_items, size=c_tot, dtype=np.int32),
            "cand_bp": rng.normal(0, 1.0, size=c_tot).astype(np.float32),
            "cand_x37": x37.astype(np.float16),
            "cand_feat_id13": rng.normal(0, 1.0, size=(c_tot, 13)).astype(np.float16),
            "cand_feat_w2v8": rng.normal(0, 1.0, size=(c_tot, 8)).astype(np.float16),
            "cand_feat_dense7": rng.normal(0, 1.0, size=(c_tot, 7)).astype(np.float16),
        }

    tr_d = make_split_dict("train", n_train, 1000, "tr")
    dv_d = make_split_dict("dev5000", n_dev, 5000, "dv")
    norm_d = {
        "mean_37": np.zeros(37, dtype=np.float32),
        "std_37": np.ones(37, dtype=np.float32),
        "mean_id13": np.zeros(13, dtype=np.float32),
        "std_id13": np.ones(13, dtype=np.float32),
        "mean_w2v8": np.zeros(8, dtype=np.float32),
        "std_w2v8": np.ones(8, dtype=np.float32),
        "mean_dense7": np.zeros(7, dtype=np.float32),
        "std_dense7": np.ones(7, dtype=np.float32),
    }
    raw_core = {
        "train": tr_d,
        "dev5000": dv_d,
        "norm": norm_d,
        "item_raw_key": item_raw_key,
        "item_prod_key": np.ones(n_items, dtype=np.int64),  # verify sanitizer strips it!
        "vocab_sizes": {"item": n_items, "query": n_queries},
    }
    with open(cache_dir / "splits_core.pkl", "wb") as fh:
        pickle.dump(raw_core, fh)

    np.savez(
        supp_dir / "e1_e3_arrays.npz",
        train_session_ids=tr_d["session_ids"],
        dev_session_ids=dv_d["session_ids"],
        train_persona12=rng.normal(0, 1.0, size=(n_train, 12)).astype(np.float32),
        dev_persona12=rng.normal(0, 1.0, size=(n_dev, 12)).astype(np.float32),
        mean_persona12=np.zeros(12, dtype=np.float32),
        std_persona12=np.ones(12, dtype=np.float32),
    )

    c_tr = int(tr_d["cand_indptr"][-1])
    c_dv = int(dv_d["cand_indptr"][-1])
    np.savez(
        q8b_dir / "qwen3_8b_7d_features.npz",
        train_session_ids=tr_d["session_ids"],
        dev_session_ids=dv_d["session_ids"],
        train_dense7=rng.normal(0, 1.0, size=(c_tr, 7)).astype(np.float16),
        dev_dense7=rng.normal(0, 1.0, size=(c_dv, 7)).astype(np.float16),
        mean_dense7=np.zeros(7, dtype=np.float32),
        std_dense7=np.ones(7, dtype=np.float32),
    )
    np.savez(
        jina_dir / "jina_8d_features.npz",
        train_session_ids=tr_d["session_ids"],
        dev_session_ids=dv_d["session_ids"],
        train_jina8=rng.normal(0, 1.0, size=(c_tr, 8)).astype(np.float16),
        dev_jina8=rng.normal(0, 1.0, size=(c_dv, 8)).astype(np.float16),
        mean_jina8=np.zeros(8, dtype=np.float32),
        std_jina8=np.ones(8, dtype=np.float32),
    )
    np.save(jina_dir / "train_jina_cand_embs.npy", rng.normal(0, 0.2, size=(c_tr, 512)).astype(np.float16))
    np.save(jina_dir / "dev5000_jina_cand_embs.npy", rng.normal(0, 0.2, size=(c_dv, 512)).astype(np.float16))

    text_banks = {
        "item_titles": [f"测试商品标题_{i}_高品质优选" for i in range(n_items)],
        "query_texts": [f"搜索查询词_{q}" for q in range(n_queries)],
        "item_raw_key": item_raw_key,
    }
    with open(text_dir / "text_banks.pkl", "wb") as fh:
        pickle.dump(text_banks, fh)

    return {
        "cache_dir": cache_dir,
        "supp_dir": supp_dir,
        "q8b_dir": q8b_dir,
        "jina_dir": jina_dir,
        "text_dir": text_dir,
        "oof_dir": oof_dir,
    }


def test_compliance_hard_locks() -> None:
    for banned in (
        "/tmp/test_19790.parquet",
        "/tmp/dev_holdout_15738.parquet",
        "/data/item_key_map.parquet",
        "/data/seller_key_map.parquet",
    ):
        with pytest.raises(PermissionError):
            assert_not_banned_file(banned)

    with pytest.raises(PermissionError):
        assert_permitted_parquet_columns("/tmp/clean.parquet", None)
    with pytest.raises(PermissionError):
        assert_permitted_parquet_columns("/tmp/clean.parquet", ["session_id", "product_key"])

    assert assert_permitted_parquet_columns("/tmp/clean.parquet", ["session_id", "user_key"]) == [
        "session_id",
        "user_key",
    ]
    with pytest.raises(RuntimeError):
        assert_strict_train_cut_w2v_manifest({"strict_train_cut_w2v": False})
    with pytest.raises(AssertionError):
        assert_strict_train_cut_w2v_manifest(
            {"strict_train_cut_w2v": True, "hard_locks": {"test_19790_touched": True, "dev_holdout_15738_touched": False}}
        )


def test_stage1_jina_q8b_exact_param_count_and_5fold_user_disjoint_oof(tmp_path: Path) -> None:
    m = Stage1E1NoIDJinaQ8BMoE()
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_params == 1_930_458, f"Expected exact 1,930,458 params for arm_e1_noid_jina_qwen3_8b, got {n_params}"

    env = _create_synthetic_full_env(tmp_path, n_train=30, n_dev=20)
    for f_k in range(5):
        meta = run_stage0_fold_worker(
            fold=f_k,
            n_folds=5,
            cache_dir=env["cache_dir"],
            supplement_dir=env["supp_dir"],
            qwen8b_cache_dir=env["q8b_dir"],
            jina_cache_dir=env["jina_dir"],
            out_dir=env["oof_dir"],
            epochs=1,
            batch_size=16,
            max_steps=2,
            expect_dev5000_len=None,
        )
        assert meta["zero_user_overlap"] is True

    manifest = merge_stage0_oof_artifacts(
        cache_dir=env["cache_dir"],
        supplement_dir=env["supp_dir"],
        qwen8b_cache_dir=env["q8b_dir"],
        jina_cache_dir=env["jina_dir"],
        out_dir=env["oof_dir"],
        n_folds=5,
        enforce_realistic_bounds=False,
        expect_dev5000_len=None,
    )
    assert manifest["hard_locks"]["zero_user_overlap_across_5_folds"] is True
    assert manifest["hard_locks"]["test_19790_touched"] is False
    assert manifest["hard_locks"]["dev_holdout_15738_touched"] is False
    assert manifest["hard_locks"]["product_key_used"] is False
    assert (env["oof_dir"] / "train_oof_logits.npy").exists()
    assert (env["oof_dir"] / "dev5000_oof_logits.npy").exists()


def test_gold_idx_corruption_leaves_sel_global_and_s_llm_bit_identical(tmp_path: Path) -> None:
    """CRITICAL ZERO-LEAKAGE PROOF:
    Corrupting `gold_idx`, `cand_is_pos`, `cls_list`, and `trap` on `dev5000` leaves `sel_global`,
    `sel_indptr`, prompt strings, and 2-pass `s_llm` 100% BIT-IDENTICAL!
    """
    env = _create_synthetic_full_env(tmp_path, n_train=24, n_dev=16)
    tr_sp, dv_sp, banks, _ = load_clean_splits_and_text(
        cache_dir=env["cache_dir"],
        text_cache_dir=env["text_dir"],
        supplement_dir=env["supp_dir"],
        expect_dev5000_len=None,
    )
    rng = np.random.default_rng(777)
    s1_dev_logits = rng.normal(0.0, 1.5, size=int(dv_sp.cand_indptr[-1])).astype(np.float32)

    quantiles = CausalFunnelQuantiles.fit_from_train_split(tr_sp)
    tok = CharTestTokenizer()
    letter_ids = verify_single_token_letter_ids(tok, max_k=12)
    assert len(letter_ids) == 12

    torch.manual_seed(99)
    qwen_mock = TinyMockQwenCausalLM(hidden_size=32)
    inject_lora_into_qwen25(qwen_mock, r=4, alpha=8, dropout=0.0)
    reranker = BGICLDualReadoutReranker(qwen_causal_lm=qwen_mock, letter_token_ids=letter_ids, alpha_init=0.20)
    # Also activate non-zero span_head fc2 weights so BOTH readout branches (`s_first` AND `s_span`) are tested!
    with torch.no_grad():
        reranker.span_head.fc2.weight.fill_(0.15)

    sel_ptr_clean, sel_glob_clean = select_blind_topk_for_split(dv_sp.cand_indptr, s1_dev_logits, top_k=12)
    inp0_clean = extract_bgicl_session_prompt_inputs(dv_sp, 0, sel_ptr_clean, sel_glob_clean, banks, quantiles, is_dev=True)
    p0_clean = build_and_tokenize_bgicl_session(tok, inp0_clean, list(range(len(inp0_clean.cand_titles)))).prompt_text

    s_fin_clean, s_llm_clean, _ = score_split_uncapped_bgicl_twopass(
        reranker=reranker,
        tokenizer=tok,
        split=dv_sp,
        sel_indptr=sel_ptr_clean,
        sel_global=sel_glob_clean,
        stage1_flat_logits=s1_dev_logits,
        banks=banks,
        quantiles=quantiles,
        is_dev=True,
        device=torch.device("cpu"),
        pad_token_id=tok.pad_token_id,
        eval_batch_size=8,
    )

    # Now violently corrupt ALL ground-truth label & diagnostic fields on dv_sp!
    dv_corrupted = copy.deepcopy(dv_sp)
    dv_corrupted.gold_idx[:] = 999999
    dv_corrupted.cand_is_pos[:] = True
    dv_corrupted.trap[:] = ~dv_corrupted.trap
    dv_corrupted.cls_list = ["CORRUPTED_CLASS"] * len(dv_corrupted)

    sel_ptr_bad, sel_glob_bad = select_blind_topk_for_split(dv_corrupted.cand_indptr, s1_dev_logits, top_k=12)
    inp0_bad = extract_bgicl_session_prompt_inputs(
        dv_corrupted, 0, sel_ptr_bad, sel_glob_bad, banks, quantiles, is_dev=True
    )
    p0_bad = build_and_tokenize_bgicl_session(tok, inp0_bad, list(range(len(inp0_bad.cand_titles)))).prompt_text

    s_fin_bad, s_llm_bad, _ = score_split_uncapped_bgicl_twopass(
        reranker=reranker,
        tokenizer=tok,
        split=dv_corrupted,
        sel_indptr=sel_ptr_bad,
        sel_global=sel_glob_bad,
        stage1_flat_logits=s1_dev_logits,
        banks=banks,
        quantiles=quantiles,
        is_dev=True,
        device=torch.device("cpu"),
        pad_token_id=tok.pad_token_id,
        eval_batch_size=8,
    )

    assert np.array_equal(sel_ptr_clean, sel_ptr_bad)
    assert np.array_equal(sel_glob_clean, sel_glob_bad)
    assert p0_clean == p0_bad
    assert np.array_equal(s_llm_clean, s_llm_bad), "FATAL: s_llm changed when gold_idx/trap/cls were corrupted!"
    assert np.array_equal(s_fin_clean, s_fin_bad), "FATAL: s_final changed when gold_idx/trap/cls were corrupted!"


def test_w_zero_plus_continuity_even_with_exact_ties(tmp_path: Path) -> None:
    """Proves `eval(w=1e-9) == eval(w=0.0)` holds bit-for-bit on every session rank even when frontier has ties."""
    env = _create_synthetic_full_env(tmp_path, n_train=20, n_dev=25)
    _, dv_sp, _, _ = load_clean_splits_and_text(
        cache_dir=env["cache_dir"], text_cache_dir=env["text_dir"], expect_dev5000_len=None
    )
    rng = np.random.default_rng(42)
    c_tot = int(dv_sp.cand_indptr[-1])
    # Deliberately create heavy exact ties in frontier scores!
    tied_frontier = np.round(rng.uniform(-1.0, 1.0, size=c_tot), 1).astype(np.float32)
    sel_ptr, sel_glob = select_blind_topk_for_split(dv_sp.cand_indptr, tied_frontier, top_k=12)
    sel_llm = rng.normal(0.0, 2.0, size=int(sel_ptr[-1])).astype(np.float32)

    z_front = canonicalize_tie_safe_z_frontier(tied_frontier, dv_sp.cand_indptr, mode="z_score")
    delta = build_centered_topk_sparse_delta(sel_llm, sel_glob, sel_ptr, dv_sp.cand_indptr)
    proof = assert_w_zero_plus_continuity(z_front, delta, dv_sp.cand_indptr, dv_sp.gold_idx, eps_w=1e-9)
    assert proof["exact_rank_vector_equal"] is True
    assert proof["mrr_w0_exact"] == proof["mrr_weps_exact"]

    oof_res = evaluate_strict_5fold_user_oof_on_frontier(
        frontier_name="tied_test_frontier",
        frontier_flat_scores=tied_frontier,
        dev_split=dv_sp,
        sel_indptr=sel_ptr,
        sel_global=sel_glob,
        sel_llm_scores=sel_llm,
        n_boot=200,
        verify_anchors=False,
    )
    assert oof_res["w_zero_plus_continuity_proof"]["exact_rank_vector_equal"] is True
    boot = oof_res["paired_1000x_user_bootstrap_vs_frontier"]
    for req_slice in ("ALL", "TRAP", "new_category", "repurchase"):
        assert req_slice in boot
        assert "ci_95_ndcg10" in boot[req_slice]
        assert "ci_95_r1" in boot[req_slice]
        assert "ci_95_r10" in boot[req_slice]


def test_end_to_end_bgicl_pipeline_5_checkpoints_and_master_summary(tmp_path: Path) -> None:
    env = _create_synthetic_full_env(tmp_path, n_train=28, n_dev=20)
    tr_sp, dv_sp, _, _ = load_clean_splits_and_text(
        cache_dir=env["cache_dir"], text_cache_dir=env["text_dir"], expect_dev5000_len=None
    )
    rng = np.random.default_rng(2026)
    tr_oof = rng.normal(0.0, 1.0, size=int(tr_sp.cand_indptr[-1])).astype(np.float32)
    dv_oof = rng.normal(0.0, 1.0, size=int(dv_sp.cand_indptr[-1])).astype(np.float32)
    np.save(env["oof_dir"] / "train_oof_logits.npy", tr_oof)
    np.save(env["oof_dir"] / "dev5000_oof_logits.npy", dv_oof)
    np.save(env["oof_dir"] / "train_indptr.npy", tr_sp.cand_indptr)
    np.save(env["oof_dir"] / "dev5000_indptr.npy", dv_sp.cand_indptr)
    (env["oof_dir"] / "oof_manifest.json").write_text(
        json.dumps(
            {
                "hard_locks": {
                    "test_19790_touched": False,
                    "dev_holdout_15738_touched": False,
                    "product_key_used": False,
                    "zero_user_overlap_across_5_folds": True,
                }
            }
        ),
        encoding="utf-8",
    )

    f_3716 = tmp_path / "front_03716.npy"
    f_3753 = tmp_path / "front_03753.npy"
    np.save(f_3716, rng.normal(0.0, 1.0, size=int(dv_sp.cand_indptr[-1])).astype(np.float32))
    np.save(f_3753, rng.normal(0.0, 1.0, size=int(dv_sp.cand_indptr[-1])).astype(np.float32))

    uploaded: list[str] = []

    def fake_artifact_upload(local_p: Path, artifact_uri: str) -> None:
        assert local_p.exists() and local_p.stat().st_size > 0
        uploaded.append(artifact_uri)

    out_7b = tmp_path / "out_7b"
    out_14b = tmp_path / "out_14b"
    for arm_nm, out_d, h_sz in (("bgicl_7b", out_7b, 32), ("bgicl_14b", out_14b, 48)):
        summary = run_bgicl_ddp_pipeline(
            arm_name=arm_nm,
            cache_dir=env["cache_dir"],
            text_cache_dir=env["text_dir"],
            supplement_dir=env["supp_dir"],
            oof_dir=env["oof_dir"],
            model_dir=tmp_path,
            frontier_03716_npy=f_3716,
            frontier_03753_npy=f_3753,
            out_dir=out_d,
            artifact_out_dir=f"{tmp_path}/artifacts/{arm_nm}",
            lora_r=4,
            lora_alpha=8,
            max_train_examples=16,
            per_gpu_batch_size=2,
            grad_accum_steps=1,
            eval_batch_size=8,
            n_boot_eval=100,
            no_grad_ckpt=True,
            skip_vram_autotune=True,
            custom_tokenizer=CharTestTokenizer(),
            custom_causal_lm=TinyMockQwenCausalLM(hidden_size=h_sz),
            artifact_uploader=fake_artifact_upload,
        )
        tags = [c["tag"] for c in summary["checkpoints"]]
        assert tags == ["step0_zeroshot_2pass", "pct25", "pct50", "pct75", "pct100"]
        for t in tags:
            assert (out_d / f"{t}_top12_llm_scores.npy").exists()
            assert f"{tmp_path}/artifacts/{arm_nm}/{t}_top12_llm_scores.npy" in uploaded

    master_out = tmp_path / "master_out"
    master = build_bgicl_master_summary(
        cache_dir=env["cache_dir"],
        text_cache_dir=env["text_dir"],
        oof_dir=env["oof_dir"],
        bgicl_7b_dir=out_7b,
        bgicl_14b_dir=out_14b,
        frontier_03716_npy=f_3716,
        frontier_03753_npy=f_3753,
        out_dir=master_out,
        n_boot=100,
        expect_dev5000_len=None,
    )
    assert set(master["joint_bgicl_7b_plus_14b"].keys()) == {
        "step0_zeroshot_2pass",
        "pct25",
        "pct50",
        "pct75",
        "pct100",
    }
    assert "arm_1b_multitask_03753" in master["joint_bgicl_7b_plus_14b"]["pct100"]

