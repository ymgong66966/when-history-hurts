"""Self-verification pytest suite for `public_search_pilot.domain_rerank_qwen3_reranker`."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

from whh.diagnostics.domain_rerank.qwen3 import TRAIN_CUT
from whh.diagnostics.domain_rerank.qwen3.blind_top24 import (
    assert_select_blind_top24_signature_clean,
    select_blind_top24,
)
from whh.diagnostics.domain_rerank.qwen3.compliance import (
    assert_not_banned_file,
    assert_permitted_parquet_columns,
)
from whh.diagnostics.domain_rerank.qwen3.dataset import (
    MmapDomainTrainSampler,
    MmapUTF8Bank,
    build_domain_pure_text_cache,
    format_item_document,
    write_utf8_bank,
)
from whh.diagnostics.domain_rerank.qwen3.metrics_oof import (
    assert_zero_weight_invariance,
    canonicalize_tie_safe_signal,
    run_v12_5fold_user_oof_fusion,
)
from whh.diagnostics.domain_rerank.qwen3.modeling_lora import (
    Qwen3YesNoTemplateTokenizer,
    assert_intact_frozen_lm_head,
    compute_session_rerank_loss,
    extract_lora_state_dict,
    forward_yes_no_scores,
    inject_lora_adapters,
    load_lora_state_dict,
)


def test_compliance_bans_product_key_and_disallowed_items_cols() -> None:
    with pytest.raises(PermissionError):
        assert_not_banned_file("/tmp/item_key_map.parquet")
    with pytest.raises(PermissionError):
        assert_not_banned_file("/tmp/test_19790.parquet")
    with pytest.raises(PermissionError):
        assert_not_banned_file("/tmp/dev_holdout_15738.parquet")
    with pytest.raises(PermissionError):
        assert_permitted_parquet_columns("/tmp/items.parquet", ["item_key", "product_key"])
    with pytest.raises(PermissionError):
        assert_permitted_parquet_columns("/tmp/items.parquet", ["item_key", "title", "category_l1"])
    cols = assert_permitted_parquet_columns(
        "/tmp/items.parquet",
        ["item_key", "title", "brand_name", "category_key", "seller_key"],
    )
    assert cols == ["item_key", "title", "brand_name", "category_key", "seller_key"]


def test_blind_top24_signature_and_selection() -> None:
    assert_select_blind_top24_signature_clean()
    indptr = np.array([0, 5, 35], dtype=np.int64)
    logits = np.arange(35, dtype=np.float32)
    sel_ptr, sel_glob = select_blind_top24(indptr, logits, top_k=24)
    assert sel_ptr.tolist() == [0, 5, 29]
    # Second session has 30 items [5..34]; top 24 highest logits are [11..34] in ascending pool order
    assert sel_glob[5:].tolist() == list(range(11, 35))


def test_pure_text_formatter_and_mmap_utf8_bank(tmp_path: Path) -> None:
    doc = format_item_document("华为P40手机壳防摔硅胶套", "华为", "手机保护套")
    assert doc == "华为P40手机壳防摔硅胶套 | 品牌: 华为 | 类目: 手机保护套"
    doc_null_brand = format_item_document("纯棉短袖T恤", "无品牌", "UNKNOWN")
    assert doc_null_brand == "纯棉短袖T恤"

    strs = ["", "蓝牙耳机 降噪", doc, "纯文本测试 🚀"]
    write_utf8_bank(strs, tmp_path / "u.npy", tmp_path / "o.npy")
    bank = MmapUTF8Bank(tmp_path / "u.npy", tmp_path / "o.npy")
    assert len(bank) == len(strs)
    assert [bank[i] for i in range(len(strs))] == strs


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 2
    padding_side = "left"

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {"yes": 11, "no": 12}.get(tok, 2)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [3 + ( ord(ch) % 7 ) for ch in text[:12]]

    def __call__(
        self,
        texts: list[str],
        padding: bool = False,
        truncation: bool = True,
        max_length: int = 128,
        add_special_tokens: bool = False,
        return_attention_mask: bool = False,
    ) -> dict[str, list[list[int]]]:
        out = [[13 + (ord(c) % 15) for c in t[:max_length]] for t in texts]
        return {"input_ids": out}


class _ToyQwenCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "q_proj": nn.Linear(hidden, hidden, bias=False),
                        "v_proj": nn.Linear(hidden, hidden, bias=False),
                        "up_proj": nn.Linear(hidden, hidden, bias=False),
                        "down_proj": nn.Linear(hidden, hidden, bias=False),
                    }
                )
            ]
        )
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool = False,
        logits_to_keep: int = 0,
    ) -> SimpleNamespace:
        h = self.embed(input_ids)
        for blk in self.layers:
            h = h + blk["down_proj"](torch.tanh(blk["up_proj"](blk["q_proj"](h) + blk["v_proj"](h))))
        if logits_to_keep == 1:
            h = h[:, -1:, :]
        return SimpleNamespace(logits=self.lm_head(h))


def test_intact_lm_head_lora_zero_init_and_backward() -> None:
    torch.manual_seed(0)
    model = _ToyQwenCausalLM()
    helper = Qwen3YesNoTemplateTokenizer(_DummyTokenizer(), max_body_tokens=32)
    seqs = helper.encode_pairs_unpadded([("苹果手机壳", "iPhone15硅胶壳 | 品牌: 苹果"), ("苹果手机壳", "安卓数据线")])
    inp, am = helper.pad_token_lists(seqs, device=torch.device("cpu"))

    model.eval()
    with torch.no_grad():
        base_scores = forward_yes_no_scores(model, inp, am, helper.pos_id, helper.neg_id)

    info = inject_lora_adapters(model, r=4, alpha=8.0, dropout=0.0)
    assert info["n_lora_modules"] == 4
    assert_intact_frozen_lm_head(model, max(helper.pos_id, helper.neg_id))

    model.eval()
    with torch.no_grad():
        step0_scores = forward_yes_no_scores(model, inp, am, helper.pos_id, helper.neg_id)
    # Zero-initialized lora_B guarantees bit-exact zero-shot equivalence at Step 0!
    assert torch.allclose(base_scores, step0_scores, atol=1e-6)

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    lm_head_before = model.lm_head.weight.detach().clone()
    sc = forward_yes_no_scores(model, inp, am, helper.pos_id, helper.neg_id).view(1, 2)
    loss, stats = compute_session_rerank_loss(sc, torch.tensor([1]))
    loss.backward()
    opt.step()

    assert torch.equal(model.lm_head.weight, lm_head_before), "lm_head must remain completely frozen!"
    sd = extract_lora_state_dict(model)
    assert any(v.abs().sum().item() > 0 for k, v in sd.items() if "lora_B" in k)
    load_lora_state_dict(model, sd)
    assert stats["loss"] > 0.0


def test_dataset_builder_strict_cutoff_and_same_session_hard_negs(tmp_path: Path) -> None:
    ks_dir = tmp_path / "ks"
    cache_dir = tmp_path / "step1"
    oof_dir = tmp_path / "oof"
    out_dir = tmp_path / "out"
    for d in (ks_dir, cache_dir, oof_dir, out_dir):
        d.mkdir(parents=True)

    # items.parquet includes product_key on disk to verify builder NEVER reads it
    pq.write_table(
        pa.table(
            {
                "item_key": [10, 11, 12, 13, 14],
                "product_key": [900, 901, 902, 903, 904],
                "title": ["无线蓝牙耳机", "有线入耳式耳机", "手机充电器快充", "蓝牙音箱便携", "运动蓝牙耳机防水"],
                "brand_name": ["小米", "无品牌", "华为", "索尼", "漫步者"],
                "category_key": ["蓝牙耳机", "有线耳机", "充电器", "音箱", "蓝牙耳机"],
                "seller_key": [1, 2, 3, 4, 5],
            }
        ),
        ks_dir / "items.parquet",
    )

    # sessions.parquet:
    #   sid 1: train purchase (< TRAIN_CUT)
    #   sid 2: train click-only (< TRAIN_CUT)
    #   sid 3: time_index >= TRAIN_CUT even if part=='train' -> MUST BE EXCLUDED from training!
    #   sid 100: locked dev5000 session
    #   sid 200: dev_holdout session -> MUST NEVER BE TOUCHED!
    pq.write_table(
        pa.table(
            {
                "session_id": [1, 2, 3, 100, 200],
                "user_key": ["u1", "u2", "u3", "ud1", "uh1"],
                "time_index": [100_000, 500_000, TRAIN_CUT + 5, TRAIN_CUT + 100, TRAIN_CUT + 200],
                "part": ["train", "train", "train", "dev", "dev"],
                "query": ["蓝牙耳机", "快充充电器", "泄露测试词", "运动耳机", "holdout词"],
                "candidates": [[10, 11, 12, 13], [12, 10, 13], [10, 11], [14, 11, 12], [10, 12]],
                "clicked": [[10, 11], [12], [10], [14], [10]],
                "purchased": [[10], [], [10], [14], [10]],
            }
        ),
        ks_dir / "sessions.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "session_id": [1, 2],
                "part": ["train", "train"],
                "row_type": ["purchase", "click"],
                "purchase_item_key": [10, None],
                "clicked_item_keys": [[10, 11], [12]],
            }
        ),
        ks_dir / "labels.parquet",
    )

    # Toy splits_core.pkl (override 5000-len check by providing synthetic 5000/15738 dev_split_sids? Wait: builder asserts 5000)
    # Build 5000 synthetic dev5000 sids (100..5099) and 15738 holdout sids (10000..25737)
    dev_sids = list(range(100, 5100))
    holdout_sids = list(range(10000, 25738))
    (tmp_path / "dev_split_sids.json").write_text(
        json.dumps({"dev5000": dev_sids, "dev_holdout": holdout_sids}), encoding="utf-8"
    )

    # Update sessions.parquet to contain all dev_sids + train sids 1, 2, 3 + holdout 10000
    all_sids = [1, 2, 3, 10000] + dev_sids
    n_dev = len(dev_sids)
    pq.write_table(
        pa.table(
            {
                "session_id": all_sids,
                "user_key": ["u1", "u2", "u3", "uh"] + [f"ud_{i}" for i in range(n_dev)],
                "time_index": [100_000, 500_000, TRAIN_CUT + 5, TRAIN_CUT + 50] + [TRAIN_CUT + 100 + i for i in range(n_dev)],
                "part": ["train", "train", "train", "dev"] + ["dev"] * n_dev,
                "query": ["蓝牙耳机", "快充充电器", "泄露测试词", "holdout词"] + ["运动耳机"] * n_dev,
                "candidates": [[10, 11, 12, 13], [12, 10, 13], [10, 11], [10, 12]] + [[14, 11]] * n_dev,
                "clicked": [[10, 11], [12], [10], [10]] + [[14]] * n_dev,
                "purchased": [[10], [], [10], [10]] + [[14]] * n_dev,
            }
        ),
        ks_dir / "sessions.parquet",
    )

    (cache_dir / "cache_manifest.json").write_text(
        json.dumps({"hard_locks": {"test_19790_touched": False, "dev_holdout_15738_touched": False}}),
        encoding="utf-8",
    )
    tr_sp = {
        "name": "train",
        "session_ids": np.array([1], dtype=np.int64),
        "user_keys": ["u1"],
        "cls_list": ["new_category"],
        "trap": np.array([True]),
        "gold_idx": np.array([0], dtype=np.int32),
        "mp_rk": np.array([2], dtype=np.int32),
        "pb_rk": np.array([2], dtype=np.int32),
        "cand_indptr": np.array([0, 4], dtype=np.int64),
        "cand_local_item": np.array([1, 2, 3, 4], dtype=np.int32),
        "cand_x37": np.zeros((4, 37), dtype=np.float16),
    }
    dv_sp = {
        "name": "dev5000",
        "session_ids": np.array(dev_sids, dtype=np.int64),
        "user_keys": [f"ud_{i}" for i in range(n_dev)],
        "cls_list": ["new_category"] * n_dev,
        "trap": np.array([i % 2 == 0 for i in range(n_dev)], dtype=np.bool_),
        "gold_idx": np.zeros(n_dev, dtype=np.int32),
        "mp_rk": np.ones(n_dev, dtype=np.int32),
        "pb_rk": np.ones(n_dev, dtype=np.int32),
        "cand_indptr": np.arange(0, 2 * n_dev + 1, 2, dtype=np.int64),
        "cand_local_item": np.tile(np.array([5, 2], dtype=np.int32), n_dev),
        "cand_x37": np.zeros((2 * n_dev, 37), dtype=np.float16),
    }
    with open(cache_dir / "splits_core.pkl", "wb") as fh:
        pickle.dump(
            {
                "train": tr_sp,
                "dev5000": dv_sp,
                "item_raw_key": np.array([0, 10, 11, 12, 13, 14], dtype=np.int64),
                "item_prod_key": np.array([0, 900, 901, 902, 903, 904], dtype=np.int64),
            },
            fh,
        )
    np.save(oof_dir / "train_oof_logits.npy", np.array([0.5, 0.2, 0.1, -0.3], dtype=np.float32))
    np.save(oof_dir / "dev5000_oof_logits.npy", np.zeros(2 * n_dev, dtype=np.float32))

    meta = build_domain_pure_text_cache(
        ks_dir=ks_dir,
        step1_cache_dir=cache_dir,
        dev_split_json_path=tmp_path / "dev_split_sids.json",
        oof_stage1_dir=oof_dir,
        out_dir=out_dir,
        probe_train_sessions=1,
    )
    assert meta["population_lt_1546477"]["retained_train_total_sessions"] == 2
    assert meta["max_train_time_index"] < TRAIN_CUT

    sampler = MmapDomainTrainSampler(out_dir, num_negs=2)
    assert sampler.session_ids.tolist() == [1, 2]
    # For sid=1: candidates=[10,11,12,13], purchased=[10], clicked=[10,11] -> item 11 was clicked so hard negs MUST ONLY be {12, 13}!
    pairs_s1, is_pur_1 = sampler.sample_session_pairs(0, np.random.default_rng(0))
    assert is_pur_1 == 1
    assert "无线蓝牙耳机" in pairs_s1[0][1]
    for _, neg_doc in pairs_s1[1:]:
        assert "有线入耳式耳机" not in neg_doc, "Clicked item 11 must NOT be sampled as an unengaged negative!"


def test_w_to_zero_plus_5fold_oof_invariance() -> None:
    rng = np.random.default_rng(42)
    n_sess = 40
    indptr = np.arange(0, 4 * n_sess + 1, 4, dtype=np.int64)
    c_tot = int(indptr[-1])
    anc_raw = rng.normal(size=c_tot).astype(np.float32)
    dom_raw = rng.normal(size=c_tot).astype(np.float32)
    gold_idx = rng.integers(0, 4, size=n_sess, dtype=np.int32)

    anc_sig = canonicalize_tie_safe_signal(anc_raw, indptr, mode="log_prob", is_log_prob=True)
    dom_sig = canonicalize_tie_safe_signal(dom_raw, indptr, mode="log_prob", is_log_prob=False)
    proof = assert_zero_weight_invariance(anc_sig, [dom_sig], ["dom"], indptr, gold_idx, eps_w=1e-9)
    assert proof["per_candidate_passed"]["dom"] is True

    dev_eval = {
        "session_ids": np.arange(n_sess, dtype=np.int64),
        "user_keys": np.array([f"u_{i // 2}" for i in range(n_sess)], dtype=object),
        "cls_list": np.array(["new_category"] * n_sess, dtype=object),
        "trap": np.array([i % 3 == 0 for i in range(n_sess)], dtype=np.bool_),
        "gold_idx": gold_idx,
        "mp_rk": np.ones(n_sess, dtype=np.int32) * 2,
        "pb_rk": np.ones(n_sess, dtype=np.int32) * 2,
        "cand_indptr": indptr,
        "sel_top24_indptr": indptr,
        "sel_top24_global": np.arange(c_tot, dtype=np.int64),
    }
    res = run_v12_5fold_user_oof_fusion(anc_raw, dev_eval, dom_raw, dom_raw, verify_anchors=False)
    assert res["best_oof_config"] in res["configs"]


def test_evaluate_and_checkpoint_15m_end_to_end(tmp_path: Path) -> None:
    from whh.diagnostics.domain_rerank.qwen3.train_ddp import evaluate_and_checkpoint_15m

    write_utf8_bank(["", "蓝牙耳机", "充电器"], tmp_path / "qu.npy", tmp_path / "qo.npy")
    write_utf8_bank(["商品", "无线蓝牙耳机 | 品牌: 小米", "快充充电器 | 品牌: 华为"], tmp_path / "du.npy", tmp_path / "do.npy")
    qb = MmapUTF8Bank(tmp_path / "qu.npy", tmp_path / "qo.npy")
    db = MmapUTF8Bank(tmp_path / "du.npy", tmp_path / "do.npy")

    model = _ToyQwenCausalLM()
    inject_lora_adapters(model, r=4, alpha=8.0, dropout=0.0)
    helper = Qwen3YesNoTemplateTokenizer(_DummyTokenizer(), max_body_tokens=32)

    n_s = 10
    indptr = np.arange(0, 2 * n_s + 1, 2, dtype=np.int64)
    fake_eval = {
        "session_ids": np.arange(1, n_s + 1, dtype=np.int64),
        "user_keys": np.array([f"u_{i // 2}" for i in range(n_s)], dtype=object),
        "cls_list": np.array(["new_category"] * n_s, dtype=object),
        "trap": np.array([i % 2 == 0 for i in range(n_s)], dtype=np.bool_),
        "gold_idx": np.zeros(n_s, dtype=np.int32),
        "mp_rk": np.ones(n_s, dtype=np.int32),
        "pb_rk": np.ones(n_s, dtype=np.int32),
        "query_id": np.ones(n_s, dtype=np.int32),
        "cand_indptr": indptr,
        "cand_doc_id": np.tile(np.array([1, 2], dtype=np.int32), n_s),
        "cand_x37": np.zeros((2 * n_s, 37), dtype=np.float16),
        "stage1_oof_logits": np.linspace(1.0, -1.0, 2 * n_s, dtype=np.float32),
        "sel_top24_indptr": indptr,
        "sel_top24_global": np.arange(2 * n_s, dtype=np.int64),
    }
    v12_lp = np.linspace(0.5, -0.5, 2 * n_s, dtype=np.float32)

    entry = evaluate_and_checkpoint_15m(
        ckpt_tag="ckpt_00m_smoke",
        opt_step=0,
        cum_train_sec=0.0,
        sessions_seen=0,
        pairs_seen=0,
        model=model,
        helper=helper,
        query_bank=qb,
        doc_bank=db,
        dev_eval=fake_eval,
        tr_probe_eval=fake_eval,
        v12_anchor_lp=v12_lp,
        out_dir=tmp_path / "run_out",
        artifact_out_dir=None,
        device=torch.device("cpu"),
        eval_max_bs=8,
        rank=0,
        world_size=1,
    )
    assert entry["ckpt_tag"] == "ckpt_00m_smoke"
    assert (tmp_path / "run_out" / "checkpoints" / "ckpt_00m_smoke" / "lora_adapter.pt").exists()
    assert (tmp_path / "run_out" / "checkpoints" / "ckpt_00m_smoke" / "dev5000_top24.npz").exists()
    assert (tmp_path / "run_out" / "eval_history.jsonl").exists()

