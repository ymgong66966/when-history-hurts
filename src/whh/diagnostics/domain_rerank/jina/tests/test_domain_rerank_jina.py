"""Unit tests verifying leakage guardrails, pure-text formatting, label-blind sampling, listwise CE, & w->0+ OOF fusion."""
from __future__ import annotations

import inspect
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from whh.diagnostics.domain_rerank.jina import (
    PURCHASE_LOSS_WEIGHT,
    CLICK_LOSS_WEIGHT,
    assert_permitted_parquet_columns,
)
from whh.diagnostics.domain_rerank.jina.data_788k import (
    format_item_pure_text,
    format_query_pure_text,
)
from whh.diagnostics.domain_rerank.jina.fast_oof_shard import merge_lora_into_base_inplace
from whh.diagnostics.domain_rerank.jina.k8s_pod import build_jina_ddp8_pod_spec
from whh.diagnostics.domain_rerank.jina.metrics_oof import (
    assign_user_key_folds,
    run_w0plus_5fold_user_oof_fusion,
)
from whh.diagnostics.domain_rerank.jina.modeling_jina_ddp import (
    LoRALinear,
    compute_masked_multipos_listwise_ce,
    format_jina_listwise_prompt,
    remap_positives_after_label_blind_slice,
    select_label_blind_candidates,
)


class TestDomainRerankJina(unittest.TestCase):
    def test_parquet_leakage_guardrails(self) -> None:
        self.assertEqual(PURCHASE_LOSS_WEIGHT, 2.0)
        self.assertEqual(CLICK_LOSS_WEIGHT, 1.0)
        with self.assertRaises(PermissionError):
            assert_permitted_parquet_columns("/tmp/item_key_map.parquet", ["item_key"])
        with self.assertRaises(PermissionError):
            assert_permitted_parquet_columns("/tmp/seller_key_map.parquet", ["seller_key"])
        with self.assertRaises(PermissionError):
            assert_permitted_parquet_columns("/tmp/items.parquet", ["item_key", "product_key"])
        with self.assertRaises(PermissionError):
            assert_permitted_parquet_columns("/tmp/labels.parquet", ["session_id", "purchase_product_key"])
        with self.assertRaises(PermissionError):
            assert_permitted_parquet_columns("/tmp/labels.parquet", ["session_id", "target_class_product"])
        with self.assertRaises(PermissionError):
            assert_permitted_parquet_columns("/tmp/sessions.parquet", None)
        cols = assert_permitted_parquet_columns("/tmp/items.parquet", ["item_key", "title", "brand_name", "category_key"])
        self.assertEqual(cols, ["item_key", "title", "brand_name", "category_key"])

    def test_pure_text_formatting_and_prompt_tokens(self) -> None:
        txt = format_item_pure_text("华为 Mate60 Pro <|embed_token|>", "华为", "手机")
        self.assertEqual(txt, "华为 Mate60 Pro | 品牌:华为 | 类目:手机")
        self.assertNotIn("<|embed_token|>", txt)

        txt_bad = format_item_pure_text("纯棉T恤", "无品牌", "unknown")
        self.assertEqual(txt_bad, "纯棉T恤")
        self.assertEqual(format_query_pure_text(""), "商品推荐")

        docs = [txt, txt_bad, "第三件商品 | 类目:服饰"]
        pr = format_jina_listwise_prompt("手机 <|rerank_token|>", docs)
        self.assertEqual(pr.count("<|embed_token|>"), 3)
        self.assertEqual(pr.count("<|rerank_token|>"), 1)

    def test_label_blind_candidate_selector_has_no_label_args(self) -> None:
        sig = inspect.signature(select_label_blind_candidates)
        for forbidden in ("gold_idx", "pos_indices", "trap", "purchased", "clicked", "labels"):
            self.assertNotIn(forbidden, sig.parameters)

        self.assertIsNone(select_label_blind_candidates(120, max_cands=250, seed=0, epoch=1, session_id=42))
        sel = select_label_blind_candidates(400, max_cands=250, seed=0, epoch=1, session_id=42)
        assert sel is not None
        self.assertEqual(len(sel), 250)
        self.assertTrue(np.all(np.diff(sel) > 0))

        # Remapping positives works cleanly when positive is inside or outside label-blind draw
        in_elem = int(sel[10])
        all_set = set(range(400)) - set(sel.tolist())
        out_elem = min(all_set)
        remapped = remap_positives_after_label_blind_slice(np.array([out_elem, in_elem]), sel)
        self.assertEqual(remapped.tolist(), [10])
        remapped_empty = remap_positives_after_label_blind_slice(np.array([out_elem]), sel)
        self.assertEqual(len(remapped_empty), 0)

    def test_masked_multipos_listwise_ce(self) -> None:
        scores = torch.tensor([0.45, -0.10, 0.25, 0.05], dtype=torch.float32, requires_grad=True)
        loss_1 = compute_masked_multipos_listwise_ce(scores, [2], inv_temp=20.0)
        assert loss_1 is not None
        ref_1 = F.cross_entropy((scores * 20.0).unsqueeze(0), torch.tensor([2]))
        self.assertAlmostEqual(float(loss_1.item()), float(ref_1.item()), places=6)

        # Multi-positive: positives 0 and 2 do not penalize each other in denominator
        loss_2 = compute_masked_multipos_listwise_ce(scores, [0, 2], inv_temp=20.0)
        assert loss_2 is not None
        loss_2.backward()
        assert scores.grad is not None
        self.assertLess(float(scores.grad[0].item()), 0.0)
        self.assertLess(float(scores.grad[2].item()), 0.0)
        self.assertGreater(float(scores.grad[1].item()), 0.0)
        self.assertGreater(float(scores.grad[3].item()), 0.0)

        self.assertIsNone(compute_masked_multipos_listwise_ce(scores, [], inv_temp=20.0))

    def test_user_disjoint_folds_and_w0plus_fusion(self) -> None:
        rng = np.random.default_rng(7)
        users = [f"u_{i // 3}" for i in range(120)]
        folds2 = assign_user_key_folds(users, n_folds=2, seed=42)
        u0 = {u for u, f in zip(users, folds2.tolist()) if f == 0}
        u1 = {u for u, f in zip(users, folds2.tolist()) if f == 1}
        self.assertTrue(u0.isdisjoint(u1))
        self.assertLessEqual(abs(int((folds2 == 0).sum()) - int((folds2 == 1).sum())), 6)

        n_sess = 60
        indptr = np.arange(0, (n_sess + 1) * 10, 10, dtype=np.int64)
        c_tot = int(indptr[-1])
        anc_lp = rng.normal(size=c_tot).astype(np.float32)
        jina_cos = rng.uniform(-0.5, 0.8, size=c_tot).astype(np.float32)
        gold = rng.integers(0, 10, size=n_sess, dtype=np.int32)
        mp_rk = rng.integers(1, 10, size=n_sess, dtype=np.int32)
        pb_rk = rng.integers(1, 10, size=n_sess, dtype=np.int32)
        cls_list = ["new_category" if i % 2 == 0 else "no_history" for i in range(n_sess)]
        trap = np.array([i % 5 == 0 for i in range(n_sess)], dtype=np.bool_)

        fus = run_w0plus_5fold_user_oof_fusion(
            anchor_name="v12_arm1b_abc",
            anchor_log_probs=anc_lp,
            jina_cosine_scores=jina_cos,
            session_ids=np.arange(1, n_sess + 1, dtype=np.int64),
            user_keys=users[:n_sess],
            cls_list=cls_list,
            trap=trap,
            cand_indptr=indptr,
            gold_idx=gold,
            mp_rk=mp_rk,
            pb_rk=pb_rk,
            compute_ci=True,
            verify_anchors=False,
        )
        for fam, proof in fus["w0plus_invariance_proofs"].items():
            self.assertTrue(proof["exact_rank_parity"], msg=f"Invariance failed on {fam}")
            self.assertEqual(proof["w0_mrr_exact"], proof["weps_mrr_exact"])

    def test_merge_lora_into_base_inplace(self) -> None:
        class Dummy(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                base = torch.nn.Linear(16, 12, bias=False)
                self.q_proj = LoRALinear(base, r=4, alpha=8, dropout=0.0)
                torch.nn.init.normal_(self.q_proj.lora_b, std=0.05)

        mod = Dummy().eval()
        x = torch.randn(5, 16)
        y_before = mod.q_proj(x).detach()
        n_m = merge_lora_into_base_inplace(mod)
        self.assertEqual(n_m, 1)
        self.assertIsInstance(mod.q_proj, torch.nn.Linear)
        y_after = mod.q_proj(x).detach()
        self.assertLess(float(torch.max(torch.abs(y_before - y_after)).item()), 1e-5)

    def test_k8s_pod_spec_guardrails(self) -> None:
        spec = build_jina_ddp8_pod_spec("rl-v13-jina-f0", gpus=4)
        ns = spec["spec"]["nodeSelector"]
        self.assertEqual(ns["karpenter.sh/nodepool"], "gpu-general-v2")
        self.assertEqual(ns["karpenter.k8s.aws/instance-family"], "g6e")
        res = spec["spec"]["containers"][0]["resources"]
        self.assertEqual(res["requests"]["nvidia.com/gpu"], "4")
        self.assertEqual(res["limits"]["nvidia.com/gpu"], "4")
        self.assertEqual(res["requests"]["memory"], res["limits"]["memory"])
        tols = {t["key"] for t in spec["spec"]["tolerations"]}
        self.assertIn("gpu", tols)


if __name__ == "__main__":
    unittest.main()
