"""Unit tests for DIN unnormalized activation unit, Dice, and SIM GSU + ESU (zero `product_key`)."""
from __future__ import annotations

import copy

import torch

from whh.baselines.din_sim.data import CAUSAL_FEAT_DIM
from whh.baselines.din_sim.models import (
    DINActivationUnit,
    DINReranker,
    Dice,
    SIMReranker,
    compute_rerank_loss,
    gsu_retrieve_batch,
)


def test_dice_eval_batch_invariance_and_gradients() -> None:
    torch.manual_seed(42)
    dice = Dice(16)
    dice.train()
    for _ in range(5):
        x = torch.randn(12, 16, requires_grad=True)
        y = dice(x)
        y.pow(2).mean().backward()
    assert dice.alpha.grad is not None and torch.isfinite(dice.alpha.grad).all()

    dice.eval()
    x_test = torch.randn(8, 16)
    out_batch = dice(x_test)
    out_single = dice(x_test[0:1])
    assert torch.allclose(out_batch[0:1], out_single, atol=1e-5)


def test_din_activation_fast_decomp_exact_equivalence_and_unnormalized_sum() -> None:
    torch.manual_seed(7)
    unit_fast = DINActivationUnit(dim=32, hidden=(24, 12))
    unit_ref = copy.deepcopy(unit_fast)

    e_h1 = torch.randn(3, 6, 32, requires_grad=True)
    e_c1 = torch.randn(3, 5, 32, requires_grad=True)
    e_h2 = e_h1.detach().clone().requires_grad_(True)
    e_c2 = e_c1.detach().clone().requires_grad_(True)
    mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, False, False, False, False, False],
            [False, False, False, False, False, False],
        ]
    )

    u_fast, w_fast = unit_fast(e_h1, e_c1, mask, use_fast_decomp=True, return_weights=True)
    u_ref, w_ref = unit_ref(e_h2, e_c2, mask, use_fast_decomp=False, return_weights=True)

    assert torch.allclose(w_fast, w_ref, atol=1e-5)
    assert torch.allclose(u_fast, u_ref, atol=1e-5)
    assert torch.all(w_fast[0, :, 3:] == 0.0)
    assert torch.all(u_fast[2] == 0.0)

    (u_fast.sum() * 0.5).backward()
    (u_ref.sum() * 0.5).backward()
    assert torch.allclose(e_h1.grad, e_h2.grad, atol=1e-5)
    assert torch.allclose(e_c1.grad, e_c2.grad, atol=1e-5)
    assert torch.allclose(unit_fast.fc1.weight.grad, unit_ref.fc1.weight.grad, atol=1e-5)

    unit_fast.eval()
    h_base = torch.randn(1, 4, 32)
    h_base[0, 1] = h_base[0, 0]
    h_base[0, 2:] = 1e6
    c_base = torch.randn(1, 3, 32)
    m_one = torch.tensor([[True, False, False, False]])
    m_two = torch.tensor([[True, True, False, False]])

    u_one = unit_fast(h_base, c_base, m_one)
    u_two = unit_fast(h_base, c_base, m_two)
    assert torch.allclose(u_two, 2.0 * u_one, atol=1e-5)


def test_sim_gsu_uncapped_retrieval_beyond_200_and_chronological_order() -> None:
    torch.manual_seed(11)
    l_len = 320
    cand_cat = torch.tensor([[5, 9]])    # cand 0 has cat=5; cand 1 has cat=9 (no hard match -> pure GSU-Soft!)
    cand_item = torch.tensor([[500, 600]])
    c_vec0 = torch.nn.functional.normalize(torch.randn(128), dim=0)
    c_vec1 = torch.nn.functional.normalize(torch.randn(128), dim=0)
    cand_w2v_norm = torch.stack([c_vec0, c_vec1], dim=0).unsqueeze(0)
    cand_mask = torch.tensor([[True, True]])
    sess_time = torch.tensor([5000])

    full_item = torch.arange(1, l_len + 1).unsqueeze(0)
    full_cat = torch.full((1, l_len), 3, dtype=torch.long)
    full_type = torch.ones((1, l_len), dtype=torch.long)
    full_time = torch.arange(1000, 1000 + l_len).unsqueeze(0)
    full_w2v = torch.nn.functional.normalize(torch.randn(1, l_len, 128), dim=-1)
    full_mask = torch.ones((1, l_len), dtype=torch.bool)

    full_cat[0, 4] = 5
    full_cat[0, 15] = 5
    full_w2v[0, 8] = c_vec0
    full_w2v[0, 260] = c_vec1

    out = gsu_retrieve_batch(
        cand_cat=cand_cat,
        cand_item=cand_item,
        cand_w2v_norm=cand_w2v_norm,
        cand_mask=cand_mask,
        sess_time=sess_time,
        full_hist_item=full_item,
        full_hist_cat=full_cat,
        full_hist_type=full_type,
        full_hist_time=full_time,
        full_hist_w2v_norm=full_w2v,
        full_hist_mask=full_mask,
        k_gsu=10,
        k_soft=6,
    )

    val0 = out["gsu_valid"][0, 0]
    items0 = out["gsu_item"][0, 0][val0].tolist()
    srcs0 = out["gsu_src"][0, 0][val0].tolist()
    assert len(items0) == 8
    assert 5 in items0 and 16 in items0 and 9 in items0
    assert items0 == sorted(items0)
    assert srcs0[items0.index(5)] == 1
    assert srcs0[items0.index(16)] == 1
    assert srcs0[items0.index(9)] == 2

    val1 = out["gsu_valid"][0, 1]
    items1 = out["gsu_item"][0, 1][val1].tolist()
    assert len(items1) == 6
    assert 261 in items1
    assert items1 == sorted(items1)
    assert all(s == 2 for s in out["gsu_src"][0, 1][val1].tolist())


def test_din_and_sim_forward_backward_including_no_history() -> None:
    torch.manual_seed(99)
    bsz, m_len = 4, 7
    n_items, n_cats, n_brands = 30, 8, 6

    cand_mask = torch.tensor(
        [
            [True, True, True, True, True, True, True],
            [True, True, True, True, True, False, False],
            [True, True, True, True, False, False, False],
            [True, True, True, False, False, False, False],
        ]
    )
    pos_mask = torch.zeros_like(cand_mask)
    pos_mask[:, 0] = True
    pos_mask[0, 2] = True

    cand_ids = torch.randint(1, n_items, (bsz, m_len)) * cand_mask.long()
    item_w2v = torch.randn(n_items + 1, 128); item_w2v[0] = 0.0
    item_wn = torch.nn.functional.normalize(item_w2v, dim=-1); item_wn[0] = 0.0
    item_cat = torch.randint(2, n_cats, (n_items + 1,)); item_cat[0] = 0
    item_brand = torch.randint(2, n_brands, (n_items + 1,)); item_brand[0] = 0

    base_batch = {
        "cand_item": cand_ids,
        "cand_mask": cand_mask,
        "pos_mask": pos_mask,
        "cand_feats": torch.randn(bsz, m_len, CAUSAL_FEAT_DIM),
        "cand_w2v": item_w2v[cand_ids],
        "cand_w2v_norm": item_wn[cand_ids],
        "cand_cat": item_cat[cand_ids],
        "cand_brand": item_brand[cand_ids],
        "query_w2v": torch.randn(bsz, 128),
        "query_w2v_norm": torch.nn.functional.normalize(torch.randn(bsz, 128), dim=-1),
        "sess_time": torch.tensor([2000, 2100, 2200, 2300]),
    }

    # --- Test DIN ---
    din_batch = dict(base_batch)
    h_mk = torch.tensor([[True] * 5 + [False] * 3, [True] * 2 + [False] * 6, [True] * 4 + [False] * 4, [False] * 8])
    h_items = torch.randint(1, n_items, (bsz, 8)) * h_mk.long()
    din_batch["hist_mask"] = h_mk
    din_batch["hist_w2v"] = item_w2v[h_items]
    din_batch["hist_cat"] = item_cat[h_items]
    din_batch["hist_brand"] = item_brand[h_items]
    din_batch["hist_type"] = torch.randint(1, 3, (bsz, 8)) * h_mk.long()

    din = DINReranker(n_cats=n_cats, n_brands=n_brands)
    z_din = din(din_batch)
    assert z_din.shape == (bsz, m_len)
    assert torch.isfinite(z_din).all()
    loss_bce = compute_rerank_loss(z_din, cand_mask, pos_mask, loss_type="bce")
    loss_bce.backward()
    for name, p in din.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"DIN bad grad on {name}"

    # --- Test SIM (including row 3 `no_history`, zero `product_key`) ---
    sim_batch = dict(base_batch)
    f_mk = torch.zeros((bsz, 25), dtype=torch.bool)
    f_mk[0, :25] = True
    f_mk[1, :7] = True
    f_mk[2, :12] = True
    f_items = torch.randint(1, n_items, (bsz, 25)) * f_mk.long()
    sim_batch["full_hist_item"] = f_items
    sim_batch["full_hist_cat"] = item_cat[f_items]
    sim_batch["full_hist_type"] = torch.randint(1, 3, (bsz, 25)) * f_mk.long()
    sim_batch["full_hist_time"] = torch.arange(100, 125).unsqueeze(0).expand(bsz, 25) * f_mk.long()
    sim_batch["full_hist_w2v_norm"] = item_wn[f_items]
    sim_batch["full_hist_mask"] = f_mk

    s_mk = f_mk[:, :10]
    s_items = f_items[:, :10]
    sim_batch["short_mask"] = s_mk
    sim_batch["short_w2v"] = item_w2v[s_items]
    sim_batch["short_cat"] = item_cat[s_items]
    sim_batch["short_brand"] = item_brand[s_items]
    sim_batch["short_type"] = sim_batch["full_hist_type"][:, :10]
    sim_batch["short_time_bucket"] = torch.randint(1, 10, (bsz, 10)) * s_mk.long()
    sim_batch["item_w2v_table"] = item_w2v
    sim_batch["item_cat_table"] = item_cat
    sim_batch["item_brand_table"] = item_brand

    sim = SIMReranker(n_cats=n_cats, n_brands=n_brands)
    z_sim = sim(sim_batch)
    assert z_sim.shape == (bsz, m_len)
    assert torch.isfinite(z_sim).all()
    loss_ce = compute_rerank_loss(z_sim, cand_mask, pos_mask, loss_type="listwise_ce")
    loss_ce.backward()
    for name, p in sim.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"SIM bad grad on {name}"
