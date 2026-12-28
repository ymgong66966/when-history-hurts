from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from whh.baselines.tabular.dcn_v2 import (
    CrossNetMix,
    CrossNetV2,
    DCNv2Ranker,
    PackedListwiseSplit,
    masked_listwise_ce_loss,
    predict_dcn_v2_scores,
    train_and_select_dcn_v2,
)
from whh.baselines.tabular.features import compute_train_zscore_stats


def test_crossnet_v2_exact_polynomial_math_and_cross_hessian() -> None:
    torch.manual_seed(11)
    net = CrossNetV2(in_features=5, num_layers=2)
    # Assign non-trivial weights to verify exact Eq. 2 recurrence: x_{l+1} = x_0 * (W_l x_l + b_l) + x_l
    with torch.no_grad():
        for l, layer in enumerate(net.layers):
            layer.weight.copy_(torch.randn_like(layer.weight) * 0.4)
            layer.bias.copy_(torch.randn_like(layer.bias) * 0.1)

    x0 = torch.randn(7, 5, requires_grad=True)
    out = net(x0)

    x1_ref = x0 * (x0 @ net.layers[0].weight.T + net.layers[0].bias) + x0
    x2_ref = x0 * (x1_ref @ net.layers[1].weight.T + net.layers[1].bias) + x1_ref
    torch.testing.assert_close(out, x2_ref, rtol=1e-6, atol=1e-6)

    # Verify explicit multiplicative feature interaction: mixed partial d^2(sum(out)) / (dx_i dx_j) != 0
    scalar = out[0].sum()
    grad_x0 = torch.autograd.grad(scalar, x0, create_graph=True)[0][0]
    hess_row0 = torch.autograd.grad(grad_x0[0], x0, retain_graph=True)[0][0]
    assert float(hess_row0[1:].abs().max().item()) > 1e-3


def test_crossnet_mix_matches_explicit_expert_loop() -> None:
    torch.manual_seed(19)
    d, L, K, r = 12, 3, 4, 5
    mix = CrossNetMix(in_features=d, num_layers=L, num_experts=K, low_rank=r)
    x0 = torch.randn(9, d)
    got = mix(x0)

    # Explicit per-layer, per-expert reference implementation of Wang et al. WWW'21 Eq. 4
    xl = x0
    for l in range(L):
        gates = torch.softmax(mix.gates[l](xl), dim=-1)  # (N, K)
        acc = torch.zeros_like(xl)
        for k in range(K):
            v_k = torch.tanh(xl @ mix.V[l][k])  # (N, r)
            c_k = torch.tanh(v_k @ mix.C[l][k])  # (N, r)
            u_k = c_k @ mix.U[l][k].T + mix.bias[l][k]  # (N, d)
            e_k = x0 * u_k
            acc = acc + gates[:, k : k + 1] * e_k
        xl = acc + xl
    torch.testing.assert_close(got, xl, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("variant", ["raw37_parallel", "proj128_dual_cross"])
def test_dcn_v2_ranker_zero_cross_candidate_leakage(variant: str) -> None:
    torch.manual_seed(23)
    model = DCNv2Ranker(in_features=37, variant=variant).eval()
    x1 = torch.randn(16, 37)
    bp1 = torch.randn(16)
    x2 = x1.clone()
    bp2 = bp1.clone()
    # Perturb candidate 15 massively; candidates 0..14 must have identical logits
    x2[15] += 50.0
    bp2[15] -= 25.0
    with torch.no_grad():
        lg1, _ = model(x1, bp1)
        lg2, _ = model(x2, bp2)
    torch.testing.assert_close(lg1[:15], lg2[:15], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("hn_weight", [0.0, 0.25])
def test_batched_masked_listwise_loss_and_grads_match_per_session_loop(hn_weight: float) -> None:
    """Prove vectorized ragged-to-padded batch loss & parameter gradients match per-session loop to 1e-6."""
    rng = np.random.default_rng(77)
    # Include edge-case session lengths: 1, 2, 3, 4, 11, 19
    lengths = [1, 2, 3, 4, 11, 19]
    rows = []
    for i, n_c in enumerate(lengths):
        x37 = rng.normal(0.0, 1.0, size=(n_c, 37)).astype(np.float32)
        bp = rng.normal(0.0, 1.0, size=(n_c,)).astype(np.float32)
        rows.append(
            dict(
                sid=100 + i,
                user=f"u{i}",
                cls="new_category",
                trap=False,
                gold_idx=int(rng.integers(0, n_c)),
                base_prior=bp,
                x37=x37,
                rk_mp_full=1,
            )
        )

    mean_37, std_37 = compute_train_zscore_stats(rows)
    packed = PackedListwiseSplit(rows, mean_37, std_37, device="cpu")

    torch.manual_seed(101)
    m_batched = DCNv2Ranker(in_features=37, variant="proj128_dual_cross", dropout=0.0)
    m_loop = DCNv2Ranker(in_features=37, variant="proj128_dual_cross", dropout=0.0)
    m_loop.load_state_dict(m_batched.state_dict())
    # Give head non-zero weights so gradients propagate through every cross & deep parameter immediately
    with torch.no_grad():
        init_w = torch.randn_like(m_batched.head.weight) * 0.1
        m_batched.head.weight.copy_(init_w)
        m_loop.head.weight.copy_(init_w)

    b_sids = torch.arange(len(rows), dtype=torch.long)
    x_flat, bp_flat, valid_mask, lens, golds = packed.gather_padded_batch(b_sids)
    lg_flat, dl_flat = m_batched(x_flat, bp_flat)
    loss_batched = masked_listwise_ce_loss(
        logits_flat=lg_flat,
        delta_flat=dl_flat,
        valid_mask=valid_mask,
        lengths=lens,
        gold_idx=golds,
        hn_weight=hn_weight,
        l2_delta_weight=1e-4,
    )
    loss_batched.backward()

    # Exact per-session loop reference (identical to run_v8_attribution.py lines 184-187)
    per_losses = []
    for i, r in enumerate(rows):
        off = int(packed.offsets[i].item())
        ln = int(packed.lengths[i].item())
        g = int(r["gold_idx"])
        lg_s, dl_s = m_loop(packed.x_std[off : off + ln], packed.bp[off : off + ln])
        ce_s = F.cross_entropy(lg_s.unsqueeze(0), torch.tensor([g]))
        if hn_weight > 0.0 and ln > 1:
            negs = torch.cat([lg_s[:g], lg_s[g + 1 :]])
            hn_s = F.softplus(0.4 - (lg_s[g] - torch.topk(negs, k=min(3, ln - 1)).values)).mean()
        else:
            hn_s = ce_s.new_zeros(())
        per_losses.append(ce_s + hn_weight * hn_s + 1e-4 * dl_s.square().mean())
    loss_loop = torch.stack(per_losses).mean()
    loss_loop.backward()

    torch.testing.assert_close(loss_batched, loss_loop, rtol=1e-6, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(m_batched.named_parameters(), m_loop.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-6)


def test_dcn_v2_end_to_end_train_and_dev_selection() -> None:
    rng = np.random.default_rng(314)
    train_rows, dev_rows = [], []
    # True target prefers large x37[:, 0] * x37[:, 25] interaction + base_prior
    for split_rows, n_sess, offset in [(train_rows, 160, 0), (dev_rows, 32, 1000)]:
        for i in range(n_sess):
            n_c = int(rng.integers(6, 15))
            x37 = rng.normal(0.0, 1.0, size=(n_c, 37)).astype(np.float32)
            bp = rng.normal(0.0, 0.3, size=(n_c,)).astype(np.float32)
            true_utility = bp + 2.5 * x37[:, 0] * x37[:, 25] + 1.5 * x37[:, 13]
            gold = int(np.argmax(true_utility))
            split_rows.append(
                dict(
                    sid=offset + i,
                    user=f"u_{i % 7}",
                    cls="new_category" if i % 2 == 0 else "repurchase",
                    trap=bool(i % 4 == 0),
                    gold_idx=gold,
                    base_prior=bp,
                    x37=x37,
                    rk_mp_full=int(rng.integers(1, n_c + 1)),
                )
            )

    mean_37, std_37 = compute_train_zscore_stats(train_rows)
    p_tr = PackedListwiseSplit(train_rows, mean_37, std_37, device="cpu")
    p_dv = PackedListwiseSplit(dev_rows, mean_37, std_37, device="cpu")

    out = train_and_select_dcn_v2(
        packed_train=p_tr,
        packed_dev=p_dv,
        dev_rows=dev_rows,
        seed=0,
        variant="proj128_dual_cross",
        epochs=10,
        batch_size=16,
        lr=3e-3,
        log_fn=lambda _: None,
    )
    assert 1 <= out["best_epoch"] <= 10
    assert out["best_dev5000_mrr"] > 0.65
    assert out["epoch_history"][-1]["train_loss"] < out["epoch_history"][0]["train_loss"]
    preds = predict_dcn_v2_scores(out["model"], p_dv)
    assert len(preds) == len(dev_rows)
