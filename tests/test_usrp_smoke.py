"""Synthetic end-to-end smoke tests for the architecture claims.

Three groups:

1. **USRP forward/backward.** On a synthetic batch the model produces one global softmax over the
   whole slate, is anchored at the causal prior at initialisation (every residual head is
   zero-initialised), masks padded slots to exactly zero probability, stays permutation-equivariant,
   and trains end to end.
2. **Theorem / Proposition 1.** The ``log(|N_s| / |O_s|)`` partition-denominator bias of a
   disjoint-simplex copy-explore mixture is verified numerically against its closed form, and the
   unified global softmax is shown to carry none of it.
3. **HyperSlate.** The uncapped ``O(M.K)`` full-slate hypergraph layer runs a forward pass over a
   long slate and is a no-op at initialisation (zero-initialised, therefore safe to bolt on).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from whh.models.usrp import (
    USRP,
    DisjointSimplexMoE,
    USRPConfig,
    disjoint_simplex_log_odds_bias,
    masked_argmax,
    masked_max,
    unified_global_log_softmax,
    usrp_loss,
)

torch.manual_seed(0)

B, M, CAND_DIM, BYPASS_DIM = 4, 12, 16, 5


def make_batch(
    b: int = B, m: int = M, cand_dim: int = CAND_DIM, bypass_dim: int = BYPASS_DIM,
    n_valid: int | None = None, seed: int = 0,
) -> dict[str, torch.Tensor]:
    """A synthetic slate batch: valid mask, causal prior, seen/unseen split, and features."""
    g = torch.Generator().manual_seed(seed)
    valid = torch.zeros(b, m, dtype=torch.bool)
    for i in range(b):
        k = m if n_valid is None else n_valid
        valid[i, : max(2, k - i)] = True
    is_old = torch.zeros(b, m, dtype=torch.bool)
    is_old[:, 0] = True  # exactly one seen candidate per session -> |O_s| = 1
    return {
        "cand_feats": torch.randn(b, m, cand_dim, generator=g),
        "cand_valid": valid,
        "cand_prior": torch.randn(b, m, generator=g),
        "cand_is_old": is_old & valid,
        "bypass_feats": torch.randn(b, m, bypass_dim, generator=g),
        "sess_feats": torch.randn(b, 12, generator=g),
    }


# ------------------------------------------------------------------ masked helpers
def test_masked_helpers_ignore_padding_and_survive_empty_rows() -> None:
    x = torch.tensor([[1.0, 5.0, 3.0], [2.0, 2.0, 2.0]])
    mask = torch.tensor([[True, False, True], [False, False, False]])
    assert masked_max(x, mask).tolist() == [3.0, 0.0]
    assert masked_argmax(x, mask).tolist() == [2, 0]


def test_unified_global_log_softmax_zeroes_padded_slots() -> None:
    logits = torch.randn(B, M)
    valid = torch.zeros(B, M, dtype=torch.bool)
    valid[:, :5] = True
    lp = unified_global_log_softmax(logits, valid)
    probs = lp.exp() * valid
    assert torch.allclose(probs.sum(dim=1), torch.ones(B), atol=1e-5)
    assert float(lp[~valid].exp().max()) == pytest.approx(0.0, abs=1e-30)


# ------------------------------------------------------------------ USRP forward / backward
def test_usrp_forward_produces_one_global_softmax() -> None:
    model = USRP(USRPConfig(cand_dim=CAND_DIM, bypass_dim=BYPASS_DIM)).eval()
    batch = make_batch()
    with torch.no_grad():
        out = model(batch)
    probs = out["log_probs"].exp() * batch["cand_valid"]
    assert torch.allclose(probs.sum(dim=1), torch.ones(B), atol=1e-5)
    assert torch.isfinite(out["log_probs"][batch["cand_valid"]]).all()


def test_usrp_starts_exactly_at_the_causal_prior_anchor() -> None:
    """Every residual head is zero-initialised, so optimization begins at the funnel prior."""
    model = USRP(USRPConfig(cand_dim=CAND_DIM, bypass_dim=BYPASS_DIM)).eval()
    batch = make_batch()
    with torch.no_grad():
        out = model(batch)
    valid = batch["cand_valid"]
    expected = unified_global_log_softmax(batch["cand_prior"], valid)
    assert torch.allclose(out["log_probs"][valid], expected[valid], atol=1e-5)
    # The gate is zero-initialised too, so it contributes no shift at step 0.
    assert torch.allclose(out["gate_logit"], torch.zeros(B), atol=1e-6)


def test_residual_purchase_bypass_is_the_identity_at_initialisation() -> None:
    """Stage-2 fine-tuning must resume exactly where click pretraining left the shared trunk."""
    model = USRP(USRPConfig(cand_dim=CAND_DIM, bypass_dim=BYPASS_DIM)).eval()
    batch = make_batch()
    with torch.no_grad():
        h = model.encode_slate(batch)
        h_bypassed = model.apply_purchase_bypass(h, batch)
    assert torch.allclose(h, h_bypassed, atol=1e-6)


def test_usrp_is_permutation_equivariant_over_the_slate() -> None:
    """A Set Transformer has no positional encoding: shuffling the slate must shuffle the scores."""
    model = USRP(USRPConfig(cand_dim=CAND_DIM, bypass_dim=0, use_gate=False)).eval()
    batch = make_batch(b=1, n_valid=M, bypass_dim=0)
    batch.pop("bypass_feats")
    perm = torch.randperm(M, generator=torch.Generator().manual_seed(3))
    shuffled = {k: (v[:, perm] if v.dim() >= 2 and v.shape[1] == M else v) for k, v in batch.items()}
    with torch.no_grad():
        base = model(batch)["log_probs"][0]
        other = model(shuffled)["log_probs"][0]
    assert torch.allclose(base[perm], other, atol=1e-4)


def test_usrp_backward_updates_every_trainable_parameter_group() -> None:
    model = USRP(USRPConfig(cand_dim=CAND_DIM, bypass_dim=BYPASS_DIM))
    batch = make_batch()
    gold = torch.tensor([0, 1, 1, 0])
    is_trap = torch.tensor([True, False, True, False])
    out = model(batch)
    loss, parts = usrp_loss(
        out, batch["cand_valid"], gold, is_trap=is_trap,
        teacher_log_probs=unified_global_log_softmax(batch["cand_prior"], batch["cand_valid"]),
        is_repeat_session=torch.tensor([True, False, True, False]),
        teacher_weight=0.3,
    )
    assert torch.isfinite(loss) and float(loss.detach()) > 0.0
    assert {"nll", "hard_negative", "gate_bce", "teacher_anchor", "delta_l2", "loss"} <= set(parts)
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    assert all(g is not None for g in grads.values()), "some parameter received no gradient"
    assert any(float(g.abs().sum()) > 0 for g in grads.values())
    assert torch.isfinite(torch.cat([g.flatten() for g in grads.values()])).all()


def test_repeat_teacher_anchor_is_zero_against_itself() -> None:
    from whh.models.usrp import repeat_teacher_anchor

    batch = make_batch()
    lp = unified_global_log_softmax(batch["cand_prior"], batch["cand_valid"])
    kl = repeat_teacher_anchor(lp, lp, batch["cand_valid"], torch.ones(B, dtype=torch.bool))
    assert float(kl) == pytest.approx(0.0, abs=1e-5)


def test_usrp_listwise_runs_without_the_gate() -> None:
    """The unseen-user benchmarks deploy the same trunk with no gate and no signed dynamics."""
    model = USRP(USRPConfig(cand_dim=CAND_DIM, bypass_dim=0, use_gate=False)).eval()
    batch = make_batch(bypass_dim=0)
    batch.pop("bypass_feats")
    with torch.no_grad():
        out = model(batch)
    assert torch.allclose(out["gate_logit"], torch.zeros(B))
    probs = out["log_probs"].exp() * batch["cand_valid"]
    assert torch.allclose(probs.sum(dim=1), torch.ones(B), atol=1e-5)


# ------------------------------------------------------------------ Proposition 1
@pytest.mark.parametrize("n_new", [1, 10, 49, 100, 200])
def test_disjoint_simplex_carries_the_log_pool_ratio_bias(n_new: int) -> None:
    """With equal logits in each pool the partition-normalizer ratio is exactly log(|N_s|/|O_s|)."""
    n_old = 1
    m = n_old + n_new
    is_old = torch.zeros(1, m, dtype=torch.bool)
    is_old[0, :n_old] = True
    is_new = ~is_old
    rep = torch.zeros(1, m)
    exp = torch.zeros(1, m)
    bias = disjoint_simplex_log_odds_bias(rep, exp, is_old, is_new)
    assert float(bias) == pytest.approx(math.log(n_new / n_old), abs=1e-5)


def test_proposition_1_calibrated_gate_still_pins_the_old_distractor() -> None:
    """Proposition 1, worked numerically.

    ``|O_s| = 1``, ``|N_s| = K = 100``, and the gate is *correctly* calibrated at ``p_rep = 0.20``
    (it predicts 80% exploration). The single old item still receives 20% of the mass while each new
    item receives ``0.8 / 100 = 0.8%``, so the log-odds of the old distractor against the average new
    candidate is exactly ``log(K * p / (1 - p)) = log(25) ~ 3.22`` nats: that is the margin a new
    candidate has to beat the new-pool mean by before it can outrank a *correctly calibrated* gate's
    single seen item. Scoring the same logits in one global softmax removes the asymmetry entirely.
    """
    k = 100
    m = 1 + k
    is_old = torch.zeros(1, m, dtype=torch.bool)
    is_old[0, 0] = True
    is_new = ~is_old
    p_rep = 0.20
    gate_logit = torch.tensor([math.log(p_rep / (1 - p_rep))])
    rep = torch.zeros(1, m)
    exp = torch.zeros(1, m)

    lp = DisjointSimplexMoE()(rep, exp, is_old, is_new, gate_logit)
    probs = lp.exp()
    assert float(probs[0, 0]) == pytest.approx(p_rep, abs=1e-5)
    assert float(probs[0, 1]) == pytest.approx((1 - p_rep) / k, abs=1e-6)
    assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-5)

    # Required margin against the new-pool mean: log(K * p / (1 - p)) = log(25) nats.
    required = math.log(k * p_rep / (1 - p_rep))
    assert required == pytest.approx(math.log(25.0), abs=1e-9)
    assert float(lp[0, 0] - lp[0, 1]) == pytest.approx(required, abs=1e-5)

    # Boosting one new item also enlarges the explore-branch denominator, so the *exact* crossing
    # point is log(p * (K - 1) / (1 - 2p)) = log(33). The first-order log(25) understates it by
    # log((K - 1)(1 - p) / (K(1 - 2p))); the bias is real either way, and log(25) is the optimistic
    # bound while the true requirement is strictly larger.
    exact = math.log(p_rep * (k - 1) / (1 - 2 * p_rep))
    assert exact == pytest.approx(math.log(33.0), abs=1e-9)
    assert exact > required
    assert exact - required == pytest.approx(
        math.log((k - 1) * (1 - p_rep) / (k * (1 - 2 * p_rep))), abs=1e-12
    )
    for delta, should_win in ((exact - 1e-2, False), (exact + 1e-2, True)):
        boosted = exp.clone()
        boosted[0, 1] = delta
        lp_b = DisjointSimplexMoE()(rep, boosted, is_old, is_new, gate_logit)
        assert (float(lp_b[0, 1]) > float(lp_b[0, 0])) is should_win

    # One shared denominator: identical logits mean identical probabilities, no pool-size term,
    # and no margin whatsoever is required to break the tie.
    unified = unified_global_log_softmax(exp, torch.ones(1, m, dtype=torch.bool))
    assert float(unified[0, 0]) == pytest.approx(float(unified[0, 1]), abs=1e-6)
    assert float(unified.exp().max()) == pytest.approx(1.0 / m, abs=1e-6)
    nudged = exp.clone()
    nudged[0, 1] = 1e-3
    unified_b = unified_global_log_softmax(nudged, torch.ones(1, m, dtype=torch.bool))
    assert float(unified_b[0, 1]) > float(unified_b[0, 0])


def test_bias_grows_with_the_pool_ratio_and_vanishes_when_pools_match() -> None:
    ratios = []
    for n_new in (2, 8, 32, 128):
        m = 1 + n_new
        is_old = torch.zeros(1, m, dtype=torch.bool)
        is_old[0, 0] = True
        ratios.append(float(disjoint_simplex_log_odds_bias(torch.zeros(1, m), torch.zeros(1, m), is_old, ~is_old)))
    assert ratios == sorted(ratios)
    # Equal pool sizes -> no bias at all.
    is_old = torch.tensor([[True, True, False, False]])
    assert float(
        disjoint_simplex_log_odds_bias(torch.zeros(1, 4), torch.zeros(1, 4), is_old, ~is_old)
    ) == pytest.approx(0.0, abs=1e-6)


def test_logit_space_gate_shifts_populations_inside_one_denominator() -> None:
    """The unified gate moves seen vs. unseen apart but never breaks the single normalizer."""
    cfg = USRPConfig(cand_dim=CAND_DIM, bypass_dim=0, gate_scale=2.0)
    model = USRP(cfg).eval()
    with torch.no_grad():  # force the gate fully towards "repeat"
        model.gate_net[-1].bias.fill_(8.0)
    batch = make_batch(bypass_dim=0)
    batch.pop("bypass_feats")
    with torch.no_grad():
        out = model(batch)
    valid = batch["cand_valid"]
    probs = out["log_probs"].exp() * valid
    assert torch.allclose(probs.sum(dim=1), torch.ones(B), atol=1e-5)
    # Mixed sessions get the +lambda/2 / -lambda/2 split; the sum still normalises to 1.
    assert bool(out["is_mixed"].any())
    assert float(out["p_repeat_gate"][out["is_mixed"]].min()) > 0.9


# ------------------------------------------------------------------ HyperSlate
D_MODEL_HG, GATE_CTX_DIM, N_ITEMS = 64, 32, 96


def _hypergraph_inputs(
    b: int = 2, m: int = N_ITEMS, d_model: int = D_MODEL_HG, n_valid: int | None = None, seed: int = 1
):
    """One long-slate batch in the shape ``FullSlateHypergraphLayer.forward`` expects."""
    g = torch.Generator().manual_seed(seed)
    valid = torch.zeros(b, m, dtype=torch.bool)
    valid[0, :] = True
    valid[1, : (n_valid or 40)] = True
    h_in = torch.randn(b, m, d_model, generator=g)
    prior_s = torch.randn(b, m, generator=g)
    gate_ctx = torch.randn(b, GATE_CTX_DIM, generator=g)
    batch = {
        "cand_qwen_u": torch.randn(b, m, 256, generator=g),
        "cand_bp": prior_s.clone(),
        "cand_raw_dense7": torch.randn(b, m, 7, generator=g),
        "cand_raw_w2v8": torch.randn(b, m, 8, generator=g),
        "cand_brand_id": torch.randint(1, 7, (b, m), generator=g) * valid.long(),
        "cand_seller_id": torch.randint(1, 5, (b, m), generator=g) * valid.long(),
        "cand_cat3_id": torch.randint(1, 9, (b, m), generator=g) * valid.long(),
    }
    is_old = torch.zeros(b, m, dtype=torch.bool)
    is_old[:, 0] = True
    s_qc_c = torch.randn(b, m, generator=g)
    return h_in, prior_s, gate_ctx, batch, valid, is_old & valid, s_qc_c


def test_hyperslate_full_slate_layer_is_a_zero_initialised_no_op() -> None:
    """Uncapped O(M.K) routing is safe to bolt on because every output head starts at zero."""
    from whh.models.hyperslate import FullSlateHypergraphLayer

    torch.manual_seed(1)
    layer = FullSlateHypergraphLayer(d_model=D_MODEL_HG, gate_ctx_dim=GATE_CTX_DIM, n_proto=12).eval()
    h_in, prior_s, gate_ctx, batch, valid, is_old, s_qc_c = _hypergraph_inputs()
    with torch.no_grad():
        delta_h, d_rep, d_exp = layer(h_in, prior_s, gate_ctx, batch, valid, is_old, s_qc_c)
    assert delta_h.shape == h_in.shape
    assert d_rep.shape == prior_s.shape and d_exp.shape == prior_s.shape
    assert torch.isfinite(delta_h).all() and torch.isfinite(d_rep).all() and torch.isfinite(d_exp).all()
    # Zero-initialised output projections => the whole module is the identity at step 0.
    assert float(delta_h.abs().max()) == pytest.approx(0.0, abs=1e-7)
    assert float(d_rep.abs().max()) == pytest.approx(0.0, abs=1e-7)
    assert float(d_exp.abs().max()) == pytest.approx(0.0, abs=1e-7)


def test_hyperslate_full_slate_layer_routes_every_candidate_uncapped() -> None:
    """The point of O(M.K) routing: items beyond any Top-K prefix still receive gradient."""
    from whh.models.hyperslate import FullSlateHypergraphLayer

    torch.manual_seed(2)
    layer = FullSlateHypergraphLayer(d_model=D_MODEL_HG, gate_ctx_dim=GATE_CTX_DIM, n_proto=12)
    with torch.no_grad():  # lift it off the zero-init identity so gradients are informative
        for p in layer.parameters():
            p.add_(0.05 * torch.randn_like(p))
    h_in, prior_s, gate_ctx, batch, valid, is_old, s_qc_c = _hypergraph_inputs(n_valid=N_ITEMS)
    h_in.requires_grad_(True)
    delta_h, d_rep, d_exp = layer(h_in, prior_s, gate_ctx, batch, valid, is_old, s_qc_c)
    (delta_h.sum() + d_rep.sum() + d_exp.sum()).backward()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
    # Every valid slot, including slot 95 (far past a Top-64 prefix), gets a non-zero gradient.
    per_item = h_in.grad.abs().sum(dim=-1)
    assert float(per_item[0, 64:].min()) > 0.0
    assert float(per_item[0, -1]) > 0.0
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def test_truncation_blindness_is_arithmetic_not_a_modelling_choice() -> None:
    """A static Top-K prefix cannot score what it never admits: coverage caps achievable recall."""
    rng = np.random.default_rng(0)
    slate_sizes = rng.integers(65, 220, size=2000)
    gold_rank_in_prior = rng.integers(1, slate_sizes + 1)
    covered_top64 = float(np.mean(gold_rank_in_prior <= 64))
    assert covered_top64 < 1.0
    # Whatever the reranker does, recall@20 is bounded above by prefix coverage.
    assert covered_top64 >= float(np.mean(gold_rank_in_prior <= 20))
