"""Comprehensive guardrail, architecture, simplex, and evaluation unit tests for `instacart_v2_4arm`."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from whh.models.moe_ablations.instacart_4arm import ARM_NAMES
from whh.models.moe_ablations.instacart_4arm.data import (
    BANNED_FEATURE_NAMES,
    FEATURE_NAMES_INSTACART_37,
    HIST_COL_INDICES_37,
    K_HIST_SEQ,
    build_feature_manifest,
)
from whh.models.moe_ablations.instacart_4arm.metrics import (
    compute_session_ranks_and_analytic_matrices,
    compute_trap_dose_response,
    ensemble_seed_scores,
    write_and_verify_ranks_parquet,
)
from whh.models.moe_ablations.instacart_4arm.models import (
    FastTrackModelConfig,
    InstacartV2FastTrackModel,
    compute_fasttrack_loss,
    verify_prob_simplex,
)
from whh.models.moe_ablations.instacart_4arm.test_builder_37d import verify_selection_lock_exists


def _make_dummy_model_and_batch(
    arm: str,
    backbones: tuple[str, ...] = ("jina_reranker_v35",),
    has_rex: bool = True,
    bsz: int = 6,
) -> tuple[InstacartV2FastTrackModel, dict[str, torch.Tensor], list[str], np.ndarray]:
    fnames, non_hist_mask = build_feature_manifest(backbones, has_rexbert_emb=has_rex)
    fin = len(fnames)
    rng = np.random.default_rng(42)
    item_w2v = rng.normal(0.0, 0.2, size=(200, 128)).astype(np.float16)
    item_w2v[0] = 0.0
    query_w2v = rng.normal(0.0, 0.2, size=(129, 128)).astype(np.float16)

    cfg = FastTrackModelConfig(
        arm=arm,
        in_features=fin,
        n_rel_backbones=len(backbones),
    )
    torch.manual_seed(123)
    model = InstacartV2FastTrackModel(cfg, non_hist_mask, item_w2v, query_w2v)

    x_raw = torch.randn(bsz, 50, fin) * 0.3
    # Row 0..1: mixed (2 old, 48 new); Row 2..3: all new (0 old); Row 4: all old (50 old); Row 5: TRAP-like (1 old, gold in new)
    x_raw[:, :, 0] = 0.0
    x_raw[0, :2, 0] = 1.0
    if bsz > 1:
        x_raw[1, :5, 0] = 1.0
    if bsz > 4:
        x_raw[4, :, 0] = 1.0
    if bsz > 5:
        x_raw[5, 0, 0] = 1.0
    # Deliberately set same_cat_buy (col 6) = 1.0 everywhere to test is_old never reads col 6!
    x_raw[:, :, 6] = 1.0

    batch = {
        "cands": torch.randint(1, 200, (bsz, 50)),
        "qids": torch.randint(0, 129, (bsz,)),
        "cand_bp": torch.randn(bsz, 50),
        "cand_rel_z": torch.randn(bsz, 50, len(backbones)),
        "cand_x_raw": x_raw,
        "cand_x_norm": x_raw.clone(),
        "hist_iks": torch.randint(0, 200, (bsz, K_HIST_SEQ)),
        "hist_meta": torch.rand(bsz, K_HIST_SEQ, 3),
    }
    return model, batch, fnames, non_hist_mask


def test_feature_manifest_indices_and_zero_banned_cols() -> None:
    fnames, mask = build_feature_manifest(("jina_reranker_v35", "gte_modernbert_base"), has_rexbert_emb=True)
    assert fnames[0] == "exact_buy"
    assert fnames[6] == "same_cat_buy"
    assert fnames[37] == "cad_bought_prev_order"
    assert fnames[42] == "cad_habit_due_bell"
    assert fnames[46] == "w2v_q_z"
    for fn in fnames:
        assert fn not in BANNED_FEATURE_NAMES
        assert "product_key" not in fn.lower()
    # Every x37 history col, cadence col, w2v_hist col, rex_hist col, and *_vs_old_max col MUST be masked (0.0)
    for idx in HIST_COL_INDICES_37:
        assert mask[idx] == 0.0, f"x37 hist col {idx} ({FEATURE_NAMES_INSTACART_37[idx]}) not masked!"
    for idx, fn in enumerate(fnames):
        if fn.startswith(("cad_", "w2v_hist_", "rex_hist_")) or fn.endswith("_vs_old_max"):
            assert mask[idx] == 0.0, f"History-derived col {idx} ({fn}) must have non_hist_mask == 0.0!"


def test_no_hist_arm_is_strictly_invariant_to_all_history_mutations() -> None:
    model, batch, _, non_hist_mask = _make_dummy_model_and_batch("no_hist")
    model.eval()
    with torch.no_grad():
        out1 = model(batch)
        mutated = {k: v.clone() for k, v in batch.items()}
        hist_cols = np.flatnonzero(non_hist_mask == 0.0).tolist()
        mutated["cand_x_raw"][:, :, hist_cols] = 999.0
        mutated["cand_x_norm"][:, :, hist_cols] = -777.0
        mutated["hist_iks"] = torch.randint(1, 200, mutated["hist_iks"].shape)
        mutated["hist_meta"] = torch.randn_like(mutated["hist_meta"]) * 50.0
        out2 = model(mutated)

    assert float((out1["scores"] - out2["scores"]).abs().max().item()) == 0.0
    assert float((out1["probs"] - out2["probs"]).abs().max().item()) == 0.0
    assert not bool(out1["is_old"].any())


def test_is_old_uses_exact_buy_col0_only_never_same_cat_buy_col6() -> None:
    model, batch, _, _ = _make_dummy_model_and_batch("logit_moe")
    model.eval()
    with torch.no_grad():
        out = model(batch)
    # Row 5 has x_raw[5, 0, 0] == 1.0 and x_raw[5, 1:, 0] == 0.0, while x_raw[5, :, 6] == 1.0 everywhere!
    assert bool(out["is_old"][5, 0].item()) is True
    assert int(out["is_old"][5].sum().item()) == 1
    assert bool(out["is_old"][5, 1:].any().item()) is False


@pytest.mark.parametrize("arm", ARM_NAMES)
def test_all_4_arms_simplex_and_backward_gradients(arm: str) -> None:
    model, batch, _, _ = _make_dummy_model_and_batch(arm)
    model.train()
    gold = torch.tensor([0, 10, 5, 20, 3, 12], dtype=torch.long)
    out = model(batch)
    verify_prob_simplex(out)
    loss, stats = compute_fasttrack_loss(model, out, gold)
    assert math.isfinite(stats["loss"])
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(bool(torch.isfinite(g).all()) for g in grads)


def test_separate_moe_exhibits_cardinality_bias_eliminated_by_logit_moe() -> None:
    """At zero-init residual heads (`rep_l == exp_l == 0`, `gl == 0` -> `p_gate = 0.5`):
    - On a TRAP session with `|Old| = 1, |New| = 49` and equal base/rel scores,
      `separate_moe` gives `P(old) = 0.5 / 1 = 0.50` vs `P(new_j) = 0.5 / 49 = 0.010204` (`log_diff = log(49) = 3.8918`!).
    - `logit_moe` gives `bonus = 2.0 * (0.5 - 0.5) = 0.0`, so `P(old) == P(new_j) == 1/50 = 0.02` (`log_diff = 0.0`!).
    """
    sep_model, batch, _, _ = _make_dummy_model_and_batch("separate_moe", bsz=1)
    log_model, _, _, _ = _make_dummy_model_and_batch("logit_moe", bsz=1)
    sep_model.eval()
    log_model.eval()

    batch["cand_bp"].zero_()
    batch["cand_rel_z"].zero_()
    batch["cand_x_raw"].zero_()
    batch["cand_x_raw"][0, 0, 0] = 1.0  # 1 Old item, 49 New items

    with torch.no_grad():
        out_sep = sep_model(batch)
        out_log = log_model(batch)

    sep_bias = float((out_sep["finite_log_probs"][0, 0] - out_sep["finite_log_probs"][0, 1]).item())
    log_bias = float((out_log["finite_log_probs"][0, 0] - out_log["finite_log_probs"][0, 1]).item())
    assert abs(sep_bias - math.log(49.0)) < 1e-4
    assert abs(log_bias) < 1e-6


def test_test_split_quarantine_requires_frozen_lock(tmp_path: Path) -> None:
    missing = tmp_path / "dev5000_selection_lock.json"
    with pytest.raises(PermissionError):
        verify_selection_lock_exists(missing)

    unlocked = tmp_path / "unlocked.json"
    unlocked.write_text(json.dumps({"dev5000_selection_locked": False, "dev_holdout_touched": False}))
    with pytest.raises(PermissionError):
        verify_selection_lock_exists(unlocked)

    locked = tmp_path / "locked.json"
    locked.write_text(json.dumps({"dev5000_selection_locked": True, "dev_holdout_touched": False}))
    obj = verify_selection_lock_exists(locked)
    assert obj["dev5000_selection_locked"] is True


def test_metrics_tie_break_ensemble_dose_response_and_parquet(tmp_path: Path) -> None:
    sids = np.array([10, 20, 30, 40], dtype=np.int64)
    users = np.array(["u1", "u2", "u3", "u4"])
    cands = np.tile(np.arange(1, 51, dtype=np.int32), (4, 1))
    gold = np.array([0, 1, 2, 3], dtype=np.int32)
    sc0 = np.zeros((4, 50), dtype=np.float32)
    sc0[0, 0] = 5.0
    sc0[1, 1] = 3.0
    sc1 = sc0 + 0.1
    ens = ensemble_seed_scores([sc0, sc1])
    comp = compute_session_ranks_and_analytic_matrices(sids, cands, gold, ens)
    assert comp["first_positive_ranks"][0] == 1
    assert comp["first_positive_ranks"][1] == 1

    x37 = np.zeros((4, 50, 37), dtype=np.float32)
    x37[2, :1, 0] = 1.0
    x37[3, :5, 0] = 1.0
    traps = np.array([False, False, True, True])
    dr = compute_trap_dose_response(users, traps, x37, comp["materialized_mat"][:, 0], n_boot=50)
    assert dr["n"] == 2 and "slope" in dr

    records = [
        dict(
            session_id=int(sids[i]),
            user_key=str(users[i]),
            best_positive_rank=int(comp["first_positive_ranks"][i]),
            missing=False,
            rr=1.0 / float(comp["first_positive_ranks"][i]),
            cls="repurchase",
            trap=bool(traps[i]),
        )
        for i in range(4)
    ]
    pq_info = write_and_verify_ranks_parquet(records, tmp_path / "ranks.parquet", expected_sids=sids)
    assert pq_info["n_rows"] == 4 and pq_info["bytes"] > 100


def test_all_4_arms_symmetric_hn_loss_and_logit_difference_identity() -> None:
    """Verifies `hn_loss > 0` across all 4 arms (including `separate_moe`) and exact difference identity
    `finite_lp[g] - finite_lp[n] == raw_logits[g] - raw_logits[n]` on global-softmax arms.
    """
    gold = torch.tensor([0, 10, 5, 20, 3, 12], dtype=torch.long)
    for arm in ARM_NAMES:
        model, batch, _, _ = _make_dummy_model_and_batch(arm, backbones=("zerank2_4b",), has_rex=False)
        model.eval()
        with torch.no_grad():
            out = model(batch)
            _, stats = compute_fasttrack_loss(model, out, gold)
        assert stats["hn"] > 0.0, f"Expected symmetric non-zero hn_loss for {arm}, got {stats['hn']}"
        if arm in ("no_hist", "single_list", "logit_moe"):
            lp_diff = out["finite_log_probs"][:, :1] - out["finite_log_probs"]
            raw_diff = out["raw_logits"][:, :1] - out["raw_logits"]
            assert float((lp_diff - raw_diff).abs().max().item()) < 1e-5

