"""Comprehensive unit tests for JDsearch 39d zero-leakage, 4-arm MoE, metrics, dose-response."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from whh.models.moe_ablations.jdsearch_39d import ARM_NAMES
from whh.models.moe_ablations.jdsearch_39d.data import (
    FEATURE_NAMES_39,
    GPUListwiseSplit,
    HIST_COL_INDICES,
    JDSplitArrays,
    NON_HIST_COL_INDICES,
    apply_no_hist_mask_np,
    compute_session_old_new_counts,
    compute_train_zscore_stats,
)
from whh.models.moe_ablations.jdsearch_39d.dose_response import compute_trap_dose_response
from whh.models.moe_ablations.jdsearch_39d.metrics import (
    SEVEN_CLASSES,
    compute_first_positive_ranks,
    compute_multi_metrics,
    ensemble_flat_scores,
    evaluate_split_ranks,
    verify_ranks_parquet,
    write_ranks_parquet,
)
from whh.models.moe_ablations.jdsearch_39d.models import (
    JD39ListwiseModel,
    JD39ModelConfig,
    compute_jd39_loss,
    verify_prob_simplex,
)
from whh.models.moe_ablations.jdsearch_39d.summarize_all import build_summary_all_arms
from whh.models.moe_ablations.jdsearch_39d.train_eval import run_full_arm_3seed


def _make_synthetic_pack(split: str = "test", n_sess: int = 24, seed: int = 7) -> JDSplitArrays:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(8, 25, size=n_sess, dtype=np.int32)
    offsets = np.zeros(n_sess, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths[:-1], dtype=np.int64)
    tot = int(lengths.sum())

    x = rng.normal(0.0, 0.5, size=(tot, 39)).astype(np.float32)
    x[:, 0:5] = 0.0
    x[:, 5] = 1.0
    x[:, 25] = 0.0
    labels = np.zeros(tot, dtype=np.float32)
    trap = np.zeros(n_sess, dtype=bool)
    has_purch = np.zeros(n_sess, dtype=bool)
    trap_pur = np.zeros(n_sess, dtype=bool)
    cls_arr = np.empty(n_sess, dtype="<U24")

    for i in range(n_sess):
        o, l = int(offsets[i]), int(lengths[i])
        c_name = SEVEN_CLASSES[i % len(SEVEN_CLASSES)]
        cls_arr[i] = c_name
        # Put 1..2 old candidates in first 75% of sessions (leave no_history empty)
        if c_name != "no_history" and i % 4 != 3:
            n_old_i = min(2, l - 3)
            x[o : o + n_old_i, 0] = 1.0
            x[o : o + n_old_i, 3] = 0.5
            x[o : o + n_old_i, 4] = 0.3
            x[o : o + n_old_i, 5] = 0.2
            x[o : o + l, 25] = 1.0
            if c_name in ("new_category", "new_in_bought", "new_in_clicked"):
                trap[i] = True
                pos_k = n_old_i + 1
            else:
                pos_k = 0
        else:
            pos_k = 1
        if i % 3 == 0:
            labels[o + pos_k] = 3.0
            has_purch[i] = True
            trap_pur[i] = trap[i]
        else:
            labels[o + pos_k] = 1.0

    bp = x[:, 36].copy()
    sids = np.arange(100, 100 + n_sess, dtype=np.int64)
    users = np.array([f"user_{s}" for s in sids], dtype="<U24")
    rk_mp = rng.integers(1, 8, size=n_sess, dtype=np.int32)
    rk_pop = rng.integers(1, 8, size=n_sess, dtype=np.int32)
    rk_mp_pur = np.where(has_purch, rng.integers(1, 8, size=n_sess, dtype=np.int32), 0).astype(np.int32)
    rk_pop_pur = np.where(has_purch, rng.integers(1, 8, size=n_sess, dtype=np.int32), 0).astype(np.int32)

    pack = JDSplitArrays(
        split=split,
        X=x,
        base_prior=bp,
        labels=labels,
        offsets=offsets,
        lengths=lengths,
        sids=sids,
        users=users,
        cls=cls_arr,
        trap=trap,
        has_purch=has_purch,
        cls_pur=np.where(has_purch, cls_arr, ""),
        trap_pur=trap_pur,
        v6_cls=cls_arr.copy(),
        rk_mp=rk_mp,
        rk_pop=rk_pop,
        rk_mp_pur=rk_mp_pur,
        rk_pop_pur=rk_pop_pur,
    )
    pack.validate()
    return pack


def test_feature_partition_and_strict_no_hist_invariance() -> None:
    assert len(FEATURE_NAMES_39) == 39
    assert len(HIST_COL_INDICES) == 21
    assert len(NON_HIST_COL_INDICES) == 18
    assert FEATURE_NAMES_39[38] == "bp_vs_old_max"
    assert 38 in HIST_COL_INDICES

    rng = np.random.default_rng(123)
    x = rng.normal(size=(16, 39)).astype(np.float32)
    xm = apply_no_hist_mask_np(x)
    assert np.all(xm[:, list(HIST_COL_INDICES)] == 0.0)
    assert np.array_equal(xm[:, list(NON_HIST_COL_INDICES)], x[:, list(NON_HIST_COL_INDICES)])

    torch.manual_seed(9)
    model = JD39ListwiseModel(JD39ModelConfig(arm="no_hist")).eval()
    valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
    xn1 = torch.randn(2, 4, 39)
    xr1 = torch.randn(2, 4, 39)
    bp = xr1[..., 36].clone()

    xn2 = xn1.clone()
    xr2 = xr1.clone()
    for c in HIST_COL_INDICES:
        xn2[..., c] = torch.randn(2, 4) * 100.0 - 42.0
        xr2[..., c] = torch.randn(2, 4) * 100.0 + 99.0

    with torch.no_grad():
        o1 = model({"cand_valid": valid, "cand_x_norm": xn1, "cand_x_raw": xr1, "cand_bp": bp})
        o2 = model({"cand_valid": valid, "cand_x_norm": xn2, "cand_x_raw": xr2, "cand_bp": bp})
    assert float((o1["scores"] - o2["scores"]).abs().max().item()) == 0.0


@pytest.mark.parametrize("arm", ARM_NAMES)
def test_all_four_arms_forward_backward_and_simplex(arm: str) -> None:
    pack = _make_synthetic_pack("train", n_sess=16, seed=11)
    mean39, std39 = compute_train_zscore_stats(pack.X)
    gpu_sp = GPUListwiseSplit(pack, mean39, std39, device="cpu")
    batch = gpu_sp.gather_batch(torch.arange(16))

    torch.manual_seed(0)
    model = JD39ListwiseModel(JD39ModelConfig(arm=arm))
    out = model(batch)
    verify_prob_simplex(out, batch["cand_valid"])
    loss, stats = compute_jd39_loss(model, out, batch)
    assert np.isfinite(stats["loss"])
    loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
    assert np.isfinite(grad_norm) and grad_norm > 0.0


def test_separate_simplex_concentration_bias_vs_logit_space() -> None:
    """Directly verifies that on 1 Old vs 99 New equal-logit candidates, separate_simplex_moe
    inflates Old candidate probability by |New|/|Old|=99x under g=0.5 whereas logit_space_moe does not!
    """
    valid = torch.ones((1, 100), dtype=torch.bool)
    xn = torch.zeros((1, 100, 39), dtype=torch.float32)
    xr = torch.zeros((1, 100, 39), dtype=torch.float32)
    xr[0, 0, 0] = 1.0  # 1 Old item at index 0, 99 New items at indices 1..99
    bp = torch.zeros((1, 100), dtype=torch.float32)
    batch = {"cand_valid": valid, "cand_x_norm": xn, "cand_x_raw": xr, "cand_bp": bp}

    # Zero-initialized output heads & gate_net[-1] -> exp_l == 0, rep_l == 0, gl == 0 (g == 0.5)
    m_sep = JD39ListwiseModel(JD39ModelConfig(arm="separate_simplex_moe")).eval()
    m_log = JD39ListwiseModel(JD39ModelConfig(arm="logit_space_moe")).eval()
    with torch.no_grad():
        o_sep = m_sep(batch)
        o_log = m_log(batch)
    verify_prob_simplex(o_sep, valid)
    verify_prob_simplex(o_log, valid)

    # Under separate_simplex_moe with g=0.5, P(old)=0.5 while P(each new)=0.5/99 (~99x concentration bias!)
    assert abs(float(o_sep["probs"][0, 0].item()) - 0.5) < 1e-6
    assert abs(float(o_sep["probs"][0, 1].item()) - (0.5 / 99.0)) < 1e-6
    # Under logit_space_moe with g=0.5 (bonus=0), all 100 equal-logit items get uniform 1/100=0.01!
    assert abs(float(o_log["probs"][0, 0].item()) - 0.01) < 1e-6
    assert abs(float(o_log["probs"][0, 1].item()) - 0.01) < 1e-6


def test_first_positive_rank_parquet_and_dose_response(tmp_path: Path) -> None:
    # Verify non-optimistic stable tie-break on first_positive_rank
    scores = np.array([1.0, 1.0, 1.0, 0.2], dtype=np.float32)
    labels = np.array([0.0, 0.0, 3.0, 1.0], dtype=np.float32)
    rks_all, rks_pur, ties = compute_first_positive_ranks(
        scores, labels, np.array([0], dtype=np.int64), np.array([4], dtype=np.int32)
    )
    assert int(rks_all[0]) == 3 and int(rks_pur[0]) == 3 and ties == 1

    mm = compute_multi_metrics(np.array([1, 2, 10]))
    assert mm["mrr"] == round((1.0 + 0.5 + 0.1) / 3.0, 4)
    assert mm["r1"] == round(1.0 / 3.0, 4)
    assert mm["r5"] == round(2.0 / 3.0, 4)
    assert mm["r10"] == 1.0

    pack = _make_synthetic_pack("test", n_sess=40, seed=99)
    pq_path = tmp_path / "ranks.parquet"
    ver = write_ranks_parquet(pack, pack.rk_mp, pq_path)
    assert ver["num_rows"] == 40
    assert verify_ranks_parquet(pq_path, pack.sids)["num_rows"] == 40

    n_old, n_new = compute_session_old_new_counts(pack)
    rr_sep = np.full(pack.n_sessions, 0.20, dtype=np.float64)
    log_rat = np.log(np.maximum(n_new, 1) / np.maximum(n_old, 1))
    rr_log = np.clip(0.20 + 0.05 * log_rat, 0.0, 1.0)
    dr = compute_trap_dose_response(pack, n_old, n_new, rr_log, rr_sep, B=100)
    assert dr["n_mixed_trap"] > 0
    assert dr["slope_vs_log_new_over_old"] > 0.02


def test_end_to_end_tiny_4arm_pipeline_and_summary(tmp_path: Path) -> None:
    tr = _make_synthetic_pack("train", n_sess=20, seed=1)
    dv = _make_synthetic_pack("dev", n_sess=14, seed=2)
    te = _make_synthetic_pack("test", n_sess=14, seed=3)
    npz_path = tmp_path / "tiny_jd39.npz"
    arrays: dict[str, np.ndarray] = {}
    for sp, pk in (("train", tr), ("dev", dv), ("test", te)):
        for field in (
            "X", "base_prior", "labels", "offsets", "lengths", "sids", "users",
            "cls", "trap", "has_purch", "cls_pur", "trap_pur", "v6_cls",
            "rk_mp", "rk_pop", "rk_mp_pur", "rk_pop_pur",
        ):
            arrays[f"{sp}_{field}"] = getattr(pk, field)
    np.savez(npz_path, **arrays)

    arms_dir = tmp_path / "runs"
    for arm in ARM_NAMES:
        run_full_arm_3seed(
            arm=arm,
            npz_path=npz_path,
            out_dir=arms_dir / arm,
            epochs=2,
            batch_size=8,
            lr=1e-3,
        )
        assert (arms_dir / arm / "ranks_ens3.parquet").exists()
        assert (arms_dir / arm / "dev_ranks_s0.parquet").exists()

    all_json = arms_dir / "summary_all_arms.json"
    summary = build_summary_all_arms(
        arms_root_dir=arms_dir,
        out_json_path=all_json,
        npz_path=npz_path,
        B=50,
    )
    assert set(summary["arms"].keys()) == set(ARM_NAMES)
    assert "logit_space_moe - separate_simplex_moe" in summary["paired_bootstrap_95ci"]["ens3"]
    assert "logit_space_moe_minus_separate_simplex_moe" in summary["trap_log_new_over_old_dose_response"]["ens3"]

