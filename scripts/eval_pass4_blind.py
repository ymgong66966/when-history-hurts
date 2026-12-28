#!/usr/bin/env python3
"""Pass-4 Pre-Registered Single-Pass Blind Evaluator (6 Locked Arms / 18 Frozen Checkpoints).

Enforces Two Mandatory Pre-Flight Gates BEFORE touching `dev_holdout_15738` or `test_19790`:
  - Gate 1: Verifies causal (< TRAIN_CUT = 1,546,477) 30d Block E (`user_demo`) caches & `dev5000`
    parity `max_abs_err < 1e-4` + SHA-256 lock of all Pass-4 feature caches + S3 ETag/bytes of all 18 checkpoints.
  - Gate 2: Reloads all 18/18 frozen checkpoints on read-only `dev5000` (n=5,000), verifies weight/file
    SHA-256 immutability, and hard-asserts exact MRR parity (`<= 1e-4` drift) on every seed and ensemble.

Only after 18/18 pass Gate 2, executes single-pass pure-forward `float32` inference on
`dev_holdout_15738 (n=15,738)` and `test_19790 (n=19,790)` with zero post-hoc tuning, exact analytical
expected tie-breaking, symmetric 10-slice x 8-metric reporting, and 1,000x user-clustered paired bootstrap CIs.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import gc
import hashlib
import json
import math
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch


from whh.baselines.parity import JINA_EMB_DIM, STRUCTURED_DIM, TOTAL_FEATURE_DIM  # noqa: E402
from whh.baselines.parity.catboost_yetirank import (  # noqa: E402
    build_sorted_catboost_csr_matrix,
    restore_flat_scores_to_csr,
)
from whh.baselines.parity.dcn_v2 import (  # noqa: E402
    DCNv2ParityRanker,
    PackedCSRListwiseSplit,
    predict_dcn_v2_flat_scores,
)
from whh.baselines.parity.feature_matrix import (  # noqa: E402
    V12ParitySplit,
    _assert_finite_chunked,
    load_v12_parity_splits,
    standardize_matrix_inplace,
)
from whh.models.pairformer_v2 import KEEP_KNOW35_IDX, PairformerV2Collator, V14PairformerV2Model, load_know35_denoised  # noqa: E402
from whh.models.components.listwise_core import assert_strict_train_cut_w2v_manifest, publish_artifact, verify_artifact_nonempty  # noqa: E402
from whh.models.components.listwise_core.collator import V12ChampionGPUCollator  # noqa: E402
from whh.models.components.listwise_core.data import CleanCatalogBanks, CleanCSRSplit, CleanNormStats, load_clean_shared_cache  # noqa: E402
from whh.models.components.listwise_core.evaluation import pack_sorted_indices_capped, verify_global_softmax_outputs  # noqa: E402
from whh.models.components.listwise_core.models import V12ChampionMoE, build_v12_config  # noqa: E402
from whh.models.esmm import V14ESMMModel, load_click_650k_and_extend_banks  # noqa: E402
from whh.models.pairformer import PairformerGPUCollator, V14PairformerModel, load_catalog_relations_and_specs  # noqa: E402
from whh import config as whh_config

SEEDS: tuple[int, ...] = (0, 1, 2)
ARM_ORDER: tuple[str, ...] = (
    "catboost_yetirank_660d",
    "dcn_v2_660d",
    "v12_arm1b_abc",
    "esmm_e1_frozen",
    "p1_toprank_frozen",
    "pf2_know35_zeroinit",
)
PASS4_SLICES: tuple[str, ...] = (
    "ALL",
    "TRAP",
    "repurchase",
    "reclick",
    "new_category",
    "new_in_bought_category",
    "new_in_clicked_category",
    "no_history",
    "cold_unseen",
    "LONG_SLATE_GT30",
)
METRIC_KEYS: tuple[str, ...] = ("mrr", "mrr_exact", "ndcg5", "ndcg10", "r1", "r3", "r5", "r10", "r20")
LOCKED_CB_NTREE: dict[int, int] = {0: 3000, 1: 2500, 2: 3000}
LOCKED_DCN_CFG = "proj192_dual_cross_ce"
LOCKED_DCN_VARIANT = "proj192_dual_cross"
LOCKED_DCN_EPOCHS: dict[int, int] = {0: 1, 1: 1, 2: 2}

GATE2_DEV5000_EXPECTED: dict[str, dict[str, Any]] = {
    "catboost_yetirank_660d": {"seeds": [0.371184, 0.370545, 0.371484], "3s": 0.371071, "ens3_logit": 0.370460},
    "dcn_v2_660d": {"seeds": [0.370336, 0.371705, 0.373307], "3s": 0.371800, "ens3_logit": 0.378100},
    "v12_arm1b_abc": {"seeds": None, "3s": 0.381380, "ens3_prob": 0.382024, "ens3_logit": 0.381855},
    "esmm_e1_frozen": {"seeds": [0.381351, 0.382615, 0.384272], "3s": 0.382746, "ens3_prob": 0.384328, "ens3_logit": 0.384191},
    "p1_toprank_frozen": {"seeds": [0.382922, 0.383596, 0.384918], "3s": 0.383812, "ens3_prob": 0.385297, "ens3_logit": 0.385804},
    "pf2_know35_zeroinit": {"seeds": [0.383805, 0.384560, 0.384924], "3s": 0.384430, "ens3_prob": 0.384978, "ens3_logit": 0.385075},
}

STEPWISE_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("dcn_v2_vs_catboost", "dcn_v2_660d", "catboost_yetirank_660d"),
    ("v12_vs_catboost", "v12_arm1b_abc", "catboost_yetirank_660d"),
    ("v12_vs_dcn_v2", "v12_arm1b_abc", "dcn_v2_660d"),
    ("esmm_vs_v12", "esmm_e1_frozen", "v12_arm1b_abc"),
    ("esmm_vs_dcn_v2", "esmm_e1_frozen", "dcn_v2_660d"),
    ("p1_toprank_vs_esmm", "p1_toprank_frozen", "esmm_e1_frozen"),
    ("p1_toprank_vs_v12", "p1_toprank_frozen", "v12_arm1b_abc"),
    ("p1_toprank_vs_dcn_v2", "p1_toprank_frozen", "dcn_v2_660d"),
    ("p1_toprank_vs_catboost", "p1_toprank_frozen", "catboost_yetirank_660d"),
    ("pf2_know35_vs_p1_toprank", "pf2_know35_zeroinit", "p1_toprank_frozen"),
    ("pf2_know35_vs_esmm", "pf2_know35_zeroinit", "esmm_e1_frozen"),
    ("pf2_know35_vs_v12", "pf2_know35_zeroinit", "v12_arm1b_abc"),
    ("pf2_know35_vs_dcn_v2", "pf2_know35_zeroinit", "dcn_v2_660d"),
    ("pf2_know35_vs_catboost", "pf2_know35_zeroinit", "catboost_yetirank_660d"),
)

RANKS_ARROW_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("best_positive_rank", pa.int64()),
        ("missing", pa.bool_()),
        ("rr", pa.float64()),
        ("cls", pa.string()),
        ("trap", pa.bool_()),
        ("cold_unseen", pa.bool_()),
        ("long_slate_gt30", pa.bool_()),
        ("p_repeat_gate", pa.float32()),
        ("mp_rk", pa.int64()),
        ("pb_rk", pa.int64()),
    ]
)


class _CompatBag:
    pass


class _SafeEvalUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name in ("EvalCSRSplit", "CausalHistoryCSR", "PackedCSRSplit", "CleanCSRSplit", "NormalizationStats", "CleanNormStats"):
            return _CompatBag
        if module.startswith("numpy._core") and int(np.__version__.split(".")[0]) < 2:
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


def sha256_file(path: str | Path) -> tuple[str, int]:
    h = hashlib.sha256()
    sz = 0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
            sz += len(b)
    return h.hexdigest(), sz


def sha256_model_params(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def parse_artifact_uri(uri: str) -> tuple[str, str]:
    u = urlparse(uri)
    assert u.scheme == "s3" and u.netloc
    return u.netloc, u.path.lstrip("/")


def local_ckpt_path(ckpt_root: Path, arm_id: str, seed: int) -> Path:
    if arm_id == "catboost_yetirank_660d":
        return ckpt_root / arm_id / f"seed_{seed}.cbm"
    if arm_id == "dcn_v2_660d":
        return ckpt_root / arm_id / f"dcn_v2_ckpts_s{seed}.pt"
    return ckpt_root / arm_id / f"seed_{seed}.pt"


def verify_prereg_lock_and_gate1_caches(lock_path: Path, cache_root: Path, ckpt_root: Path) -> dict[str, Any]:
    assert not list(cache_root.rglob("item_key_map.parquet")) and not list(cache_root.rglob("seller_key_map.parquet"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock["lock_version"] == "pass4_v1"
    assert lock["hard_guardrails"]["product_key_used"] is False
    assert lock["hard_guardrails"]["raw_item_or_seller_id_used"] is False
    assert lock["hard_guardrails"]["post_hoc_blend_or_threshold_tuning_on_blind_splits"] is False

    s3 = boto3.client("s3", region_name="us-east-2")
    ckpt_ver: dict[str, Any] = {}
    arm_entries = {a["arm_id"]: a for a in lock["frozen_arms"]}
    assert tuple(arm_entries.keys()) == ARM_ORDER

    for arm_id in ARM_ORDER:
        for ck in arm_entries[arm_id]["checkpoints"]:
            s = int(ck["seed"])
            bkt, key = parse_artifact_uri(ck["artifact_uri"])
            head = s3.head_object(Bucket=bkt, Key=key)
            artifact_bytes = int(head["ContentLength"])
            artifact_digest = str(head["ETag"]).strip('"')
            exp_bytes = int(ck["bytes"])
            exp_etag = str(ck["etag"]).strip('"')
            assert artifact_bytes == exp_bytes and artifact_digest == exp_etag, (
                f"S3 lock mismatch on {arm_id}/s{s}: got ({artifact_bytes}, {artifact_digest}) vs lock ({exp_bytes}, {exp_etag})"
            )
            lp = local_ckpt_path(ckpt_root, arm_id, s)
            f_sha, f_sz = sha256_file(lp)
            assert f_sz == exp_bytes, f"Local checkpoint byte mismatch on {lp}: {f_sz} != {exp_bytes}"
            ckpt_ver[f"{arm_id}/seed_{s}"] = {
                "artifact_uri": ck["artifact_uri"],
                "bytes": f_sz,
                "artifact_digest_verified": artifact_digest,
                "local_sha256": f_sha,
            }
    assert len(ckpt_ver) == 18

    feat_dir = cache_root / "pass4_feat"
    feat_ver: dict[str, Any] = {}
    for fn, finfo in lock["holdout_test_feature_caches"]["files"].items():
        sha, sz = sha256_file(feat_dir / fn)
        assert sha == finfo["sha256"] and sz == int(finfo["bytes"]), f"Feature cache lock mismatch on {fn}"
        feat_ver[fn] = {"bytes": sz, "sha256": sha, "verified_against": "prereg_lock_pass4.json"}

    be_audit = json.loads((feat_dir / "block_e_cache_audit.json").read_text(encoding="utf-8"))
    assert be_audit["zero_future_leakage"] is True and be_audit["product_key_used"] is False
    assert be_audit["zero_model_checkpoints_loaded"] is True
    p_be = be_audit["dev5000_full_5000sess_parity"]
    assert float(p_be["cand_demo18_max_abs_err"]) < 1e-4 and float(p_be["sess_demo12_max_abs_err"]) < 1e-4
    for fn, finfo in be_audit["files"].items():
        sha, sz = sha256_file(feat_dir / fn)
        assert sha == finfo["sha256"] and sz == int(finfo["bytes"]), f"Block E cache hash mismatch on {fn}"
        feat_ver[fn] = {"bytes": sz, "sha256": sha, "verified_against": "block_e_cache_audit.json"}

    return {"lock": lock, "checkpoints_18of18": ckpt_ver, "feature_caches": feat_ver, "gate1_block_e_audit": be_audit}


def margins_to_session_z_log_probs(raw_scores: np.ndarray, cand_indptr: np.ndarray) -> np.ndarray:
    """Within-session z-score -> float64 log_softmax -> float32 log_probs.

    Preserves exact per-seed ordering while making `ens3_logit` mathematically identical in ranking
    to `baselines.v12_parity.metrics_eval.ensemble_flat_seed_scores` (`0.370460` CB / `0.378111` DCN-v2).
    """
    sc = np.asarray(raw_scores, dtype=np.float32)
    assert sc.dtype == np.float32 and np.all(np.isfinite(sc))
    out = np.empty_like(sc, dtype=np.float32)
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        seg = sc[cs:ce].astype(np.float64)
        sd = float(seg.std())
        z = (seg - float(seg.mean())) / (sd + 1e-6) if sd > 1e-12 else (seg - float(seg.mean()))
        mx = float(z.max())
        lse = mx + math.log(float(np.exp(z - mx).sum()))
        out[cs:ce] = (z - lse).astype(np.float32)
    return out


def ensemble_3seed_log_probs(seed_lps: list[np.ndarray], cand_indptr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(ens3_prob_log_probs, ens3_logit_log_probs)` in strict `float32`."""
    assert len(seed_lps) == 3
    p_mix = np.mean(np.stack([np.exp(lp.astype(np.float64)) for lp in seed_lps], axis=0), axis=0)
    l_mix = np.mean(np.stack([lp.astype(np.float64) for lp in seed_lps], axis=0), axis=0)
    ens_prob = np.empty_like(seed_lps[0], dtype=np.float32)
    ens_logit = np.empty_like(seed_lps[0], dtype=np.float32)
    for i in range(len(cand_indptr) - 1):
        cs, ce = int(cand_indptr[i]), int(cand_indptr[i + 1])
        ps = p_mix[cs:ce]
        psum = float(ps.sum())
        assert abs(psum - 1.0) <= 2e-3, f"Prob ensemble sum drift at session {i}: {psum}"
        ens_prob[cs:ce] = np.log(np.maximum(ps / psum, 1e-300)).astype(np.float32)
        ls = l_mix[cs:ce]
        mx = float(ls.max())
        ens_logit[cs:ce] = (ls - (mx + math.log(float(np.exp(ls - mx).sum())))).astype(np.float32)
    return ens_prob, ens_logit


@torch.inference_mode()
def score_neural_split(model: torch.nn.Module, collator: Any, split: CleanCSRSplit, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(split)
    order = np.argsort(split.cand_counts, kind="mergesort")
    flat_lp = np.empty(int(split.cand_indptr[-1]), dtype=np.float32)
    gate_p = np.empty(n, dtype=np.float32)
    for idx in pack_sorted_indices_capped(order, counts=split.cand_counts, max_batch_size=batch_size):
        batch = collator.collate(split, idx)
        out = model.forward_purchase(batch)
        verify_global_softmax_outputs(out, batch["cand_valid"], atol=1e-3)
        lp_np = out["finite_log_probs"].detach().float().cpu().numpy().astype(np.float32)
        gp_np = out["p_repeat_gate"].detach().float().cpu().numpy().astype(np.float32)
        for b_loc, r_i in enumerate(idx.tolist()):
            cs, ce = int(split.cand_indptr[r_i]), int(split.cand_indptr[r_i + 1])
            flat_lp[cs:ce] = lp_np[b_loc, : ce - cs]
            gate_p[r_i] = gp_np[b_loc]
    return flat_lp, gate_p


class SplitEvalContext:
    """Precomputes 10 slice masks and exact first-appearance user-clustered 1,000x bootstrap tables."""

    def __init__(
        self,
        name: str,
        session_ids: np.ndarray,
        user_keys: list[str],
        cls_list: list[str],
        trap: np.ndarray,
        gold_idx: np.ndarray,
        mp_rk: np.ndarray,
        pb_rk: np.ndarray,
        cand_indptr: np.ndarray,
        cand_x37: np.ndarray,
        n_boot: int = 1000,
        seed: int = 0,
    ) -> None:
        self.name = name
        self.session_ids = np.asarray(session_ids, dtype=np.int64)
        self.user_keys = [str(u) for u in user_keys]
        self.cls_list = [str(c) for c in cls_list]
        self.trap = np.asarray(trap, dtype=np.bool_)
        self.gold_idx = np.asarray(gold_idx, dtype=np.int32)
        self.mp_rk = np.asarray(mp_rk, dtype=np.int32)
        self.pb_rk = np.asarray(pb_rk, dtype=np.int32)
        self.cand_indptr = np.asarray(cand_indptr, dtype=np.int64)
        self.n_sessions = int(len(self.session_ids))
        self.mp_rr = 1.0 / self.mp_rk.astype(np.float64)
        self.pb_rr = 1.0 / self.pb_rk.astype(np.float64)

        gold_flat_idx = self.cand_indptr[:-1] + self.gold_idx.astype(np.int64)
        self.cold_unseen = np.asarray(cand_x37[gold_flat_idx, 21], dtype=np.float32) <= 1e-6
        self.long_slate_gt30 = (self.cand_indptr[1:] - self.cand_indptr[:-1]) > 30

        cls_arr = np.array(self.cls_list, dtype=object)
        self.slice_masks: dict[str, np.ndarray] = {
            "ALL": np.ones(self.n_sessions, dtype=np.bool_),
            "TRAP": self.trap,
            "repurchase": cls_arr == "repurchase",
            "reclick": cls_arr == "reclick",
            "new_category": cls_arr == "new_category",
            "new_in_bought_category": cls_arr == "new_in_bought_category",
            "new_in_clicked_category": cls_arr == "new_in_clicked_category",
            "no_history": cls_arr == "no_history",
            "cold_unseen": self.cold_unseen,
            "LONG_SLATE_GT30": self.long_slate_gt30,
        }
        self._boot_plan: dict[str, tuple[np.ndarray, int, np.ndarray, np.ndarray]] = {}
        for sn, m in self.slice_masks.items():
            rows = np.flatnonzero(m)
            if rows.size == 0:
                continue
            u_to_id: dict[str, int] = {}
            u_inv = np.empty(rows.size, dtype=np.int64)
            for k, r_i in enumerate(rows.tolist()):
                uk = self.user_keys[r_i]
                uid = u_to_id.get(uk)
                if uid is None:
                    uid = len(u_to_id)
                    u_to_id[uk] = uid
                u_inv[k] = uid
            n_u = len(u_to_id)
            cnts = np.bincount(u_inv, minlength=n_u).astype(np.float64)
            rng = np.random.default_rng(seed)
            b_idx = rng.integers(0, n_u, size=(n_boot, n_u))
            denom = cnts[b_idx].sum(axis=1)
            self._boot_plan[sn] = (u_inv, n_u, b_idx, denom)

    def boot_ci(self, sn: str, vec_full: np.ndarray) -> list[float]:
        if sn not in self._boot_plan:
            return [0.0, 0.0]
        u_inv, n_u, b_idx, denom = self._boot_plan[sn]
        vals = vec_full[self.slice_masks[sn]]
        sums = np.bincount(u_inv, weights=vals, minlength=n_u)
        means = sums[b_idx].sum(axis=1) / denom
        lo, hi = np.percentile(means, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]


def evaluate_flat_float32_analytical(
    ctx: SplitEvalContext,
    flat_scores_f32: np.ndarray,
    gate_probs: np.ndarray | None = None,
    compute_ci: bool = True,
) -> dict[str, Any]:
    """Strict `float32` score evaluation with `first_positive_rank` & exact analytical expected tie-breaking."""
    sc = np.asarray(flat_scores_f32, dtype=np.float32)
    assert sc.dtype == np.float32 and sc.shape == (int(ctx.cand_indptr[-1]),) and np.all(np.isfinite(sc))

    n = ctx.n_sessions
    rk_arr = np.empty(n, dtype=np.int64)
    ties_other_arr = np.empty(n, dtype=np.int64)
    rr = np.empty(n, dtype=np.float64)
    ndcg5 = np.empty(n, dtype=np.float64)
    ndcg10 = np.empty(n, dtype=np.float64)
    r1 = np.empty(n, dtype=np.float64)
    r3 = np.empty(n, dtype=np.float64)
    r5 = np.empty(n, dtype=np.float64)
    r10 = np.empty(n, dtype=np.float64)
    r20 = np.empty(n, dtype=np.float64)

    for i in range(n):
        cs, ce = int(ctx.cand_indptr[i]), int(ctx.cand_indptr[i + 1])
        seg = sc[cs:ce]  # strict float32 comparison
        g = int(ctx.gold_idx[i])
        gs = seg[g]
        gt = int(np.sum(seg > gs))
        ties_tot = int(np.sum(seg == gs))
        ties_other = ties_tot - 1
        ties_other_arr[i] = ties_other
        rk_arr[i] = 1 + gt
        if ties_other == 0:
            rf = float(1 + gt)
            rr[i] = 1.0 / rf
            ndcg5[i] = (1.0 / math.log2(rf + 1.0)) if rf <= 5.0 else 0.0
            ndcg10[i] = (1.0 / math.log2(rf + 1.0)) if rf <= 10.0 else 0.0
            r1[i] = 1.0 if rf <= 1.0 else 0.0
            r3[i] = 1.0 if rf <= 3.0 else 0.0
            r5[i] = 1.0 if rf <= 5.0 else 0.0
            r10[i] = 1.0 if rf <= 10.0 else 0.0
            r20[i] = 1.0 if rf <= 20.0 else 0.0
        else:
            rp = np.arange(1 + gt, 1 + gt + ties_tot, dtype=np.float64)
            rr[i] = float(np.mean(1.0 / rp))
            ndcg5[i] = float(np.mean(np.where(rp <= 5.0, 1.0 / np.log2(rp + 1.0), 0.0)))
            ndcg10[i] = float(np.mean(np.where(rp <= 10.0, 1.0 / np.log2(rp + 1.0), 0.0)))
            r1[i] = float(np.mean(rp <= 1.0))
            r3[i] = float(np.mean(rp <= 3.0))
            r5[i] = float(np.mean(rp <= 5.0))
            r10[i] = float(np.mean(rp <= 10.0))
            r20[i] = float(np.mean(rp <= 20.0))

    n_tied = int(np.sum(ties_other_arr > 0))
    tie_rate = float(n_tied) / float(max(1, n))
    assert tie_rate < 1e-3, f"Unexpected tie_rate={tie_rate:.6f} ({n_tied}/{n})"

    slices: dict[str, Any] = {}
    for sn in PASS4_SLICES:
        m = ctx.slice_masks[sn]
        cnt = int(m.sum())
        if cnt == 0:
            continue
        m_rr = float(np.mean(rr[m]))
        mp_m = float(np.mean(ctx.mp_rr[m]))
        pb_m = float(np.mean(ctx.pb_rr[m]))
        s_tied = int(np.sum(ties_other_arr[m] > 0))
        row: dict[str, Any] = {
            "n": cnt,
            "mrr": round(m_rr, 4),
            "mrr_exact": round(m_rr, 6),
            "ndcg5": round(float(np.mean(ndcg5[m])), 4),
            "ndcg10": round(float(np.mean(ndcg10[m])), 4),
            "r1": round(float(np.mean(r1[m])), 4),
            "r3": round(float(np.mean(r3[m])), 4),
            "r5": round(float(np.mean(r5[m])), 4),
            "r10": round(float(np.mean(r10[m])), 4),
            "r20": round(float(np.mean(r20[m])), 4),
            "mem_pop_mrr": round(mp_m, 4),
            "pop_bm25_mrr": round(pb_m, 4),
            "vs_mem_pop": round(float(np.mean(rr[m] - ctx.mp_rr[m])), 4),
            "vs_pop_bm25": round(float(np.mean(rr[m] - ctx.pb_rr[m])), 4),
            "n_tied_sessions": s_tied,
            "tie_rate": round(float(s_tied) / float(cnt), 6),
        }
        if compute_ci:
            row["mrr_ci"] = ctx.boot_ci(sn, rr)
            row["vs_mem_pop_ci"] = ctx.boot_ci(sn, rr - ctx.mp_rr)
        slices[sn] = row

    if ctx.name == "dev5000" and n == 5000:
        assert abs(slices["ALL"]["mem_pop_mrr"] - 0.3424) < 1e-4 and abs(slices["ALL"]["pop_bm25_mrr"] - 0.3197) < 1e-4
    elif ctx.name == "dev_holdout_15738" and n == 15_738:
        assert abs(slices["ALL"]["mem_pop_mrr"] - 0.3477) < 1e-4 and abs(slices["ALL"]["pop_bm25_mrr"] - 0.3222) < 1e-4
    elif ctx.name == "test_19790" and n == 19_790:
        assert abs(slices["ALL"]["mem_pop_mrr"] - 0.3577) < 1e-4 and slices["TRAP"]["n"] == 3_503

    gp = np.asarray(gate_probs, dtype=np.float32) if gate_probs is not None else np.zeros(n, dtype=np.float32)
    return {
        "slices": slices,
        "rr": rr,
        "rk": rk_arr,
        "gate_probs": gp,
        "tie_audit": {
            "n_tied_sessions": n_tied,
            "total_ties_with_gold": int(ties_other_arr.sum()),
            "tie_rate": round(tie_rate, 6),
            "tie_rate_zero_verified": bool(n_tied == 0),
        },
    }


def write_ranks_parquet(ctx: SplitEvalContext, eval_res: dict[str, Any], out_path: Path) -> None:
    tbl = pa.Table.from_arrays(
        [
            pa.array(ctx.session_ids, type=pa.int64()),
            pa.array(ctx.user_keys, type=pa.string()),
            pa.array(eval_res["rk"], type=pa.int64()),
            pa.array(np.zeros(ctx.n_sessions, dtype=np.bool_), type=pa.bool_()),
            pa.array(eval_res["rr"], type=pa.float64()),
            pa.array(ctx.cls_list, type=pa.string()),
            pa.array(ctx.trap, type=pa.bool_()),
            pa.array(ctx.cold_unseen, type=pa.bool_()),
            pa.array(ctx.long_slate_gt30, type=pa.bool_()),
            pa.array(eval_res["gate_probs"], type=pa.float32()),
            pa.array(ctx.mp_rk.astype(np.int64), type=pa.int64()),
            pa.array(ctx.pb_rk.astype(np.int64), type=pa.int64()),
        ],
        schema=RANKS_ARROW_SCHEMA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, str(out_path), compression="zstd")


def aggregate_3seed_slices(seed_slice_list: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sn in PASS4_SLICES:
        if not all(sn in sd for sd in seed_slice_list):
            continue
        row: dict[str, Any] = {
            "n": seed_slice_list[0][sn]["n"],
            "mem_pop_mrr": seed_slice_list[0][sn]["mem_pop_mrr"],
            "pop_bm25_mrr": seed_slice_list[0][sn]["pop_bm25_mrr"],
        }
        for mk in (*METRIC_KEYS, "vs_mem_pop", "vs_pop_bm25"):
            vals = np.array([float(sd[sn][mk]) for sd in seed_slice_list], dtype=np.float64)
            prec = 6 if mk == "mrr_exact" else 4
            mv = round(float(np.mean(vals)), prec)
            sv = round(float(np.std(vals, ddof=1)), prec)
            row[f"{mk}_mean"] = mv
            row[f"{mk}_std"] = sv
            row[f"{mk}_mean_pm_std"] = f"{mv:.{prec}f} +- {sv:.{prec}f}"
        row["total_tied_sessions_across_3seeds"] = int(sum(int(sd[sn]["n_tied_sessions"]) for sd in seed_slice_list))
        out[sn] = row
    return out


def compute_paired_bootstrap_comparison(
    ctx: SplitEvalContext,
    bundle_a: dict[str, np.ndarray],
    bundle_b: dict[str, np.ndarray],
) -> dict[str, Any]:
    modes = (
        ("3s_vs_3s", "mean_3seed"),
        ("ens3_prob_vs_ens3_prob", "ens3_prob"),
        ("ens3_logit_vs_ens3_logit", "ens3_logit"),
    )
    res: dict[str, Any] = {}
    for mode_label, key in modes:
        ra, rb = bundle_a[key], bundle_b[key]
        diff = ra - rb
        by_slice: dict[str, Any] = {}
        for sn in PASS4_SLICES:
            m = ctx.slice_masks[sn]
            cnt = int(m.sum())
            if cnt == 0:
                continue
            ci = ctx.boot_ci(sn, diff)
            ma = float(np.mean(ra[m]))
            mb = float(np.mean(rb[m]))
            dm = float(np.mean(diff[m]))
            by_slice[sn] = {
                "n": cnt,
                "arm_a_mrr": round(ma, 4),
                "arm_a_mrr_exact": round(ma, 6),
                "arm_b_mrr": round(mb, 4),
                "arm_b_mrr_exact": round(mb, 6),
                "diff_mrr": round(dm, 4),
                "diff_mrr_exact": round(dm, 6),
                "ci_95": ci,
                "statistically_significant_95": bool(ci[0] > 0.0 or ci[1] < 0.0),
            }
        res[mode_label] = by_slice
    return res


def assemble_eval_660d_and_clean_splits(cache_root: Path, base_banks: CleanCatalogBanks) -> tuple[
    dict[str, V12ParitySplit],
    dict[str, CleanCSRSplit],
    dict[str, SplitEvalContext],
    CleanCatalogBanks,
    dict[str, np.ndarray],
]:
    with open(cache_root / "eval_prep/eval_splits_prep.pkl", "rb") as fh:
        ep = _SafeEvalUnpickler(fh).load()
    ep.pop("item_prod_key", None)
    ext_rk = np.asarray(ep["ext_item_raw_key"], dtype=np.int64)
    ext_iw = np.load(cache_root / "eval_w2v/ext_item_w2v.npy")
    ext_qw = np.load(cache_root / "eval_w2v/ext_query_w2v.npy")
    assert np.array_equal(ext_rk[: len(base_banks.item_raw_key)], base_banks.item_raw_key)
    assert base_banks.item_w2v is not None and base_banks.query_w2v is not None
    assert np.array_equal(ext_iw[: len(base_banks.item_w2v)], base_banks.item_w2v)
    assert np.array_equal(ext_qw[: len(base_banks.query_w2v)], base_banks.query_w2v)

    eval_banks = CleanCatalogBanks(
        vocab_sizes=base_banks.vocab_sizes,
        item_raw_key=ext_rk,
        dense_tier="qwen3_8b",
        item_w2v=ext_iw,
        query_w2v=ext_qw,
    )

    with np.load(cache_root / "eval_w2v/w2v8_eval.npz", allow_pickle=False) as zw:
        w2v_map = {"dev_holdout_15738": zw["holdout_w2v8"], "test_19790": zw["test_w2v8"]}
    with np.load(cache_root / "eval_q8b/qwen3_8b_7d_eval.npz", allow_pickle=False) as zq:
        q8_map = {"dev_holdout_15738": zq["holdout_dense7"], "test_19790": zq["test_dense7"]}
    with np.load(cache_root / "eval_jina/jina8_eval.npz", allow_pickle=False) as zj:
        j8_map = {"dev_holdout_15738": zj["holdout_jina8"], "test_19790": zj["test_jina8"]}

    parity_splits: dict[str, V12ParitySplit] = {}
    neural_splits: dict[str, CleanCSRSplit] = {}
    ctxs: dict[str, SplitEvalContext] = {}
    know35_map: dict[str, np.ndarray] = {}

    for out_name, pkl_key, file_pref in (
        ("dev_holdout_15738", "holdout_15738", "holdout_15738"),
        ("test_19790", "test_19790", "test_19790"),
    ):
        raw_sp = ep[pkl_key]
        d = raw_sp.__dict__ if hasattr(raw_sp, "__dict__") else dict(raw_sp)
        for k_drop in ("cand_feat_id", "cand_feat_id13", "cand_feat_id12", "cand_feat_id18", "item_prod_key"):
            d.pop(k_drop, None)

        sids = np.asarray(d["session_ids"], dtype=np.int64)
        indptr = np.asarray(d["cand_indptr"], dtype=np.int64)
        counts = indptr[1:] - indptr[:-1]
        n_sess, c_tot = int(len(sids)), int(indptr[-1])
        gold = np.asarray(d["gold_idx"], dtype=np.int32)
        bp = np.asarray(d["cand_bp"], dtype=np.float32)
        x37 = np.asarray(d["cand_x37"], dtype=np.float16)
        p12 = np.asarray(d["sess_persona12"], dtype=np.float32)

        with np.load(cache_root / f"pass4_feat/{file_pref}_track1_abc.npz", allow_pickle=False) as zt1:
            assert np.array_equal(zt1["session_ids"], sids) and np.array_equal(zt1["cand_indptr"], indptr)
            ba, bb, bc = zt1["block_a"], zt1["block_b"], zt1["block_c"]
        with np.load(cache_root / f"pass4_feat/{file_pref}_block_e.npz", allow_pickle=False) as zbe:
            assert np.array_equal(zbe["session_ids"], sids) and np.array_equal(zbe["cand_indptr"], indptr)
            be_cand, be_sess = zbe["cand_demo"], zbe["sess_demo"].astype(np.float32)
        with np.load(cache_root / f"pass4_feat/{file_pref}_know35.npz", allow_pickle=False) as zk:
            assert np.array_equal(zk["session_ids"], sids) and np.array_equal(zk["cand_indptr"], indptr)
            know35_map[out_name] = np.ascontiguousarray(zk["know35"])

        jemb_mm = np.load(cache_root / f"eval_jina/{file_pref}_jina_cand_embs.npy", mmap_mode="r")
        assert jemb_mm.shape == (c_tot, JINA_EMB_DIM)

        X660 = np.empty((c_tot, TOTAL_FEATURE_DIM), dtype=np.float32)
        X660[:, 0:37] = x37
        X660[:, 37:45] = w2v_map[out_name]
        X660[:, 45:57] = np.repeat(p12, counts, axis=0)
        X660[:, 57:64] = q8_map[out_name]
        X660[:, 64:72] = j8_map[out_name]
        X660[:, 72:88] = ba
        X660[:, 88:106] = bb
        X660[:, 106:118] = bc
        X660[:, 118:136] = be_cand
        X660[:, 136:148] = np.repeat(be_sess, counts, axis=0)
        for st in range(0, c_tot, 250_000):
            en = min(c_tot, st + 250_000)
            X660[st:en, 148:660] = jemb_mm[st:en]
        _assert_finite_chunked(X660, f"{out_name}_X660")

        u_keys = [str(u) for u in d["user_keys"]]
        cls_l = [str(c) for c in d["cls_list"]]
        trap_b = np.asarray(d["trap"], dtype=np.bool_)
        mp_rk = np.asarray(d["mp_rk"], dtype=np.int32)
        pb_rk = np.asarray(d["pb_rk"], dtype=np.int32)

        parity_splits[out_name] = V12ParitySplit(
            name=out_name,
            session_ids=sids,
            user_keys=u_keys,
            cls_list=cls_l,
            trap=trap_b,
            gold_idx=gold,
            mp_rk=mp_rk,
            pb_rk=pb_rk,
            cand_indptr=indptr,
            cand_bp=bp,
            X=X660,
        )
        cand_pos = np.zeros(c_tot, dtype=np.bool_)
        cand_pos[indptr[:-1] + gold.astype(np.int64)] = True
        neural_splits[out_name] = CleanCSRSplit(
            name=out_name,
            session_ids=sids,
            user_keys=u_keys,
            cls_list=cls_l,
            trap=trap_b,
            gold_idx=gold,
            mp_rk=mp_rk,
            pb_rk=pb_rk,
            query_bank_idx=np.asarray(d["query_bank_idx"], dtype=np.int32),
            query_cat_id=np.zeros(n_sess, dtype=np.int32),
            hist_indptr=np.asarray(d["hist_indptr"], dtype=np.int64),
            hist_local_item=np.asarray(d["hist_local_item"], dtype=np.int32),
            hist_query_idx=np.asarray(d["hist_query_idx"], dtype=np.int32),
            hist_type_id=np.asarray(d["hist_type_id"], dtype=np.uint8),
            hist_recency=np.asarray(d["hist_recency"], dtype=np.float16),
            cand_indptr=indptr,
            cand_local_item=np.asarray(d["cand_local_item"], dtype=np.int32),
            cand_is_pos=cand_pos,
            cand_bp=bp,
            cand_x37=x37,
            cand_feat_id=None,
            cand_feat_w2v8=np.asarray(w2v_map[out_name], dtype=np.float16),
            cand_feat_dense7=np.asarray(q8_map[out_name], dtype=np.float16),
            sess_persona12=p12,
            cand_feat_jina8=np.asarray(j8_map[out_name], dtype=np.float16),
            cand_jina_emb=jemb_mm,
            has_jina=True,
            cand_block_a=ba,
            cand_block_b=bb,
            cand_block_c=bc,
        )
        ctxs[out_name] = SplitEvalContext(
            name=out_name,
            session_ids=sids,
            user_keys=u_keys,
            cls_list=cls_l,
            trap=trap_b,
            gold_idx=gold,
            mp_rk=mp_rk,
            pb_rk=pb_rk,
            cand_indptr=indptr,
            cand_x37=x37,
        )

    assert len(parity_splits["dev_holdout_15738"]) == 15_738 and len(parity_splits["test_19790"]) == 19_790
    return parity_splits, neural_splits, ctxs, eval_banks, know35_map


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-root", default="/tmp/p4_cache")
    ap.add_argument("--ckpt-root", default="/tmp/p4_ckpts")
    ap.add_argument("--out-dir", default="/tmp/p4_results")
    ap.add_argument(
        "--artifact-out-dir",
        default=str(whh_config.output_path("runs", "pass4_blind_eval", "results")),
    )
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--dev5000-tol", type=float, default=1e-4)
    args = ap.parse_args()
    t0 = time.time()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cr = Path(args.cache_root)
    ck_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Pass4 1/5] Verifying prereg_lock_pass4.json, 18/18 S3 ETags/bytes, & Gate-1 Block E parity audit...", flush=True)
    preflight = verify_prereg_lock_and_gate1_caches(cr / "prereg_lock_pass4.json", cr, ck_root)
    print("[Pass4 1/5] Pre-flight S3 lock & Gate-1 feature cache SHA256 audit PASSED!", flush=True)

    # ---- GATE 2: Read-Only dev5000 Parity on ALL 18/18 Frozen Checkpoints BEFORE opening eval_splits_prep.pkl ----
    print("[Pass4 2/5] Running GATE 2 read-only dev5000 parity check across ALL 18/18 frozen checkpoints...", flush=True)
    from catboost import CatBoostRanker, Pool

    tr_660_unused, dv_660, _ = load_v12_parity_splits(
        shared_cache_dir=cr / "core",
        supplement_dir=cr / "supp",
        qwen3_8b_cache_dir=cr / "qwen3_8b",
        jina_v35_cache_dir=cr / "jina_v35",
        track1_dir=cr / "track1",
        track2_dir=cr / "track2",
        dev_split_sids_path=cr / "dev_split_sids.json",
        verify_dev5000_anchors=True,
    )
    del tr_660_unused
    gc.collect()

    tr_sp, dv_sp, norm_v12, base_banks, manifest = load_clean_shared_cache(
        cache_dir=cr / "core",
        dense_tier="qwen3_8b",
        dense_cache_dir=cr / "qwen3_8b",
        supplement_dir=cr / "supp",
        use_e1=True,
        jina_cache_dir=cr / "jina_v35",
        use_jina=True,
        use_jina_emb=True,
        use_w2v=True,
        track1_dir=cr / "track1",
        use_block_a=True,
        use_block_b=True,
        use_block_c=True,
    )
    assert_strict_train_cut_w2v_manifest(manifest)
    dv_ctx = SplitEvalContext(
        name="dev5000",
        session_ids=dv_sp.session_ids,
        user_keys=dv_sp.user_keys,
        cls_list=dv_sp.cls_list,
        trap=dv_sp.trap,
        gold_idx=dv_sp.gold_idx,
        mp_rk=dv_sp.mp_rk,
        pb_rk=dv_sp.pb_rk,
        cand_indptr=dv_sp.cand_indptr,
        cand_x37=dv_sp.cand_x37,
    )
    _, clk_ext_banks, _ = load_click_650k_and_extend_banks(cr / "click_cache", base_banks)
    cat_rel_dv = load_catalog_relations_and_specs(cr / "kuaisearch/items.parquet", clk_ext_banks.item_raw_key)
    item_mrl_dv = np.load(cr / "qwen3_8b/item_qwen3_8b_mrl256.npy", mmap_mode="r")
    _, dv_k35, mk35, sk35 = load_know35_denoised(cr / "pair_know_cache_v1.npz", tr_sp.session_ids, dv_sp.session_ids)
    del tr_sp
    gc.collect()

    cb_models: dict[int, Any] = {}
    dcn_models: dict[int, DCNv2ParityRanker] = {}
    dcn_mean660: np.ndarray | None = None
    dcn_std660: np.ndarray | None = None
    neural_models: dict[tuple[str, int], torch.nn.Module] = {}
    immutability_before: dict[str, str] = {}
    gate2_report: dict[str, Any] = {}
    tol = float(args.dev5000_tol)

    # 2.1 CatBoost YetiRank 660d (3 seeds)
    dv_cb_mat = build_sorted_catboost_csr_matrix(dv_660, is_train=False)
    dv_cb_pool = Pool(data=dv_cb_mat["X"])
    cb_dv_lps: list[np.ndarray] = []
    cb_dv_mrrs: list[float] = []
    for s in SEEDS:
        cbm_p = local_ckpt_path(ck_root, "catboost_yetirank_660d", s)
        sha_b, _ = sha256_file(cbm_p)
        immutability_before[f"catboost_yetirank_660d/seed_{s}"] = sha_b
        rk = CatBoostRanker()
        rk.load_model(str(cbm_p))
        raw_p = rk.predict(dv_cb_pool, ntree_end=LOCKED_CB_NTREE[s])
        flat_raw = restore_flat_scores_to_csr(raw_p, dv_cb_mat["group_lengths_sorted"], dv_cb_mat["perm"], dv_660.cand_indptr)
        sha_a, _ = sha256_file(cbm_p)
        assert sha_a == sha_b
        lp = margins_to_session_z_log_probs(flat_raw, dv_660.cand_indptr)
        ev = evaluate_flat_float32_analytical(dv_ctx, lp, compute_ci=False)
        mrr_ex = float(ev["slices"]["ALL"]["mrr_exact"])
        exp_mrr = float(GATE2_DEV5000_EXPECTED["catboost_yetirank_660d"]["seeds"][s])
        assert abs(mrr_ex - exp_mrr) <= tol, f"Gate2 CatBoost s{s} drift: {mrr_ex:.6f} vs {exp_mrr:.6f}"
        cb_models[s] = rk
        cb_dv_lps.append(lp)
        cb_dv_mrrs.append(mrr_ex)
    del dv_cb_pool, dv_cb_mat
    cb_ep, cb_el = ensemble_3seed_log_probs(cb_dv_lps, dv_660.cand_indptr)
    cb_ep_mrr = float(evaluate_flat_float32_analytical(dv_ctx, cb_ep, compute_ci=False)["slices"]["ALL"]["mrr_exact"])
    cb_el_mrr = float(evaluate_flat_float32_analytical(dv_ctx, cb_el, compute_ci=False)["slices"]["ALL"]["mrr_exact"])
    assert abs(float(np.mean(cb_dv_mrrs)) - 0.371071) <= tol and abs(cb_el_mrr - 0.370460) <= tol
    gate2_report["catboost_yetirank_660d"] = {
        "per_seed_mrr_exact": cb_dv_mrrs,
        "mean_3seed_mrr_exact": round(float(np.mean(cb_dv_mrrs)), 6),
        "ens3_prob_mrr_exact": cb_ep_mrr,
        "ens3_logit_mrr_exact": cb_el_mrr,
        "passed_3of3": True,
    }
    print(
        f"  [Gate2 PASSED] {'catboost_yetirank_660d':24s} | seeds={[round(x, 6) for x in cb_dv_mrrs]} "
        f"| 3s={np.mean(cb_dv_mrrs):.6f} | ens3_prob={cb_ep_mrr:.6f} | ens3_logit={cb_el_mrr:.6f}",
        flush=True,
    )

    # 2.2 DCN-v2 660d (3 seeds)
    dcn_summary_ref = json.loads((ck_root / "dcn_v2_660d/summary.json").read_text(encoding="utf-8"))
    for s in SEEDS:
        with np.load(ck_root / f"dcn_v2_660d/dcn_v2_scores_s{s}.npz", allow_pickle=False) as zs:
            m660 = np.asarray(zs["train_mean_660"], dtype=np.float32)
            s660 = np.asarray(zs["train_std_660"], dtype=np.float32)
        if dcn_mean660 is None:
            dcn_mean660, dcn_std660 = m660, s660
        else:
            assert dcn_std660 is not None
            assert np.allclose(dcn_mean660, m660, atol=1e-6) and np.allclose(dcn_std660, s660, atol=1e-6)
        payload = torch.load(local_ckpt_path(ck_root, "dcn_v2_660d", s), map_location="cpu", weights_only=False)
        cfg_entry = payload[LOCKED_DCN_CFG]
        assert int(cfg_entry["best_epoch"]) == LOCKED_DCN_EPOCHS[s]
        mdl = DCNv2ParityRanker(in_features=TOTAL_FEATURE_DIM, structured_dim=STRUCTURED_DIM, variant=LOCKED_DCN_VARIANT)
        mdl.load_state_dict(cfg_entry["state_dict"], strict=True)
        mdl = mdl.to(device).eval()
        for p in mdl.parameters():
            p.requires_grad_(False)
        immutability_before[f"dcn_v2_660d/seed_{s}"] = sha256_model_params(mdl)
        dcn_models[s] = mdl

    assert dcn_mean660 is not None and dcn_std660 is not None
    x_dv_std = dv_660.X.astype(np.float32, copy=True)
    standardize_matrix_inplace(x_dv_std, dcn_mean660, dcn_std660)
    packed_dv = PackedCSRListwiseSplit(x_dv_std, dv_660.cand_bp, dv_660.cand_indptr, dv_660.gold_idx, device=device)
    del x_dv_std, dv_660
    dcn_dv_lps: list[np.ndarray] = []
    dcn_dv_mrrs: list[float] = []
    for s in SEEDS:
        raw_d = predict_dcn_v2_flat_scores(dcn_models[s], packed_dv)
        assert sha256_model_params(dcn_models[s]) == immutability_before[f"dcn_v2_660d/seed_{s}"]
        lp = margins_to_session_z_log_probs(raw_d, dv_ctx.cand_indptr)
        mrr_ex = float(evaluate_flat_float32_analytical(dv_ctx, lp, compute_ci=False)["slices"]["ALL"]["mrr_exact"])
        exp_mrr = float(GATE2_DEV5000_EXPECTED["dcn_v2_660d"]["seeds"][s])
        assert abs(mrr_ex - exp_mrr) <= tol, f"Gate2 DCN-v2 s{s} drift: {mrr_ex:.6f} vs {exp_mrr:.6f}"
        dcn_dv_lps.append(lp)
        dcn_dv_mrrs.append(mrr_ex)
    del packed_dv, dcn_summary_ref
    dcn_ep, dcn_el = ensemble_3seed_log_probs(dcn_dv_lps, dv_ctx.cand_indptr)
    dcn_ep_mrr = float(evaluate_flat_float32_analytical(dv_ctx, dcn_ep, compute_ci=False)["slices"]["ALL"]["mrr_exact"])
    dcn_el_mrr = float(evaluate_flat_float32_analytical(dv_ctx, dcn_el, compute_ci=False)["slices"]["ALL"]["mrr_exact"])
    assert abs(float(np.mean(dcn_dv_mrrs)) - 0.3718) <= tol and abs(dcn_el_mrr - 0.3781) <= tol
    gate2_report["dcn_v2_660d"] = {
        "per_seed_mrr_exact": dcn_dv_mrrs,
        "mean_3seed_mrr_exact": round(float(np.mean(dcn_dv_mrrs)), 6),
        "ens3_prob_mrr_exact": dcn_ep_mrr,
        "ens3_logit_mrr_exact": dcn_el_mrr,
        "passed_3of3": True,
    }
    print(
        f"  [Gate2 PASSED] {'dcn_v2_660d':24s} | seeds={[round(x, 6) for x in dcn_dv_mrrs]} "
        f"| 3s={np.mean(dcn_dv_mrrs):.6f} | ens3_prob={dcn_ep_mrr:.6f} | ens3_logit={dcn_el_mrr:.6f}",
        flush=True,
    )

    # 2.3 Neural Arms 3-6 (12 checkpoints)
    dv_base_col = V12ChampionGPUCollator(
        banks=clk_ext_banks, norm=norm_v12, use_w2v=True, use_e1=True,
        use_jina=True, use_jina_emb=True, use_block_a=True, use_block_b=True, use_block_c=True, device=device,
    )
    dv_pf_col = PairformerGPUCollator(dv_base_col, item_mrl_dv, cat_rel_dv)
    dv_pf2_col = PairformerV2Collator(dv_base_col, item_mrl_dv, cat_rel_dv, dv_k35, mk35, sk35, None, "dev5000")

    def _make_neural_model(arm_id: str) -> torch.nn.Module:
        if arm_id == "v12_arm1b_abc":
            return V12ChampionMoE(build_v12_config("v12_arm1b_abc"))
        if arm_id == "esmm_e1_frozen":
            return V14ESMMModel(arm_mode="E1")
        if arm_id == "p1_toprank_frozen":
            return V14PairformerModel(arm_mode="P1_toprank")
        if arm_id == "pf2_know35_zeroinit":
            return V14PairformerV2Model(v2_arm="pf2_know35_zeroinit")
        raise ValueError(f"Unknown neural arm: {arm_id}")

    for arm_id in ("v12_arm1b_abc", "esmm_e1_frozen", "p1_toprank_frozen", "pf2_know35_zeroinit"):
        col_use = dv_base_col if arm_id in ("v12_arm1b_abc", "esmm_e1_frozen") else (dv_pf_col if arm_id == "p1_toprank_frozen" else dv_pf2_col)
        seed_lps: list[np.ndarray] = []
        seed_mrrs: list[float] = []
        for s in SEEDS:
            mdl = _make_neural_model(arm_id).to(device)
            ck = torch.load(local_ckpt_path(ck_root, arm_id, s), map_location=device, weights_only=False)
            sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
            mdl.load_state_dict(sd, strict=True)
            mdl.eval()
            for p in mdl.parameters():
                p.requires_grad_(False)
            p_sha = sha256_model_params(mdl)
            immutability_before[f"{arm_id}/seed_{s}"] = p_sha

            lp, _ = score_neural_split(mdl, col_use, dv_sp)
            assert sha256_model_params(mdl) == p_sha
            mrr_ex = float(evaluate_flat_float32_analytical(dv_ctx, lp, compute_ci=False)["slices"]["ALL"]["mrr_exact"])
            if arm_id == "v12_arm1b_abc":
                arch_lp = np.load(ck_root / f"v12_arm1b_abc/dev5000_s{s}.npy").astype(np.float32)
                exp_mrr = float(evaluate_flat_float32_analytical(dv_ctx, arch_lp, compute_ci=False)["slices"]["ALL"]["mrr_exact"])
            else:
                exp_mrr = float(GATE2_DEV5000_EXPECTED[arm_id]["seeds"][s])
            assert abs(mrr_ex - exp_mrr) <= tol, f"Gate2 {arm_id} s{s} drift: {mrr_ex:.6f} vs {exp_mrr:.6f}"
            neural_models[(arm_id, s)] = mdl
            seed_lps.append(lp)
            seed_mrrs.append(mrr_ex)

        ep_lp, el_lp = ensemble_3seed_log_probs(seed_lps, dv_ctx.cand_indptr)
        ep_mrr = float(evaluate_flat_float32_analytical(dv_ctx, ep_lp, compute_ci=False)["slices"]["ALL"]["mrr_exact"])
        el_mrr = float(evaluate_flat_float32_analytical(dv_ctx, el_lp, compute_ci=False)["slices"]["ALL"]["mrr_exact"])
        exp_cfg = GATE2_DEV5000_EXPECTED[arm_id]
        assert abs(float(np.mean(seed_mrrs)) - float(exp_cfg["3s"])) <= tol, f"Gate2 {arm_id} 3s drift!"
        if "ens3_prob" in exp_cfg:
            assert abs(ep_mrr - float(exp_cfg["ens3_prob"])) <= tol, f"Gate2 {arm_id} ens3_prob drift!"
        if "ens3_logit" in exp_cfg:
            assert abs(el_mrr - float(exp_cfg["ens3_logit"])) <= tol, f"Gate2 {arm_id} ens3_logit drift!"
        gate2_report[arm_id] = {
            "per_seed_mrr_exact": seed_mrrs,
            "mean_3seed_mrr_exact": round(float(np.mean(seed_mrrs)), 6),
            "ens3_prob_mrr_exact": ep_mrr,
            "ens3_logit_mrr_exact": el_mrr,
            "passed_3of3": True,
        }
        print(
            f"  [Gate2 PASSED] {arm_id:24s} | seeds={[round(x, 6) for x in seed_mrrs]} "
            f"| 3s={np.mean(seed_mrrs):.6f} | ens3_prob={ep_mrr:.6f} | ens3_logit={el_mrr:.6f}",
            flush=True,
        )

    assert len(gate2_report) == 6 and all(v["passed_3of3"] for v in gate2_report.values())
    assert len(immutability_before) == 18
    print("[Pass4 2/5] ALL 18/18 FROZEN CHECKPOINTS PASSED GATE 2 (dev5000 drift <= 1e-4)!", flush=True)
    del dv_sp, dv_ctx, dv_base_col, dv_pf_col, dv_pf2_col, cat_rel_dv, dv_k35
    gc.collect()

    # ---- STEP 3: Assemble Blind Splits (dev_holdout_15738 & test_19790) ONLY AFTER 18/18 Gate 2 Passed ----
    print("[Pass4 3/5] Loading verified blind feature caches for dev_holdout_15738 (n=15,738) & test_19790 (n=19,790)...", flush=True)
    parity_splits, neural_splits, eval_ctxs, eval_banks, eval_know35 = assemble_eval_660d_and_clean_splits(cr, base_banks)
    item_mrl_eval = np.load(cr / "eval_q8b/ext_item_qwen3_8b_mrl256.npy", mmap_mode="r")
    assert np.array_equal(item_mrl_eval[: len(item_mrl_dv)], item_mrl_dv)
    del item_mrl_dv
    cat_rel_eval = load_catalog_relations_and_specs(cr / "kuaisearch/items.parquet", eval_banks.item_raw_key)

    eval_base_col = V12ChampionGPUCollator(
        banks=eval_banks, norm=norm_v12, use_w2v=True, use_e1=True,
        use_jina=True, use_jina_emb=True, use_block_a=True, use_block_b=True, use_block_c=True, device=device,
    )
    eval_pf_col = PairformerGPUCollator(eval_base_col, item_mrl_eval, cat_rel_eval)
    eval_pf2_cols = {
        sp_n: PairformerV2Collator(eval_base_col, item_mrl_eval, cat_rel_eval, eval_know35[sp_n], mk35, sk35, None, sp_n)
        for sp_n in ("dev_holdout_15738", "test_19790")
    }

    # ---- STEP 4: Single-Pass Blind Inference, Per-Arm Artifacts, & Symmetric Metrics ----
    print("[Pass4 4/5] Executing single-pass forward inference across 6 locked arms on holdout_15738 & test_19790...", flush=True)
    immutability_audit: dict[str, Any] = {}
    split_arm_reports: dict[str, dict[str, Any]] = {"dev_holdout_15738": {}, "test_19790": {}}
    rr_bundles: dict[str, dict[str, dict[str, np.ndarray]]] = {"dev_holdout_15738": {}, "test_19790": {}}

    for sp_name, file_pref in (("dev_holdout_15738", "holdout_15738"), ("test_19790", "test_19790")):
        ctx = eval_ctxs[sp_name]
        p_sp = parity_splits[sp_name]
        n_sp = neural_splits[sp_name]

        # Pre-pack CatBoost Pool & DCN-v2 standardized tensor once per split
        cb_mat = build_sorted_catboost_csr_matrix(p_sp, is_train=False)
        cb_pool = Pool(data=cb_mat["X"])
        x_std = p_sp.X.astype(np.float32, copy=True)
        standardize_matrix_inplace(x_std, dcn_mean660, dcn_std660)
        dcn_packed = PackedCSRListwiseSplit(x_std, p_sp.cand_bp, p_sp.cand_indptr, p_sp.gold_idx, device=device)
        del x_std

        for arm_id in ARM_ORDER:
            arm_dir = out_dir / "arms" / arm_id
            arm_dir.mkdir(parents=True, exist_ok=True)
            seed_lps: list[np.ndarray] = []
            seed_gps: list[np.ndarray] = []
            seed_evals: list[dict[str, Any]] = []

            for s in SEEDS:
                ck_key = f"{arm_id}/seed_{s}"
                if arm_id == "catboost_yetirank_660d":
                    raw_p = cb_models[s].predict(cb_pool, ntree_end=LOCKED_CB_NTREE[s])
                    flat_raw = restore_flat_scores_to_csr(raw_p, cb_mat["group_lengths_sorted"], cb_mat["perm"], p_sp.cand_indptr)
                    lp = margins_to_session_z_log_probs(flat_raw, p_sp.cand_indptr)
                    gp = np.zeros(ctx.n_sessions, dtype=np.float32)
                    sha_after, _ = sha256_file(local_ckpt_path(ck_root, arm_id, s))
                elif arm_id == "dcn_v2_660d":
                    raw_d = predict_dcn_v2_flat_scores(dcn_models[s], dcn_packed)
                    lp = margins_to_session_z_log_probs(raw_d, p_sp.cand_indptr)
                    gp = np.zeros(ctx.n_sessions, dtype=np.float32)
                    sha_after = sha256_model_params(dcn_models[s])
                else:
                    col_u = (
                        eval_base_col if arm_id in ("v12_arm1b_abc", "esmm_e1_frozen")
                        else (eval_pf_col if arm_id == "p1_toprank_frozen" else eval_pf2_cols[sp_name])
                    )
                    lp, gp = score_neural_split(neural_models[(arm_id, s)], col_u, n_sp)
                    sha_after = sha256_model_params(neural_models[(arm_id, s)])

                assert sha_after == immutability_before[ck_key], f"FATAL weight mutation detected on {ck_key}!"
                immutability_audit[ck_key] = {
                    "sha256_before": immutability_before[ck_key],
                    "sha256_after": sha_after,
                    "immutable": True,
                }
                ev_s = evaluate_flat_float32_analytical(ctx, lp, gp, compute_ci=False)
                np.save(arm_dir / f"{sp_name}_seed_{s}_log_probs.npy", lp)
                write_ranks_parquet(ctx, ev_s, arm_dir / f"{sp_name}_seed_{s}_ranks.parquet")
                seed_lps.append(lp)
                seed_gps.append(gp)
                seed_evals.append(ev_s)

            ep_lp, el_lp = ensemble_3seed_log_probs(seed_lps, ctx.cand_indptr)
            gp_ens = np.mean(np.stack(seed_gps, axis=0), axis=0).astype(np.float32)
            ev_ep = evaluate_flat_float32_analytical(ctx, ep_lp, gp_ens, compute_ci=True)
            ev_el = evaluate_flat_float32_analytical(ctx, el_lp, gp_ens, compute_ci=True)

            np.save(arm_dir / f"{sp_name}_ens3_prob_log_probs.npy", ep_lp)
            np.save(arm_dir / f"{sp_name}_ens3_logit_log_probs.npy", el_lp)
            write_ranks_parquet(ctx, ev_ep, arm_dir / f"{sp_name}_ens3_prob_ranks.parquet")
            write_ranks_parquet(ctx, ev_el, arm_dir / f"{sp_name}_ens3_logit_ranks.parquet")

            mean_3s_rr = np.mean(np.stack([e["rr"] for e in seed_evals], axis=0), axis=0)
            rr_bundles[sp_name][arm_id] = {
                "mean_3seed": mean_3s_rr,
                "ens3_prob": ev_ep["rr"],
                "ens3_logit": ev_el["rr"],
            }
            m3s_slices = aggregate_3seed_slices([e["slices"] for e in seed_evals])
            arm_rep = {
                "arm_id": arm_id,
                "split": sp_name,
                "n_sessions": ctx.n_sessions,
                "per_seed_all_mrr": [e["slices"]["ALL"]["mrr"] for e in seed_evals],
                "per_seed_all_mrr_exact": [e["slices"]["ALL"]["mrr_exact"] for e in seed_evals],
                "per_seed_slices": {f"seed_{s}": seed_evals[s]["slices"] for s in SEEDS},
                "mean_std_3seed": m3s_slices,
                "ens3_prob": ev_ep["slices"],
                "ens3_logit": ev_el["slices"],
                "tie_audit": {
                    "seed_0": seed_evals[0]["tie_audit"],
                    "seed_1": seed_evals[1]["tie_audit"],
                    "seed_2": seed_evals[2]["tie_audit"],
                    "ens3_prob": ev_ep["tie_audit"],
                    "ens3_logit": ev_el["tie_audit"],
                },
            }
            split_arm_reports[sp_name][arm_id] = arm_rep
            print(
                f"  [{sp_name:17s} | {arm_id:22s}] 3s={m3s_slices['ALL']['mrr_mean_pm_std']} "
                f"| ens3_prob={ev_ep['slices']['ALL']['mrr']:.4f} ({ev_ep['slices']['ALL']['mrr_exact']:.6f}) "
                f"| ens3_logit={ev_el['slices']['ALL']['mrr']:.4f} ({ev_el['slices']['ALL']['mrr_exact']:.6f}) "
                f"| TRAP={ev_ep['slices']['TRAP']['mrr']:.4f} | cold={ev_ep['slices']['cold_unseen']['mrr']:.4f} "
                f"| GT30={ev_ep['slices']['LONG_SLATE_GT30']['mrr']:.4f} | ties={ev_ep['tie_audit']['n_tied_sessions']}",
                flush=True,
            )

        del cb_pool, cb_mat, dcn_packed
        # Free large 660d split buffer once done
        parity_splits[sp_name].X = np.empty((0, 0), dtype=np.float32)
        gc.collect()

    # Load Pass-3 Arm 1b & Mem+Pop / Pop+BM25 exact reference bundles across all 10 slices
    print("[Pass4 5/5] Computing 1,000x user-clustered paired bootstrap 95% CIs & writing pass4_master_summary.json...", flush=True)
    ref_summaries: dict[str, dict[str, Any]] = {}
    paired_boot_out: dict[str, dict[str, Any]] = {}

    for sp_name, p3_pref in (("dev_holdout_15738", "holdout_15738"), ("test_19790", "test_19790")):
        ctx = eval_ctxs[sp_name]
        p3_dir = cr / "pass3_arm1b"
        p3_s_evals = [
            evaluate_flat_float32_analytical(ctx, np.load(p3_dir / f"{p3_pref}_log_probs_s{s}.npy").astype(np.float32), compute_ci=False)
            for s in SEEDS
        ]
        p3_ep_ev = evaluate_flat_float32_analytical(ctx, np.load(p3_dir / f"{p3_pref}_log_probs_ens3_prob.npy").astype(np.float32), compute_ci=True)
        p3_el_ev = evaluate_flat_float32_analytical(ctx, np.load(p3_dir / f"{p3_pref}_log_probs_ens3_logit.npy").astype(np.float32), compute_ci=True)
        p3_bundle = {
            "mean_3seed": np.mean(np.stack([e["rr"] for e in p3_s_evals], axis=0), axis=0),
            "ens3_prob": p3_ep_ev["rr"],
            "ens3_logit": p3_el_ev["rr"],
        }
        mp_bundle = {"mean_3seed": ctx.mp_rr, "ens3_prob": ctx.mp_rr, "ens3_logit": ctx.mp_rr}
        pb_bundle = {"mean_3seed": ctx.pb_rr, "ens3_prob": ctx.pb_rr, "ens3_logit": ctx.pb_rr}

        ref_summaries[sp_name] = {
            "pass3_arm1b_ep2_v99t050_jina": {
                "mean_std_3seed": aggregate_3seed_slices([e["slices"] for e in p3_s_evals]),
                "ens3_prob": p3_ep_ev["slices"],
                "ens3_logit": p3_el_ev["slices"],
            },
            "mem_pop": {"ALL_mrr": round(float(np.mean(ctx.mp_rr)), 4), "ALL_mrr_exact": round(float(np.mean(ctx.mp_rr)), 6)},
            "pop_bm25": {"ALL_mrr": round(float(np.mean(ctx.pb_rr)), 4), "ALL_mrr_exact": round(float(np.mean(ctx.pb_rr)), 6)},
        }

        stepwise_ci: dict[str, Any] = {}
        for comp_name, arm_a, arm_b in STEPWISE_COMPARISONS:
            stepwise_ci[comp_name] = compute_paired_bootstrap_comparison(ctx, rr_bundles[sp_name][arm_a], rr_bundles[sp_name][arm_b])

        vs_anchors_ci: dict[str, Any] = {}
        for arm_id in ARM_ORDER:
            vs_anchors_ci[arm_id] = {
                "vs_pass3_arm1b": compute_paired_bootstrap_comparison(ctx, rr_bundles[sp_name][arm_id], p3_bundle),
                "vs_mem_pop": compute_paired_bootstrap_comparison(ctx, rr_bundles[sp_name][arm_id], mp_bundle),
                "vs_pop_bm25": compute_paired_bootstrap_comparison(ctx, rr_bundles[sp_name][arm_id], pb_bundle),
            }
        paired_boot_out[sp_name] = {
            "stepwise_comparisons": stepwise_ci,
            "vs_pass3_arm1b_and_baselines": vs_anchors_ci,
        }

    for arm_id in ARM_ORDER:
        arm_sum_p = out_dir / "arms" / arm_id / f"{arm_id}_summary.json"
        arm_sum_p.write_text(
            json.dumps(
                {
                    "arm_id": arm_id,
                    "gate2_dev5000_parity": gate2_report[arm_id],
                    "dev_holdout_15738": split_arm_reports["dev_holdout_15738"][arm_id],
                    "test_19790": split_arm_reports["test_19790"][arm_id],
                },
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )

    all_ties_zero = all(
        split_arm_reports[sp_n][a_id]["tie_audit"][k]["tie_rate_zero_verified"]
        for sp_n in ("dev_holdout_15738", "test_19790")
        for a_id in ARM_ORDER
        for k in ("seed_0", "seed_1", "seed_2", "ens3_prob", "ens3_logit")
    )

    master_summary = {
        "benchmark": "KuaiSearch v1.1 — Pass-4 Pre-Registered Single-Pass Blind Evaluation",
        "lock_version": "pass4_v1",
        "prereg_lock_uri": str(whh_config.output_path("runs", "pass4_blind_eval", "prereg_lock_pass4.json")),
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit_sha": args.git_sha,
        "elapsed_sec": round(time.time() - t0, 2),
        "compliance_and_guardrails": {
            "single_pass_blind_eval": True,
            "zero_post_hoc_tuning": True,
            "product_key_used": False,
            "raw_item_or_seller_id_used": False,
            "banned_key_maps_touched": False,
            "score_precision": "float32",
            "rank_convention": "first_positive_rank",
            "tie_breaking": "exact_analytical_expected_reciprocal_rank",
            "all_blind_evaluations_zero_ties_verified": all_ties_zero,
            "bootstrap_protocol": "1000x_paired_user_key_clustered_95ci",
        },
        "gate1_causal_block_e_and_cache_lock": {
            "gate1_block_e_dev5000_parity": preflight["gate1_block_e_audit"]["dev5000_full_5000sess_parity"],
            "verified_feature_caches": preflight["feature_caches"],
            "verified_18_checkpoints_lock": preflight["checkpoints_18of18"],
        },
        "gate2_readonly_dev5000_18of18_parity": {
            "tolerance": tol,
            "all_18_of_18_passed_before_blind_eval": True,
            "arms": gate2_report,
            "checkpoint_immutability_18of18": immutability_audit,
        },
        "splits": {
            "dev_holdout_15738": {
                "n_sessions": 15_738,
                "reference_anchors": ref_summaries["dev_holdout_15738"],
                "arms": split_arm_reports["dev_holdout_15738"],
                "paired_user_clustered_bootstrap_95ci": paired_boot_out["dev_holdout_15738"],
            },
            "test_19790": {
                "n_sessions": 19_790,
                "reference_anchors": ref_summaries["test_19790"],
                "arms": split_arm_reports["test_19790"],
                "paired_user_clustered_bootstrap_95ci": paired_boot_out["test_19790"],
            },
        },
    }

    master_p = out_dir / "pass4_master_summary.json"
    master_p.write_text(json.dumps(master_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest_entries = []
    for fp in sorted(out_dir.rglob("*")):
        if fp.is_file() and fp.name != "artifact_manifest_sha256.json":
            f_sha, f_sz = sha256_file(fp)
            manifest_entries.append({"rel_path": str(fp.relative_to(out_dir)), "sha256": f_sha, "bytes": f_sz})
    (out_dir / "artifact_manifest_sha256.json").write_text(
        json.dumps({"total_files": len(manifest_entries), "files": manifest_entries}, indent=2) + "\n",
        encoding="utf-8",
    )

    artifact_dst = args.artifact_out_dir.rstrip("/")
    whh_config.sync_artifact_dir(str(out_dir) + "/", artifact_dst + "/", check=True)
    publish_artifact(Path(__file__).resolve(), f"{artifact_dst}/code/run_pass4_blind_eval.py", check=True)
    verify_artifact_nonempty(f"{artifact_dst}/pass4_master_summary.json")
    verify_artifact_nonempty(f"{artifact_dst}/artifact_manifest_sha256.json")
    print(f"[PASS4-BLIND-EVAL-DONE] master_sha256={sha256_file(master_p)[0]} total_artifacts={len(manifest_entries)}", flush=True)


if __name__ == "__main__":
    main()
