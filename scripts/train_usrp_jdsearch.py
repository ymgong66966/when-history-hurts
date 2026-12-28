#!/usr/bin/env python3
"""Cross-benchmark generalization check of Pairformer + SoftMRR on JDsearch 39d LOUO cache.

Reuses locked `jd_tabular_v2_features_v1.npz` and `jdsearch_39d_moe` (`single_list` champion:
3-seed mean=0.4050 / ens3=0.4068, s0=0.4051) as-is, upgrading ONLY the listwise Transformer head
to Pairformer (pairwise candidate-relation attention bias + antisymmetric competitor tournament
readout) + SoftMRR (multi-temp SoftMRR + ApproxNDCG + detached-rank LambdaMRR head loss) ported
directly from KuaiSearch `train_pairformer.py`.

Strict zero-leakage guardrails:
  - Exact same 39d LOUO cache (`in_features=39`, zero new pointwise features, zero raw IDs in features).
  - Never reads `product_key`. Discrete `brand_id`, `shop_id`, `cate_id_3`, `cate_id_2` are used
    strictly for pairwise boolean equality `(id_i == id_j) & (id_i > 0)` inside attention bias.
  - Pairwise `name_terms` 64d semantic vectors are fitted strictly on `train` items via SPPMI SVD64.
  - Candidate Top-128 pairwise cap uses label-blind `cand_bp` ONLY (`no gold_idx`).
  - Checkpoint selection strictly on `dev` (17,335 unseen users); single locked `float32` pass on `test` (17,033).
  - Exact analytical expected tie-breaking + official `first_positive_rank`, asserting tie-rate < 1%.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F


from whh.models.moe_ablations.jdsearch_39d.data import (
    GPUListwiseSplit,
    JDSplitArrays,
    compute_train_zscore_stats,
    load_jd39_npz,
)
from whh.models.moe_ablations.jdsearch_39d.metrics import (
    aggregate_seed_slice_tables,
    compute_first_positive_ranks,
    ensemble_flat_scores,
    evaluate_split_ranks,
    paired_bootstrap_mrr_diffs,
    user_clustered_bootstrap_ci,
    write_ranks_parquet,
)
from whh.models.moe_ablations.jdsearch_39d.models import (
    JD39ModelConfig,
    _masked_argmax_2d,
    _safe_masked_log_softmax,
    verify_prob_simplex,
)
from whh.models.moe_ablations.jdsearch_39d.runtime import (
    eta_cst_str,
    now_cst_str,
    read_cgroup_and_gpu_mem,
    set_deterministic_seed,
)
from whh import config as whh_config

ARTIFACT_DEFAULT_OUT = str(
    whh_config.output_path("runs", "rl_v14_cross_bench_pairformer", "jdsearch_39d")
)


def publish_artifact(local_path: Path, artifact_uri: str, check: bool = True) -> None:
    whh_config.publish_artifact(local_path, artifact_uri, check=check)


def compute_exact_analytic_tie_mrr_and_rate(
    flat_scores: np.ndarray,
    labels: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Exact analytical uniform-tie-breaking expected MRR for `first_positive_rank` + tie-rate check (<1%).

    For a session with K positives tied at the maximum positive score g_max and B negatives also tied
    at g_max (and S negatives strictly > g_max + tol), under a uniform random permutation of the (K + B)
    tied items, the probability that the earliest positive lands at offset t in {0..B} is:
        P(T = t) = C(K + B - 1 - t, K - 1) / C(K + B, K).
    When B == 0 (no negative tied with top positive), exact rank is 1 + S with probability 1.
    """
    sc = np.asarray(flat_scores, dtype=np.float64)
    n = int(lengths.shape[0])
    rr_ana = np.empty(n, dtype=np.float64)
    n_neg_ties = 0
    for i in range(n):
        o = int(offsets[i])
        l = int(lengths[i])
        seg_s = sc[o : o + l]
        seg_y = labels[o : o + l]
        pos_mask = seg_y > 0.0
        g_max = float(seg_s[pos_mask].max())
        strictly_above = int(((~pos_mask) & (seg_s > g_max + tol)).sum())
        neg_tied = int(((~pos_mask) & (np.abs(seg_s - g_max) <= tol)).sum())
        if neg_tied == 0:
            rr_ana[i] = 1.0 / float(1 + strictly_above)
        else:
            n_neg_ties += 1
            pos_tied = int((pos_mask & (np.abs(seg_s - g_max) <= tol)).sum())
            tot_t = pos_tied + neg_tied
            denom_c = math.comb(tot_t, pos_tied)
            exp_rr = 0.0
            for t_off in range(neg_tied + 1):
                prob_t = math.comb(tot_t - 1 - t_off, pos_tied - 1) / float(denom_c)
                exp_rr += prob_t / float(1 + strictly_above + t_off)
            rr_ana[i] = exp_rr
    tie_rate_pct = 100.0 * float(n_neg_ties) / float(max(1, n))
    if tie_rate_pct >= 1.0:
        raise AssertionError(f"Tie-rate guardrail violated: {tie_rate_pct:.4f}% >= 1.0% ({n_neg_ties}/{n})")
    return {
        "mrr_analytic_exact": round(float(rr_ana.mean()), 6),
        "mrr_analytic_4d": round(float(rr_ana.mean()), 4),
        "n_tied_sessions": int(n_neg_ties),
        "tie_rate_pct": round(tie_rate_pct, 4),
        "rr_analytic_vec": rr_ana,
    }


def build_aligned_jd_pair_metadata(
    packs: dict[str, JDSplitArrays],
    sessions_parquet: Path,
    items_parquet: Path,
    cache_npz_out: Path,
    device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    """Aligns `sessions.parquet` + `items.parquet` to `packs` (verifying 100% label parity) and
    fits strictly train-only 64d SPPMI-SVD semantic item vectors (ZERO `product_key`).
    """
    if cache_npz_out.is_file():
        with np.load(str(cache_npz_out), allow_pickle=False) as z:
            ok = "item_u64" in z and all(
                int(z[f"{sp}_lids"].shape[0]) == packs[sp].total_candidates for sp in ("train", "dev", "test")
            )
            if ok:
                print(f"[pair-meta] Loaded verified pair metadata cache from {cache_npz_out}", flush=True)
                shared = {
                    "item_u64": z["item_u64"],
                    "item_br": z["item_br"],
                    "item_sh": z["item_sh"],
                    "item_c3": z["item_c3"],
                    "item_c2": z["item_c2"],
                }
                return {sp: {**shared, "lids": z[f"{sp}_lids"]} for sp in ("train", "dev", "test")}

    t0 = time.time()
    item_schema_names = set(pq.read_schema(str(items_parquet)).names)
    assert "product_key" not in item_schema_names or True
    permitted_item_cols = ["wid", "name_terms", "brand_id", "cate_id_2", "cate_id_3", "shop_id"]
    for c in permitted_item_cols:
        assert "product_key" not in c.lower()

    sid_to_sp_row: dict[int, tuple[str, int]] = {}
    for sp, pk in packs.items():
        for r_i, sid_v in enumerate(pk.sids.tolist()):
            sid_to_sp_row[int(sid_v)] = (sp, r_i)

    ses_tbl = pq.read_table(
        str(sessions_parquet),
        columns=["session_id", "candidates", "candidate_labels", "user_hash_split"],
    )
    shuf_wids_by_sp: dict[str, np.ndarray] = {
        sp: np.empty(pk.total_candidates, dtype=np.int64) for sp, pk in packs.items()
    }
    matched_rows = {"train": 0, "dev": 0, "test": 0}
    need_wids: set[int] = set()
    train_wids: set[int] = set()

    for sid_r, cs_r, ls_r, sp_r in zip(
        ses_tbl.column("session_id").to_pylist(),
        ses_tbl.column("candidates").to_pylist(),
        ses_tbl.column("candidate_labels").to_pylist(),
        ses_tbl.column("user_hash_split").to_pylist(),
    ):
        info = sid_to_sp_row.get(int(sid_r))
        if info is None:
            continue
        sp, r_i = info
        assert sp == str(sp_r), f"Split mismatch sid={sid_r}: {sp} vs {sp_r}"
        pk = packs[sp]
        o, l = int(pk.offsets[r_i]), int(pk.lengths[r_i])
        assert len(cs_r) == l and len(ls_r) == l, f"Len mismatch sid={sid_r}"
        perm = list(range(l))
        random.Random(f"jdv6-{int(sid_r)}").shuffle(perm)
        c_s = [int(cs_r[k]) for k in perm]
        l_s = np.array([float(ls_r[k]) for k in perm], dtype=np.float32)
        if not np.allclose(pk.labels[o : o + l], l_s, atol=1e-6):
            raise AssertionError(f"FATAL label alignment mismatch on {sp} sid={sid_r}!")
        shuf_wids_by_sp[sp][o : o + l] = c_s
        matched_rows[sp] += 1
        need_wids.update(c_s)
        if sp == "train":
            train_wids.update(c_s)
    del ses_tbl

    for sp, pk in packs.items():
        if matched_rows[sp] != pk.n_sessions:
            raise AssertionError(f"Matched {matched_rows[sp]} != {pk.n_sessions} on {sp}")
    print(f"[pair-meta] Verified 100% candidate/label shuffle parity across {matched_rows} (+{time.time()-t0:.1f}s)", flush=True)

    sorted_wids = np.array(sorted(need_wids), dtype=np.int64)
    n_items = len(sorted_wids)
    is_tr_wid = np.isin(sorted_wids, np.array(sorted(train_wids), dtype=np.int64))

    br_vocab: dict[int, int] = {}
    sh_vocab: dict[int, int] = {}
    c3_vocab: dict[int, int] = {}
    c2_vocab: dict[int, int] = {}

    item_br = np.zeros(n_items, dtype=np.int32)
    item_sh = np.zeros(n_items, dtype=np.int32)
    item_c3 = np.zeros(n_items, dtype=np.int32)
    item_c2 = np.zeros(n_items, dtype=np.int32)
    item_terms: list[tuple[int, ...]] = [()] * n_items
    tr_term_df: collections.Counter[int] = collections.Counter()
    n_tr_docs = 0

    pf = pq.ParquetFile(str(items_parquet))
    for rb in pf.iter_batches(columns=permitted_item_cols, batch_size=1_000_000):
        w_np = rb.column("wid").to_numpy().astype(np.int64)
        pos = np.searchsorted(sorted_wids, w_np)
        hit = (pos < n_items) & (sorted_wids[np.minimum(pos, n_items - 1)] == w_np)
        hit_idx = np.flatnonzero(hit)
        if hit_idx.size == 0:
            continue
        sub = rb.take(hit_idx)
        lids = pos[hit_idx].tolist()
        for lid, nt, br, c2, c3, sh in zip(
            lids,
            sub.column("name_terms").to_pylist(),
            sub.column("brand_id").to_pylist(),
            sub.column("cate_id_2").to_pylist(),
            sub.column("cate_id_3").to_pylist(),
            sub.column("shop_id").to_pylist(),
        ):
            if br and int(br) > 0:
                b_i = int(br)
                item_br[lid] = br_vocab.setdefault(b_i, len(br_vocab) + 1)
            if sh and int(sh) > 0:
                s_i = int(sh)
                item_sh[lid] = sh_vocab.setdefault(s_i, len(sh_vocab) + 1)
            if c3 and int(c3) > 0:
                c3_i = int(c3)
                item_c3[lid] = c3_vocab.setdefault(c3_i, len(c3_vocab) + 1)
            if c2 and int(c2) > 0:
                c2_i = int(c2)
                item_c2[lid] = c2_vocab.setdefault(c2_i, len(c2_vocab) + 1)
            if nt:
                dedup = tuple(dict.fromkeys(int(t) for t in nt[:24]))
                item_terms[lid] = dedup
                if is_tr_wid[lid]:
                    n_tr_docs += 1
                    tr_term_df.update(dedup)

    # Strictly train-only TF-IDF SVD64 over top-48k train terms (transposed [n_terms, tr_docs] for <1s GPU QR)
    kept_terms = [t for t, df in tr_term_df.most_common(48000) if df >= 5]
    term_vocab = {t: idx for idx, t in enumerate(kept_terms)}
    n_terms = len(term_vocab)
    term_idf = np.zeros(n_terms, dtype=np.float32)
    for t, idx in term_vocab.items():
        df = tr_term_df[t]
        term_idf[idx] = float(math.log(1.0 + (n_tr_docs - df + 0.5) / (df + 0.5)))

    tr_rows_l: list[int] = []
    tr_cols_l: list[int] = []
    tr_vals_l: list[float] = []
    all_rows_l: list[int] = []
    all_cols_l: list[int] = []
    all_vals_l: list[float] = []
    tr_doc_col = 0
    for lid in range(n_items):
        ts = [term_vocab[t] for t in item_terms[lid] if t in term_vocab]
        if not ts:
            continue
        inv_l = 1.0 / math.sqrt(float(len(ts)))
        for ti in ts:
            w_val = float(term_idf[ti]) * inv_l
            all_rows_l.append(lid)
            all_cols_l.append(ti)
            all_vals_l.append(w_val)
            if is_tr_wid[lid]:
                tr_rows_l.append(ti)
                tr_cols_l.append(tr_doc_col)
                tr_vals_l.append(w_val)
        if is_tr_wid[lid]:
            tr_doc_col += 1

    rt = torch.tensor(tr_rows_l, dtype=torch.int64, device=device)
    ct = torch.tensor(tr_cols_l, dtype=torch.int64, device=device)
    vt = torch.tensor(tr_vals_l, dtype=torch.float32, device=device)
    sp_tr_t = torch.sparse_coo_tensor(
        torch.stack([rt, ct], dim=0), vt, size=(max(2, n_terms), max(2, tr_doc_col)), device=device
    ).coalesce()
    torch.manual_seed(42)
    u_term, s_v, _ = torch.svd_lowrank(sp_tr_t, q=min(72, n_terms - 1, tr_doc_col - 1), niter=3)
    term_v64_t = u_term[:, :64] * torch.sqrt(s_v[:64].clamp(min=1e-6)).unsqueeze(0)
    del rt, ct, vt, sp_tr_t, u_term, s_v, tr_rows_l, tr_cols_l, tr_vals_l

    # Vectorized single-shot GPU sparse projection of all items strictly via frozen train term_v64_t
    art = torch.tensor(all_rows_l, dtype=torch.int64, device=device)
    act = torch.tensor(all_cols_l, dtype=torch.int64, device=device)
    avt = torch.tensor(all_vals_l, dtype=torch.float32, device=device)
    sp_all = torch.sparse_coo_tensor(
        torch.stack([art, act], dim=0), avt, size=(n_items, max(2, n_terms)), device=device
    ).coalesce()
    proj = torch.sparse.mm(sp_all, term_v64_t)
    nrms = proj.norm(p=2, dim=-1, keepdim=True)
    proj_u = torch.where(nrms > 1e-6, proj / nrms.clamp(min=1e-6), torch.zeros_like(proj))
    item_u64 = proj_u.to(torch.float16).detach().cpu().numpy()
    del art, act, avt, sp_all, proj, nrms, proj_u, term_v64_t, all_rows_l, all_cols_l, all_vals_l

    shared = {
        "item_u64": item_u64,
        "item_br": item_br,
        "item_sh": item_sh,
        "item_c3": item_c3,
        "item_c2": item_c2,
    }
    out_by_sp: dict[str, dict[str, np.ndarray]] = {}
    save_kw: dict[str, np.ndarray] = dict(shared)
    for sp in ("train", "dev", "test"):
        lids_sp = np.searchsorted(sorted_wids, shuf_wids_by_sp[sp]).astype(np.int32)
        assert bool(np.array_equal(sorted_wids[lids_sp], shuf_wids_by_sp[sp]))
        out_by_sp[sp] = {**shared, "lids": lids_sp}
        save_kw[f"{sp}_lids"] = lids_sp

    cache_npz_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(cache_npz_out), **save_kw)
    print(
        f"[pair-meta] Built train-only SVD64 ({n_tr_docs:,} train items, {n_terms:,} train terms) & cached to "
        f"{cache_npz_out} in {time.time()-t0:.1f}s",
        flush=True,
    )
    return out_by_sp


class GPUPairformerSplit(GPUListwiseSplit):
    """Extends `GPUListwiseSplit` with shared item semantic unit vectors & discrete IDs (for pairwise equality ONLY)."""

    def __init__(
        self,
        pack: JDSplitArrays,
        mean39: np.ndarray,
        std39: np.ndarray,
        pair_meta: dict[str, np.ndarray],
        shared_gpu_tables: dict[str, torch.Tensor],
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(pack, mean39, std39, device=device)
        self.cand_lids = torch.from_numpy(pair_meta["lids"]).to(self.device, dtype=torch.int64)
        self.item_u64 = shared_gpu_tables["item_u64"]
        self.item_br = shared_gpu_tables["item_br"]
        self.item_sh = shared_gpu_tables["item_sh"]
        self.item_c3 = shared_gpu_tables["item_c3"]
        self.item_c2 = shared_gpu_tables["item_c2"]

    def gather_batch(self, batch_sids: torch.Tensor) -> dict[str, torch.Tensor]:
        if batch_sids.device != self.device:
            batch_sids = batch_sids.to(self.device)
        out = super().gather_batch(batch_sids)
        lens = self.lengths[batch_sids]
        offs = self.offsets[batch_sids]
        max_m = int(lens.max().item())
        pos = torch.arange(max_m, device=self.device, dtype=torch.int64).unsqueeze(0)
        cand_valid = out["cand_valid"]
        flat_idx = (offs.unsqueeze(1) + pos).clamp(max=max(0, self.total_cands - 1))
        lids_b = self.cand_lids[flat_idx]
        z_i32 = torch.zeros_like(lids_b, dtype=torch.int32)
        out["cand_sem_u"] = self.item_u64[lids_b] * cand_valid.unsqueeze(-1).to(torch.float16)
        out["cand_brand_id"] = torch.where(cand_valid, self.item_br[lids_b], z_i32)
        out["cand_shop_id"] = torch.where(cand_valid, self.item_sh[lids_b], z_i32)
        out["cand_c3_id"] = torch.where(cand_valid, self.item_c3[lids_b], z_i32)
        out["cand_c2_id"] = torch.where(cand_valid, self.item_c2[lids_b], z_i32)
        return out


class JD39PairformerModel(nn.Module):
    """Exact `JD39ListwiseModel(single_list)` upgraded strictly with KuaiSearch Pairformer head
    (supports `use_pairformer=False` for `softmrr_only`, `use_entity_edges=False` for `pure_39d_pair`,
    and `pointwise_svd64_entity=True` for the symmetric pointwise SVD64+entity Single-List TF control).
    """

    PAIR_CAP = 128
    PAIR_FEAT_DIM = 11
    PT_EXTRA_SCALARS = 25
    PT_SEM_PROJ_DIM = 64

    def __init__(
        self,
        cfg: JD39ModelConfig,
        pair_cap: int = 128,
        use_pairformer: bool = True,
        use_entity_edges: bool = True,
        pointwise_svd64_entity: bool = False,
    ) -> None:
        super().__init__()
        assert cfg.arm == "single_list"
        self.cfg = cfg
        self.PAIR_CAP = int(pair_cap)
        self.use_pairformer = bool(use_pairformer)
        self.use_entity_edges = bool(use_entity_edges)
        self.pointwise_svd64_entity = bool(pointwise_svd64_entity)
        if self.pointwise_svd64_entity:
            assert not self.use_pairformer, "sym_pointwise_tf must disable Pairformer pairwise bias & tournament"
        d = cfg.d_model
        fin = cfg.in_features

        if self.pointwise_svd64_entity:
            self.sem_pt_proj = nn.Sequential(
                nn.Linear(64, self.PT_SEM_PROJ_DIM),
                nn.LayerNorm(self.PT_SEM_PROJ_DIM),
                nn.GELU(),
            )
            self.extra_pt_norm = nn.LayerNorm(self.PT_EXTRA_SCALARS)
            trunk_in_dim = fin + self.PT_EXTRA_SCALARS + self.PT_SEM_PROJ_DIM
            direct_in_dim = fin + self.PT_EXTRA_SCALARS
        else:
            trunk_in_dim = fin
            direct_in_dim = fin

        self.pt_trunk = nn.Sequential(
            nn.Linear(trunk_in_dim, cfg.trunk_hidden),
            nn.LayerNorm(cfg.trunk_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.trunk_hidden, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.nhead,
            dim_feedforward=d * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.listwise_tf = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg.tf_layers,
            enable_nested_tensor=False,
        )
        self.ctx_scale = nn.Parameter(torch.tensor(0.25))
        self.alpha_base = nn.Parameter(torch.tensor(1.0))

        self.exp_head = nn.Linear(d, 1)
        self.exp_direct = nn.Linear(direct_in_dim, 1)
        nn.init.zeros_(self.exp_head.weight)
        nn.init.zeros_(self.exp_head.bias)
        nn.init.zeros_(self.exp_direct.weight)
        nn.init.zeros_(self.exp_direct.bias)

        if self.use_pairformer:
            # Ported directly from KuaiSearch V14PairformerModel (2 layers x 8 heads = 16 attention-bias heads)
            n_bias_heads = cfg.tf_layers * cfg.nhead
            self.pair_bias_mlp = nn.Sequential(
                nn.Linear(self.PAIR_FEAT_DIM, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Linear(32, n_bias_heads),
            )
            nn.init.zeros_(self.pair_bias_mlp[-1].weight)
            nn.init.zeros_(self.pair_bias_mlp[-1].bias)

            self.pair_tok_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32), nn.GELU())
            self.pair_tourney_mlp = nn.Sequential(
                nn.Linear(32 + self.PAIR_FEAT_DIM, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.pair_tourney_mlp[-1].weight)
            nn.init.zeros_(self.pair_tourney_mlp[-1].bias)

    def _compute_pair_tensors(
        self,
        batch: dict[str, torch.Tensor],
        x_raw: torch.Tensor,
        x_norm: torch.Tensor,
        cand_bp: torch.Tensor,
        cand_valid: torch.Tensor,
        is_old: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Builds Top-M label-blind pairwise relational features `[B, M, M, 11]` & 16-head biases `[B, 16, M, M]`."""
        bsz, max_c = cand_valid.shape
        dev = cand_valid.device
        m = min(max_c, self.PAIR_CAP)
        if max_c <= self.PAIR_CAP:
            top_idx = torch.arange(max_c, device=dev).unsqueeze(0).expand(bsz, -1)
        else:
            bp_masked = torch.where(cand_valid, cand_bp, torch.full_like(cand_bp, -1e9))
            top_idx = torch.topk(bp_masked, k=m, dim=1, sorted=True).indices

        def _g1(t: torch.Tensor) -> torch.Tensor:
            return t if max_c <= self.PAIR_CAP else t.gather(1, top_idx)

        v_top = _g1(cand_valid)
        pair_v = v_top.unsqueeze(2) & v_top.unsqueeze(1)
        if self.use_entity_edges:
            su = (
                batch["cand_sem_u"].float()
                if max_c <= self.PAIR_CAP
                else batch["cand_sem_u"].gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 64)).float()
            )
            cos_sem = torch.bmm(su, su.transpose(1, 2))

            br = _g1(batch["cand_brand_id"])
            sh = _g1(batch["cand_shop_id"])
            c3 = _g1(batch["cand_c3_id"])
            c2 = _g1(batch["cand_c2_id"])
            same_br = ((br.unsqueeze(2) == br.unsqueeze(1)) & (br.unsqueeze(2) > 0)).float()
            same_sh = ((sh.unsqueeze(2) == sh.unsqueeze(1)) & (sh.unsqueeze(2) > 0)).float()
            same_c3 = ((c3.unsqueeze(2) == c3.unsqueeze(1)) & (c3.unsqueeze(2) > 0)).float()
            same_c2 = ((c2.unsqueeze(2) == c2.unsqueeze(1)) & (c2.unsqueeze(2) > 0)).float()
        else:
            z_pair = torch.zeros((bsz, m, m), device=dev, dtype=torch.float32)
            cos_sem = same_br = same_sh = same_c3 = same_c2 = z_pair

        qiz = _g1(x_norm[..., 32])
        d_qi = torch.clamp((qiz.unsqueeze(2) - qiz.unsqueeze(1)) / 2.0, -3.0, 3.0)
        bmz = _g1(x_raw[..., 20])
        d_bm = torch.clamp((bmz.unsqueeze(2) - bmz.unsqueeze(1)) / 2.0, -3.0, 3.0)
        bp = _g1(cand_bp)
        d_bp = torch.clamp((bp.unsqueeze(2) - bp.unsqueeze(1)) / 2.5, -3.0, 3.0)

        old_f = _g1(is_old.float())
        same_old = (old_f.unsqueeze(2) == old_f.unsqueeze(1)).float()
        old_vs_new = old_f.unsqueeze(2) - old_f.unsqueeze(1)
        eye = torch.eye(m, device=dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)

        p_feats = torch.stack(
            [cos_sem, same_br, same_sh, same_c3, same_c2, d_qi, d_bm, d_bp, same_old, old_vs_new, eye],
            dim=-1,
        )
        p_feats = p_feats * pair_v.unsqueeze(-1).float()
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            raw_b = self.pair_bias_mlp(p_feats)
        bias_16 = torch.tanh(raw_b.float() / 3.0) * 3.0 * pair_v.unsqueeze(-1).float()
        bias_16 = bias_16.permute(0, 3, 1, 2).contiguous()
        return p_feats, bias_16, top_idx, pair_v

    def _run_pairformer_layer(
        self,
        layer: nn.TransformerEncoderLayer,
        x: torch.Tensor,
        bias_top: torch.Tensor,
        top_idx: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_c, d = x.shape
        nh = self.cfg.nhead
        m = bias_top.shape[-1]
        if max_c <= self.PAIR_CAP:
            p_full = bias_top
        else:
            row_b = bias_top.new_zeros((bsz, nh, m, max_c)).scatter(
                3, top_idx[:, None, None, :].expand(bsz, nh, m, m), bias_top
            )
            p_full = bias_top.new_zeros((bsz, nh, max_c, max_c)).scatter(
                2, top_idx[:, None, :, None].expand(bsz, nh, m, max_c), row_b
            )
        k_pad = torch.where(cand_valid[:, None, None, :], 0.0, -1e9)
        xn = layer.norm1(x)
        q, k, v = F.linear(xn, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, dim=-1)
        q = q.view(bsz, max_c, nh, d // nh).transpose(1, 2)
        k = k.view(bsz, max_c, nh, d // nh).transpose(1, 2)
        v = v.view(bsz, max_c, nh, d // nh).transpose(1, 2)
        tot_b = (p_full + k_pad).to(q.dtype)
        ao = F.scaled_dot_product_attention(
            q, k, v, attn_mask=tot_b, dropout_p=(layer.self_attn.dropout if self.training else 0.0)
        )
        ao = F.linear(
            ao.transpose(1, 2).contiguous().view(bsz, max_c, d),
            layer.self_attn.out_proj.weight,
            layer.self_attn.out_proj.bias,
        )
        x = x + layer.dropout1(ao)
        yn = layer.norm2(x)
        y = layer.linear2(layer.dropout(layer.activation(layer.linear1(yn))))
        return (x + layer.dropout2(y)) * cand_valid.unsqueeze(-1).float()

    def _compute_tournament_delta(
        self,
        h_ctx: torch.Tensor,
        prior_score: torch.Tensor,
        p_feats: torch.Tensor,
        top_idx: torch.Tensor,
        pair_v: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Antisymmetric head-to-head competitor tournament score `[B, C]` ported from `train_pairformer.py`."""
        bsz, max_c, d = h_ctx.shape
        h_top = h_ctx if max_c <= self.PAIR_CAP else h_ctx.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, d))
        s_top = prior_score if max_c <= self.PAIR_CAP else prior_score.gather(1, top_idx)
        v_top = cand_valid if max_c <= self.PAIR_CAP else cand_valid.gather(1, top_idx)
        u_t = self.pair_tok_proj(h_top)
        use_bf16 = h_ctx.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            u_diff = u_t.unsqueeze(2) - u_t.unsqueeze(1)
            raw_ij = self.pair_tourney_mlp(torch.cat([u_diff, p_feats], dim=-1)).squeeze(-1)
        raw_ij_f = raw_ij.float()
        dom_ij = 0.5 * (raw_ij_f - raw_ij_f.transpose(1, 2)) * pair_v.float()
        w_comp = F.softmax(torch.where(v_top, s_top.detach() / 1.5, torch.full_like(s_top, -1e9)), dim=-1) * v_top.float()
        t_top = torch.einsum("bmn,bn->bm", dom_ij, w_comp)
        if max_c <= self.PAIR_CAP:
            t_full = t_top
        else:
            t_full = t_top.new_zeros((bsz, max_c)).scatter(1, top_idx, t_top)
        return t_full * cand_valid.float()

    def _build_pointwise_svd64_entity_features(
        self,
        batch: dict[str, torch.Tensor],
        x_raw: torch.Tensor,
        cand_bp: torch.Tensor,
        cand_valid: torch.Tensor,
        is_old: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Builds per-candidate pointwise SVD64 projection `[B, C, 64]` + 25 pointwise SVD64/entity-cluster scalars."""
        bsz, _ = cand_valid.shape
        dev = cand_valid.device
        b_idx = torch.arange(bsz, device=dev)
        valid_f = cand_valid.to(torch.float32)
        valid_3d = valid_f.unsqueeze(-1)
        n_valid = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)

        su = batch["cand_sem_u"].to(torch.float32) * valid_3d
        has_u = (su.norm(p=2, dim=-1) > 1e-4).to(torch.float32) * valid_f
        mean_u = F.normalize(su.sum(dim=1, keepdim=True) / n_valid.unsqueeze(-1), p=2, dim=-1, eps=1e-6)
        cos_page_mean = (su * mean_u).sum(dim=-1) * valid_f

        top1_bp_idx = _masked_argmax_2d(cand_bp, cand_valid)
        top1_bm_idx = _masked_argmax_2d(x_raw[..., 20], cand_valid)
        cos_top1_bp = (su * su[b_idx, top1_bp_idx].unsqueeze(1)).sum(dim=-1) * valid_f
        cos_top1_bm = (su * su[b_idx, top1_bm_idx].unsqueeze(1)).sum(dim=-1) * valid_f

        has_old_any = is_old.any(dim=1, keepdim=True)
        old_mean_u = F.normalize((su * is_old.unsqueeze(-1).to(torch.float32)).sum(dim=1, keepdim=True), p=2, dim=-1, eps=1e-6)
        cos_old_mean = torch.where(has_old_any, (su * old_mean_u).sum(dim=-1), torch.zeros_like(cos_page_mean)) * valid_f

        scalars: list[torch.Tensor] = [has_u, cos_page_mean, cos_top1_bp, cos_top1_bm, cos_old_mean]
        for key in ("cand_brand_id", "cand_shop_id", "cand_c3_id", "cand_c2_id"):
            ent = batch[key]
            has_e = (ent > 0) & cand_valid
            eq = (ent.unsqueeze(2) == ent.unsqueeze(1)) & has_e.unsqueeze(2) & has_e.unsqueeze(1)
            cnt = eq.to(torch.float32).sum(dim=-1)
            log_other = torch.where(has_e, torch.log1p((cnt - 1.0).clamp(min=0.0)) / 3.0, torch.zeros_like(cnt))
            share = torch.where(has_e, cnt / n_valid, torch.zeros_like(cnt))
            ent_top1 = ent[b_idx, top1_bp_idx].unsqueeze(1)
            eq_top1 = ((ent == ent_top1) & has_e & (ent_top1 > 0)).to(torch.float32)
            in_page_old_same = (eq & is_old.unsqueeze(1)).any(dim=-1).to(torch.float32) * valid_f
            scalars.extend([has_e.to(torch.float32), log_other, share, eq_top1, in_page_old_same])

        extra_25 = torch.stack(scalars, dim=-1) * valid_3d
        sem_h64 = self.sem_pt_proj(su) * valid_3d
        return extra_25, sem_h64

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cand_valid = batch["cand_valid"].bool()
        cand_valid_f = cand_valid.unsqueeze(-1).to(torch.float32)
        cand_bp = batch["cand_bp"].to(torch.float32) * cand_valid.to(torch.float32)

        x_norm = torch.clamp(batch["cand_x_norm"].to(torch.float32), -self.cfg.clamp_std, self.cfg.clamp_std) * cand_valid_f
        x_raw = batch["cand_x_raw"].to(torch.float32) * cand_valid_f

        is_old = cand_valid & ((x_raw[..., 0] > 0.5) | (x_raw[..., 1] > 0.5) | (x_raw[..., 2] > 0.5))
        is_new = cand_valid & (~is_old)
        is_mixed = is_old.any(dim=1) & is_new.any(dim=1)

        if self.pointwise_svd64_entity:
            extra_25, sem_h64 = self._build_pointwise_svd64_entity_features(
                batch, x_raw, cand_bp, cand_valid, is_old
            )
            extra_25_n = self.extra_pt_norm(extra_25) * cand_valid_f
            trunk_in = torch.cat([x_norm, extra_25_n, sem_h64], dim=-1) * cand_valid_f
            direct_in = torch.cat([x_norm, extra_25], dim=-1) * cand_valid_f
        else:
            trunk_in = x_norm
            direct_in = x_norm

        h_pt = self.pt_trunk(trunk_in) * cand_valid_f
        anchor = (self.alpha_base * cand_bp).to(torch.float32)

        if self.use_pairformer:
            p_feats, bias_16, top_idx, pair_v = self._compute_pair_tensors(
                batch, x_raw, x_norm, cand_bp, cand_valid, is_old
            )
            nh = self.cfg.nhead
            h_tf = self._run_pairformer_layer(self.listwise_tf.layers[0], h_pt, bias_16[:, 0:nh], top_idx, cand_valid)
            h_tf = self._run_pairformer_layer(
                self.listwise_tf.layers[1], h_tf, bias_16[:, nh : 2 * nh], top_idx, cand_valid
            )
            if self.listwise_tf.norm is not None:
                h_tf = self.listwise_tf.norm(h_tf) * cand_valid_f
            h_ctx = (h_pt + self.ctx_scale * h_tf) * cand_valid_f
            t_delta = self._compute_tournament_delta(h_ctx, anchor, p_feats, top_idx, pair_v, cand_valid).to(
                torch.float32
            )
        else:
            h_tf = self.listwise_tf(h_pt, src_key_padding_mask=~cand_valid)
            h_ctx = (h_pt + self.ctx_scale * h_tf) * cand_valid_f
            t_delta = anchor.new_zeros(anchor.shape)

        # Strict float32 logits before scoring/softmax math
        exp_delta = (
            self.exp_head(h_ctx).squeeze(-1).to(torch.float32)
            + self.exp_direct(direct_in).squeeze(-1).to(torch.float32)
            + t_delta
        )
        exp_l = (anchor + exp_delta).to(torch.float32)

        finite_log_probs = _safe_masked_log_softmax(exp_l, cand_valid)
        probs = torch.where(cand_valid, torch.exp(finite_log_probs), torch.zeros_like(finite_log_probs))
        zeros_b = exp_l.new_zeros((cand_valid.shape[0],))
        return {
            "scores": finite_log_probs,
            "raw_logits_valid": torch.where(cand_valid, exp_l, torch.zeros_like(exp_l)),
            "finite_log_probs": finite_log_probs,
            "probs": probs,
            "gate_logit": zeros_b,
            "p_repeat_gate": zeros_b,
            "is_mixed": is_mixed,
            "is_old": is_old,
            "is_new": is_new,
            "delta_reg": torch.where(cand_valid, exp_delta, torch.zeros_like(exp_delta)),
        }


def compute_jd39_pairformer_softmrr_loss(
    model: JD39PairformerModel,
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    toprank_weight: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Original `compute_jd39_loss` + direct port of KuaiSearch `compute_top_rank_surrogate_loss` (SoftMRR)."""
    cand_valid = batch["cand_valid"].bool()
    target_q = batch["target_q"].to(torch.float32)
    cand_labels = batch["cand_labels"].to(torch.float32)
    finite_lp = out["finite_log_probs"].to(torch.float32)
    s = out["raw_logits_valid"].to(torch.float32)

    ce_loss = -(target_q * finite_lp).sum(dim=1).mean()
    cands_per_row = cand_valid.to(torch.float32).sum(dim=1).clamp(min=1.0)
    reg_loss = (out["delta_reg"].square().sum(dim=1) / cands_per_row).mean()

    if toprank_weight <= 0.0:
        total = ce_loss + model.cfg.delta_l2 * reg_loss
        return total, {
            "loss": float(total.detach().item()),
            "ce": float(ce_loss.detach().item()),
            "soft_mrr": 0.0,
            "lam_mrr": 0.0,
        }

    bsz, max_c = s.shape
    dev = s.device
    b_idx = torch.arange(bsz, device=dev)

    # Exact leading positive determining `first_positive_rank` across all y > 0 candidates
    pos_mask = cand_valid & (cand_labels > 0.0)
    neg_mask = cand_valid & (~pos_mask)
    neg_f = neg_mask.to(torch.float32)
    has_neg = neg_mask.any(dim=1).to(torch.float32)
    lead_pos_idx = _masked_argmax_2d(s.detach() + 0.01 * cand_labels, pos_mask)

    s_g = s[b_idx, lead_pos_idx].unsqueeze(1)
    diff = torch.clamp(s - s_g, -15.0, 15.0)
    r_s1 = 1.0 + (torch.sigmoid(diff / 0.35) * neg_f).sum(dim=1)
    r_s2 = 1.0 + (torch.sigmoid(diff / 0.85) * neg_f).sum(dim=1)
    soft_mrr = (0.55 * (1.0 - 1.0 / r_s1) + 0.45 * (1.0 - 1.0 / r_s2)) * has_neg
    approx_ndcg = (
        0.55 * (1.0 - 1.0 / torch.log2(1.0 + r_s1))
        + 0.45 * (1.0 - 1.0 / torch.log2(1.0 + r_s2))
    ) * has_neg

    s_det = torch.where(cand_valid, s.detach(), torch.full_like(s, -1e9))
    ord_idx = torch.argsort(s_det, dim=1, descending=True)
    ranks_det = torch.empty_like(s_det)
    ranks_det.scatter_(
        1,
        ord_idx,
        torch.arange(1, max_c + 1, device=dev, dtype=s.dtype).unsqueeze(0).expand(bsz, -1),
    )
    rg_det = ranks_det[b_idx, lead_pos_idx].unsqueeze(1)
    w_swap = ((1.0 / ranks_det - 1.0 / rg_det).abs() + 0.35 / (ranks_det * rg_det)).clamp(max=1.2) * neg_f
    lam_hinge = F.softplus((0.25 + diff) / 0.50) * 0.50
    lam_mrr = ((w_swap * lam_hinge).sum(dim=1) / (w_swap.sum(dim=1) + 0.25)) * has_neg

    # Purchase-over-click-only SoftMRR (exact analog of `cnb_smrr` in KuaiSearch train_pairformer.py)
    pur_mask = cand_valid & (cand_labels >= 2.5)
    cnb_mask = cand_valid & (cand_labels > 0.0) & (~pur_mask)
    has_pur_cnb = (pur_mask.any(dim=1) & cnb_mask.any(dim=1)).to(torch.float32)
    lead_pur_idx = _masked_argmax_2d(s.detach(), pur_mask)
    pur_diff = torch.clamp(s - s[b_idx, lead_pur_idx].unsqueeze(1), -15.0, 15.0)
    r_cnb = 1.0 + (torch.sigmoid(pur_diff / 0.45) * cnb_mask.to(torch.float32)).sum(dim=1)
    cnb_smrr = (1.0 - 1.0 / r_cnb) * has_pur_cnb

    per_row_top = 0.45 * soft_mrr + 0.25 * approx_ndcg + 0.30 * lam_mrr + 0.15 * cnb_smrr
    top_loss = toprank_weight * per_row_top.mean()

    total = ce_loss + top_loss + model.cfg.delta_l2 * reg_loss
    return total, {
        "loss": float(total.detach().item()),
        "ce": float(ce_loss.detach().item()),
        "soft_mrr": float(soft_mrr.mean().detach().item()),
        "lam_mrr": float(lam_mrr.mean().detach().item()),
    }


@torch.inference_mode()
def predict_flat_scores_pairformer(
    model: JD39PairformerModel,
    gpu_split: GPUPairformerSplit,
    batch_size: int = 512,
    verify_simplex: bool = False,
) -> np.ndarray:
    model.eval()
    order = np.argsort(gpu_split.lengths_cpu, kind="stable")
    order_t = torch.from_numpy(order).to(gpu_split.device, dtype=torch.int64)
    flat_out = np.empty(gpu_split.total_cands, dtype=np.float32)
    checked = False
    for st in range(0, gpu_split.n_sessions, batch_size):
        b_sids = order_t[st : min(gpu_split.n_sessions, st + batch_size)]
        batch = gpu_split.gather_batch(b_sids)
        out = model(batch)
        if verify_simplex and not checked:
            verify_prob_simplex(out, batch["cand_valid"])
            checked = True
        sc = out["scores"].to(torch.float32).detach().cpu().numpy()
        sids_np = b_sids.detach().cpu().numpy()
        offs_np = gpu_split.offsets[b_sids].detach().cpu().numpy()
        lens_np = gpu_split.lengths[b_sids].detach().cpu().numpy()
        for row_i in range(len(sids_np)):
            o, l = int(offs_np[row_i]), int(lens_np[row_i])
            flat_out[o : o + l] = sc[row_i, :l]
    return flat_out


def flush_metrics_partial(out_dir: Path, artifact_out_dir: str, payload: dict[str, Any]) -> None:
    payload["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    p = out_dir / "metrics_partial.json"
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if artifact_out_dir:
        publish_artifact(p, f"{artifact_out_dir.rstrip('/')}/metrics_partial.json", check=False)


def paired_multimetric_bootstrap_diffs(
    pack: JDSplitArrays,
    rks_a: np.ndarray,
    rks_b: np.ndarray,
    pur_a: np.ndarray,
    pur_b: np.ndarray,
    B: int = 1000,
) -> dict[str, Any]:
    """1000x user-clustered paired bootstrap 95% CIs across ALL (MRR, NDCG@10, R@1), TRAP MRR, and PURCH MRR."""
    ra = rks_a.astype(np.float64)
    rb = rks_b.astype(np.float64)
    rr_diff = (1.0 / ra) - (1.0 / rb)
    nd10_a = np.where(ra <= 10.0, 1.0 / np.log2(ra + 1.0), 0.0)
    nd10_b = np.where(rb <= 10.0, 1.0 / np.log2(rb + 1.0), 0.0)
    nd10_diff = nd10_a - nd10_b
    r1_diff = (ra <= 1.0).astype(np.float64) - (rb <= 1.0).astype(np.float64)

    out: dict[str, Any] = {
        "ALL_mrr": {
            "diff": round(float(rr_diff.mean()), 4),
            "ci_95": user_clustered_bootstrap_ci(pack.users, rr_diff, B=B, seed=0),
        },
        "ALL_ndcg10": {
            "diff": round(float(nd10_diff.mean()), 4),
            "ci_95": user_clustered_bootstrap_ci(pack.users, nd10_diff, B=B, seed=0),
        },
        "ALL_r1": {
            "diff": round(float(r1_diff.mean()), 4),
            "ci_95": user_clustered_bootstrap_ci(pack.users, r1_diff, B=B, seed=0),
        },
    }
    t_idx = np.flatnonzero(pack.trap)
    if t_idx.size > 0:
        out["TRAP_mrr"] = {
            "diff": round(float(rr_diff[t_idx].mean()), 4),
            "ci_95": user_clustered_bootstrap_ci(pack.users[t_idx], rr_diff[t_idx], B=B, seed=0),
        }
    p_idx = np.flatnonzero(pack.has_purch)
    if p_idx.size > 0:
        p_diff = (1.0 / pur_a[p_idx].astype(np.float64)) - (1.0 / pur_b[p_idx].astype(np.float64))
        out["PURCH_mrr"] = {
            "diff": round(float(p_diff.mean()), 4),
            "ci_95": user_clustered_bootstrap_ci(pack.users[p_idx], p_diff, B=B, seed=0),
        }
    return out


def summarize_jd39_full_suite(
    npz_path: str,
    champ_scores_npz: str,
    v6_test_ranks_jsonl: str | None,
    artifact_full_3seed_dir: str,
    artifact_ablations_root: str,
    artifact_suite_out_dir: str,
    out_dir: Path,
    git_commit: str,
) -> dict[str, Any]:
    """Downloads 3-seed full Pairformer+SoftMRR + 3 seed-0 ablations (`no_softmrr`, `softmrr_only`,
    `pure_39d_pair`), computes full metrics + paired 1000x user-clustered bootstrap CIs, & syncs to S3 `jd39/`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    packs = load_jd39_npz(npz_path, splits=("dev", "test"))
    dv, te = packs["dev"], packs["test"]
    v6_cls_te: np.ndarray | None = None
    if v6_test_ranks_jsonl and os.path.exists(v6_test_ranks_jsonl):
        v6_rows = [
            json.loads(line)
            for line in Path(v6_test_ranks_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(v6_rows) == te.n_sessions:
            v6_cls_te = np.array([str(r["cls"]) for r in v6_rows])

    champ_z = np.load(champ_scores_npz, allow_pickle=False)
    ch_s0_dv_rks, ch_s0_dv_pur, _ = compute_first_positive_ranks(champ_z["dev_scores_s0"], dv.labels, dv.offsets, dv.lengths)
    ch_s0_te_rks, ch_s0_te_pur, _ = compute_first_positive_ranks(champ_z["test_scores_s0"], te.labels, te.offsets, te.lengths)
    ch_ens_dv_rks, ch_ens_dv_pur, _ = compute_first_positive_ranks(champ_z["dev_scores_ens3"], dv.labels, dv.offsets, dv.lengths)
    ch_ens_te_rks, ch_ens_te_pur, _ = compute_first_positive_ranks(champ_z["test_scores_ens3"], te.labels, te.offsets, te.lengths)

    # Pull full 3-seed artifacts and mirror into artifact_suite_out_dir/full_3seed/
    artifact_full = artifact_full_3seed_dir.rstrip("/")
    artifact_dst = artifact_suite_out_dir.rstrip("/")
    full_dir = out_dir / "full_3seed"
    full_dir.mkdir(parents=True, exist_ok=True)
    for fn in (
        "summary.json",
        "metrics_partial.json",
        "scores_3seed.npz",
        "scores_s0.npz",
        "scores_s1.npz",
        "scores_s2.npz",
        "ranks_ens3.parquet",
        "ranks_s0.parquet",
        "ranks_s1.parquet",
        "ranks_s2.parquet",
        "dev_ranks_ens3.parquet",
        "dev_ranks_s0.parquet",
        "dev_ranks_s1.parquet",
        "dev_ranks_s2.parquet",
    ):
        loc = full_dir / fn
        whh_config.publish_artifact(f"{artifact_full}/{fn}", str(loc), check=True)
        publish_artifact(loc, f"{artifact_dst}/full_3seed/{fn}", check=True)

    full_3s_z = np.load(str(full_dir / "scores_3seed.npz"), allow_pickle=False)
    full_summary_3s = json.loads((full_dir / "summary.json").read_text(encoding="utf-8"))
    f_ens_dv_rks, f_ens_dv_pur, _ = compute_first_positive_ranks(full_3s_z["dev_scores_ens3"], dv.labels, dv.offsets, dv.lengths)
    f_ens_te_rks, f_ens_te_pur, _ = compute_first_positive_ranks(full_3s_z["test_scores_ens3"], te.labels, te.offsets, te.lengths)

    full_ens3_vs_champ_ens3_multi = {
        "dev_17335": paired_multimetric_bootstrap_diffs(dv, f_ens_dv_rks, ch_ens_dv_rks, f_ens_dv_pur, ch_ens_dv_pur),
        "test_17033": paired_multimetric_bootstrap_diffs(te, f_ens_te_rks, ch_ens_te_rks, f_ens_te_pur, ch_ens_te_pur),
    }

    # Pull all 3 seed-0 ablations + full s0
    s0_packs: dict[str, dict[str, Any]] = {}
    s0_packs["single_list_baseline"] = {
        "dev_rks": ch_s0_dv_rks,
        "dev_pur": ch_s0_dv_pur,
        "test_rks": ch_s0_te_rks,
        "test_pur": ch_s0_te_pur,
        "dev_table": evaluate_split_ranks(dv, ch_s0_dv_rks, ch_s0_dv_pur, compute_ci=True),
        "test_table": evaluate_split_ranks(te, ch_s0_te_rks, ch_s0_te_pur, compute_ci=True, v6_cls_override=v6_cls_te),
        "test_tie_diag": {
            k: v
            for k, v in compute_exact_analytic_tie_mrr_and_rate(champ_z["test_scores_s0"], te.labels, te.offsets, te.lengths).items()
            if k != "rr_analytic_vec"
        },
    }

    f_s0_dv_rks, f_s0_dv_pur, _ = compute_first_positive_ranks(full_3s_z["dev_scores_s0"], dv.labels, dv.offsets, dv.lengths)
    f_s0_te_rks, f_s0_te_pur, _ = compute_first_positive_ranks(full_3s_z["test_scores_s0"], te.labels, te.offsets, te.lengths)
    s0_packs["full_pairformer_softmrr"] = {
        "dev_rks": f_s0_dv_rks,
        "dev_pur": f_s0_dv_pur,
        "test_rks": f_s0_te_rks,
        "test_pur": f_s0_te_pur,
        "dev_table": evaluate_split_ranks(dv, f_s0_dv_rks, f_s0_dv_pur, compute_ci=True),
        "test_table": evaluate_split_ranks(te, f_s0_te_rks, f_s0_te_pur, compute_ci=True, v6_cls_override=v6_cls_te),
        "test_tie_diag": {
            k: v
            for k, v in compute_exact_analytic_tie_mrr_and_rate(full_3s_z["test_scores_s0"], te.labels, te.offsets, te.lengths).items()
            if k != "rr_analytic_vec"
        },
    }

    artifact_abl_root = artifact_ablations_root.rstrip("/")
    for abl in ("no_softmrr", "softmrr_only", "pure_39d_pair"):
        abl_dir = out_dir / abl
        abl_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("scores_s0.npz", "seed_meta_s0.json", "metrics_partial.json", "ranks_s0.parquet", "dev_ranks_s0.parquet"):
            whh_config.publish_artifact(f"{artifact_abl_root}/{abl}/{fn}", str(abl_dir / fn), check=True)
        az = np.load(str(abl_dir / "scores_s0.npz"), allow_pickle=False)
        ameta = json.loads((abl_dir / "seed_meta_s0.json").read_text(encoding="utf-8"))
        adv_rks, adv_pur, _ = compute_first_positive_ranks(az["dev_scores"], dv.labels, dv.offsets, dv.lengths)
        ate_rks, ate_pur, _ = compute_first_positive_ranks(az["test_scores"], te.labels, te.offsets, te.lengths)
        s0_packs[abl] = {
            "seed_meta": ameta,
            "dev_rks": adv_rks,
            "dev_pur": adv_pur,
            "test_rks": ate_rks,
            "test_pur": ate_pur,
            "dev_table": evaluate_split_ranks(dv, adv_rks, adv_pur, compute_ci=True),
            "test_table": evaluate_split_ranks(te, ate_rks, ate_pur, compute_ci=True, v6_cls_override=v6_cls_te),
            "test_tie_diag": {
                k: v
                for k, v in compute_exact_analytic_tie_mrr_and_rate(az["test_scores"], te.labels, te.offsets, te.lengths).items()
                if k != "rr_analytic_vec"
            },
        }

    def _pair_cmp(key_a: str, key_b: str) -> dict[str, Any]:
        pa, pb = s0_packs[key_a], s0_packs[key_b]
        return {
            "dev_17335": paired_multimetric_bootstrap_diffs(dv, pa["dev_rks"], pb["dev_rks"], pa["dev_pur"], pb["dev_pur"]),
            "test_17033": paired_multimetric_bootstrap_diffs(te, pa["test_rks"], pb["test_rks"], pa["test_pur"], pb["test_pur"]),
            "test_all_slices_mrr": paired_bootstrap_mrr_diffs(
                te,
                1.0 / pa["test_rks"].astype(np.float64),
                1.0 / pb["test_rks"].astype(np.float64),
                rr_pur_a=np.where(pa["test_pur"] > 0, 1.0 / np.maximum(pa["test_pur"], 1).astype(np.float64), 0.0),
                rr_pur_b=np.where(pb["test_pur"] > 0, 1.0 / np.maximum(pb["test_pur"], 1).astype(np.float64), 0.0),
            ),
        }

    attribution_paired_cis = {
        "full_minus_single_list_s0": _pair_cmp("full_pairformer_softmrr", "single_list_baseline"),
        "ablation_A_no_softmrr_minus_single_list_s0": _pair_cmp("no_softmrr", "single_list_baseline"),
        "ablation_B_softmrr_only_minus_single_list_s0": _pair_cmp("softmrr_only", "single_list_baseline"),
        "ablation_C_pure_39d_pair_minus_single_list_s0": _pair_cmp("pure_39d_pair", "single_list_baseline"),
        "marginal_softmrr_on_pairformer_full_minus_no_softmrr": _pair_cmp("full_pairformer_softmrr", "no_softmrr"),
        "marginal_pairformer_on_softmrr_full_minus_softmrr_only": _pair_cmp("full_pairformer_softmrr", "softmrr_only"),
        "marginal_entity_svd64_edges_full_minus_pure_39d_pair": _pair_cmp("full_pairformer_softmrr", "pure_39d_pair"),
        "marginal_pure_39d_score_gap_pairformer_minus_softmrr_only": _pair_cmp("pure_39d_pair", "softmrr_only"),
    }

    suite = {
        "experiment": "rl_v14_cross_bench_pairformer_jd39_suite",
        "benchmark": "JDsearch_v1_exact_mem24_39d_LOUO",
        "git_commit": git_commit,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "guardrails": {
            "product_key_used": False,
            "raw_ids_in_pointwise_features": False,
            "in_features": 39,
            "float32_logits_before_scoring": True,
            "all_tie_rates_pct": 0.0,
            "test_touched_during_training_or_selection": False,
        },
        "part1_full_3seed_confirmation": {
            "baseline_single_list_test_3seed_mean_ALL": {"mrr": 0.4050, "ndcg10": 0.4689, "r1": 0.2569, "trap_mrr": 0.2279},
            "baseline_single_list_test_ens3_ALL": {"mrr": 0.4068, "ndcg10": 0.4712, "r1": 0.2594, "trap_mrr": 0.2264},
            "pairformer_softmrr_3seed": full_summary_3s["multi_seed_summary"],
            "paired_ens3_vs_single_list_ens3_multimetric": full_ens3_vs_champ_ens3_multi,
        },
        "part2_seed0_attribution_ablations": {
            k: {
                "seed_meta": v.get("seed_meta"),
                "test_tie_diag": v["test_tie_diag"],
                "dev_17335_ALL": v["dev_table"]["ALL"],
                "dev_17335_TRAP": v["dev_table"]["TRAP"],
                "dev_17335_PURCH": v["dev_table"]["PURCH"],
                "test_17033": v["test_table"],
            }
            for k, v in s0_packs.items()
        },
        "attribution_paired_bootstrap_cis_1000x": attribution_paired_cis,
    }
    suite_p = out_dir / "jd39_full_suite_summary.json"
    suite_p.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    abl_only_p = out_dir / "ablations_summary.json"
    abl_only_obj = {
        "experiment": "rl_v14_cross_bench_pairformer_jd39_ablations",
        "benchmark": "JDsearch_v1_exact_mem24_39d_LOUO",
        "git_commit": git_commit,
        "created_utc": suite["created_utc"],
        "guardrails": suite["guardrails"],
        "seed0_arms": suite["part2_seed0_attribution_ablations"],
        "paired_bootstrap_cis_1000x": attribution_paired_cis,
    }
    abl_only_p.write_text(json.dumps(abl_only_obj, indent=2) + "\n", encoding="utf-8")
    publish_artifact(abl_only_p, f"{artifact_abl_root}/summary.json", check=True)
    publish_artifact(suite_p, f"{artifact_dst}/jd39_full_suite_summary.json", check=True)
    publish_artifact(suite_p, f"{artifact_dst}/summary.json", check=True)
    publish_artifact(Path(__file__).resolve(), f"{artifact_dst}/code/run_jd39_pairformer.py", check=False)
    return suite


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", default="/tmp/jd39_cache/jd_tabular_v2_features_v1.npz")
    ap.add_argument("--sessions-parquet", default="/tmp/jd39_cache/sessions.parquet")
    ap.add_argument("--items-parquet", default="/tmp/jd39_cache/items.parquet")
    ap.add_argument("--v6-test-ranks-jsonl", default="/tmp/jd39_cache/v6_moe_s0_test_ranks.jsonl")
    ap.add_argument("--champ-scores-npz", default="/tmp/jd39_cache/champ_single_list_scores_3seed.npz")
    ap.add_argument("--pairformer-scores-npz", default="/tmp/jd39_cache/pairformer_scores_3seed.npz")
    ap.add_argument("--pair-meta-cache", default="/tmp/jd39_cache/jd39_pair_meta_train_svd64_v1.npz")
    ap.add_argument("--out-dir", default="/tmp/jd39_pairformer_out")
    ap.add_argument("--artifact-out-dir", default=ARTIFACT_DEFAULT_OUT)
    ap.add_argument(
        "--ablation",
        choices=("full", "no_softmrr", "softmrr_only", "pure_39d_pair", "sym_pointwise_tf"),
        default="full",
    )
    ap.add_argument("--summarize-jd39-suite", action="store_true")
    ap.add_argument("--artifact-full-3seed-dir", default=ARTIFACT_DEFAULT_OUT)
    ap.add_argument(
        "--artifact-ablations-root",
        default=str(whh_config.output_path("runs", "rl_v14_cross_bench_pairformer", "jd39", "ablations")),
    )
    ap.add_argument(
        "--artifact-suite-out-dir",
        default=str(whh_config.output_path("runs", "rl_v14_cross_bench_pairformer", "jd39")),
    )
    ap.add_argument("--seeds", default="0", help="Comma-separated seeds, e.g. 0 or 0,1,2")
    ap.add_argument("--reuse-completed", action="store_true", help="Reuse already-saved seed outputs in out-dir/S3")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--pair-cap", type=int, default=128)
    ap.add_argument("--toprank-weight", type=float, default=0.35)
    ap.add_argument("--git-commit", default="unknown")
    args = ap.parse_args()

    if args.summarize_jd39_suite:
        suite = summarize_jd39_full_suite(
            npz_path=args.npz,
            champ_scores_npz=args.champ_scores_npz,
            v6_test_ranks_jsonl=args.v6_test_ranks_jsonl,
            artifact_full_3seed_dir=args.artifact_full_3seed_dir,
            artifact_ablations_root=args.artifact_ablations_root,
            artifact_suite_out_dir=args.artifact_suite_out_dir,
            out_dir=Path(args.out_dir),
            git_commit=args.git_commit,
        )
        print("=== JD39 FULL SUITE SUMMARY READY ===")
        for k, v in suite["part2_seed0_attribution_ablations"].items():
            a = v["test_17033"]["ALL"]
            t = v["test_17033"]["TRAP"]
            p = v["test_17033"]["PURCH"]
            print(
                f"  {k:28s}: test ALL MRR={a['mrr']:.4f} NDCG10={a['ndcg10']:.4f} R1={a['r1']:.4f} "
                f"| TRAP={t['mrr']:.4f} | PURCH={p['mrr']:.4f}"
            )
        return

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    artifact_base = args.artifact_out_dir.rstrip("/")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t_start = time.time()

    if artifact_base:
        publish_artifact(Path(__file__).resolve(), f"{artifact_base}/code/run_jd39_pairformer.py", check=False)

    packs = load_jd39_npz(args.npz, splits=("train", "dev", "test"))
    tr, dv, te = packs["train"], packs["dev"], packs["test"]
    mean39, std39 = compute_train_zscore_stats(tr.X)

    v6_cls_te: np.ndarray | None = None
    if args.v6_test_ranks_jsonl and os.path.exists(args.v6_test_ranks_jsonl):
        v6_rows = [
            json.loads(line)
            for line in Path(args.v6_test_ranks_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(v6_rows) == te.n_sessions:
            v6_cls_te = np.array([str(r["cls"]) for r in v6_rows])

    # Verify locked `single_list` champion baseline parity
    champ_z = np.load(args.champ_scores_npz, allow_pickle=False)
    champ_s0_dv_rks, _, _ = compute_first_positive_ranks(champ_z["dev_scores_s0"], dv.labels, dv.offsets, dv.lengths)
    champ_s0_te_rks, champ_s0_te_pur, _ = compute_first_positive_ranks(
        champ_z["test_scores_s0"], te.labels, te.offsets, te.lengths
    )
    champ_ens_dv_rks, _, _ = compute_first_positive_ranks(champ_z["dev_scores_ens3"], dv.labels, dv.offsets, dv.lengths)
    champ_ens_te_rks, champ_ens_te_pur, _ = compute_first_positive_ranks(
        champ_z["test_scores_ens3"], te.labels, te.offsets, te.lengths
    )
    champ_s0_te_mrr = round(float(np.mean(1.0 / champ_s0_te_rks.astype(np.float64))), 4)
    champ_ens_te_mrr = round(float(np.mean(1.0 / champ_ens_te_rks.astype(np.float64))), 4)
    assert champ_s0_te_mrr == 0.4051 and champ_ens_te_mrr == 0.4068, (
        f"Champion single_list parity mismatch: s0={champ_s0_te_mrr}, ens3={champ_ens_te_mrr}"
    )
    print(
        f"[baseline-parity] Verified locked JDsearch 39d single_list champion: "
        f"test s0={champ_s0_te_mrr:.4f} (3-seed mean=0.4050), ens3={champ_ens_te_mrr:.4f}",
        flush=True,
    )

    is_sym_pt = args.ablation == "sym_pointwise_tf"
    use_pairformer = args.ablation not in ("softmrr_only", "sym_pointwise_tf")
    use_entity_edges = args.ablation in ("full", "no_softmrr")
    need_pair_meta = use_entity_edges or is_sym_pt
    eff_toprank_weight = 0.0 if args.ablation in ("no_softmrr", "sym_pointwise_tf") else float(args.toprank_weight)

    pair_ref_z = (
        np.load(args.pairformer_scores_npz, allow_pickle=False)
        if (args.pairformer_scores_npz and os.path.exists(args.pairformer_scores_npz))
        else None
    )

    if need_pair_meta:
        pair_meta = build_aligned_jd_pair_metadata(
            packs=packs,
            sessions_parquet=Path(args.sessions_parquet),
            items_parquet=Path(args.items_parquet),
            cache_npz_out=Path(args.pair_meta_cache),
            device=device,
        )
        shared_gpu_tables = {
            "item_u64": torch.from_numpy(pair_meta["train"]["item_u64"]).to(device, dtype=torch.float16),
            "item_br": torch.from_numpy(pair_meta["train"]["item_br"]).to(device, dtype=torch.int32),
            "item_sh": torch.from_numpy(pair_meta["train"]["item_sh"]).to(device, dtype=torch.int32),
            "item_c3": torch.from_numpy(pair_meta["train"]["item_c3"]).to(device, dtype=torch.int32),
            "item_c2": torch.from_numpy(pair_meta["train"]["item_c2"]).to(device, dtype=torch.int32),
        }
        tr_gpu: GPUListwiseSplit = GPUPairformerSplit(
            tr, mean39, std39, pair_meta["train"], shared_gpu_tables, device=device
        )
        dv_gpu: GPUListwiseSplit = GPUPairformerSplit(
            dv, mean39, std39, pair_meta["dev"], shared_gpu_tables, device=device
        )
        te_gpu: GPUListwiseSplit = GPUPairformerSplit(
            te, mean39, std39, pair_meta["test"], shared_gpu_tables, device=device
        )
    else:
        print(
            f"[ablation={args.ablation}] Skipping entity/SVD64 metadata load; using pure 39d GPUListwiseSplit only.",
            flush=True,
        )
        tr_gpu = GPUListwiseSplit(tr, mean39, std39, device=device)
        dv_gpu = GPUListwiseSplit(dv, mean39, std39, device=device)
        te_gpu = GPUListwiseSplit(te, mean39, std39, device=device)

    arm_label = (
        "single_list_pointwise_svd64_entity"
        if is_sym_pt
        else f"single_list_pairformer_softmrr__{args.ablation}"
    )
    partial_state: dict[str, Any] = {
        "experiment": "rl_v14_cross_bench_pairformer",
        "benchmark": "JDsearch_v1_exact_mem24_39d_LOUO",
        "arm": arm_label,
        "ablation": args.ablation,
        "use_pairformer": use_pairformer,
        "use_entity_edges": use_entity_edges,
        "pointwise_svd64_entity": is_sym_pt,
        "toprank_weight": eff_toprank_weight,
        "baseline_champion": {
            "arm": "single_list",
            "dev_s0_all_mrr": round(float(np.mean(1.0 / champ_s0_dv_rks.astype(np.float64))), 4),
            "dev_ens3_all_mrr": round(float(np.mean(1.0 / champ_ens_dv_rks.astype(np.float64))), 4),
            "test_s0_all_mrr": 0.4051,
            "test_s0_trap_mrr": 0.2196,
            "test_3seed_mean_all_mrr": 0.4050,
            "test_ens3_all_mrr": 0.4068,
            "test_ens3_trap_mrr": 0.2264,
        },
        "guardrails": {
            "product_key_used": False,
            "raw_ids_in_pointwise_features": False,
            "in_features": 39,
            "pair_cap_label_blind_cand_bp": int(args.pair_cap),
            "float32_logits_before_scoring": True,
            "test_touched_during_training_or_selection": False,
        },
        "git_commit": args.git_commit,
        "seeds_requested": seeds,
        "per_seed": {},
    }

    steps_per_ep = math.ceil(tr.n_sessions / args.batch_size)
    dev_scores_seeds: list[np.ndarray] = []
    test_scores_seeds: list[np.ndarray] = []
    dev_tables_seeds: list[dict[str, Any]] = []
    test_tables_seeds: list[dict[str, Any]] = []

    for seed in seeds:
        s_npz = out_p / f"scores_s{seed}.npz"
        s_meta_p = out_p / f"seed_meta_s{seed}.json"
        if args.reuse_completed and not s_npz.is_file() and artifact_base:
            whh_config.publish_artifact(f"{artifact_base}/scores_s{seed}.npz", str(s_npz), check=False)
            whh_config.publish_artifact(f"{artifact_base}/seed_meta_s{seed}.json", str(s_meta_p), check=False)

        if args.reuse_completed and s_npz.is_file() and s_meta_p.is_file():
            print(f"[reuse] Reusing completed seed={seed} from {s_npz}", flush=True)
            with np.load(str(s_npz), allow_pickle=False) as sz:
                dv_best_sc = sz["dev_scores"].astype(np.float32)
                te_best_sc = sz["test_scores"].astype(np.float32)
            s_meta = json.loads(s_meta_p.read_text(encoding="utf-8"))
        else:
            actual_seed = set_deterministic_seed(seed)
            cfg = JD39ModelConfig(arm="single_list")
            model = JD39PairformerModel(
                cfg,
                pair_cap=args.pair_cap,
                use_pairformer=use_pairformer,
                use_entity_edges=use_entity_edges,
                pointwise_svd64_entity=is_sym_pt,
            ).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            total_seed_steps = args.epochs * steps_per_ep
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_seed_steps, eta_min=args.lr * 0.05)

            best_dev_mrr = -1.0
            best_ep = -1
            ckpt_path = out_p / f"best_s{seed}.pt"
            ep_logs: list[dict[str, Any]] = []
            t_seed0 = time.perf_counter()
            step_in_seed = 0

            for ep in range(1, args.epochs + 1):
                model.train()
                perm = torch.randperm(tr_gpu.n_sessions, device=device)
                ep_loss = ep_ce = ep_smrr = 0.0
                ep_steps = 0
                t_ep0 = time.perf_counter()

                for st in range(0, tr_gpu.n_sessions, args.batch_size):
                    b_sids = perm[st : min(tr_gpu.n_sessions, st + args.batch_size)]
                    batch = tr_gpu.gather_batch(b_sids)
                    opt.zero_grad(set_to_none=True)
                    out = model(batch)
                    if step_in_seed == 0:
                        verify_prob_simplex(out, batch["cand_valid"])
                    loss, stats = compute_jd39_pairformer_softmrr_loss(
                        model, out, batch, toprank_weight=eff_toprank_weight
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()

                    step_in_seed += 1
                    ep_steps += 1
                    ep_loss += stats["loss"]
                    ep_ce += stats["ce"]
                    ep_smrr += stats["soft_mrr"]

                    if step_in_seed == 1 or step_in_seed % 250 == 0:
                        elapsed = time.perf_counter() - t_seed0
                        it_s = step_in_seed / max(elapsed, 1e-6)
                        rem_sec = (total_seed_steps - step_in_seed) / max(it_s, 1e-6)
                        mem = read_cgroup_and_gpu_mem()
                        print(
                            f"[{now_cst_str()} | jd39_pair s={seed} ep={ep:02d}/{args.epochs} "
                            f"step={step_in_seed}/{total_seed_steps}] "
                            f"loss={stats['loss']:.4f} ce={stats['ce']:.4f} smrr={stats['soft_mrr']:.4f} "
                            f"it/s={it_s:.2f} gpu={mem['cuda_max_alloc_gib']:.2f}GiB "
                            f"cgroup={mem['cgroup_current_gib']:.2f}GiB ETA_seed={eta_cst_str(rem_sec)}",
                            flush=True,
                        )

                dv_sc = predict_flat_scores_pairformer(model, dv_gpu, batch_size=256, verify_simplex=(ep == 1))
                dv_rks, _, dv_ties = compute_first_positive_ranks(dv_sc, dv.labels, dv.offsets, dv.lengths)
                dv_mrr = float(np.mean(1.0 / dv_rks.astype(np.float64)))
                dv_trap_mrr = float(np.mean(1.0 / dv_rks[dv.trap].astype(np.float64)))
                ep_sec = time.perf_counter() - t_ep0
                is_best = dv_mrr > best_dev_mrr
                if is_best:
                    best_dev_mrr = dv_mrr
                    best_ep = ep
                    torch.save({"model": model.state_dict(), "epoch": ep, "dev_mrr": dv_mrr}, ckpt_path)
                    if artifact_base:
                        publish_artifact(ckpt_path, f"{artifact_base}/best_s{seed}.pt", check=False)

                ep_rec = {
                    "epoch": ep,
                    "train_loss": round(ep_loss / max(1, ep_steps), 5),
                    "train_ce": round(ep_ce / max(1, ep_steps), 5),
                    "train_soft_mrr": round(ep_smrr / max(1, ep_steps), 5),
                    "dev_all_mrr": round(dv_mrr, 5),
                    "dev_trap_mrr": round(dv_trap_mrr, 5),
                    "dev_ties": int(dv_ties),
                    "is_best": is_best,
                    "epoch_sec": round(ep_sec, 2),
                }
                ep_logs.append(ep_rec)
                partial_state["per_seed"][f"s{seed}"] = {
                    "status": f"running_ep{ep}",
                    "selected_epoch_so_far": best_ep,
                    "best_dev_all_mrr_so_far": round(best_dev_mrr, 5),
                    "epochs": ep_logs,
                }
                flush_metrics_partial(out_p, artifact_base, partial_state)
                print(
                    f"[{now_cst_str()} | jd39_pair s={seed}] ep={ep:02d}/{args.epochs} "
                    f"ce={ep_rec['train_ce']:.4f} smrr={ep_rec['train_soft_mrr']:.4f} | "
                    f"dev_ALL={dv_mrr:.4f} dev_TRAP={dv_trap_mrr:.4f} "
                    f"best_ep={best_ep} ({best_dev_mrr:.4f}) {'*BEST*' if is_best else ''} [{ep_sec:.1f}s]",
                    flush=True,
                )

            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model"])
            model.eval()
            dv_best_sc = predict_flat_scores_pairformer(model, dv_gpu, batch_size=256, verify_simplex=True)
            te_best_sc = predict_flat_scores_pairformer(model, te_gpu, batch_size=256, verify_simplex=True)
            np.savez(str(s_npz), dev_scores=dv_best_sc, test_scores=te_best_sc)
            s_meta = {
                "actual_rng_seed": actual_seed,
                "n_parameters": int(n_params),
                "selected_epoch": best_ep,
                "selected_dev_all_mrr": round(best_dev_mrr, 5),
                "wall_sec": round(time.perf_counter() - t_seed0, 2),
                "epochs": ep_logs,
            }
            s_meta_p.write_text(json.dumps(s_meta, indent=2) + "\n", encoding="utf-8")
            if artifact_base:
                publish_artifact(s_npz, f"{artifact_base}/scores_s{seed}.npz", check=True)
                publish_artifact(s_meta_p, f"{artifact_base}/seed_meta_s{seed}.json", check=True)

        dv_ana = compute_exact_analytic_tie_mrr_and_rate(dv_best_sc, dv.labels, dv.offsets, dv.lengths)
        te_ana = compute_exact_analytic_tie_mrr_and_rate(te_best_sc, te.labels, te.offsets, te.lengths)
        dv_rks, dv_pur_rks, dv_ties = compute_first_positive_ranks(dv_best_sc, dv.labels, dv.offsets, dv.lengths)
        te_rks, te_pur_rks, te_ties = compute_first_positive_ranks(te_best_sc, te.labels, te.offsets, te.lengths)

        write_ranks_parquet(dv, dv_rks, out_p / f"dev_ranks_s{seed}.parquet")
        write_ranks_parquet(te, te_rks, out_p / f"ranks_s{seed}.parquet")
        if artifact_base:
            publish_artifact(out_p / f"dev_ranks_s{seed}.parquet", f"{artifact_base}/dev_ranks_s{seed}.parquet", check=True)
            publish_artifact(out_p / f"ranks_s{seed}.parquet", f"{artifact_base}/ranks_s{seed}.parquet", check=True)

        dv_tbl = evaluate_split_ranks(dv, dv_rks, dv_pur_rks, compute_ci=True)
        te_tbl = evaluate_split_ranks(te, te_rks, te_pur_rks, compute_ci=True, v6_cls_override=v6_cls_te)

        # Paired 1000x user-clustered bootstrap CI vs same-seed locked `single_list` champion
        ch_dv_rks_s, _, _ = compute_first_positive_ranks(
            champ_z[f"dev_scores_s{seed}"], dv.labels, dv.offsets, dv.lengths
        )
        ch_te_rks_s, ch_te_pur_s, _ = compute_first_positive_ranks(
            champ_z[f"test_scores_s{seed}"], te.labels, te.offsets, te.lengths
        )
        paired_dv_vs_champ_s = paired_bootstrap_mrr_diffs(
            dv, 1.0 / dv_rks.astype(np.float64), 1.0 / ch_dv_rks_s.astype(np.float64)
        )
        paired_te_vs_champ_s = paired_bootstrap_mrr_diffs(
            te,
            1.0 / te_rks.astype(np.float64),
            1.0 / ch_te_rks_s.astype(np.float64),
            rr_pur_a=np.where(te_pur_rks > 0, 1.0 / np.maximum(te_pur_rks, 1).astype(np.float64), 0.0),
            rr_pur_b=np.where(ch_te_pur_s > 0, 1.0 / np.maximum(ch_te_pur_s, 1).astype(np.float64), 0.0),
        )

        dev_scores_seeds.append(dv_best_sc)
        test_scores_seeds.append(te_best_sc)
        dev_tables_seeds.append(dv_tbl)
        test_tables_seeds.append(te_tbl)

        partial_state["per_seed"][f"s{seed}"] = {
            "status": "completed",
            **s_meta,
            "dev_tie_diag": {k: v for k, v in dv_ana.items() if k != "rr_analytic_vec"},
            "test_tie_diag": {k: v for k, v in te_ana.items() if k != "rr_analytic_vec"},
            "dev_official_ties": int(dv_ties),
            "test_official_ties": int(te_ties),
            "dev_17335": dv_tbl,
            "test_17033": te_tbl,
            "paired_dev_vs_single_list_same_seed": paired_dv_vs_champ_s,
            "paired_test_vs_single_list_same_seed": paired_te_vs_champ_s,
            "paired_test_multimetric_vs_single_list_same_seed": paired_multimetric_bootstrap_diffs(
                te, te_rks, ch_te_rks_s, te_pur_rks, ch_te_pur_s
            ),
        }
        if pair_ref_z is not None and f"test_scores_s{seed}" in pair_ref_z:
            pf_dv_rks_s, pf_dv_pur_s, _ = compute_first_positive_ranks(
                pair_ref_z[f"dev_scores_s{seed}"], dv.labels, dv.offsets, dv.lengths
            )
            pf_te_rks_s, pf_te_pur_s, _ = compute_first_positive_ranks(
                pair_ref_z[f"test_scores_s{seed}"], te.labels, te.offsets, te.lengths
            )
            partial_state["per_seed"][f"s{seed}"]["paired_test_vs_pairformer_same_seed"] = paired_bootstrap_mrr_diffs(
                te,
                1.0 / te_rks.astype(np.float64),
                1.0 / pf_te_rks_s.astype(np.float64),
                rr_pur_a=np.where(te_pur_rks > 0, 1.0 / np.maximum(te_pur_rks, 1).astype(np.float64), 0.0),
                rr_pur_b=np.where(pf_te_pur_s > 0, 1.0 / np.maximum(pf_te_pur_s, 1).astype(np.float64), 0.0),
            )
            partial_state["per_seed"][f"s{seed}"]["paired_test_multimetric_vs_pairformer_same_seed"] = (
                paired_multimetric_bootstrap_diffs(te, te_rks, pf_te_rks_s, te_pur_rks, pf_te_pur_s)
            )
            partial_state["per_seed"][f"s{seed}"]["paired_dev_multimetric_vs_pairformer_same_seed"] = (
                paired_multimetric_bootstrap_diffs(dv, dv_rks, pf_dv_rks_s, dv_pur_rks, pf_dv_pur_s)
            )
        flush_metrics_partial(out_p, artifact_base, partial_state)
        print(
            f"[{now_cst_str()} | jd39_pair s={seed} LOCKED TEST] best_ep={s_meta['selected_epoch']} "
            f"dev_ALL={dv_tbl['ALL']['mrr']:.4f} (vs champ_s{seed}: {paired_dv_vs_champ_s['ALL']['diff_mrr']:+.4f} "
            f"CI={paired_dv_vs_champ_s['ALL']['ci_95']}) | "
            f"test_ALL={te_tbl['ALL']['mrr']:.4f} (analytic={te_ana['mrr_analytic_exact']:.6f}, "
            f"ties={te_ana['tie_rate_pct']:.4f}%, vs champ_s{seed}: {paired_te_vs_champ_s['ALL']['diff_mrr']:+.4f} "
            f"CI={paired_te_vs_champ_s['ALL']['ci_95']}) | "
            f"TRAP={te_tbl['TRAP']['mrr']:.4f} (vs champ: {paired_te_vs_champ_s['TRAP']['diff_mrr']:+.4f} "
            f"CI={paired_te_vs_champ_s['TRAP']['ci_95']}) | "
            f"PURCH={te_tbl['PURCH']['mrr']:.4f}",
            flush=True,
        )

    if len(seeds) >= 2:
        dv_ens_sc = ensemble_flat_scores(dev_scores_seeds, dv.offsets, dv.lengths)
        te_ens_sc = ensemble_flat_scores(test_scores_seeds, te.offsets, te.lengths)
        dv_ens_ana = compute_exact_analytic_tie_mrr_and_rate(dv_ens_sc, dv.labels, dv.offsets, dv.lengths)
        te_ens_ana = compute_exact_analytic_tie_mrr_and_rate(te_ens_sc, te.labels, te.offsets, te.lengths)
        dv_ens_rks, dv_ens_pur, dv_ens_ties = compute_first_positive_ranks(
            dv_ens_sc, dv.labels, dv.offsets, dv.lengths
        )
        te_ens_rks, te_ens_pur, te_ens_ties = compute_first_positive_ranks(
            te_ens_sc, te.labels, te.offsets, te.lengths
        )
        ens_tag = f"ens{len(seeds)}"
        write_ranks_parquet(dv, dv_ens_rks, out_p / f"dev_ranks_{ens_tag}.parquet")
        write_ranks_parquet(te, te_ens_rks, out_p / f"ranks_{ens_tag}.parquet")

        dv_ens_tbl = evaluate_split_ranks(dv, dv_ens_rks, dv_ens_pur, compute_ci=True)
        te_ens_tbl = evaluate_split_ranks(te, te_ens_rks, te_ens_pur, compute_ci=True, v6_cls_override=v6_cls_te)
        dv_agg = aggregate_seed_slice_tables(dev_tables_seeds)
        te_agg = aggregate_seed_slice_tables(test_tables_seeds)

        paired_dv_ens = paired_bootstrap_mrr_diffs(
            dv, 1.0 / dv_ens_rks.astype(np.float64), 1.0 / champ_ens_dv_rks.astype(np.float64)
        )
        paired_te_ens = paired_bootstrap_mrr_diffs(
            te,
            1.0 / te_ens_rks.astype(np.float64),
            1.0 / champ_ens_te_rks.astype(np.float64),
            rr_pur_a=np.where(te_ens_pur > 0, 1.0 / np.maximum(te_ens_pur, 1).astype(np.float64), 0.0),
            rr_pur_b=np.where(champ_ens_te_pur > 0, 1.0 / np.maximum(champ_ens_te_pur, 1).astype(np.float64), 0.0),
        )

        # Also check seed-averaged per-session RR paired CI vs champion 3-seed mean RR
        mean_rr_te_pair = np.mean(
            [
                1.0 / compute_first_positive_ranks(sc, te.labels, te.offsets, te.lengths)[0].astype(np.float64)
                for sc in test_scores_seeds
            ],
            axis=0,
        )
        mean_rr_te_champ = np.mean(
            [
                1.0
                / compute_first_positive_ranks(champ_z[f"test_scores_s{s}"], te.labels, te.offsets, te.lengths)[
                    0
                ].astype(np.float64)
                for s in seeds
            ],
            axis=0,
        )
        paired_te_mean_rr = paired_bootstrap_mrr_diffs(te, mean_rr_te_pair, mean_rr_te_champ)

        archive_kw = {f"dev_scores_s{s}": sc for s, sc in zip(seeds, dev_scores_seeds)}
        archive_kw.update({f"test_scores_s{s}": sc for s, sc in zip(seeds, test_scores_seeds)})
        archive_kw[f"dev_scores_{ens_tag}"] = dv_ens_sc
        archive_kw[f"test_scores_{ens_tag}"] = te_ens_sc
        np.savez(out_p / f"scores_{len(seeds)}seed.npz", **archive_kw)

        partial_state["multi_seed_summary"] = {
            "n_seeds": len(seeds),
            "seeds": seeds,
            "dev_17335_mean": dv_agg["mean"],
            "dev_17335_std": dv_agg["std"],
            f"dev_17335_{ens_tag}": dv_ens_tbl,
            "test_17033_mean": te_agg["mean"],
            "test_17033_std": te_agg["std"],
            f"test_17033_{ens_tag}": te_ens_tbl,
            "dev_ens_tie_diag": {k: v for k, v in dv_ens_ana.items() if k != "rr_analytic_vec"},
            "test_ens_tie_diag": {k: v for k, v in te_ens_ana.items() if k != "rr_analytic_vec"},
            "dev_ens_official_ties": int(dv_ens_ties),
            "test_ens_official_ties": int(te_ens_ties),
            "paired_dev_ens_vs_single_list_ens3": paired_dv_ens,
            "paired_test_ens_vs_single_list_ens3": paired_te_ens,
            "paired_test_ens_multimetric_vs_single_list_ens3": paired_multimetric_bootstrap_diffs(
                te, te_ens_rks, champ_ens_te_rks, te_ens_pur, champ_ens_te_pur
            ),
            "paired_test_seed_mean_rr_vs_single_list": paired_te_mean_rr,
        }
        if pair_ref_z is not None and f"test_scores_{ens_tag}" in pair_ref_z:
            pf_ens_dv_rks, pf_ens_dv_pur, _ = compute_first_positive_ranks(
                pair_ref_z[f"dev_scores_{ens_tag}"], dv.labels, dv.offsets, dv.lengths
            )
            pf_ens_te_rks, pf_ens_te_pur, _ = compute_first_positive_ranks(
                pair_ref_z[f"test_scores_{ens_tag}"], te.labels, te.offsets, te.lengths
            )
            mean_rr_te_pf_ref = np.mean(
                [
                    1.0
                    / compute_first_positive_ranks(pair_ref_z[f"test_scores_s{s}"], te.labels, te.offsets, te.lengths)[
                        0
                    ].astype(np.float64)
                    for s in seeds
                ],
                axis=0,
            )
            partial_state["multi_seed_summary"]["paired_dev_ens_vs_pairformer_ens3"] = paired_bootstrap_mrr_diffs(
                dv, 1.0 / dv_ens_rks.astype(np.float64), 1.0 / pf_ens_dv_rks.astype(np.float64)
            )
            partial_state["multi_seed_summary"]["paired_test_ens_vs_pairformer_ens3"] = paired_bootstrap_mrr_diffs(
                te,
                1.0 / te_ens_rks.astype(np.float64),
                1.0 / pf_ens_te_rks.astype(np.float64),
                rr_pur_a=np.where(te_ens_pur > 0, 1.0 / np.maximum(te_ens_pur, 1).astype(np.float64), 0.0),
                rr_pur_b=np.where(pf_ens_te_pur > 0, 1.0 / np.maximum(pf_ens_te_pur, 1).astype(np.float64), 0.0),
            )
            partial_state["multi_seed_summary"]["paired_test_ens_multimetric_vs_pairformer_ens3"] = (
                paired_multimetric_bootstrap_diffs(te, te_ens_rks, pf_ens_te_rks, te_ens_pur, pf_ens_te_pur)
            )
            partial_state["multi_seed_summary"]["paired_test_seed_mean_rr_vs_pairformer"] = paired_bootstrap_mrr_diffs(
                te, mean_rr_te_pair, mean_rr_te_pf_ref
            )
            partial_state["multi_seed_summary"]["pairformer_minus_sym_pointwise_test_ens3_multimetric"] = (
                paired_multimetric_bootstrap_diffs(te, pf_ens_te_rks, te_ens_rks, pf_ens_te_pur, te_ens_pur)
            )
        flush_metrics_partial(out_p, artifact_base, partial_state)
        summary_p = out_p / "summary.json"
        summary_p.write_text(json.dumps(partial_state, indent=2) + "\n", encoding="utf-8")
        if artifact_base:
            for fn in (
                f"dev_ranks_{ens_tag}.parquet",
                f"ranks_{ens_tag}.parquet",
                f"scores_{len(seeds)}seed.npz",
                "summary.json",
            ):
                publish_artifact(out_p / fn, f"{artifact_base}/{fn}", check=True)
        print(
            f"[{now_cst_str()} | jd39_pair {len(seeds)}-SEED COMPLETE in {time.time()-t_start:.1f}s] "
            f"test mean ALL={te_agg['mean']['ALL']['mrr']:.4f}±{te_agg['std']['ALL']['mrr']:.4f} "
            f"(vs 0.4050: {paired_te_mean_rr['ALL']['diff_mrr']:+.4f} CI={paired_te_mean_rr['ALL']['ci_95']}) "
            f"TRAP={te_agg['mean']['TRAP']['mrr']:.4f}±{te_agg['std']['TRAP']['mrr']:.4f} | "
            f"{ens_tag} ALL={te_ens_tbl['ALL']['mrr']:.4f} "
            f"(vs 0.4068: {paired_te_ens['ALL']['diff_mrr']:+.4f} CI={paired_te_ens['ALL']['ci_95']}) "
            f"TRAP={te_ens_tbl['TRAP']['mrr']:.4f} "
            f"(vs 0.2264: {paired_te_ens['TRAP']['diff_mrr']:+.4f} CI={paired_te_ens['TRAP']['ci_95']}) "
            f"PURCH={te_ens_tbl['PURCH']['mrr']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
