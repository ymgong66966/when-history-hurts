#!/usr/bin/env python3
"""`HyperSlate`: uncapped O(M.K) full-slate routing, entity hyperedges, and the 237-config MMR grid.
  Step 0: Top-10 Redundancy Diagnostic on P1_toprank dev5000_log_probs.npy -> redundancy_diag.json
  Arm R1: Multi-Cutoff Metric Objective (ESMM + ApproxNDCG@10 + SmoothRecall@5/10/20 + Multi-Cutoff LambdaRank)
  Arm R2: Full-Slate Uncapped Hypergraph O(M*K) (K=12 ISAB Sub-Intent Prototypes + Brand/Seller/Cat3 Entity Hyperedges) + R1
  Arm R3: Epistemic Cold-Item Confidence Gate (log(1+item_imp)) + Conditional Submodular Top-10 Slate Decoder + R2
Strictly locked dev5000 ONLY; <TRAIN_CUT (1,546,477) & <T causal; ZERO product_key; float32 exact analytical tie-breaking.
"""
from __future__ import annotations

import argparse, collections, datetime, json, math, subprocess, sys, time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F


from whh.models.components.listwise_core import (
    TRAIN_CUT, assert_permitted_parquet_columns, assert_strict_train_cut_w2v_manifest,
    format_cst_eta, publish_artifact, verify_artifact_nonempty,
)
from whh.models.components.listwise_core.collator import V12ChampionGPUCollator
from whh.models.components.listwise_core.data import CleanCatalogBanks, CleanCSRSplit, CleanNormStats, load_clean_shared_cache
from whh.models.components.listwise_core.evaluation import (
    make_unbiased_macro_batches, pack_sorted_indices_capped, precompute_v99t_teacher_on_train,
    set_global_seed, verify_global_softmax_outputs,
)
from whh.models.components.listwise_core.loss import compute_v12_moe_loss
from whh.models.components.listwise_core.metrics import ALL_SLICES, cgroup_mem_gb, paired_user_bootstrap_ci
from whh.models.components.listwise_core.models import masked_argmax_2d, masked_max_2d, masked_mean_2d, masked_mean_3d, masked_min_2d, safe_masked_attention
from whh.models.esmm import (
    build_esmm_optimizer, build_exact_causal_labels, compute_click650k_esmm_loss,
    compute_purchase_esmm_aux_loss, load_click_650k_and_extend_banks, slice_batch_labels,
)
from whh.models.pairformer import (
    PairformerGPUCollator, V14PairformerModel, compute_top_rank_surrogate_loss, load_catalog_relations_and_specs,
)
from whh import config as whh_config

EXT_SLICES: tuple[str, ...] = tuple(ALL_SLICES) + ("LONG_GT30", "ULTRA_GT64", "BP_TAIL_GT64")


def evaluate_dev5000_pareto(
    dev_split: CleanCSRSplit, flat_scores: np.ndarray, compute_ci: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Float32 exact analytical uniform tie-breaking over full Pareto metric suite + LONG_GT30/ULTRA_GT64/BP_TAIL_GT64."""
    sc_all = np.asarray(flat_scores, dtype=np.float32)
    assert sc_all.dtype == np.float32 and np.all(np.isfinite(sc_all))
    ptr, gold = dev_split.cand_indptr, dev_split.gold_idx
    n_sess = len(dev_split)
    assert n_sess == 5000
    records: list[dict[str, Any]] = []
    n_tied = 0
    for i in range(n_sess):
        cs, ce = int(ptr[i]), int(ptr[i + 1])
        cl = ce - cs
        seg = sc_all[cs:ce].astype(np.float64)
        g = int(gold[i])
        bp_seg = np.asarray(dev_split.cand_bp[cs:ce], dtype=np.float32)
        bp_rk = 1 + int(np.sum(bp_seg > bp_seg[g]))
        gs = float(seg[g])
        gt = int(np.sum(seg > gs))
        ties = int(np.sum(seg == gs))
        if ties > 1:
            n_tied += 1
        tr = np.arange(gt + 1, gt + ties + 1, dtype=np.float64)
        records.append({
            "session_id": int(dev_split.session_ids[i]), "user_key": str(dev_split.user_keys[i]),
            "cls": str(dev_split.cls_list[i]), "trap": bool(dev_split.trap[i]), "slate_len": cl, "bp_rk": bp_rk,
            "fpr": 1 + gt, "ties": ties, "rr": float(np.mean(1.0 / tr)), "rr_fpr": 1.0 / float(1 + gt),
            "ndcg5": float(np.mean(np.where(tr <= 5, 1.0 / np.log2(tr + 1.0), 0.0))),
            "ndcg10": float(np.mean(np.where(tr <= 10, 1.0 / np.log2(tr + 1.0), 0.0))),
            "ndcg20": float(np.mean(np.where(tr <= 20, 1.0 / np.log2(tr + 1.0), 0.0))),
            "r1": float(np.mean(tr <= 1)), "r3": float(np.mean(tr <= 3)), "r5": float(np.mean(tr <= 5)),
            "r10": float(np.mean(tr <= 10)), "r20": float(np.mean(tr <= 20)),
            "mp_rr": 1.0 / float(dev_split.mp_rk[i]), "pb_rr": 1.0 / float(dev_split.pb_rk[i]),
        })
    tie_rate = float(n_tied) / float(n_sess)
    assert tie_rate < 0.01, f"Tie-rate gate violation: {tie_rate:.4f} >= 0.01"

    slices: dict[str, Any] = {}
    for sn in EXT_SLICES:
        if sn == "ALL":
            ps = records
        elif sn == "TRAP":
            ps = [r for r in records if r["trap"]]
        elif sn == "LONG_GT30":
            ps = [r for r in records if r["slate_len"] > 30]
        elif sn == "ULTRA_GT64":
            ps = [r for r in records if r["slate_len"] > 64]
        elif sn == "BP_TAIL_GT64":
            ps = [r for r in records if r["bp_rk"] > 64]
        else:
            ps = [r for r in records if r["cls"] == sn]
        if not ps:
            continue
        row: dict[str, Any] = {
            "n": len(ps),
            "mrr": round(float(np.mean([r["rr"] for r in ps])), 4),
            "mrr_exact": round(float(np.mean([r["rr"] for r in ps])), 6),
            "ndcg5": round(float(np.mean([r["ndcg5"] for r in ps])), 4),
            "ndcg5_exact": round(float(np.mean([r["ndcg5"] for r in ps])), 6),
            "ndcg10": round(float(np.mean([r["ndcg10"] for r in ps])), 4),
            "ndcg10_exact": round(float(np.mean([r["ndcg10"] for r in ps])), 6),
            "ndcg20": round(float(np.mean([r["ndcg20"] for r in ps])), 4),
            "r1": round(float(np.mean([r["r1"] for r in ps])), 4),
            "r3": round(float(np.mean([r["r3"] for r in ps])), 4),
            "r5": round(float(np.mean([r["r5"] for r in ps])), 4),
            "r10": round(float(np.mean([r["r10"] for r in ps])), 4),
            "r10_exact": round(float(np.mean([r["r10"] for r in ps])), 6),
            "r20": round(float(np.mean([r["r20"] for r in ps])), 4),
            "r20_exact": round(float(np.mean([r["r20"] for r in ps])), 6),
            "mem_pop_mrr": round(float(np.mean([r["mp_rr"] for r in ps])), 4),
            "pop_bm25_mrr": round(float(np.mean([r["pb_rr"] for r in ps])), 4),
        }
        row["vs_mem_pop"] = round(row["mrr"] - row["mem_pop_mrr"], 4)
        if compute_ci:
            row["mrr_ci"] = paired_user_bootstrap_ci([(r["user_key"], r["rr"]) for r in ps])
        slices[sn] = row
    assert abs(slices["ALL"]["mem_pop_mrr"] - 0.3424) < 1e-4 and abs(slices["ALL"]["pop_bm25_mrr"] - 0.3197) < 1e-4
    return slices, records, {"tie_rate": round(tie_rate, 6), "n_tied_gold": n_tied}


def run_step0_redundancy_diag(
    dev_split: CleanCSRSplit, item_qwen_mrl: np.ndarray, cat_rel: dict[str, np.ndarray],
    p1_s0_lp_path: str, p1_ens_lp_path: str, out_json: Path, artifact_out_dir: str,
) -> dict[str, Any]:
    """Step 0: Measures Top-10 near-duplicate crowding on P1_toprank dev5000_log_probs.npy while gold sits at 11..30."""
    t0 = time.time()
    n_mrl = int(item_qwen_mrl.shape[0])
    cat3_a, seller_a, brand_a = cat_rel["cat3"], cat_rel["seller"], cat_rel["brand"]
    ptr, gold = dev_split.cand_indptr, dev_split.gold_idx

    def _analyze_scores(flat_lp: np.ndarray) -> dict[str, Any]:
        sl, recs, td = evaluate_dev5000_pareto(dev_split, flat_lp, compute_ci=False)
        cohorts: dict[str, list[dict[str, float]]] = collections.defaultdict(list)
        bp_gt64_all = bp_gt64_long30 = 0
        for i in range(len(dev_split)):
            cs, ce = int(ptr[i]), int(ptr[i + 1])
            cl = ce - cs
            g = int(gold[i])
            bp_seg = np.asarray(dev_split.cand_bp[cs:ce], dtype=np.float32)
            bp_rk = 1 + int(np.sum(bp_seg > bp_seg[g]))
            if bp_rk > 64:
                bp_gt64_all += 1
                if cl > 30:
                    bp_gt64_long30 += 1
            if cl < 10:
                continue
            seg = flat_lp[cs:ce].astype(np.float64)
            ord_idx = np.argsort(-seg, kind="mergesort")
            top10 = ord_idx[:10]
            lids10 = dev_split.cand_local_item[cs + top10]
            in_m = (lids10 > 0) & (lids10 < n_mrl)
            vecs = np.asarray(item_qwen_mrl[np.where(in_m, lids10, 0)], dtype=np.float32)
            nrm = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = np.where((nrm > 1e-6) & in_m[:, None], vecs / np.maximum(nrm, 1e-6), 0.0)
            cos_m = vecs @ vecs.T
            sl10, c3_10, br10 = seller_a[lids10], cat3_a[lids10], brand_a[lids10]
            old10 = ((dev_split.cand_x37[cs + top10, 0] > 0.5) | (dev_split.cand_x37[cs + top10, 1] > 0.5))

            dup_cos = dup_sel = dup_c3 = dup_br = dup_any = dup_cos_or_sel = 0
            for k in range(1, 10):
                c_hit = bool(np.any(cos_m[k, :k] > 0.85))
                s_hit = bool(sl10[k] > 0 and np.any(sl10[:k] == sl10[k]))
                c3_hit = bool(c3_10[k] > 0 and np.any(c3_10[:k] == c3_10[k]))
                b_hit = bool(br10[k] > 0 and np.any(br10[:k] == br10[k]))
                dup_cos += int(c_hit); dup_sel += int(s_hit); dup_c3 += int(c3_hit); dup_br += int(b_hit)
                dup_cos_or_sel += int(c_hit or s_hit)
                dup_any += int(c_hit or s_hit or c3_hit)

            g_lid = int(dev_split.cand_local_item[cs + g])
            g_vec = np.asarray(item_qwen_mrl[g_lid], dtype=np.float32) if (0 < g_lid < n_mrl) else np.zeros(256, np.float32)
            gn = float(np.linalg.norm(g_vec))
            g_vec = (g_vec / gn) if gn > 1e-6 else np.zeros(256, np.float32)
            g_max_cos_top10 = float(np.max(vecs @ g_vec))
            g_diff_sel = float(seller_a[g_lid] == 0 or not np.any(sl10 == seller_a[g_lid]))
            rk_g = int(recs[i]["fpr"])
            row_d = {
                "dup_slots_cos85": float(dup_cos), "dup_slots_same_seller": float(dup_sel),
                "dup_slots_same_cat3": float(dup_c3), "dup_slots_same_brand": float(dup_br),
                "dup_slots_cos85_or_seller": float(dup_cos_or_sel), "dup_slots_any": float(dup_any),
                "has_dup_cos85": float(dup_cos >= 1), "has_dup_seller": float(dup_sel >= 1),
                "has_dup_cos85_or_seller": float(dup_cos_or_sel >= 1), "has_ge3_dup_any": float(dup_any >= 3),
                "old_slots_in_top10": float(old10.sum()),
                "gold_uncovered_cos85": float(g_max_cos_top10 <= 0.85), "gold_new_seller_vs_top10": g_diff_sel,
            }
            cohorts["all_ge10"].append(row_d)
            if cl > 30:
                cohorts["long_gt30"].append(row_d)
            if 11 <= rk_g <= 30:
                cohorts["gold_rank_11_30_all"].append(row_d)
                if cl > 30:
                    cohorts["gold_rank_11_30_long_gt30"].append(row_d)
            if recs[i]["trap"] and rk_g > 1:
                cohorts["trap_missed_r1"].append(row_d)

        summ = {
            k: {"n": len(v), **{mk: round(float(np.mean([x[mk] for x in v])), 4) for mk in v[0]}}
            for k, v in cohorts.items() if v
        }
        return {"pareto_slices": sl, "tie_diag": td, "gold_bp_rank_gt64": {"all": bp_gt64_all, "long_gt30": bp_gt64_long30}, "redundancy_cohorts": summ}

    diag: dict[str, Any] = {"experiment": "rl_v14_beyond_pairwise_step0_diag", "eval_split": "dev5000_only", "product_key_used": False}
    if Path(p1_s0_lp_path).exists():
        diag["P1_toprank_seed0"] = _analyze_scores(np.load(p1_s0_lp_path).astype(np.float32))
    if Path(p1_ens_lp_path).exists():
        diag["P1_toprank_3seed_logit_ens"] = _analyze_scores(np.load(p1_ens_lp_path).astype(np.float32))
    diag["elapsed_sec"] = round(time.time() - t0, 2)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(out_json, f"{artifact_out_dir.rstrip('/')}/redundancy_diag.json", check=True)
    return diag


def build_causal_item_log_imp(
    sessions_parquet_path: str | Path, train_split: CleanCSRSplit, click_split: CleanCSRSplit, dev_split: CleanCSRSplit, n_items: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal <T (for train/click) and <TRAIN_CUT (for dev5000) rate-calibrated log(1 + item_imp)."""
    cols = assert_permitted_parquet_columns(sessions_parquet_path, ["session_id", "time_index", "part"])
    tr_map = {int(s): i for i, s in enumerate(train_split.session_ids.tolist())}
    ck_map = {int(s): i for i, s in enumerate(click_split.session_ids.tolist())}
    tr_ti = np.zeros(len(train_split), dtype=np.int64)
    ck_ti = np.zeros(len(click_split), dtype=np.int64)
    pf = pq.ParquetFile(str(sessions_parquet_path))
    for rb in pf.iter_batches(batch_size=500_000, columns=cols):
        for s_r, t_r, p_r in zip(rb.column("session_id").to_pylist(), rb.column("time_index").to_pylist(), rb.column("part").to_pylist()):
            ti = int(t_r)
            if p_r != "train" or ti >= TRAIN_CUT:
                continue
            si = int(s_r)
            if si in tr_map:
                tr_ti[tr_map[si]] = ti
            elif si in ck_map:
                ck_ti[ck_map[si]] = ti

    n_tr, n_ck = len(train_split), len(click_split)
    n_tot = n_tr + n_ck
    all_ti = np.concatenate([tr_ti, ck_ti])
    order = np.argsort(all_ti, kind="mergesort")
    imp_cnt = np.zeros(n_items, dtype=np.int32)
    tr_limp = np.zeros(int(train_split.cand_indptr[-1]), dtype=np.float16)
    ck_limp = np.zeros(int(click_split.cand_indptr[-1]), dtype=np.float16)

    cuts = sorted(set([int(n_tot * f) for f in (0.002, 0.005, 0.01, 0.02)] + [int(n_tot * b / 64) for b in range(1, 65)]))
    prev = 0
    for nxt in cuts:
        if nxt <= prev:
            continue
        chunk = order[prev:nxt]
        scale = float(n_tot) / float(max(prev, 2500))
        tr_rows = chunk[chunk < n_tr]
        ck_rows = chunk[chunk >= n_tr] - n_tr
        for r in tr_rows.tolist():
            cs, ce = int(train_split.cand_indptr[r]), int(train_split.cand_indptr[r + 1])
            tr_limp[cs:ce] = np.log1p(imp_cnt[train_split.cand_local_item[cs:ce]].astype(np.float32) * scale).astype(np.float16)
        for r in ck_rows.tolist():
            cs, ce = int(click_split.cand_indptr[r]), int(click_split.cand_indptr[r + 1])
            ck_limp[cs:ce] = np.log1p(imp_cnt[click_split.cand_local_item[cs:ce]].astype(np.float32) * scale).astype(np.float16)
        for r in tr_rows.tolist():
            cs, ce = int(train_split.cand_indptr[r]), int(train_split.cand_indptr[r + 1])
            np.add.at(imp_cnt, train_split.cand_local_item[cs:ce], 1)
        for r in ck_rows.tolist():
            cs, ce = int(click_split.cand_indptr[r]), int(click_split.cand_indptr[r + 1])
            np.add.at(imp_cnt, click_split.cand_local_item[cs:ce], 1)
        prev = nxt
    dv_limp = np.log1p(imp_cnt[dev_split.cand_local_item].astype(np.float32)).astype(np.float16)
    return tr_limp, ck_limp, dv_limp


class BeyondPairwiseCollator:
    def __init__(self, pair_col: PairformerGPUCollator, log_imp: np.ndarray) -> None:
        self.pair_col = pair_col
        self.log_imp = log_imp
        self.dev = pair_col.dev

    def collate(self, split: CleanCSRSplit, indices: np.ndarray) -> dict[str, torch.Tensor]:
        out = self.pair_col.collate(split, indices)
        bsz, max_c = out["cand_valid"].shape
        imp_np = np.zeros((bsz, max_c), dtype=np.float32)
        for b, r in enumerate(indices.tolist()):
            cs, ce = int(split.cand_indptr[r]), int(split.cand_indptr[r + 1])
            imp_np[b, : ce - cs] = self.log_imp[cs:ce]
        out["cand_log_imp"] = torch.from_numpy(imp_np).to(self.dev) * out["cand_valid"].float()
        return out


class FullSlateHypergraphLayer(nn.Module):
    """O(M*K) Uncapped Full-Slate Hypergraph: K=12 ISAB Sub-Intent Prototypes + Brand/Seller/Cat3 Entity Hyperedges."""

    def __init__(self, d_model: int, gate_ctx_dim: int, n_proto: int = 12, d_hg: int = 128) -> None:
        super().__init__()
        self.n_proto, self.d_hg = n_proto, d_hg
        self.qwen_proj = nn.Sequential(nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU())
        self.node_in = nn.Sequential(nn.LayerNorm(d_model + 64 + 5), nn.Linear(d_model + 64 + 5, d_hg), nn.GELU())
        self.proto_seeds = nn.Parameter(torch.randn(n_proto, d_hg) * 0.25)
        nn.init.orthogonal_(self.proto_seeds)
        self.proto_ctx = nn.Linear(gate_ctx_dim, d_hg)
        self.proto_norm = nn.LayerNorm(d_hg)
        self.gather_q = nn.Linear(d_hg, d_hg)
        self.gather_kv = nn.Linear(d_hg, 2 * d_hg)
        self.proto_self = nn.TransformerEncoderLayer(d_model=d_hg, nhead=4, dim_feedforward=256, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.bcast_q = nn.Linear(d_hg, d_hg)
        self.bcast_kv = nn.Linear(d_hg, 2 * d_hg)
        self.assign_q = nn.Linear(d_hg, 32)
        self.assign_k = nn.Linear(d_hg, 32)
        self.ent_val_proj = nn.Sequential(nn.Linear(d_hg, 24), nn.LayerNorm(24), nn.GELU())
        fuse_dim = d_hg + 23 + 72
        self.out_h = nn.Sequential(nn.LayerNorm(fuse_dim), nn.Linear(fuse_dim, d_hg), nn.GELU(), nn.Linear(d_hg, d_model))
        self.out_logits = nn.Sequential(nn.LayerNorm(fuse_dim), nn.Linear(fuse_dim, 64), nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.out_h[-1].weight); nn.init.zeros_(self.out_h[-1].bias)
        nn.init.zeros_(self.out_logits[-1].weight); nn.init.zeros_(self.out_logits[-1].bias)

    def _entity_hyperedge_stats(self, z24: torch.Tensor, prior_s: torch.Tensor, batch: dict[str, torch.Tensor], cand_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, max_c, _ = z24.shape
        dev = z24.device
        ent3 = torch.stack([batch["cand_brand_id"], batch["cand_seller_id"], batch["cand_cat3_id"]], dim=0).to(torch.int64)
        has_e = cand_valid.unsqueeze(0) & (ent3 > 0)
        t_id = torch.arange(3, device=dev, dtype=torch.int64).view(3, 1, 1)
        b_id = torch.arange(bsz, device=dev, dtype=torch.int64).view(1, bsz, 1)
        keys = ((t_id << 48) | (b_id << 32) | (ent3 & 0xFFFFFFFF)).reshape(-1)
        uk, inv = torch.unique(keys, return_inverse=True)
        g_tot = uk.shape[0]
        he_f = has_e.reshape(-1).float()
        q_rep = prior_s.unsqueeze(0).expand(3, -1, -1).reshape(-1)
        z_rep = z24.unsqueeze(0).expand(3, -1, -1, -1).reshape(-1, 24)

        cnt_g = torch.zeros(g_tot, device=dev, dtype=torch.float32).scatter_add_(0, inv, he_f)
        sum_q_g = torch.zeros(g_tot, device=dev, dtype=torch.float32).scatter_add_(0, inv, q_rep * he_f)
        max_q_g = torch.full((g_tot,), -1e9, device=dev, dtype=torch.float32).scatter_reduce_(0, inv, torch.where(has_e.reshape(-1), q_rep, torch.full_like(q_rep, -1e9)), reduce="amax", include_self=True)
        sum_z_g = torch.zeros((g_tot, 24), device=dev, dtype=torch.float32).scatter_add_(0, inv.unsqueeze(1).expand(-1, 24), z_rep * he_f.unsqueeze(1))

        p1 = torch.argsort(torch.where(has_e.reshape(-1), q_rep.detach(), torch.full_like(q_rep, -1e9)), descending=True)
        p2 = torch.argsort(inv[p1], stable=True)
        perm = p1[p2]
        inv_s = inv[perm]
        st = torch.ones_like(inv_s, dtype=torch.bool)
        st[1:] = inv_s[1:] != inv_s[:-1]
        ar = torch.arange(inv_s.numel(), device=dev)
        gs = torch.cummax(torch.where(st, ar, torch.zeros_like(ar)), dim=0).values
        rk_flat = torch.empty_like(q_rep)
        rk_flat.scatter_(0, perm, (ar - gs).float())

        he_3 = has_e.float()
        c_sz = torch.where(has_e, cnt_g[inv].view(3, bsz, max_c), torch.ones((3, bsz, max_c), device=dev))
        m_q = (sum_q_g[inv] / cnt_g[inv].clamp(min=1.0)).view(3, bsz, max_c)
        mx_q = torch.where(has_e, max_q_g[inv].view(3, bsz, max_c), prior_s.unsqueeze(0))
        rk_e = rk_flat.view(3, bsz, max_c) * he_3
        sl_m = masked_mean_2d(prior_s, cand_valid).view(1, bsz, 1)
        sl_n = cand_valid.float().sum(dim=1).clamp(min=1.0).view(1, bsz, 1)

        s6 = torch.stack([
            ((rk_e < 0.5) & has_e).float(),
            torch.log1p(rk_e) * he_3,
            (1.0 / (1.0 + rk_e)) * he_3,
            torch.log1p((c_sz - 1.0).clamp(min=0.0)) * he_3,
            ((c_sz / sl_n) * he_3),
            torch.clamp(prior_s.unsqueeze(0) - mx_q, -6.0, 0.0) * he_3,
            torch.clamp(mx_q - sl_m, -5.0, 5.0) * he_3,
        ], dim=-1)  # [3, B, M, 7]
        s21 = s6.permute(1, 2, 0, 3).reshape(bsz, max_c, 21)
        mz = (sum_z_g[inv] / cnt_g[inv].clamp(min=1.0).unsqueeze(1)).view(3, bsz, max_c, 24)
        z_diff = ((z24.unsqueeze(0) - mz) * he_3.unsqueeze(-1)).permute(1, 2, 0, 3).reshape(bsz, max_c, 72)
        return s21, z_diff

    def forward(self, h_in: torch.Tensor, prior_s: torch.Tensor, gate_seq_ctx: torch.Tensor, batch: dict[str, torch.Tensor], cand_valid: torch.Tensor, is_old: torch.Tensor, s_qc_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, max_c, _ = h_in.shape
        cv_f = cand_valid.unsqueeze(-1).float()
        qw = self.qwen_proj(batch["cand_qwen_u"].float()) * cv_f
        sc5 = torch.stack([
            batch["cand_bp"].float(), batch["cand_raw_dense7"][..., 1].float(),
            batch["cand_raw_w2v8"][..., 1].float(), s_qc_c, is_old.float(),
        ], dim=-1) * cv_f
        x = self.node_in(torch.cat([h_in, qw, sc5], dim=-1)) * cv_f

        p0 = self.proto_norm(self.proto_seeds.unsqueeze(0) + self.proto_ctx(gate_seq_ctx).unsqueeze(1))
        q_g = self.gather_q(p0).view(bsz, self.n_proto, 4, self.d_hg // 4).transpose(1, 2)
        k_g, v_g = self.gather_kv(x).chunk(2, dim=-1)
        k_g = k_g.view(bsz, max_c, 4, self.d_hg // 4).transpose(1, 2)
        v_g = v_g.view(bsz, max_c, 4, self.d_hg // 4).transpose(1, 2)
        m_pad = torch.where(cand_valid[:, None, None, :], 0.0, -1e9).to(q_g.dtype)
        p1 = p0 + F.scaled_dot_product_attention(q_g, k_g, v_g, attn_mask=m_pad).transpose(1, 2).reshape(bsz, self.n_proto, self.d_hg)
        p2 = self.proto_self(p1)

        q_b = self.bcast_q(x).view(bsz, max_c, 4, self.d_hg // 4).transpose(1, 2)
        k_b, v_b = self.bcast_kv(p2).chunk(2, dim=-1)
        k_b = k_b.view(bsz, self.n_proto, 4, self.d_hg // 4).transpose(1, 2)
        v_b = v_b.view(bsz, self.n_proto, 4, self.d_hg // 4).transpose(1, 2)
        h_isab = F.scaled_dot_product_attention(q_b, k_b, v_b).transpose(1, 2).reshape(bsz, max_c, self.d_hg) * cv_f

        w_mk = F.softmax(torch.bmm(self.assign_q(x), self.assign_k(p2).transpose(1, 2)) / math.sqrt(32.0), dim=-1) * cv_f
        mass_k = w_mk.sum(dim=1)
        lse_in = torch.where(cand_valid.unsqueeze(-1), (prior_s.detach().unsqueeze(-1) + torch.log(w_mk.clamp(min=1e-5))) / 0.5, torch.full_like(w_mk, -1e9))
        smax_k = 0.5 * torch.logsumexp(lse_in, dim=1)
        sub_crowd = torch.log1p((w_mk * mass_k.unsqueeze(1)).sum(dim=-1))
        sub_dom = torch.clamp(prior_s.detach() - (w_mk * smax_k.unsqueeze(1)).sum(dim=-1), -6.0, 6.0)

        s21, z_diff = self._entity_hyperedge_stats(self.ent_val_proj(x) * cv_f, prior_s.detach(), batch, cand_valid)
        s_all = F.dropout(torch.cat([h_isab + 0.5 * x, s21, torch.stack([sub_crowd, sub_dom], dim=-1), z_diff], dim=-1), p=0.30, training=self.training) * cv_f
        lg2 = 0.22 * torch.tanh(self.out_logits(s_all)) * cv_f
        return 0.20 * torch.tanh(self.out_h(s_all)) * cv_f, lg2[..., 0], lg2[..., 1]


class V14BeyondPairwiseModel(V14PairformerModel):
    """Extends P1_toprank with Learned Top-128 Pairformer (R2a), Zero-Init Pre-Pairformer Full-Slate Hypergraph (R2b), & R1/R2/R3."""

    def __init__(self, arm_mode: str = "R1", pair_cap: int | None = None) -> None:
        assert arm_mode in ("R1", "R2", "R3", "R2a", "R2b"), f"Unknown arm_mode={arm_mode}"
        super().__init__(arm_mode="P1_toprank")
        self.beyond_arm = arm_mode
        self.use_learned_top = arm_mode in ("R2a", "R2b")
        self.use_pre_hg = arm_mode == "R2b"
        self.use_hg = arm_mode in ("R2", "R3", "R2b")
        self.use_r3 = arm_mode == "R3"
        if pair_cap is not None:
            self.PAIR_CAP = int(pair_cap)
        elif self.use_learned_top:
            self.PAIR_CAP = 128

        d = self.cfg.d_model
        if self.use_learned_top:
            self.coarse_mlp = nn.Sequential(nn.LayerNorm(d + 7), nn.Linear(d + 7, 64), nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.coarse_mlp[-1].weight)
            nn.init.zeros_(self.coarse_mlp[-1].bias)
        if self.use_hg:
            self.hg_layer = FullSlateHypergraphLayer(d_model=d, gate_ctx_dim=64, n_proto=12, d_hg=128)
        if self.use_r3:
            self.ep_slope = nn.Parameter(torch.tensor(0.85))
            self.ep_mid = nn.Parameter(torch.tensor(2.30))
            self.ep_bp_scale = nn.Parameter(torch.tensor(0.0))
            self.ep_gate_mlp = nn.Sequential(nn.LayerNorm(6), nn.Linear(6, 24), nn.GELU(), nn.Linear(24, 1))
            self.cold_sem_mlp = nn.Sequential(nn.LayerNorm(6), nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 2))
            nn.init.zeros_(self.ep_gate_mlp[-1].weight); nn.init.zeros_(self.ep_gate_mlp[-1].bias)
            nn.init.zeros_(self.cold_sem_mlp[-1].weight); nn.init.zeros_(self.cold_sem_mlp[-1].bias)

            self.dec_tok_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32), nn.GELU())
            self.cond_mlp = nn.Sequential(nn.LayerNorm(14), nn.Linear(14, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.cond_mlp[-1].weight)
            nn.init.zeros_(self.cond_mlp[-1].bias)

    def _compute_pair_tensors_scored(
        self, batch: dict[str, torch.Tensor], cand_valid: torch.Tensor, is_old: torch.Tensor, sel_score: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, max_c = cand_valid.shape
        dev = cand_valid.device
        m = min(max_c, self.PAIR_CAP)
        if max_c <= self.PAIR_CAP:
            top_idx = torch.arange(max_c, device=dev).unsqueeze(0).expand(bsz, -1)
        else:
            sc_src = sel_score.detach().float() if sel_score is not None else batch["cand_bp"].float()
            sc_masked = torch.where(cand_valid, sc_src, torch.full_like(sc_src, -1e9))
            top_idx = torch.topk(sc_masked, k=m, dim=1, sorted=True).indices

        def _g1(t: torch.Tensor) -> torch.Tensor:
            return t if max_c <= self.PAIR_CAP else t.gather(1, top_idx)

        v_top = _g1(cand_valid)
        pair_v = v_top.unsqueeze(2) & v_top.unsqueeze(1)
        qu = batch["cand_qwen_u"].float() if max_c <= self.PAIR_CAP else batch["cand_qwen_u"].float().gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 256))
        cos_qwen = torch.bmm(qu, qu.transpose(1, 2))
        br, sl, c3, c2 = _g1(batch["cand_brand_id"]), _g1(batch["cand_seller_id"]), _g1(batch["cand_cat3_id"]), _g1(batch["cand_cat2_id"])
        same_br = ((br.unsqueeze(2) == br.unsqueeze(1)) & (br.unsqueeze(2) > 0)).float()
        same_sl = ((sl.unsqueeze(2) == sl.unsqueeze(1)) & (sl.unsqueeze(2) > 0)).float()
        same_c3 = ((c3.unsqueeze(2) == c3.unsqueeze(1)) & (c3.unsqueeze(2) > 0)).float()
        same_c2 = ((c2.unsqueeze(2) == c2.unsqueeze(1)) & (c2.unsqueeze(2) > 0)).float()
        has_j = batch.get("has_jina", torch.zeros(bsz, device=dev)).float().view(bsz, 1, 1)
        if "cand_raw_jina8" in batch:
            jz = _g1(batch["cand_raw_jina8"][..., 1].float())
            d_jina = has_j * torch.clamp((jz.unsqueeze(2) - jz.unsqueeze(1)) / 2.0, -3.0, 3.0)
        else:
            d_jina = torch.zeros_like(cos_qwen)
        qz = _g1(batch["cand_raw_dense7"][..., 1].float())
        d_qwen = torch.clamp((qz.unsqueeze(2) - qz.unsqueeze(1)) / 2.0, -3.0, 3.0)
        bp = _g1(batch["cand_bp"].float())
        d_bp = torch.clamp((bp.unsqueeze(2) - bp.unsqueeze(1)) / 2.5, -3.0, 3.0)
        old_f = _g1(is_old.float())
        same_old = (old_f.unsqueeze(2) == old_f.unsqueeze(1)).float()
        old_vs_new = old_f.unsqueeze(2) - old_f.unsqueeze(1)
        eye = torch.eye(m, device=dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
        p_feats = torch.stack([cos_qwen, same_br, same_sl, same_c3, same_c2, d_jina, d_qwen, d_bp, same_old, old_vs_new, eye], dim=-1) * pair_v.unsqueeze(-1).float()
        bias_24 = (torch.tanh(self.pair_bias_mlp(p_feats) / 3.0) * 3.0 * pair_v.unsqueeze(-1).float()).permute(0, 3, 1, 2).contiguous()
        return p_feats, bias_24, top_idx, pair_v

    def _forward_shared_pairformer_trunk(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        if not self.use_learned_top:
            st = super()._forward_shared_pairformer_trunk(batch)
            if self.use_hg:
                cand_valid = st["cand_valid"]
                prior_s = (
                    self.alpha_clk_base * batch["cand_bp"].float()
                    + self.alpha_clk_dense * batch["cand_raw_dense7"][..., 1].float()
                    + self.alpha_clk_w2v * batch["cand_raw_w2v8"][..., 1].float()
                    + self.alpha_clk_bi * st["s_qc_centered"]
                ).detach()
                h_hg_in = 0.20 * st["h_ctx_shared"] + 0.80 * st["h_ctx_shared"].detach()
                _, d_clk, d_cvr = self.hg_layer(
                    h_hg_in, prior_s, st["gate_seq_ctx"].detach(), batch, cand_valid, st["is_old"], st["s_qc_centered"].detach()
                )
                st["hg_clk_delta"] = d_clk
                st["hg_cvr_delta"] = d_cvr
            return st

        b = self.base
        cand_valid = batch["cand_valid"].bool()
        cand_valid_f = cand_valid.unsqueeze(-1).float()
        raw_x37 = batch["cand_raw_x37"].float()
        bsz, max_c = cand_valid.shape
        dev = cand_valid.device
        is_old = cand_valid & ((raw_x37[..., 0] > 0.5) | (raw_x37[..., 1] > 0.5))
        is_new = cand_valid & (~is_old)
        is_mixed = is_old.any(dim=1) & is_new.any(dim=1)

        hist_valid = batch["hist_valid"].bool()
        hist_type, hist_rec, hist_lens = batch["hist_type_id"], batch["hist_recency"].float(), batch["hist_lengths"]
        seq_len = hist_valid.shape[1]
        is_hist_item = hist_valid & (hist_type != 3)
        is_hist_buy = hist_valid & (hist_type == 2)

        u_c_w = F.normalize(b.cand_w2v_proj(batch["cand_w2v"].float()), p=2, dim=-1, eps=1e-6) * cand_valid_f
        pool_w = F.normalize(masked_mean_3d(u_c_w, cand_valid), p=2, dim=-1, eps=1e-6)
        u_q_w = F.normalize(b.query_w2v_proj(torch.cat([batch["query_w2v"].float(), pool_w], dim=-1)), p=2, dim=-1, eps=1e-6)
        mod_cos = (u_c_w * u_q_w.unsqueeze(1)).sum(dim=-1)
        u_c = F.normalize(b.cand_fuse(u_c_w), p=2, dim=-1, eps=1e-6) * cand_valid_f
        u_q = F.normalize(b.query_fuse(u_q_w), p=2, dim=-1, eps=1e-6)
        u_pool = F.normalize(masked_mean_3d(u_c, cand_valid), p=2, dim=-1, eps=1e-6)

        pos_idx = torch.arange(seq_len, device=dev, dtype=torch.float32).unsqueeze(0)
        denom_l = hist_lens.clamp(min=1).float().unsqueeze(1)
        rel_age = ((denom_l - 1.0 - pos_idx) / denom_l).clamp(0.0, 1.0)
        is_buy_f, is_item_f = is_hist_buy.float(), is_hist_item.float()
        rec_emb = b.recency_mlp(torch.stack([hist_rec, rel_age, is_buy_f, is_item_f], dim=-1))
        x_hist = b.hist_in_proj(torch.cat([batch["hist_w2v"].float(), b.type_emb(hist_type), rec_emb], dim=-1))
        h_seq, _ = b.hist_gru(x_hist * hist_valid.unsqueeze(-1).float())
        h_seq = h_seq * hist_valid.unsqueeze(-1).float()

        b_ar = torch.arange(bsz, device=dev)
        h_last = torch.where((hist_lens > 0).unsqueeze(-1), h_seq[b_ar, (hist_lens - 1).clamp(min=0)], b.empty_hist_state.unsqueeze(0).expand(bsz, -1))
        attn_h = torch.tanh(b.attn_W(h_seq) + b.attn_U(h_last).unsqueeze(1) + b.attn_Q(u_q).unsqueeze(1))
        c_hist = safe_masked_attention(b.attn_v_all(attn_h).squeeze(-1), h_seq, hist_valid, b.empty_hist_state)
        c_hist_buy = safe_masked_attention(b.attn_v_buy(attn_h).squeeze(-1), h_seq, is_hist_buy, b.empty_buy_state)
        u_h = F.normalize(b.hist_ctx_proj(torch.cat([c_hist, h_last], dim=-1)), p=2, dim=-1, eps=1e-6)
        u_hb = F.normalize(b.hist_buy_proj(c_hist_buy), p=2, dim=-1, eps=1e-6)

        s_qc = (b.bi_q(u_q).unsqueeze(1) * u_c).sum(dim=-1)
        s_hc = (b.bi_h(u_h).unsqueeze(1) * u_c).sum(dim=-1)
        s_hbc = (b.bi_hb(u_hb).unsqueeze(1) * u_c).sum(dim=-1)
        s_pool = (u_pool.unsqueeze(1) * u_c).sum(dim=-1)
        has_old_col = is_old.any(dim=1, keepdim=True)
        s_qc_c = s_qc - masked_mean_2d(s_qc, cand_valid).unsqueeze(1)
        s_qc_vs_max = s_qc - masked_max_2d(s_qc, cand_valid).detach().unsqueeze(1)
        s_qc_vs_old = torch.where(has_old_col, s_qc - masked_max_2d(s_qc, is_old).detach().unsqueeze(1), torch.zeros_like(s_qc))
        s_hc_c = s_hc - masked_mean_2d(s_hc, cand_valid).unsqueeze(1)
        s_hc_vs_old = torch.where(has_old_col, s_hc - masked_max_2d(s_hc, is_old).detach().unsqueeze(1), torch.zeros_like(s_hc))

        s_qc_centered = s_qc_c * cand_valid.float()
        rel_scalars = torch.stack([s_qc, s_qc_c, s_qc_vs_max, s_qc_vs_old, s_hc, s_hc_c, s_hc_vs_old, s_hbc, s_pool, mod_cos], dim=-1) * cand_valid_f
        inter_vec = b.inter_proj(torch.cat([u_c * u_q.unsqueeze(1), u_c * u_h.unsqueeze(1), u_c - u_pool.unsqueeze(1)], dim=-1)) * cand_valid_f

        e1_z_cand = b.e1_q_cand_proj(torch.cat([u_c * u_q.unsqueeze(1), u_c - u_pool.unsqueeze(1)], dim=-1)) * cand_valid_f
        mem_hist_pool = b.e1_q_hist_proj(torch.cat([u_h, u_hb, u_h * u_q], dim=-1))
        mem_inpool = safe_masked_attention(s_qc + 0.5 * s_hc, e1_z_cand, is_old, b.e1_empty_mem)
        e1_mem_q = b.e1_mem_norm(torch.where(has_old_col, 0.65 * mem_inpool + 0.35 * mem_hist_pool, mem_hist_pool))
        mem_exp = e1_mem_q.unsqueeze(1).expand(-1, max_c, -1)
        e1_diff = b.e1_cand_diff_proj(torch.cat([e1_z_cand, mem_exp, e1_z_cand - mem_exp], dim=-1)) * cand_valid_f

        exact_match = (is_hist_item.unsqueeze(2) & cand_valid.unsqueeze(1)) & (batch["hist_item_key"].unsqueeze(2) == batch["cand_item_key"].unsqueeze(1))
        ptr_in = torch.cat([h_seq, h_last.unsqueeze(1).expand(-1, seq_len, -1), u_q.unsqueeze(1).expand(-1, seq_len, -1), torch.stack([is_buy_f, hist_rec, rel_age], dim=-1)], dim=-1)
        ev_str = F.softplus(b.ptr_scorer(ptr_in).squeeze(-1)) * is_item_f
        ptr_exact_logit = b.ptr_scale_exact * torch.log1p((ev_str.unsqueeze(2) * exact_match.float()).sum(dim=1))
        gate_seq_ctx = b.gate_ctx_proj(torch.cat([u_h, u_q], dim=-1))

        p16 = b.persona_proj(batch["sess_persona12_norm"].float()).unsqueeze(1).expand(-1, max_c, -1)
        f_num = torch.cat([batch["cand_x37_norm"].float(), batch["cand_feat_w2v8_norm"].float(), batch["cand_feat_dense7_norm"].float(), p16 * cand_valid_f, (p16 * is_old.unsqueeze(-1).float()) * cand_valid_f, e1_diff], dim=-1) * cand_valid_f
        f_eff = torch.cat([f_num, rel_scalars], dim=-1) * cand_valid_f
        h_pt = b.pt_trunk(torch.cat([f_eff, inter_vec], dim=-1)) * cand_valid_f

        has_j_r = batch.get("has_jina", torch.zeros(bsz, device=dev)).float().unsqueeze(1)
        j_z = batch["cand_raw_jina8"][..., 1].float() if "cand_raw_jina8" in batch else torch.zeros_like(s_qc_centered)
        s_init = (
            self.alpha_clk_base * batch["cand_bp"].float()
            + self.alpha_clk_dense * batch["cand_raw_dense7"][..., 1].float()
            + self.alpha_clk_w2v * batch["cand_raw_w2v8"][..., 1].float()
            + self.alpha_clk_bi * s_qc_centered
            + has_j_r * self.alpha_clk_jina * j_z
        )
        old_in = torch.cat([is_old.unsqueeze(-1).float(), raw_x37[..., :5]], dim=-1)
        c_in = torch.cat([
            h_pt.detach(), batch["cand_bp"].float().unsqueeze(-1),
            batch["cand_raw_dense7"][..., 1:2].float(), batch["cand_raw_w2v8"][..., 1:2].float(),
            (has_j_r * j_z).unsqueeze(-1), s_qc_centered.unsqueeze(-1),
            is_old.unsqueeze(-1).float(), ptr_exact_logit.unsqueeze(-1),
        ], dim=-1) * cand_valid_f
        s_coarse = (
            s_init.detach() + self.clk_shared_head(h_pt.detach()).squeeze(-1) + self.clk_shared_direct(f_eff.detach()).squeeze(-1)
            + self.clk_old_mlp(old_in).squeeze(-1).detach() + self.clk_ptr_scale.detach() * ptr_exact_logit.detach()
            + self.coarse_mlp(c_in).squeeze(-1)
        )
        hg_clk = hg_cvr = torch.zeros_like(s_coarse)
        if self.use_pre_hg:
            dh_pt, hg_clk, hg_cvr = self.hg_layer(
                0.20 * h_pt + 0.80 * h_pt.detach(), s_coarse.detach(), gate_seq_ctx.detach(),
                batch, cand_valid, is_old, s_qc_centered.detach(),
            )
            h_pt = (h_pt + 0.65 * dh_pt) * cand_valid_f
            s_coarse = s_coarse + hg_clk

        p_feats, bias_24, top_idx, pair_v = self._compute_pair_tensors_scored(batch, cand_valid, is_old, sel_score=s_coarse)
        h_tf = self._run_pairformer_layer(b.listwise_tf.layers[0], h_pt, bias_24[:, 0:8], top_idx, cand_valid)
        h_tf = self._run_pairformer_layer(b.listwise_tf.layers[1], h_tf, bias_24[:, 8:16], top_idx, cand_valid)
        if b.listwise_tf.norm is not None:
            h_tf = b.listwise_tf.norm(h_tf) * cand_valid_f
        h_ctx = (h_pt + b.ctx_scale * h_tf) * cand_valid_f

        return {
            "cand_valid": cand_valid, "cand_valid_f": cand_valid_f, "raw_x37": raw_x37,
            "is_old": is_old, "is_new": is_new, "is_mixed": is_mixed,
            "h_ctx_shared": h_ctx, "f_eff_shared": f_eff, "s_qc_centered": s_qc_centered,
            "ptr_exact_logit": ptr_exact_logit, "gate_seq_ctx": gate_seq_ctx,
            "e1_z_cand": e1_z_cand, "e1_mem_q": e1_mem_q,
            "p_feats": p_feats, "bias_bypass": bias_24[:, 16:24], "top_idx": top_idx, "pair_v": pair_v,
            "s_coarse": torch.where(cand_valid, s_coarse, torch.zeros_like(s_coarse)),
            "hg_clk_delta": hg_clk, "hg_cvr_delta": hg_cvr,
        }

    def forward_click_only(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        st = self._forward_shared_pairformer_trunk(batch)
        cand_valid, cand_valid_f = st["cand_valid"], st["cand_valid_f"]
        raw_x37, is_old = st["raw_x37"], st["is_old"]
        h_ctx, f_eff, ptr_l = st["h_ctx_shared"], st["f_eff_shared"], st["ptr_exact_logit"]
        clk_anc = (
            self.alpha_clk_base * batch["cand_bp"].float()
            + self.alpha_clk_dense * batch["cand_raw_dense7"][..., 1].float()
            + self.alpha_clk_w2v * batch["cand_raw_w2v8"][..., 1].float()
            + self.alpha_clk_bi * st["s_qc_centered"]
        )
        old_in = torch.cat([is_old.unsqueeze(-1).float(), raw_x37[..., :5]], dim=-1)
        hg_clk = st.get("hg_clk_delta", torch.zeros_like(clk_anc))
        hg_cvr = st.get("hg_cvr_delta", torch.zeros_like(clk_anc))
        clk_raw = clk_anc + self.clk_shared_head(h_ctx).squeeze(-1) + self.clk_shared_direct(f_eff).squeeze(-1) + self.clk_old_mlp(old_in).squeeze(-1) + self.clk_ptr_scale * ptr_l + hg_clk
        clk_logits = torch.where(cand_valid, clk_raw, torch.full_like(clk_raw, float("-inf")))
        clk_lp = torch.where(cand_valid, F.log_softmax(clk_logits, dim=-1), torch.zeros_like(clk_raw))
        p_clk_det = torch.where(cand_valid, torch.exp(clk_lp).detach(), torch.zeros_like(clk_raw))
        cvr_in = torch.cat([h_ctx, f_eff, is_old.unsqueeze(-1).float(), raw_x37[..., :5], batch["cand_raw_dense7"][..., :3].float(), ptr_l.unsqueeze(-1)], dim=-1) * cand_valid_f
        z_cvr = self.cvr_shared_proj(cvr_in) * cand_valid_f
        c_comp = torch.bmm(p_clk_det.unsqueeze(1), z_cvr).squeeze(1)
        cvr_raw = self.cvr_comp_out(torch.cat([z_cvr, z_cvr - c_comp.unsqueeze(1)], dim=-1)).squeeze(-1) + self.cvr_shared_direct(f_eff).squeeze(-1) + self.cvr_shared_ptr_scale * ptr_l + hg_cvr
        return {
            "clk_raw": torch.where(cand_valid, clk_raw, torch.zeros_like(clk_raw)),
            "clk_lp": clk_lp,
            "cvr_raw": torch.where(cand_valid, cvr_raw, torch.zeros_like(cvr_raw)),
            "s_coarse": st.get("s_coarse"),
        }

    def _build_psi14(
        self, u_base: torch.Tensor, u_max: torch.Tensor, mx_q: torch.Tensor, sm_q82: torch.Tensor, mx_h: torch.Tensor,
        c_br: torch.Tensor, c_sl: torch.Tensor, c_c3: torch.Tensor, c_old: torch.Tensor,
        is_old: torch.Tensor, p_rep: torch.Tensor, conf_imp: torch.Tensor, n_valid_l: torch.Tensor, k_slot: int,
    ) -> torch.Tensor:
        bsz, max_c = u_base.shape
        new_sub = ((c_c3 > 0.5) & (c_sl < 0.5) & (mx_q < 0.85)).float()
        old_has = (c_old > 0.5).float()
        k_val = torch.full_like(u_base, min(float(k_slot), 10.0) / 10.0)
        return torch.stack([
            F.relu(mx_q - 0.85), F.relu(mx_q - 0.92), torch.log1p(sm_q82), F.relu(mx_h - 0.82),
            (c_sl > 0.5).float(), torch.log1p(c_sl), (c_br > 0.5).float(), new_sub,
            is_old.float() * old_has, (~is_old).float() * old_has * (1.0 - p_rep).unsqueeze(1),
            (1.0 - conf_imp) * new_sub, k_val, n_valid_l.expand(bsz, max_c),
            torch.clamp((u_base - u_max) / 2.0, -2.5, 0.0),
        ], dim=-1)

    def decode_submodular_slate(
        self, u_base: torch.Tensor, batch: dict[str, torch.Tensor], u_h32: torch.Tensor,
        conf_imp: torch.Tensor, p_rep: torch.Tensor, cand_valid: torch.Tensor, is_old: torch.Tensor, k_max: int = 15,
    ) -> torch.Tensor:
        """Relevance-gated sequential Top-K decoder; preserves exact R@1 and enforces monotone sequential slot logits."""
        bsz, max_c = cand_valid.shape
        dev = cand_valid.device
        k_steps = min(k_max, max_c)
        if k_steps <= 1:
            return u_base
        b_ar = torch.arange(bsz, device=dev)
        u_max = masked_max_2d(u_base, cand_valid).unsqueeze(1)
        plaus = torch.sigmoid((u_base - u_max + 2.0) / 0.65) * cand_valid.float()
        n_val_l = torch.log1p(cand_valid.float().sum(dim=1, keepdim=True)) / 6.0
        qu, br, sl, c3 = batch["cand_qwen_u"].float(), batch["cand_brand_id"], batch["cand_seller_id"], batch["cand_cat3_id"]
        rem = cand_valid.clone()
        selected_logits = torch.zeros_like(u_base)
        was_sel = torch.zeros_like(cand_valid)
        run_ceil = torch.full((bsz,), 1e9, device=dev, dtype=u_base.dtype)

        mx_q = torch.zeros_like(u_base); sm_q82 = torch.zeros_like(u_base); mx_h = torch.zeros_like(u_base)
        c_br = torch.zeros_like(u_base); c_sl = torch.zeros_like(u_base); c_c3 = torch.zeros_like(u_base); c_old = torch.zeros((bsz, 1), device=dev)

        for k in range(k_steps):
            has_rem = rem.any(dim=1)
            if not bool(has_rem.any()):
                break
            if k == 0:
                s_k = u_base
            else:
                psi = self._build_psi14(u_base, u_max, mx_q, sm_q82, mx_h, c_br, c_sl, c_c3, c_old, is_old, p_rep, conf_imp, n_val_l, k)
                s_k = u_base + 0.18 * plaus * torch.tanh(self.cond_mlp(psi).squeeze(-1))
            pi_k = torch.where(rem, s_k, torch.full_like(s_k, -1e9)).argmax(dim=1)
            raw_win = s_k[b_ar, pi_k]
            win_s = raw_win if k == 0 else torch.minimum(raw_win, run_ceil - 1.5e-3)
            run_ceil = torch.where(has_rem, win_s, run_ceil)
            rows, cols = b_ar[has_rem], pi_k[has_rem]
            selected_logits[rows, cols] = win_s[has_rem]
            was_sel[rows, cols] = True
            rem[rows, cols] = False

            hf = has_rem.float().unsqueeze(1)
            cos_q = (qu * qu[b_ar, pi_k].unsqueeze(1)).sum(dim=-1) * hf
            mx_q = torch.maximum(mx_q, cos_q)
            sm_q82 = sm_q82 + F.relu(cos_q - 0.82)
            mx_h = torch.maximum(mx_h, (u_h32 * u_h32[b_ar, pi_k].unsqueeze(1)).sum(dim=-1) * hf)
            c_br = c_br + (((br == br[b_ar, pi_k].unsqueeze(1)) & (br > 0)).float() * hf)
            c_sl = c_sl + (((sl == sl[b_ar, pi_k].unsqueeze(1)) & (sl > 0)).float() * hf)
            c_c3 = c_c3 + (((c3 == c3[b_ar, pi_k].unsqueeze(1)) & (c3 > 0)).float() * hf)
            c_old = c_old + (is_old[b_ar, pi_k].float() * has_rem.float()).unsqueeze(1)

        psi_end = self._build_psi14(u_base, u_max, mx_q, sm_q82, mx_h, c_br, c_sl, c_c3, c_old, is_old, p_rep, conf_imp, n_val_l, k_steps)
        s_rem = u_base + 0.18 * plaus * torch.tanh(self.cond_mlp(psi_end).squeeze(-1))
        rem_shift = F.relu(masked_max_2d(s_rem, rem) - (run_ceil - 1.5e-3)).unsqueeze(1)
        return torch.where(was_sel, selected_logits, torch.where(cand_valid, s_rem - rem_shift, torch.zeros_like(u_base)))

    def forward_purchase(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        b = self.base
        st = self._forward_shared_pairformer_trunk(batch)
        cand_valid, cand_valid_f = st["cand_valid"], st["cand_valid_f"]
        raw_x37, is_old, is_new, is_mixed = st["raw_x37"], st["is_old"], st["is_new"], st["is_mixed"]
        h_ctx, f_eff, ptr_l = st["h_ctx_shared"], st["f_eff_shared"], st["ptr_exact_logit"]
        bsz, max_c = cand_valid.shape
        dev = cand_valid.device
        has_j_row = batch.get("has_jina", torch.ones(bsz, device=dev)).float()
        has_j_2d, has_j_3d = has_j_row.unsqueeze(1), has_j_row.view(bsz, 1, 1)

        v12_norm = torch.cat([batch["cand_block_a_norm"].float(), batch["cand_block_b_norm"].float(), batch["cand_block_c_norm"].float()], dim=-1) * cand_valid_f
        j_feat = torch.cat([batch["cand_feat_jina8_norm"].float(), b.cand_jina_proj(batch["cand_jina_emb"].float()) * cand_valid_f], dim=-1) * has_j_3d * cand_valid_f
        b_feat = torch.cat([j_feat, v12_norm], dim=-1) * cand_valid_f
        j_in = b.jina_bypass_in(torch.cat([h_ctx, b_feat], dim=-1)) * cand_valid_f
        j_tf = self._run_pairformer_layer(b.jina_bypass_tf.layers[0], j_in, st["bias_bypass"], st["top_idx"], cand_valid)
        if b.jina_bypass_tf.norm is not None:
            j_tf = b.jina_bypass_tf.norm(j_tf) * cand_valid_f
        h_pur = (h_ctx + b.jina_bypass_scale * (b.jina_bypass_out(j_in + 0.5 * j_tf) * cand_valid_f)) * cand_valid_f
        f_pur = torch.cat([f_eff, b_feat], dim=-1) * cand_valid_f

        rw, rd, rj = batch["cand_raw_w2v8"], batch["cand_raw_dense7"], batch["cand_raw_jina8"]
        sem_z = torch.where(has_j_2d > 0.5, 0.5 * rj[..., 1].float() + 0.5 * rd[..., 1].float(), rd[..., 1].float())
        hg_clk = st.get("hg_clk_delta", torch.zeros_like(sem_z))
        hg_cvr = st.get("hg_cvr_delta", torch.zeros_like(sem_z))

        ep_clk = ep_cvr = torch.zeros_like(sem_z)
        conf_imp = torch.full_like(sem_z, 0.5)
        if self.use_r3:
            s_imp = batch["cand_log_imp"].float()
            imp_c = s_imp - masked_mean_2d(s_imp, cand_valid).unsqueeze(1)
            ep_in = torch.stack([s_imp / 5.0, imp_c / 2.0, (s_imp < 0.70).float(), (s_imp < 1.61).float(), is_old.float(), sem_z], dim=-1) * cand_valid_f
            conf_imp = torch.sigmoid(self.ep_slope * (s_imp - self.ep_mid) + self.ep_gate_mlp(ep_in).squeeze(-1)) * cand_valid.float()
            bp_c = batch["cand_bp"].float() - masked_mean_2d(batch["cand_bp"].float(), cand_valid).unsqueeze(1)
            cold_in = F.dropout(torch.stack([sem_z, rd[..., 1].float(), rw[..., 1].float(), st["s_qc_centered"], hg_clk, hg_cvr], dim=-1), p=0.25, training=self.training) * cand_valid_f
            cold_2 = 0.20 * torch.tanh(self.cold_sem_mlp(cold_in))
            ep_clk = (0.18 * torch.tanh(self.ep_bp_scale) * (conf_imp - 0.5) * bp_c + (1.0 - conf_imp) * cold_2[..., 0]) * cand_valid.float()
            ep_cvr = ((1.0 - conf_imp) * cold_2[..., 1]) * cand_valid.float()

        clk_anc = (
            self.alpha_clk_base * batch["cand_bp"].float()
            + self.alpha_clk_dense * rd[..., 1].float()
            + self.alpha_clk_w2v * rw[..., 1].float()
            + self.alpha_clk_bi * st["s_qc_centered"]
            + has_j_2d * self.alpha_clk_jina * rj[..., 1].float()
        )
        t_clk, t_cvr = self._compute_tournament_delta(h_pur, clk_anc, st["p_feats"], st["top_idx"], st["pair_v"], cand_valid)
        old_in = torch.cat([is_old.unsqueeze(-1).float(), raw_x37[..., :5]], dim=-1)
        clk_raw = (
            clk_anc + self.clk_shared_head(h_ctx).squeeze(-1) + self.clk_shared_direct(f_eff).squeeze(-1)
            + self.clk_old_mlp(old_in).squeeze(-1) + self.clk_ptr_scale * ptr_l
            + self.clk_pur_head(h_pur).squeeze(-1) + self.clk_pur_direct(b_feat).squeeze(-1) + t_clk + hg_clk + ep_clk
        )
        clk_logits = torch.where(cand_valid, clk_raw, torch.full_like(clk_raw, float("-inf")))
        clk_lp = torch.where(cand_valid, F.log_softmax(clk_logits, dim=-1), torch.zeros_like(clk_raw))
        p_clk_det = torch.where(cand_valid, torch.exp(clk_lp).detach(), torch.zeros_like(clk_raw))

        cvr_in = torch.cat([h_ctx, f_eff, is_old.unsqueeze(-1).float(), raw_x37[..., :5], rd[..., :3].float(), ptr_l.unsqueeze(-1)], dim=-1) * cand_valid_f
        z_cvr = self.cvr_shared_proj(cvr_in) * cand_valid_f
        c_comp = torch.bmm(p_clk_det.unsqueeze(1), z_cvr).squeeze(1)
        cvr_shared = self.cvr_comp_out(torch.cat([z_cvr, z_cvr - c_comp.unsqueeze(1)], dim=-1)).squeeze(-1) + self.cvr_shared_direct(f_eff).squeeze(-1)

        res_in = torch.cat([v12_norm, is_old.unsqueeze(-1).float(), raw_x37[..., :5], rd[..., :3].float()], dim=-1) * cand_valid_f
        res_out = b.v12_res_scale * b.v12_res_mlp(res_in)
        exp_delta = b.exp_head(h_pur).squeeze(-1) + b.exp_direct(f_pur).squeeze(-1) + cvr_shared + res_out[..., 0] + t_cvr + hg_cvr + ep_cvr
        rep_delta = b.rep_head(h_pur).squeeze(-1) + b.rep_direct(f_pur).squeeze(-1) + ptr_l + res_out[..., 1]

        lam = self.lambda_cvr()
        tot_exp_l = clk_raw.detach() + lam.detach() * exp_delta
        tot_rep_l = tot_exp_l + lam.detach() * rep_delta

        n_old_f, n_new_f = is_old.float().sum(dim=1), is_new.float().sum(dim=1)
        n_tot_f = cand_valid.float().sum(dim=1).clamp(min=1.0)
        max_old_rep, max_old_exp, max_new_exp = masked_max_2d(tot_rep_l, is_old), masked_max_2d(tot_exp_l, is_old), masked_max_2d(tot_exp_l, is_new)
        rba, rbb, rbc = batch["cand_raw_block_a"].float(), batch["cand_raw_block_b"].float(), batch["cand_raw_block_c"].float()
        gsc_list = [
            masked_max_2d(raw_x37[..., 0], is_old), masked_max_2d(raw_x37[..., 1], is_old),
            masked_max_2d(raw_x37[..., 2], is_old), masked_max_2d(raw_x37[..., 3], is_old),
            masked_min_2d(raw_x37[..., 4], is_old), torch.log1p(n_old_f) / 3.0, torch.log1p(n_new_f) / 4.0,
            n_old_f / n_tot_f, torch.log((n_new_f + 1.0) / (n_old_f + 1.0)) / 5.0,
            max_old_rep, max_old_exp, max_new_exp, max_new_exp - max_old_rep, max_new_exp - max_old_exp,
            masked_max_2d(raw_x37[..., 15], is_new) - masked_max_2d(raw_x37[..., 15], is_old),
            masked_max_2d(raw_x37[..., 30], is_new) - masked_max_2d(raw_x37[..., 30], is_old),
            masked_max_2d(raw_x37[..., 11], is_new), masked_mean_3d(raw_x37[..., 16:17], cand_valid).squeeze(-1),
            masked_max_2d(rw[..., 0], is_new) - masked_max_2d(rw[..., 0], is_old),
            masked_max_2d(rd[..., 0], is_new) - masked_max_2d(rd[..., 0], is_old),
            masked_max_2d(st["s_qc_centered"], is_new) - masked_max_2d(st["s_qc_centered"], is_old),
            has_j_row * (masked_max_2d(rj[..., 0], is_new) - masked_max_2d(rj[..., 0], is_old)),
            masked_max_2d(rba[..., 2], is_old), masked_max_2d(rba[..., 1], is_old),
            masked_min_2d(rba[..., 3], is_old), masked_max_2d(rba[..., 7], is_old), masked_max_2d(rba[..., 15], is_old),
            masked_max_2d(rbb[..., 6], is_new) - masked_max_2d(rbb[..., 6], is_old),
            masked_max_2d(rbb[..., 0], is_new) - masked_max_2d(rbb[..., 0], is_old),
            masked_max_2d(rbb[..., 11], is_new) - masked_max_2d(rbb[..., 11], is_old),
            rbc[:, 0, 0], rbc[:, 0, 1], rbc[:, 0, 2], rbc[:, 0, 3], rbc[:, 0, 8],
            masked_max_2d(rbc[..., 5], is_new) - masked_max_2d(rbc[..., 5], is_old), masked_max_2d(rbc[..., 11], is_old),
        ]
        c_q = safe_masked_attention(tot_exp_l.detach(), st["e1_z_cand"], is_new, b.e1_empty_c)
        c_u, m_u = F.normalize(c_q, p=2, dim=-1, eps=1e-6), F.normalize(st["e1_mem_q"], p=2, dim=-1, eps=1e-6)
        gsc_list.extend([(c_u * m_u).sum(dim=-1), (c_q - st["e1_mem_q"]).norm(p=2, dim=-1) / 8.0])
        e1_trip = torch.cat([c_q, st["e1_mem_q"], c_q - st["e1_mem_q"]], dim=-1)

        b_idx = torch.arange(bsz, device=dev)
        hn = b.gate_emb(h_pur[b_idx, masked_argmax_2d(tot_exp_l, is_new)])
        ho = b.gate_emb(h_pur[b_idx, masked_argmax_2d(tot_rep_l, is_old)])
        gl = b.gate_net(torch.cat([torch.stack(gsc_list, dim=-1), hn, ho, hn - ho, st["gate_seq_ctx"], batch["sess_persona12_norm"].float(), e1_trip], dim=-1)).squeeze(-1)
        p_repeat_gate = torch.where(is_mixed, torch.sigmoid(gl), torch.zeros_like(gl))
        bonus = b.gate_scale * (torch.sigmoid(gl) - 0.5)
        cvr_mixed = torch.where(is_old, exp_delta + rep_delta + bonus.unsqueeze(1), exp_delta - bonus.unsqueeze(1))
        cvr_raw = torch.where(is_mixed.unsqueeze(1), cvr_mixed, exp_delta)

        stage1_buy = torch.where(cand_valid, clk_raw + lam * cvr_raw, torch.zeros_like(clk_raw))
        raw_buy = stage1_buy
        u_h32 = None
        if self.use_r3:
            u_h32 = F.normalize(self.dec_tok_proj(h_pur.detach()), p=2, dim=-1, eps=1e-6) * cand_valid_f
            if not self.training:
                raw_buy = self.decode_submodular_slate(stage1_buy, batch, u_h32, conf_imp, p_repeat_gate, cand_valid, is_old, k_max=15)

        logits = torch.where(cand_valid, raw_buy, torch.full_like(raw_buy, float("-inf")))
        log_probs = F.log_softmax(logits, dim=-1)
        finite_lp = torch.where(cand_valid, log_probs, torch.zeros_like(log_probs))
        probs = torch.where(cand_valid, torch.exp(finite_lp), torch.zeros_like(finite_lp))
        esmm_sig = F.logsigmoid(clk_raw + self.clk_bce_bias) + F.logsigmoid(self.tau_cvr() * cvr_raw + self.cvr_bce_bias)
        esmm_lp = torch.where(cand_valid, F.log_softmax(torch.where(cand_valid, esmm_sig, torch.full_like(esmm_sig, float("-inf"))), dim=-1), torch.zeros_like(esmm_sig))
        stage1_lp = torch.where(cand_valid, F.log_softmax(torch.where(cand_valid, stage1_buy, torch.full_like(stage1_buy, float("-inf"))), dim=-1), torch.zeros_like(stage1_buy))
        return {
            "logits": logits, "raw_logits_valid": torch.where(cand_valid, raw_buy, torch.zeros_like(raw_buy)),
            "stage1_buy": stage1_buy, "stage1_lp": stage1_lp, "u_h32": u_h32, "conf_imp": conf_imp,
            "log_probs": log_probs, "finite_log_probs": finite_lp, "probs": probs,
            "gate_logit": gl, "p_repeat_gate": p_repeat_gate, "is_mixed": is_mixed,
            "is_old": is_old, "is_new": is_new, "sem_qc_z": sem_z * cand_valid.float(),
            "exp_delta": torch.where(cand_valid, exp_delta, torch.zeros_like(exp_delta)),
            "clk_raw": torch.where(cand_valid, clk_raw, torch.zeros_like(clk_raw)),
            "clk_lp": clk_lp, "cvr_raw": torch.where(cand_valid, cvr_raw, torch.zeros_like(cvr_raw)),
            "esmm_direct_lp": esmm_lp, "s_coarse": st.get("s_coarse"),
        }


def compute_multicutoff_surrogate_loss(
    out: dict[str, torch.Tensor], cand_valid: torch.Tensor, gold_idx: torch.Tensor,
    cand_is_pos: torch.Tensor | None, y_clk: torch.Tensor, macro_denom: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Arm R1/R2/R3 Multi-Cutoff Objective: ApproxNDCG@10 + SmoothRecall@5/10/20 (tau_K) + Multi-Cutoff LambdaRank."""
    s = out["stage1_buy"]
    bsz, max_c = s.shape
    dev = s.device
    b_idx = torch.arange(bsz, device=dev)
    pos_mask = (cand_is_pos.bool() & cand_valid).clone() if cand_is_pos is not None else torch.zeros_like(cand_valid)
    pos_mask[b_idx, gold_idx] = True
    neg_mask = cand_valid & (~pos_mask)
    neg_f = neg_mask.float()
    n_neg = neg_f.sum(dim=1)
    has_neg = (n_neg > 0.5).float()

    s_g = s[b_idx, gold_idx]
    diff = torch.clamp(s - s_g.unsqueeze(1), -15.0, 15.0)
    r_s1 = 1.0 + (torch.sigmoid(diff / 0.35) * neg_f).sum(dim=1)
    r_s2 = 1.0 + (torch.sigmoid(diff / 0.85) * neg_f).sum(dim=1)
    soft_mrr = (0.55 * (1.0 - 1.0 / r_s1) + 0.45 * (1.0 - 1.0 / r_s2)) * has_neg
    full_ndcg = (0.55 * (1.0 - 1.0 / torch.log2(1.0 + r_s1)) + 0.45 * (1.0 - 1.0 / torch.log2(1.0 + r_s2))) * has_neg
    nd10_1 = 1.0 - (1.0 / torch.log2(1.0 + r_s1)) * torch.sigmoid((10.5 - r_s1) / 1.6)
    nd10_2 = 1.0 - (1.0 / torch.log2(1.0 + r_s2)) * torch.sigmoid((10.5 - r_s2) / 1.8)
    approx_ndcg10 = (0.50 * nd10_1 + 0.50 * nd10_2) * has_neg

    s_neg_ord, _ = torch.sort(torch.where(neg_mask, s, torch.full_like(s, -1e9)), dim=1, descending=True)
    j_ar = torch.arange(max_c, device=dev, dtype=s.dtype).unsqueeze(0)
    valid_ord = j_ar < n_neg.unsqueeze(1)
    smooth_rec = s_g.new_zeros(bsz)
    for k_cut, w_k in ((5, 0.30), (10, 0.42), (20, 0.28)):
        if max_c >= k_cut:
            act_k = (n_neg >= float(k_cut)).float()
            kern = torch.where(valid_ord, -torch.abs(j_ar - float(k_cut - 1)) / 1.25, torch.full((bsz, max_c), -1e9, device=dev, dtype=s.dtype))
            w_ord = F.softmax(kern, dim=1) * valid_ord.float()
            tau_k = (w_ord * torch.where(valid_ord, s_neg_ord, torch.zeros_like(s_neg_ord))).sum(dim=1)
            l_rk = -F.logsigmoid(torch.clamp((s_g - tau_k) / 0.55, -15.0, 15.0)) * act_k
            smooth_rec = smooth_rec + w_k * l_rk

    s_det = torch.where(cand_valid, s.detach(), torch.full_like(s, -1e9))
    ord_idx = torch.argsort(s_det, dim=1, descending=True)
    ranks_det = torch.empty_like(s_det)
    ranks_det.scatter_(1, ord_idx, torch.arange(1, max_c + 1, device=dev, dtype=s.dtype).unsqueeze(0).expand(bsz, -1))
    rg_det = ranks_det[b_idx, gold_idx].unsqueeze(1)
    dcg10_j = (ranks_det <= 10.0).float() / torch.log2(1.0 + ranks_det)
    dcg10_g = (rg_det <= 10.0).float() / torch.log2(1.0 + rg_det)
    rec_j = 0.20 * (ranks_det <= 5.0).float() + 0.32 * (ranks_det <= 10.0).float() + 0.22 * (ranks_det <= 20.0).float()
    rec_g = 0.20 * (rg_det <= 5.0).float() + 0.32 * (rg_det <= 10.0).float() + 0.22 * (rg_det <= 20.0).float()
    w_swap = (0.65 * (1.0 / ranks_det - 1.0 / rg_det).abs() + 0.30 * (dcg10_j - dcg10_g).abs() + 0.20 * (rec_j - rec_g).abs() + 0.30 / (ranks_det * rg_det)).clamp(max=1.35) * neg_f
    lam_hinge = F.softplus((0.25 + diff) / 0.50) * 0.50
    lam_mc = ((w_swap * lam_hinge).sum(dim=1) / (w_swap.sum(dim=1) + 0.25)) * has_neg

    y_cnb = (y_clk & cand_valid) & (~pos_mask)
    cvr_s = out["cvr_raw"]
    cvr_diff = torch.clamp(cvr_s - cvr_s[b_idx, gold_idx].unsqueeze(1), -15.0, 15.0)
    r_cvr = 1.0 + (torch.sigmoid(cvr_diff / 0.45) * y_cnb.float()).sum(dim=1)
    cnb_smrr = (1.0 - 1.0 / r_cvr) * y_cnb.any(dim=1).float()

    per_row = 0.44 * soft_mrr + 0.22 * full_ndcg + 0.16 * approx_ndcg10 + 0.20 * smooth_rec + 0.30 * lam_mc + 0.15 * cnb_smrr
    tot = (0.35 * per_row).sum() / macro_denom
    sc = macro_denom / float(max(1, bsz))
    return tot, {
        "ndcg10_surr": float(((approx_ndcg10.sum() / macro_denom) * sc).detach().item()),
        "srec_k": float(((smooth_rec.sum() / macro_denom) * sc).detach().item()),
    }


def compute_submodular_pl_loss(
    model: V14BeyondPairwiseModel, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor],
    cand_valid: torch.Tensor, gold_idx: torch.Tensor, cand_is_pos: torch.Tensor | None, macro_denom: float,
) -> tuple[torch.Tensor, float]:
    """Arm R3 True-Prefix Sequential Top-10 Plackett-Luce Log-Likelihood on detached Stage-1 scores."""
    u_0 = out["stage1_buy"].detach()
    u_h32, conf_imp, p_rep = out["u_h32"], out["conf_imp"].detach(), out["p_repeat_gate"].detach()
    assert u_h32 is not None
    bsz, max_c = cand_valid.shape
    k_steps = min(10, max_c)
    if k_steps < 2:
        return u_0.new_zeros(()), 0.0
    dev = cand_valid.device
    b_ar = torch.arange(bsz, device=dev)
    u_max = masked_max_2d(u_0, cand_valid).unsqueeze(1)
    plaus = torch.sigmoid((u_0 - u_max + 2.0) / 0.65) * cand_valid.float()
    n_val_l = torch.log1p(cand_valid.float().sum(dim=1, keepdim=True)) / 6.0
    is_old = out["is_old"]
    qu, br, sl, c3 = batch["cand_qwen_u"].float(), batch["cand_brand_id"], batch["cand_seller_id"], batch["cand_cat3_id"]

    rem = cand_valid.clone()
    alive = cand_valid.any(dim=1)
    mx_q = torch.zeros_like(u_0); sm_q82 = torch.zeros_like(u_0); mx_h = torch.zeros_like(u_0)
    c_br = torch.zeros_like(u_0); c_sl = torch.zeros_like(u_0); c_c3 = torch.zeros_like(u_0); c_old = torch.zeros((bsz, 1), device=dev)
    pl_tot = u_0.new_zeros(bsz)
    w_sum = u_0.new_zeros(bsz)

    for k in range(k_steps):
        alive = alive & rem.any(dim=1)
        if not bool(alive.any()):
            break
        if k == 0:
            s_k = u_0
        else:
            psi = model._build_psi14(u_0, u_max, mx_q, sm_q82, mx_h, c_br, c_sl, c_c3, c_old, is_old, p_rep, conf_imp, n_val_l, k)
            dk = 0.18 * plaus * torch.tanh(model.cond_mlp(psi).squeeze(-1))
            s_k = u_0 + dk
            lp_k = F.log_softmax(torch.where(rem, s_k, torch.full_like(s_k, float("-inf"))), dim=-1)
            wk = alive.float() / math.log2(2.0 + k)
            pl_tot = pl_tot + wk * (-lp_k[b_ar, gold_idx] + 0.03 * (dk.square().sum(dim=1) / cand_valid.float().sum(dim=1).clamp(min=1.0)))
            w_sum = w_sum + wk

        pi_k = torch.where(rem, s_k.detach(), torch.full_like(s_k, -1e9)).argmax(dim=1)
        rows, cols = b_ar[alive], pi_k[alive]
        rem[rows, cols] = False
        alive = alive & (pi_k != gold_idx)
        if not bool(alive.any()):
            break
        hf = alive.float().unsqueeze(1)
        cos_q = (qu * qu[b_ar, pi_k].unsqueeze(1)).sum(dim=-1) * hf
        mx_q = torch.maximum(mx_q, cos_q)
        sm_q82 = sm_q82 + F.relu(cos_q - 0.82)
        mx_h = torch.maximum(mx_h, (u_h32 * u_h32[b_ar, pi_k].detach().unsqueeze(1)).sum(dim=-1) * hf)
        c_br = c_br + (((br == br[b_ar, pi_k].unsqueeze(1)) & (br > 0)).float() * hf)
        c_sl = c_sl + (((sl == sl[b_ar, pi_k].unsqueeze(1)) & (sl > 0)).float() * hf)
        c_c3 = c_c3 + (((c3 == c3[b_ar, pi_k].unsqueeze(1)) & (c3 > 0)).float() * hf)
        c_old = c_old + (is_old[b_ar, pi_k].float() * alive.float()).unsqueeze(1)

    row_pl = pl_tot / w_sum.clamp(min=0.35)
    loss = (0.20 * row_pl).sum() / macro_denom
    return loss, float(((row_pl.sum() / macro_denom) * (macro_denom / float(max(1, bsz)))).detach().item())


@torch.inference_mode()
def evaluate_beyond_on_dev5000(
    model: V14BeyondPairwiseModel, collator: BeyondPairwiseCollator, dev_split: CleanCSRSplit, compute_ci: bool = False
) -> dict[str, Any]:
    model.eval()
    c_tot = int(dev_split.cand_indptr[-1])
    order = np.argsort(dev_split.cand_counts, kind="mergesort")
    flat_buy_lp = np.empty(c_tot, dtype=np.float32)
    flat_st1_lp = np.empty(c_tot, dtype=np.float32)
    flat_coarse = np.zeros(c_tot, dtype=np.float32)
    for idx in pack_sorted_indices_capped(order, counts=dev_split.cand_counts, max_batch_size=256):
        batch = collator.collate(dev_split, idx)
        out = model.forward_purchase(batch)
        verify_global_softmax_outputs(out, batch["cand_valid"], atol=1e-3)
        lp_np = out["finite_log_probs"].detach().cpu().numpy().astype(np.float32)
        s1_np = out["stage1_lp"].detach().cpu().numpy().astype(np.float32)
        sc_t = out.get("s_coarse")
        sc_np = sc_t.detach().cpu().numpy().astype(np.float32) if sc_t is not None else None
        for b_loc, row_i in enumerate(idx.tolist()):
            cs, ce = int(dev_split.cand_indptr[row_i]), int(dev_split.cand_indptr[row_i + 1])
            cl = ce - cs
            flat_buy_lp[cs:ce] = lp_np[b_loc, :cl]
            flat_st1_lp[cs:ce] = s1_np[b_loc, :cl]
            if sc_np is not None:
                flat_coarse[cs:ce] = sc_np[b_loc, :cl]

    slices, records, tie_diag = evaluate_dev5000_pareto(dev_split, flat_buy_lp, compute_ci=compute_ci)
    diag: dict[str, Any] = {
        "pair_cap": int(model.PAIR_CAP),
        "lambda_cvr": round(float(model.lambda_cvr().item()), 4),
        "tau_cvr": round(float(model.tau_cvr().item()), 4),
    }
    if model.use_learned_top:
        ptr, gold = dev_split.cand_indptr, dev_split.gold_idx
        c64_m64 = c128_m64 = n_m64 = c128_bp64 = n_bp64 = 0
        for i in range(len(dev_split)):
            cs, ce = int(ptr[i]), int(ptr[i + 1])
            cl = ce - cs
            if cl <= 64:
                continue
            n_m64 += 1
            g = int(gold[i])
            sc_seg = flat_coarse[cs:ce]
            c_rk = 1 + int(np.sum(sc_seg > sc_seg[g]))
            c64_m64 += int(c_rk <= 64)
            c128_m64 += int(c_rk <= model.PAIR_CAP)
            if records[i]["bp_rk"] > 64:
                n_bp64 += 1
                c128_bp64 += int(c_rk <= model.PAIR_CAP)
        diag["coarse_top64_recall_on_M_gt_64"] = round(float(c64_m64) / max(1, n_m64), 4)
        diag[f"coarse_top{model.PAIR_CAP}_recall_on_M_gt_64"] = round(float(c128_m64) / max(1, n_m64), 4)
        diag[f"coarse_top{model.PAIR_CAP}_recall_on_bp_gt_64"] = round(float(c128_bp64) / max(1, n_bp64), 4)
    if model.use_r3:
        s1_sl, _, _ = evaluate_dev5000_pareto(dev_split, flat_st1_lp, compute_ci=False)
        diag["stage1_pre_decoder_ALL"] = {k: s1_sl["ALL"][k] for k in ("mrr_exact", "ndcg10", "r1", "r5", "r10", "r20")}
        diag["stage1_pre_decoder_LONG_GT30"] = {k: s1_sl["LONG_GT30"][k] for k in ("mrr_exact", "r10", "r20")}
        diag["ep_slope"] = round(float(model.ep_slope.item()), 4)
        diag["ep_mid"] = round(float(model.ep_mid.item()), 4)
    return {"slices": slices, "records": records, "flat_lp": flat_buy_lp, "tie_diag": tie_diag, "arm_diag": diag}


def _pareto_sel_score(sl: dict[str, Any]) -> float:
    a = sl["ALL"]
    return 0.55 * float(a["mrr_exact"]) + 0.30 * float(a["ndcg10_exact"]) + 0.09 * float(a["r10_exact"]) + 0.06 * float(a["r20_exact"])


def sync_beyond_artifacts(artifact_root: str, arm_key: str, arm_payload: dict[str, Any], out_dir: Path, best_lp: np.ndarray) -> None:
    artifact_base = artifact_root.rstrip("/")
    arm_artifact_dir = f"{artifact_base}/{arm_key}"
    lp_p, mt_p, ck_p = out_dir / "dev5000_log_probs.npy", out_dir / "dev5000_metrics.json", out_dir / "best.pt"
    np.save(lp_p, best_lp.astype(np.float32))
    mt_p.write_text(json.dumps(arm_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(lp_p, f"{arm_artifact_dir}/dev5000_log_probs.npy", check=True)
    publish_artifact(mt_p, f"{arm_artifact_dir}/dev5000_metrics.json", check=True)
    if ck_p.exists():
        publish_artifact(ck_p, f"{arm_artifact_dir}/best.pt", check=False)

    part_local = out_dir / "_merged_metrics_partial.json"
    existing: dict[str, Any] = {"experiment": "rl_v14_beyond_pairwise", "eval_split": "dev5000_only", "product_key_used": False, "arms": {}}
    fetched = whh_config.try_publish_artifact(f"{artifact_base}/metrics_partial.json", str(part_local))
    if fetched and part_local.exists():
        try:
            existing = json.loads(part_local.read_text(encoding="utf-8"))
        except Exception:
            pass
    existing.setdefault("arms", {})[arm_key] = {
        "arm": arm_payload["arm"], "seed": arm_payload["seed"], "status": arm_payload.get("status", "completed"),
        "step": arm_payload["steps_run"], "best_mrr_exact": arm_payload["best_mrr_exact"],
        "best_pareto_score": arm_payload["best_pareto_score"],
        "ALL": arm_payload["slices"]["ALL"], "LONG_GT30": arm_payload["slices"].get("LONG_GT30", {}),
        "ULTRA_GT64": arm_payload["slices"].get("ULTRA_GT64", {}), "BP_TAIL_GT64": arm_payload["slices"].get("BP_TAIL_GT64", {}),
        "TRAP": arm_payload["slices"].get("TRAP", {}),
        "new_category": arm_payload["slices"].get("new_category", {}), "repurchase": arm_payload["slices"].get("repurchase", {}),
        "tie_diag": arm_payload["tie_diag"], "arm_diag": arm_payload["arm_diag"],
        "vs_p1_toprank": arm_payload.get("vs_p1_toprank", {}),
        "elapsed_sec": arm_payload["elapsed_sec"], "artifact_log_probs": f"{arm_artifact_dir}/dev5000_log_probs.npy",
    }
    best_key = max(existing["arms"], key=lambda k: float(existing["arms"][k]["best_mrr_exact"]))
    existing["best_arm_so_far"] = best_key
    existing["best_mrr_exact_so_far"] = existing["arms"][best_key]["best_mrr_exact"]
    existing["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    part_local.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(part_local, f"{artifact_base}/metrics_partial.json", check=True)
    if best_key == arm_key:
        publish_artifact(lp_p, f"{artifact_base}/dev5000_log_probs.npy", check=True)
        if ck_p.exists():
            publish_artifact(ck_p, f"{artifact_base}/best.pt", check=False)
    verify_artifact_nonempty(f"{artifact_base}/metrics_partial.json")


def run_beyond_arm(
    arm: str, seed: int, train_split: CleanCSRSplit, click_split: CleanCSRSplit, dev_split: CleanCSRSplit,
    norm: CleanNormStats, ext_banks: CleanCatalogBanks, item_qwen_mrl256: np.ndarray, cat_rel: dict[str, np.ndarray],
    tr_limp: np.ndarray, ck_limp: np.ndarray, dv_limp: np.ndarray,
    tr_y_clk: np.ndarray, tr_y_buy: np.ndarray, clk_y_clk: np.ndarray, label_stats: dict[str, Any],
    out_dir: Path, artifact_root: str, pretrained_trunk_ckpt: str, anchor_p1_lp: str | None,
    epochs: int = 5, batch_size: int = 512, click_batch_size: int = 512, lr: float = 1e-3,
    max_steps: int | None = None, pair_cap: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    live_log = out_dir / "live.log"
    live_log.write_text("", encoding="utf-8")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    arm_key = f"{arm}_seed{seed}"

    def log(msg: str, push: bool = False) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time()-t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(live_log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push:
            publish_artifact(live_log, f"{artifact_root.rstrip('/')}/{arm_key}/live.log", check=False)

    set_global_seed(seed)
    model = V14BeyondPairwiseModel(arm_mode=arm, pair_cap=pair_cap).to(device)
    n_tr_loaded = model.load_pretrained_v12_trunk(pretrained_trunk_ckpt, device=device)

    base_pur_col = V12ChampionGPUCollator(
        banks=ext_banks, norm=norm, use_w2v=True, use_e1=True, use_jina=True, use_jina_emb=True,
        use_block_a=True, use_block_b=True, use_block_c=True, device=device,
    )
    base_clk_col = V12ChampionGPUCollator(
        banks=ext_banks, norm=norm, use_w2v=True, use_e1=True, use_jina=False, use_jina_emb=False,
        use_block_a=False, use_block_b=False, use_block_c=False, device=device,
    )
    tr_col = BeyondPairwiseCollator(PairformerGPUCollator(base_pur_col, item_qwen_mrl256, cat_rel), tr_limp)
    dv_col = BeyondPairwiseCollator(PairformerGPUCollator(base_pur_col, item_qwen_mrl256, cat_rel), dv_limp)
    ck_col = BeyondPairwiseCollator(PairformerGPUCollator(base_clk_col, item_qwen_mrl256, cat_rel), ck_limp)

    use_pure_softmrr = arm in ("R2a", "R2b")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"=== Starting {arm_key} params={n_params:,} trunk={n_tr_loaded} cap={model.PAIR_CAP} pre_hg={model.use_pre_hg} pure_softmrr={use_pure_softmrr} ===", push=True)

    pur_macros = [make_unbiased_macro_batches(train_split, macro_batch_size=batch_size, seed=seed * 100 + ep) for ep in range(1, epochs + 1)]
    total_steps = sum(len(m) for m in pur_macros)
    planned_steps = min(max_steps, total_steps) if max_steps is not None else total_steps
    warmup_steps = min(90, max(4, planned_steps // 14))
    optimizer = build_esmm_optimizer(model, lr=lr, lr_trunk_mult=0.35)

    clk_macros_flat: list[list[np.ndarray]] = []
    c_ep = 0
    while len(clk_macros_flat) < planned_steps + 5:
        c_ep += 1
        clk_macros_flat.extend(make_unbiased_macro_batches(click_split, macro_batch_size=click_batch_size, seed=seed * 1000 + 37 * c_ep))

    best_pareto = -1.0
    best_eval: dict[str, Any] | None = None
    eval_history: list[dict[str, Any]] = []
    global_step, t_tr0, stop_early = 0, time.time(), False

    for ep in range(1, epochs + 1):
        model.train()
        macros = pur_macros[ep - 1]
        mid_m = max(1, len(macros) // 2)
        for m_i, micro_chunks in enumerate(macros, start=1):
            mult = float(global_step + 1) / float(warmup_steps) if global_step < warmup_steps else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(global_step - warmup_steps) / float(max(1, planned_steps - warmup_steps))))))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["peak_lr"] * mult * (min(1.0, (global_step + 1) / 60.0) if pg.get("is_trunk") else 1.0)
            optimizer.zero_grad(set_to_none=True)
            macro_f = float(max(1, sum(len(mc) for mc in micro_chunks)))
            st_pur = st_srec = st_pl = st_c650 = 0.0

            for mc_i, mc_idx in enumerate(micro_chunks):
                batch = tr_col.collate(train_split, mc_idx)
                out = model.forward_purchase(batch)
                if global_step == 0 and mc_i == 0:
                    verify_global_softmax_outputs(out, batch["cand_valid"], atol=1e-4)
                loss_v12, lv_st = compute_v12_moe_loss(
                    out, cand_valid=batch["cand_valid"], gold_idx=batch["gold_idx"], is_trap=batch["trap"],
                    cand_is_pos=batch["cand_is_pos"], cand_raw_x37=batch.get("cand_raw_x37"),
                    cand_raw_block_a=batch.get("cand_raw_block_a"), v99t_kl_weight=0.50,
                    teacher_log_probs=batch.get("teacher_log_probs"), teacher_gate_probs=batch.get("teacher_gate_probs"),
                    is_repeat_sess=batch.get("is_repeat_sess"), macro_denom=macro_f,
                )
                y_clk_t, y_buy_t = slice_batch_labels(train_split, mc_idx, tr_y_clk, tr_y_buy, batch["cand_valid"].shape[1], batch["cand_valid"].device)
                assert y_buy_t is not None
                loss_aux, _ = compute_purchase_esmm_aux_loss(model, out, batch["cand_valid"], batch["gold_idx"], y_clk_t, y_buy_t, macro_denom=macro_f, use_cnb_margin=False)
                w_mc = float(len(mc_idx)) / macro_f
                st_pur += lv_st["loss"] * w_mc
                if use_pure_softmrr:
                    loss_top, tp_st = compute_top_rank_surrogate_loss(
                        out, batch["cand_valid"], batch["gold_idx"], batch["cand_is_pos"], y_clk_t, macro_denom=macro_f
                    )
                    c_sc = out["s_coarse"]
                    assert c_sc is not None
                    c_lp = F.log_softmax(torch.where(batch["cand_valid"], c_sc, torch.full_like(c_sc, float("-inf"))), dim=-1)
                    b_ar_mc = torch.arange(c_sc.shape[0], device=c_sc.device)
                    loss_coarse = (-c_lp[b_ar_mc, batch["gold_idx"]]).sum() / macro_f
                    tot_mc = loss_v12 + loss_aux + loss_top + 0.12 * loss_coarse
                    st_srec += tp_st["soft_mrr"] * w_mc
                else:
                    loss_mc, mc_st = compute_multicutoff_surrogate_loss(out, batch["cand_valid"], batch["gold_idx"], batch["cand_is_pos"], y_clk_t, macro_denom=macro_f)
                    tot_mc = loss_v12 + loss_aux + loss_mc
                    st_srec += mc_st["srec_k"] * w_mc
                if model.use_r3:
                    loss_pl, pl_v = compute_submodular_pl_loss(model, out, batch, batch["cand_valid"], batch["gold_idx"], batch["cand_is_pos"], macro_denom=macro_f)
                    tot_mc = tot_mc + loss_pl
                    st_pl += pl_v * w_mc
                tot_mc.backward()

            clk_chunks = clk_macros_flat[global_step]
            clk_macro_f = float(max(1, sum(len(cc) for cc in clk_chunks)))
            for cc_idx in clk_chunks:
                cbatch = ck_col.collate(click_split, cc_idx)
                cout = model.forward_click_only(cbatch)
                cy_clk_t, _ = slice_batch_labels(click_split, cc_idx, clk_y_clk, None, cbatch["cand_valid"].shape[1], cbatch["cand_valid"].device)
                closs, cst = compute_click650k_esmm_loss(model, cout, cbatch["cand_valid"], cy_clk_t, macro_denom=clk_macro_f)
                if use_pure_softmrr and cout.get("s_coarse") is not None:
                    yk_v = (cy_clk_t & cbatch["cand_valid"]).float()
                    hk_v = (yk_v.sum(dim=1) > 0.5).float()
                    cc_sc = cout["s_coarse"]
                    cc_lp = torch.where(cbatch["cand_valid"], F.log_softmax(torch.where(cbatch["cand_valid"], cc_sc, torch.full_like(cc_sc, float("-inf"))), dim=-1), torch.zeros_like(cc_sc))
                    c_ce = ((-(cc_lp * yk_v).sum(dim=1) / yk_v.sum(dim=1).clamp(min=1.0)) * hk_v).sum() / clk_macro_f
                    closs = closs + 0.06 * c_ce
                closs.backward()
                st_c650 += cst["clk650_neg_cvr"] * (float(len(cc_idx)) / clk_macro_f)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            global_step += 1

            if global_step in (20, 150):
                el = max(1e-6, time.time() - t_tr0)
                rem_s = (planned_steps - global_step) * (el / global_step)
                vram_gb = round(float(torch.cuda.max_memory_allocated() / (1024**3)), 2) if device == "cuda" else 0.0
                log(f"[step {global_step}/{planned_steps}] pur={st_pur:.4f} surr={st_srec:.4f} pl={st_pl:.4f} c650={st_c650:.4f} ({global_step/el:.2f} step/s | ETA={format_cst_eta(rem_s)} | vram={vram_gb}GB | mem={cgroup_mem_gb()}GB)", push=True)

            hit_max = max_steps is not None and global_step >= max_steps
            if m_i == mid_m or m_i == len(macros) or hit_max:
                ev = evaluate_beyond_on_dev5000(model, dv_col, dev_split, compute_ci=False)
                sm = ev["slices"]
                p_sc = float(sm["ALL"]["mrr_exact"]) if use_pure_softmrr else _pareto_sel_score(sm)
                tag = f"ep{ep}_step{global_step}"
                eval_history.append({"tag": tag, "step": global_step, "sel_score": round(p_sc, 6), "ALL": sm["ALL"], "ULTRA_GT64": sm["ULTRA_GT64"], "BP_TAIL_GT64": sm["BP_TAIL_GT64"], "LONG_GT30": sm["LONG_GT30"], "TRAP": sm["TRAP"], "arm_diag": ev["arm_diag"]})
                is_best = p_sc > best_pareto
                if is_best:
                    best_pareto = p_sc
                    best_eval = ev
                    torch.save({"state_dict": model.state_dict(), "arm": arm, "seed": seed, "step": global_step}, out_dir / "best.pt")
                    sync_beyond_artifacts(artifact_root, arm_key, {
                        "arm": arm, "seed": seed, "status": f"running_{tag}", "best_mrr_exact": float(sm["ALL"]["mrr_exact"]),
                        "best_pareto_score": round(_pareto_sel_score(sm), 6), "steps_run": global_step, "elapsed_sec": round(time.time() - t0, 2),
                        "tie_diag": ev["tie_diag"], "arm_diag": ev["arm_diag"], "slices": sm,
                    }, out_dir, ev["flat_lp"])
                el = max(1e-6, time.time() - t_tr0)
                rem_s = (planned_steps - global_step) * (el / max(1, global_step))
                a_s, u_s, b_s = sm["ALL"], sm["ULTRA_GT64"], sm["BP_TAIL_GT64"]
                c_rec = ev["arm_diag"].get(f"coarse_top{model.PAIR_CAP}_recall_on_M_gt_64", 0.0)
                log(
                    f"[{tag}] ALL mrr={a_s['mrr_exact']:.6f} nd10={a_s['ndcg10']:.4f} r5={a_s['r5']:.4f} r10={a_s['r10']:.4f} r20={a_s['r20']:.4f} | "
                    f"M>64 mrr={u_s['mrr']:.4f} r10={u_s['r10']:.4f} r20={u_s['r20']:.4f} (cTop{model.PAIR_CAP}={c_rec:.3f}) | "
                    f"BP>64 mrr={b_s['mrr']:.4f} r10={b_s['r10']:.4f} r20={b_s['r20']:.4f} {'*BEST*' if is_best else ''} | ETA={format_cst_eta(rem_s)}",
                    push=True,
                )
                model.train()
            if hit_max:
                stop_early = True; break
        if stop_early:
            break

    assert best_eval is not None
    final_slices, final_recs, tie_diag = evaluate_dev5000_pareto(dev_split, best_eval["flat_lp"], compute_ci=True)
    vs_p1: dict[str, Any] = {}
    if anchor_p1_lp and Path(anchor_p1_lp).exists():
        p_sl, p_recs, _ = evaluate_dev5000_pareto(dev_split, np.load(anchor_p1_lp).astype(np.float32), compute_ci=False)
        vs_p1["p1_toprank_s0_slices"] = {sn: p_sl[sn] for sn in ("ALL", "ULTRA_GT64", "BP_TAIL_GT64", "LONG_GT30", "TRAP")}
        for mk in ("rr", "ndcg10", "r5", "r10", "r20"):
            pairs = [(r["user_key"], r[mk] - a[mk]) for r, a in zip(final_recs, p_recs)]
            vs_p1[f"diff_{mk}"] = round(float(np.mean([d for _, d in pairs])), 6)
            vs_p1[f"ci95_{mk}"] = paired_user_bootstrap_ci(pairs, n_boot=1000, seed=0)
        for sub_nm, pred_fn in (("M_gt_64", lambda r: r["slate_len"] > 64), ("bp_gt_64", lambda r: r["bp_rk"] > 64)):
            for mk in ("rr", "ndcg10", "r10", "r20"):
                sub_p = [(r["user_key"], r[mk] - a[mk]) for r, a in zip(final_recs, p_recs) if pred_fn(r)]
                vs_p1[f"{sub_nm}_diff_{mk}"] = round(float(np.mean([d for _, d in sub_p])), 6)
                vs_p1[f"{sub_nm}_ci95_{mk}"] = paired_user_bootstrap_ci(sub_p, n_boot=1000, seed=0)

    payload = {
        "arm": arm, "seed": seed, "status": "completed", "best_mrr_exact": float(final_slices["ALL"]["mrr_exact"]),
        "best_pareto_score": round(_pareto_sel_score(final_slices), 6), "steps_run": global_step,
        "elapsed_sec": round(time.time() - t0, 2), "gpu_peak_mem_gb": round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3) if device == "cuda" else 0.0,
        "cgroup_mem_gb": cgroup_mem_gb(), "label_stats": label_stats, "tie_diag": tie_diag, "arm_diag": best_eval["arm_diag"],
        "vs_p1_toprank": vs_p1, "slices": final_slices, "eval_history": eval_history, "product_key_used": False, "raw_ids_used": False,
    }
    sync_beyond_artifacts(artifact_root, arm_key, payload, out_dir, best_eval["flat_lp"])
    publish_artifact(live_log, f"{artifact_root.rstrip('/')}/{arm_key}/live.log", check=False)
    log(f"=== Finished {arm_key}: mrr={payload['best_mrr_exact']:.6f} nd10={final_slices['ALL']['ndcg10']} r10={final_slices['ALL']['r10']} r20={final_slices['ALL']['r20']} vs_p1={vs_p1} ===", push=True)
    return payload


def finalize_beyond_ensembles(
    dev_split: CleanCSRSplit, item_qwen_mrl: np.ndarray, cat_rel: dict[str, np.ndarray],
    anchor_dir: str, out_root: str, artifact_root: str,
) -> dict[str, Any]:
    """Builds 3-seed & cross-arm ensembles + full Pareto table vs P1_toprank + post-training redundancy audit."""
    artifact_base = artifact_root.rstrip("/")
    out_p = Path(out_root) / "_final_ens"
    out_p.mkdir(parents=True, exist_ok=True)
    part_p = out_p / "metrics_partial.json"
    whh_config.publish_artifact(f"{artifact_base}/metrics_partial.json", str(part_p), check=True)
    meta = json.loads(part_p.read_text(encoding="utf-8"))

    def _norm_lp(raw_scores: np.ndarray) -> np.ndarray:
        out_lp = np.empty_like(raw_scores, dtype=np.float32)
        ptr = dev_split.cand_indptr
        for i in range(len(dev_split)):
            cs, ce = int(ptr[i]), int(ptr[i + 1])
            seg = raw_scores[cs:ce].astype(np.float64)
            mx = float(seg.max())
            out_lp[cs:ce] = (seg - (mx + math.log(float(np.exp(seg - mx).sum())))).astype(np.float32)
        return out_lp

    p1_refs: dict[str, Any] = {}
    p1_recs_map: dict[str, list[dict[str, Any]]] = {}
    for r_nm, fn in (("P1_toprank_seed0", "p1_toprank_s0.npy"), ("P1_toprank_3seed_logit_ens", "p1_toprank_ens3_logit.npy")):
        ap = Path(anchor_dir) / fn
        if ap.exists():
            sl, ar, td = evaluate_dev5000_pareto(dev_split, np.load(ap).astype(np.float32), compute_ci=True)
            p1_refs[r_nm] = {"slices": sl, "tie_diag": td}
            p1_recs_map[r_nm] = ar
    meta["p1_toprank_reference"] = p1_refs

    arm_lps: dict[str, dict[int, np.ndarray]] = collections.defaultdict(dict)
    for k, info in list(meta.get("arms", {}).items()):
        if "_seed" not in k or str(info.get("status", "")) != "completed":
            continue
        a_nm, s_str = k.rsplit("_seed", 1)
        lp_loc = out_p / f"{k}_lp.npy"
        if whh_config.try_publish_artifact(f"{artifact_base}/{k}/dev5000_log_probs.npy", str(lp_loc)):
            arm_lps[a_nm][int(s_str)] = _norm_lp(np.load(lp_loc).astype(np.float32))

    for combo, members in (("R2_plus_R3", ("R2", "R3")), ("R1_plus_R2_plus_R3", ("R1", "R2", "R3"))):
        if all(m in arm_lps and len(arm_lps[m]) >= 1 for m in members):
            idx_c = 0
            for m in members:
                for _, v in sorted(arm_lps[m].items()):
                    arm_lps[combo][idx_c] = v
                    idx_c += 1

    ens_summaries: dict[str, Any] = {}
    best_pareto = max((float(v.get("best_pareto_score", 0.0)) for v in meta.get("arms", {}).values()), default=-1.0)
    best_lp: np.ndarray | None = None
    best_name = str(meta.get("best_arm_so_far", ""))

    for a_nm, s_dict in sorted(arm_lps.items()):
        if len(s_dict) < 2:
            continue
        seeds_sorted = sorted(s_dict.keys())
        lps = [s_dict[s] for s in seeds_sorted]
        per_seed_sl = [evaluate_dev5000_pareto(dev_split, lp, compute_ci=False)[0] for lp in lps]
        mean_std = {}
        for mk in ("mrr_exact", "ndcg5_exact", "ndcg10_exact", "r1", "r3", "r5", "r10_exact", "r20_exact"):
            vals = [float(es["ALL"][mk]) for es in per_seed_sl]
            mean_std[f"{mk}_mean"] = round(float(np.mean(vals)), 6)
            mean_std[f"{mk}_std"] = round(float(np.std(vals)), 6)
        for sn_sub, mk in (("LONG_GT30", "mrr_exact"), ("LONG_GT30", "r10_exact"), ("LONG_GT30", "r20_exact"), ("TRAP", "mrr_exact"), ("TRAP", "r5"), ("TRAP", "r10_exact")):
            vals = [float(es[sn_sub][mk]) for es in per_seed_sl]
            mean_std[f"{sn_sub}_{mk}_mean"] = round(float(np.mean(vals)), 6)

        logit_lp = _norm_lp(np.mean(np.stack(lps, axis=0), axis=0))
        prob_lp = _norm_lp(np.log(np.maximum(np.mean(np.exp(np.stack(lps, axis=0).astype(np.float64)), axis=0), 1e-12)).astype(np.float32))
        for mode_nm, ens_lp in (("logit_ens", logit_lp), ("prob_ens", prob_lp)):
            sl, recs, td = evaluate_dev5000_pareto(dev_split, ens_lp, compute_ci=True)
            key_e = f"{a_nm}_{len(lps)}seed_{mode_nm}"
            fn_e = f"{key_e}_log_probs.npy"
            np.save(out_p / fn_e, ens_lp)
            publish_artifact(out_p / fn_e, f"{artifact_base}/{fn_e}", check=True)
            cis: dict[str, Any] = {}
            if "P1_toprank_3seed_logit_ens" in p1_recs_map:
                ar = p1_recs_map["P1_toprank_3seed_logit_ens"]
                for mk in ("rr", "ndcg10", "r5", "r10", "r20"):
                    pairs = [(r["user_key"], r[mk] - a[mk]) for r, a in zip(recs, ar)]
                    cis[f"vs_p1_ens3_diff_{mk}"] = round(float(np.mean([d for _, d in pairs])), 6)
                    cis[f"vs_p1_ens3_ci95_{mk}"] = paired_user_bootstrap_ci(pairs, n_boot=1000, seed=0)
            p_sc = _pareto_sel_score(sl)
            ens_summaries[key_e] = {
                "n_members": len(lps), "member_stats": mean_std, "pareto_score": round(p_sc, 6),
                "ens_mrr_exact": sl["ALL"]["mrr_exact"], "tie_diag": td, **cis, "slices": sl, "artifact_log_probs": f"{artifact_base}/{fn_e}",
            }
            if p_sc > best_pareto:
                best_pareto, best_lp, best_name = p_sc, ens_lp, key_e
            print(f"[ens] {key_e}: mrr={sl['ALL']['mrr_exact']:.6f} nd10={sl['ALL']['ndcg10']:.4f} r10={sl['ALL']['r10']:.4f} r20={sl['ALL']['r20']:.4f} LONG30_r10={sl['LONG_GT30']['r10']:.4f} TRAP_r10={sl['TRAP']['r10']:.4f}", flush=True)

    meta["ensembles"] = ens_summaries
    meta["best_arm_so_far"] = best_name
    if best_lp is not None:
        top_lp_p = out_p / "dev5000_log_probs.npy"
        np.save(top_lp_p, best_lp)
        publish_artifact(top_lp_p, f"{artifact_base}/dev5000_log_probs.npy", check=True)
    meta["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    part_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(part_p, f"{artifact_base}/metrics_partial.json", check=True)
    return meta


def run_mmr_pareto_oof(
    dev_split: CleanCSRSplit, item_qwen_mrl: np.ndarray, cat_rel: dict[str, np.ndarray],
    anchor_dir: str, out_json: Path, artifact_out_dir: str,
) -> dict[str, Any]:
    """10s GPU-vectorized 5-fold user-OOF post-hoc submodular MMR Pareto scan on frozen P1_toprank scores."""
    import hashlib
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_sess = len(dev_split)
    assert n_sess == 5000
    n_mrl = int(item_qwen_mrl.shape[0])
    seller_a, brand_a = cat_rel["seller"], cat_rel["brand"]
    ptr = dev_split.cand_indptr
    u_folds = np.array([int(hashlib.md5(uk.encode("utf-8")).hexdigest()[:8], 16) % 5 for uk in dev_split.user_keys], dtype=np.int32)
    is_long30 = (dev_split.cand_counts > 30)
    is_trap = np.asarray(dev_split.trap, dtype=np.bool_)

    def _scan_anchor(tag: str, base_lp: np.ndarray) -> dict[str, Any]:
        base_sl, base_recs, base_td = evaluate_dev5000_pareto(dev_split, base_lp, compute_ci=True)
        m_cap, k_dec = 45, 20
        s_top = np.full((n_sess, m_cap), -1e9, dtype=np.float32)
        v_top = np.zeros((n_sess, m_cap), dtype=np.bool_)
        q_top = np.zeros((n_sess, m_cap, 256), dtype=np.float32)
        sl_top = np.zeros((n_sess, m_cap), dtype=np.int32)
        br_top = np.zeros((n_sess, m_cap), dtype=np.int32)
        old_top = np.zeros((n_sess, m_cap), dtype=np.float32)
        top_cidx = np.zeros((n_sess, m_cap), dtype=np.int32)

        for i in range(n_sess):
            cs, ce = int(ptr[i]), int(ptr[i + 1])
            cl = ce - cs
            seg = base_lp[cs:ce]
            m = min(cl, m_cap)
            ord_i = np.argsort(-seg.astype(np.float64), kind="mergesort")[:m]
            top_cidx[i, :m] = ord_i
            s_top[i, :m] = seg[ord_i]
            v_top[i, :m] = True
            lids = dev_split.cand_local_item[cs + ord_i]
            in_m = (lids > 0) & (lids < n_mrl)
            vecs = np.asarray(item_qwen_mrl[np.where(in_m, lids, 0)], dtype=np.float32)
            nrm = np.linalg.norm(vecs, axis=1, keepdims=True)
            q_top[i, :m] = np.where((nrm > 1e-6) & in_m[:, None], vecs / np.maximum(nrm, 1e-6), 0.0)
            sl_top[i, :m] = seller_a[lids]
            br_top[i, :m] = brand_a[lids]
            old_top[i, :m] = ((dev_split.cand_x37[cs + ord_i, 0] > 0.5) | (dev_split.cand_x37[cs + ord_i, 1] > 0.5)).astype(np.float32)

        st_t = torch.from_numpy(s_top).to(dev)
        vt_t = torch.from_numpy(v_top).to(dev)
        qt_t = torch.from_numpy(q_top).to(dev)
        cos_mat = torch.bmm(qt_t, qt_t.transpose(1, 2))  # [5000, 45, 45]
        slt_t = torch.from_numpy(sl_top).to(dev)
        same_sel_m = ((slt_t.unsqueeze(2) == slt_t.unsqueeze(1)) & (slt_t.unsqueeze(2) > 0)).float()
        brt_t = torch.from_numpy(br_top).to(dev)
        same_br_m = ((brt_t.unsqueeze(2) == brt_t.unsqueeze(1)) & (brt_t.unsqueeze(2) > 0)).float()
        oldt_t = torch.from_numpy(old_top).to(dev)
        s_max_t = st_t[:, 0:1]
        b_ar = torch.arange(n_sess, device=dev)

        def _decode_cfg(l_cos: float, c_thr: float, l_sel: float, l_br: float, l_old: float, gap_tau: float) -> torch.Tensor:
            if l_cos == 0.0 and l_sel == 0.0 and l_br == 0.0 and l_old == 0.0:
                return st_t.clone()
            plaus = torch.sigmoid((st_t - s_max_t + gap_tau) / 0.50) * vt_t.float()
            rem = vt_t.clone()
            out_s = st_t.clone()
            was_s = torch.zeros_like(vt_t)
            mx_c = torch.zeros_like(st_t)
            h_sel = torch.zeros_like(st_t)
            h_br = torch.zeros_like(st_t)
            h_old = torch.zeros((n_sess, 1), device=dev)
            ceil_v = torch.full((n_sess,), 1e9, device=dev)
            for k in range(k_dec):
                act = rem.any(dim=1)
                if not bool(act.any()):
                    break
                if k == 0:
                    sk = st_t
                else:
                    pen = plaus * (
                        l_cos * F.relu(mx_c - c_thr) / max(0.05, 1.0 - c_thr)
                        + l_sel * (h_sel > 0.5).float()
                        + l_br * (h_br > 0.5).float()
                        + l_old * oldt_t * (h_old > 0.5).float()
                    )
                    sk = st_t - pen
                pik = torch.where(rem, sk, torch.full_like(sk, -1e9)).argmax(dim=1)
                rw = sk[b_ar, pik]
                ws = rw if k == 0 else torch.minimum(rw, ceil_v - 1e-3)
                ceil_v = torch.where(act, ws, ceil_v)
                out_s[b_ar[act], pik[act]] = ws[act]
                was_s[b_ar[act], pik[act]] = True
                rem[b_ar[act], pik[act]] = False
                af = act.float().unsqueeze(1)
                mx_c = torch.maximum(mx_c, cos_mat[b_ar, :, pik] * af)
                h_sel = h_sel + same_sel_m[b_ar, :, pik] * af
                h_br = h_br + same_br_m[b_ar, :, pik] * af
                h_old = h_old + (oldt_t[b_ar, pik] * act.float()).unsqueeze(1)
            pen_e = plaus * (
                l_cos * F.relu(mx_c - c_thr) / max(0.05, 1.0 - c_thr)
                + l_sel * (h_sel > 0.5).float() + l_br * (h_br > 0.5).float() + l_old * oldt_t * (h_old > 0.5).float()
            )
            sr = st_t - pen_e
            sh = F.relu(masked_max_2d(sr, rem) - (ceil_v - 1e-3)).unsqueeze(1)
            return torch.where(was_s, out_s, torch.where(vt_t, sr - sh, st_t))

        def _scatter_full_lp(top_sc_np: np.ndarray) -> np.ndarray:
            full_lp = base_lp.copy()
            for i in range(n_sess):
                cs, ce = int(ptr[i]), int(ptr[i + 1])
                cl = ce - cs
                m = min(cl, m_cap)
                cidx = top_cidx[i, :m]
                seg = full_lp[cs:ce].copy()
                if cl > m:
                    min_t = float(top_sc_np[i, :m].min())
                    rem_mask = np.ones(cl, dtype=np.bool_)
                    rem_mask[cidx] = False
                    shift = max(0.0, float(seg[rem_mask].max()) - (min_t - 2e-3))
                    seg[rem_mask] -= np.float32(shift)
                seg[cidx] = top_sc_np[i, :m]
                seg64 = seg.astype(np.float64)
                mx = float(seg64.max())
                full_lp[cs:ce] = (seg64 - (mx + math.log(float(np.exp(seg64 - mx).sum())))).astype(np.float32)
            return full_lp

        grid: list[tuple[float, float, float, float, float, float]] = [(0.0, 0.85, 0.0, 0.0, 0.0, 2.0)]
        for c_thr in (0.85, 0.90):
            for gap_t in (1.5, 2.5):
                for lc in (0.0, 0.05, 0.12, 0.22, 0.35, 0.55):
                    for ls in (0.0, 0.04, 0.10, 0.20, 0.35):
                        for lo in (0.0, 0.12):
                            if lc > 0.0 or ls > 0.0 or lo > 0.0:
                                grid.append((lc, c_thr, ls, 0.5 * ls, lo, gap_t))

        base_rr = np.array([r["rr"] for r in base_recs], dtype=np.float64)
        base_nd10 = np.array([r["ndcg10"] for r in base_recs], dtype=np.float64)
        base_r5 = np.array([r["r5"] for r in base_recs], dtype=np.float64)
        base_r10 = np.array([r["r10"] for r in base_recs], dtype=np.float64)
        base_r20 = np.array([r["r20"] for r in base_recs], dtype=np.float64)

        g_pos = np.full(n_sess, -1, dtype=np.int32)
        g_base_rk = np.array([r["fpr"] for r in base_recs], dtype=np.int32)
        for i in range(n_sess):
            m = min(int(ptr[i + 1] - ptr[i]), m_cap)
            hits = np.flatnonzero(top_cidx[i, :m] == int(dev_split.gold_idx[i]))
            if hits.size > 0:
                g_pos[i] = int(hits[0])
        in_pool = g_pos >= 0
        gp_t = torch.from_numpy(np.maximum(g_pos, 0)).to(dev, dtype=torch.long)
        in_pool_t = torch.from_numpy(in_pool).to(dev)
        base_rk_t = torch.from_numpy(g_base_rk).to(dev, dtype=torch.float32)

        n_g = len(grid)
        mat_rr = np.empty((n_g, n_sess), dtype=np.float32)
        mat_nd10 = np.empty((n_g, n_sess), dtype=np.float32)
        mat_r5 = np.empty((n_g, n_sess), dtype=np.float32)
        mat_r10 = np.empty((n_g, n_sess), dtype=np.float32)
        mat_r20 = np.empty((n_g, n_sess), dtype=np.float32)
        top_cache: dict[int, np.ndarray] = {}

        for gi, cfg in enumerate(grid):
            sc_g = _decode_cfg(*cfg)
            gs = sc_g[b_ar, gp_t].unsqueeze(1)
            rk_in = 1.0 + ((sc_g > gs) & vt_t).float().sum(dim=1)
            rk = torch.where(in_pool_t, rk_in, base_rk_t)
            mat_rr[gi] = (1.0 / rk).cpu().numpy()
            mat_nd10[gi] = torch.where(rk <= 10.0, 1.0 / torch.log2(rk + 1.0), torch.zeros_like(rk)).cpu().numpy()
            mat_r5[gi] = (rk <= 5.0).float().cpu().numpy()
            mat_r10[gi] = (rk <= 10.0).float().cpu().numpy()
            mat_r20[gi] = (rk <= 20.0).float().cpu().numpy()

        pareto_front: dict[str, Any] = {}
        for bud_bps in (0, 2, 5, 10, 20):
            eps = bud_bps * 1e-4
            feas = [gi for gi in range(n_g) if float(mat_rr[gi].mean()) >= float(base_rr.mean()) - eps - 1e-7]
            best_r10_gi = max(feas, key=lambda gi: (float(mat_r10[gi].mean()), float(mat_nd10[gi].mean()), float(mat_rr[gi].mean())))
            best_l30_gi = max(feas, key=lambda gi: (float(mat_r10[gi, is_long30].mean()), float(mat_rr[gi].mean())))
            pareto_front[f"budget_{bud_bps}bps_max_R10"] = {
                "cfg": grid[best_r10_gi], "mrr_delta_bps": round((float(mat_rr[best_r10_gi].mean()) - float(base_rr.mean())) * 1e4, 2),
                "ndcg10_delta_bps": round((float(mat_nd10[best_r10_gi].mean()) - float(base_nd10.mean())) * 1e4, 2),
                "r5_delta_bps": round((float(mat_r5[best_r10_gi].mean()) - float(base_r5.mean())) * 1e4, 2),
                "r10_delta_bps": round((float(mat_r10[best_r10_gi].mean()) - float(base_r10.mean())) * 1e4, 2),
                "r20_delta_bps": round((float(mat_r20[best_r10_gi].mean()) - float(base_r20.mean())) * 1e4, 2),
                "long30_r10_delta_bps": round((float(mat_r10[best_r10_gi, is_long30].mean()) - float(base_r10[is_long30].mean())) * 1e4, 2),
                "trap_r10_delta_bps": round((float(mat_r10[best_r10_gi, is_trap].mean()) - float(base_r10[is_trap].mean())) * 1e4, 2),
            }
            pareto_front[f"budget_{bud_bps}bps_max_LONG30_R10"] = {
                "cfg": grid[best_l30_gi], "mrr_delta_bps": round((float(mat_rr[best_l30_gi].mean()) - float(base_rr.mean())) * 1e4, 2),
                "r10_delta_bps": round((float(mat_r10[best_l30_gi].mean()) - float(base_r10.mean())) * 1e4, 2),
                "long30_r10_delta_bps": round((float(mat_r10[best_l30_gi, is_long30].mean()) - float(base_r10[is_long30].mean())) * 1e4, 2),
            }

        oof_results: dict[str, Any] = {}
        for bud_bps in (0, 3, 6, 10):
            eps = bud_bps * 1e-4
            oof_top = np.empty((n_sess, m_cap), dtype=np.float32)
            fold_cfgs = []
            for f in range(5):
                tr_m = (u_folds != f)
                va_m = (u_folds == f)
                tr_base_mrr = float(mat_rr[0, tr_m].mean())
                feas_f = [gi for gi in range(n_g) if float(mat_rr[gi, tr_m].mean()) >= tr_base_mrr - eps - 1e-7]
                sel_gi = max(feas_f, key=lambda gi: 0.45 * float(mat_r10[gi, tr_m].mean()) + 0.30 * float(mat_nd10[gi, tr_m].mean()) + 0.15 * float(mat_r5[gi, tr_m].mean()) + 0.10 * float(mat_r10[gi, tr_m & is_long30].mean()))
                if sel_gi not in top_cache:
                    top_cache[sel_gi] = _decode_cfg(*grid[sel_gi]).cpu().numpy()
                oof_top[va_m] = top_cache[sel_gi][va_m]
                fold_cfgs.append(grid[sel_gi])
            oof_lp = _scatter_full_lp(oof_top)
            osl, orecs, otd = evaluate_dev5000_pareto(dev_split, oof_lp, compute_ci=False)
            diffs: dict[str, Any] = {}
            for mk in ("rr", "ndcg10", "r5", "r10", "r20"):
                prs = [(r["user_key"], r[mk] - a[mk]) for r, a in zip(orecs, base_recs)]
                diffs[f"diff_{mk}_bps"] = round(float(np.mean([d for _, d in prs])) * 1e4, 2)
                diffs[f"ci95_{mk}_bps"] = [round(x * 1e4, 2) for x in paired_user_bootstrap_ci(prs, n_boot=1000, seed=0)]
            l_prs = [(r["user_key"], r["r10"] - a["r10"]) for r, a in zip(orecs, base_recs) if r["slate_len"] > 30]
            diffs["diff_long30_r10_bps"] = round(float(np.mean([d for _, d in l_prs])) * 1e4, 2)
            diffs["ci95_long30_r10_bps"] = [round(x * 1e4, 2) for x in paired_user_bootstrap_ci(l_prs, n_boot=1000, seed=0)]
            oof_results[f"oof_mrr_budget_{bud_bps}bps"] = {
                "selected_fold_cfgs": fold_cfgs, "ALL": osl["ALL"], "LONG_GT30": osl["LONG_GT30"], "TRAP": osl["TRAP"],
                "tie_diag": otd, "vs_frozen_p1": diffs,
            }
        return {"base_pareto": {"ALL": base_sl["ALL"], "LONG_GT30": base_sl["LONG_GT30"], "TRAP": base_sl["TRAP"], "tie_diag": base_td}, "n_grid": n_g, "oracle_grid_pareto_frontier": pareto_front, "user_5fold_oof": oof_results}

    res_all: dict[str, Any] = {"experiment": "mmr_submodular_5fold_user_oof_pareto", "eval_split": "dev5000_only", "product_key_used": False}
    for nm, fn in (("P1_toprank_seed0", "p1_toprank_s0.npy"), ("P1_toprank_3seed_logit_ens", "p1_toprank_ens3_logit.npy")):
        ap = Path(anchor_dir) / fn
        if ap.exists():
            res_all[nm] = _scan_anchor(nm, np.load(ap).astype(np.float32))
    res_all["elapsed_sec"] = round(time.time() - t0, 2)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res_all, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_artifact(out_json, f"{artifact_out_dir.rstrip('/')}/mmr_pareto_oof.json", check=True)
    return res_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="R1")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--mmr-oof", action="store_true")
    ap.add_argument("--finalize-ens", action="store_true")
    ap.add_argument("--cache-dir", default="/tmp/v12_shared_cache")
    ap.add_argument("--supplement-dir", default="/tmp/v12_e1_supplement")
    ap.add_argument("--dense-cache-dir", default="/tmp/v12_qwen3_8b_cache")
    ap.add_argument("--jina-cache-dir", default="/tmp/v12_jina_cache")
    ap.add_argument("--track1-dir", default="/tmp/v12_track1_blocks")
    ap.add_argument("--click-cache-dir", default="/tmp/v12_click_cache")
    ap.add_argument("--sessions-parquet", default="/tmp/kuaisearch_raw/sessions.parquet")
    ap.add_argument("--items-parquet", default="/tmp/kuaisearch_raw/items.parquet")
    ap.add_argument("--ckpt-root", default="/tmp/v12_ckpts")
    ap.add_argument("--anchor-dir", default="/tmp/v12_anchors")
    ap.add_argument("--out-root", default="/tmp/mm_runs")
    ap.add_argument("--artifact-out-dir", default=str(whh_config.output_path("runs", "rl_v14_beyond_pairwise")))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--click-batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--pair-cap", type=int, default=None)
    args = ap.parse_args()

    use_heavy = not (args.diag_only or args.mmr_oof or args.finalize_ens)
    tr_sp, dv_sp, norm, banks, manifest = load_clean_shared_cache(
        cache_dir=args.cache_dir, dense_tier="qwen3_8b", dense_cache_dir=args.dense_cache_dir,
        supplement_dir=args.supplement_dir, use_e1=True, jina_cache_dir=args.jina_cache_dir if use_heavy else None,
        use_jina=use_heavy, use_jina_emb=use_heavy, use_w2v=use_heavy, track1_dir=args.track1_dir if use_heavy else None,
        use_block_a=use_heavy, use_block_b=use_heavy, use_block_c=use_heavy,
    )
    if use_heavy:
        assert_strict_train_cut_w2v_manifest(manifest)
    clk_sp, ext_banks, _ = load_click_650k_and_extend_banks(args.click_cache_dir, banks)
    cat_rel = load_catalog_relations_and_specs(args.items_parquet, ext_banks.item_raw_key)
    item_qwen_mrl = np.load(Path(args.dense_cache_dir) / "item_qwen3_8b_mrl256.npy", mmap_mode="r")

    if args.diag_only:
        run_step0_redundancy_diag(
            dv_sp, item_qwen_mrl, cat_rel, str(Path(args.anchor_dir) / "p1_toprank_s0.npy"),
            str(Path(args.anchor_dir) / "p1_toprank_ens3_logit.npy"), Path(args.out_root) / "redundancy_diag.json", args.artifact_out_dir,
        )
        return
    if args.mmr_oof:
        run_mmr_pareto_oof(dv_sp, item_qwen_mrl, cat_rel, args.anchor_dir, Path(args.out_root) / "mmr_pareto_oof.json", args.artifact_out_dir)
        return
    if args.finalize_ens:
        finalize_beyond_ensembles(dv_sp, item_qwen_mrl, cat_rel, args.anchor_dir, args.out_root, args.artifact_out_dir)
        return

    tr_y_clk, tr_y_buy, clk_y_clk, label_stats = build_exact_causal_labels(args.sessions_parquet, tr_sp, clk_sp, dv_sp, ext_banks)
    tr_limp, ck_limp, dv_limp = build_causal_item_log_imp(args.sessions_parquet, tr_sp, clk_sp, dv_sp, len(ext_banks.item_raw_key))
    print(f"[init] Causal labels & <T log(1+item_imp) ready (dv_limp mean={float(dv_limp.mean()):.3f})", flush=True)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    publish_artifact(Path(__file__).resolve(), f"{args.artifact_out_dir.rstrip('/')}/code/train_beyond_pairwise.py", check=False)

    cached_teacher_seed: int | None = None
    for seed in seeds:
        if cached_teacher_seed != seed:
            precompute_v99t_teacher_on_train(Path(args.ckpt_root) / f"seed_{seed}" / "teacher.pt", tr_sp, dv_sp, ext_banks, norm, device=device_str, verify_anchors=True)
            cached_teacher_seed = seed
        pt_ckpt = str(Path(args.ckpt_root) / f"seed_{seed}" / "pretrained_trunk_ep2.pt")
        anc_p1 = str(Path(args.anchor_dir) / f"p1_toprank_s{seed}.npy")
        for arm in arms:
            run_beyond_arm(
                arm=arm, seed=seed, train_split=tr_sp, click_split=clk_sp, dev_split=dv_sp, norm=norm, ext_banks=ext_banks,
                item_qwen_mrl256=item_qwen_mrl, cat_rel=cat_rel, tr_limp=tr_limp, ck_limp=ck_limp, dv_limp=dv_limp,
                tr_y_clk=tr_y_clk, tr_y_buy=tr_y_buy, clk_y_clk=clk_y_clk, label_stats=label_stats,
                out_dir=Path(args.out_root) / f"{arm}_seed{seed}", artifact_root=args.artifact_out_dir,
                pretrained_trunk_ckpt=pt_ckpt, anchor_p1_lp=anc_p1,
                epochs=args.epochs, batch_size=args.batch_size, click_batch_size=args.click_batch_size,
                lr=args.lr, max_steps=args.max_steps, pair_cap=args.pair_cap,
            )


if __name__ == "__main__":
    main()


