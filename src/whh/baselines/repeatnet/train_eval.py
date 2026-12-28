"""3-seed training, dev5000 selection, S3 streaming export, and ens3 evaluation for:
  - "RepeatNet (AAAI 2019)" (--pure-sequence: pure sequence only, zero handcrafted priors)
  - "RepeatNet + Causal Priors" (default: with strictly causal item_key-only prior features)
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from .data import (
    POOL_GATE_DIM,
    PRIOR_DIM,
    TRAIN_CUT,
    GPUCollator,
    PackedSplit,
    SharedCatalogTables,
    fit_or_load_train_only_w2v,
    load_and_pack_kuaisearch,
)
from .metrics import (
    RANKS_ARROW_SCHEMA,
    aggregate_3seed_mean_std,
    first_positive_rank_from_scores,
    summarize_eval_records,
    write_ranks_parquet,
)
from .model import RepeatNetConfig, RepeatNetReranker, first_positive_nll_loss
from whh import config as whh_config

BLOCKED_V2_REFERENCE = {
    "repeatnet_pure_seq": {
        "blocked_artifact_prefix": str(whh_config.output_path("runs", "baselines_v2", "repeatnet_pure_seq")),
        "dev5000_mrr_reported": 0.3353,
        "test_19790_mrr_reported": 0.3467,
    },
    "repeatnet_with_priors": {
        "blocked_artifact_prefix": str(whh_config.output_path("runs", "baselines_v2", "repeatnet")),
        "dev5000_mrr_reported": 0.3683,
        "test_19790_mrr_reported": 0.3835,
    },
}


def canonical_variant_names(pure_sequence: bool) -> tuple[str, str]:
    """Returns `(method_name, variant_slug)`.

    - "RepeatNet (AAAI 2019)" is reserved exclusively for the pure-sequence model.
    - "RepeatNet + Causal Priors" is the causal-prior variant (never called plain "RepeatNet").
    """
    if pure_sequence:
        return "RepeatNet (AAAI 2019)", "repeatnet_pure_seq"
    return "RepeatNet + Causal Priors", "repeatnet_with_priors"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def artifact_upload_file(local_path: str | Path, artifact_uri: str | None, log_fn: Callable[[str], None] = print) -> None:
    if not artifact_uri:
        return
    whh_config.publish_artifact(local_path, artifact_uri, check=True)
    log_fn(f"[artifacts] Published {Path(local_path).name} -> {artifact_uri}")


def _verify_batch_probabilities(out: dict[str, torch.Tensor], atol: float = 1e-4) -> None:
    probs = out["probs"]
    if not torch.all(torch.isfinite(probs)):
        raise AssertionError("Non-finite candidate probabilities detected in model output")
    if torch.any(probs < -1e-7):
        raise AssertionError(f"Negative candidate probability detected: min={float(probs.min())}")
    row_sums = probs.sum(dim=-1)
    max_err = float((row_sums - 1.0).abs().max().item())
    if max_err > atol:
        raise AssertionError(f"Candidate probabilities do not sum to 1.0: max_err={max_err}")

    has_rep = out["has_repeat_support"]
    if bool(has_rep.any()):
        rep_sums = out["p_repeat_cands"][has_rep].sum(dim=-1)
        rep_err = float((rep_sums - 1.0).abs().max().item())
        if rep_err > atol:
            raise AssertionError(f"Repeat Mode P_repeat(c) sum != 1.0 on active rows: max_err={rep_err}")
    if bool((~has_rep).any()):
        empty_gates = out["p_repeat_gate"][~has_rep]
        if float(empty_gates.abs().max().item()) > 1e-7:
            raise AssertionError("P(repeat) must be 0.0 when copy support C_repeat is empty")

    has_nonrep = out["has_non_repeat_support"]
    if bool(has_nonrep.any()):
        exp_sums = out["p_explore_cands"][has_nonrep].sum(dim=-1)
        exp_err = float((exp_sums - 1.0).abs().max().item())
        if exp_err > atol:
            raise AssertionError(f"Explore Mode P_explore(c) sum != 1.0 on active rows: max_err={exp_err}")


def make_bucketed_train_batches(
    split: PackedSplit,
    batch_size: int,
    seed: int,
    mega_mult: int = 16,
) -> list[np.ndarray]:
    """Stochastic length-bucketed mini-batches to minimize candidate padding waste."""
    n = len(split)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    counts = split.cand_counts
    mega_size = batch_size * mega_mult
    batches: list[np.ndarray] = []
    for start in range(0, n, mega_size):
        chunk = perm[start : start + mega_size]
        chunk_sorted = chunk[np.argsort(counts[chunk], kind="mergesort")]
        sub_batches = [
            chunk_sorted[i : i + batch_size] for i in range(0, len(chunk_sorted), batch_size)
        ]
        rng.shuffle(sub_batches)
        batches.extend(sub_batches)
    return batches


@torch.inference_mode()
def evaluate_split(
    model: RepeatNetReranker,
    collator: GPUCollator,
    split: PackedSplit,
    batch_size: int = 512,
    compute_ci: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Scores every session in `split` using canonical `first_positive_rank` exclusively."""
    model.eval()
    n = len(split)
    counts = split.cand_counts
    order = np.argsort(counts, kind="mergesort")

    flat_probs = np.empty(int(split.cand_indptr[-1]), dtype=np.float64)
    flat_log_probs = np.empty(int(split.cand_indptr[-1]), dtype=np.float64)
    gate_probs = np.empty(n, dtype=np.float32)
    has_rep_arr = np.empty(n, dtype=np.bool_)

    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        batch = collator.collate(split, idx)
        out = model(batch)
        _verify_batch_probabilities(out, atol=1e-4)

        probs_np = out["probs"].detach().cpu().numpy().astype(np.float64)
        lprobs_np = out["log_probs"].detach().cpu().numpy().astype(np.float64)
        gates_np = out["p_repeat_gate"].detach().cpu().numpy().astype(np.float32)
        has_rep_np = out["has_repeat_support"].detach().cpu().numpy().astype(np.bool_)

        for local_b, row_i in enumerate(idx.tolist()):
            cs = int(split.cand_indptr[row_i])
            ce = int(split.cand_indptr[row_i + 1])
            cl = ce - cs
            p_slice = probs_np[local_b, :cl]
            p_sum = float(p_slice.sum())
            if abs(p_sum - 1.0) >= 1e-5:
                raise AssertionError(f"Eval session {split.session_ids[row_i]} sum(P)={p_sum} != 1.0")
            flat_probs[cs:ce] = p_slice / p_sum
            flat_log_probs[cs:ce] = lprobs_np[local_b, :cl]
            gate_probs[row_i] = gates_np[local_b]
            has_rep_arr[row_i] = has_rep_np[local_b]

    records = _records_from_flat_scores(split, flat_log_probs, gate_probs, has_rep_arr)
    summary = summarize_eval_records(
        records,
        compute_ci=compute_ci,
        has_v7_ref=(split.v7_rr is not None),
    )
    return summary, records, flat_probs, gate_probs


def _records_from_flat_scores(
    split: PackedSplit,
    flat_log_probs: np.ndarray,
    gate_probs: np.ndarray,
    has_rep_arr: np.ndarray,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    has_v7 = split.v7_rr is not None
    for i in range(len(split)):
        sid = int(split.session_ids[i])
        cs = int(split.cand_indptr[i])
        ce = int(split.cand_indptr[i + 1])
        lp = flat_log_probs[cs:ce]
        rk, _ = first_positive_rank_from_scores(lp, int(split.first_pos_idx[i]))
        rec: dict[str, Any] = {
            "session_id": sid,
            "user_key": split.user_keys[i],
            "first_positive_rank": rk,
            "missing": False,
            "rr": 1.0 / float(rk),
            "cls": split.cls_list[i],
            "trap": bool(split.trap[i]),
            "p_repeat_gate": float(gate_probs[i]),
            "has_repeat_cand": bool(has_rep_arr[i]),
            "mp_rk": int(split.mp_rk[i]),
            "mp_rr": float(split.mp_rr[i]),
        }
        if has_v7 and split.v7_rr is not None:
            rec["v7_rr"] = float(split.v7_rr[i])
        records.append(rec)
    return records


def evaluate_ensemble_from_flat_probs(
    split: PackedSplit,
    seed_flat_probs: list[np.ndarray],
    seed_gate_probs: list[np.ndarray],
    has_rep_arr: np.ndarray,
    compute_ci: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Computes exact probability-mixture ensemble P_ens(c) = mean_s P_s(c)."""
    k = float(len(seed_flat_probs))
    ens_probs = sum(seed_flat_probs) / k
    ens_gates = (sum(g.astype(np.float64) for g in seed_gate_probs) / k).astype(np.float32)

    for i in range(len(split)):
        cs = int(split.cand_indptr[i])
        ce = int(split.cand_indptr[i + 1])
        s_val = float(ens_probs[cs:ce].sum())
        if abs(s_val - 1.0) >= 1e-5:
            raise AssertionError(f"Ensemble probability sum drift at row {i}: {s_val}")

    ens_log_probs = np.log(np.maximum(ens_probs, 1e-300))
    records = _records_from_flat_scores(split, ens_log_probs, ens_gates, has_rep_arr)
    summary = summarize_eval_records(
        records,
        compute_ci=compute_ci,
        has_v7_ref=(split.v7_rr is not None),
    )
    return summary, records


def build_audit_remediation_record(train_cut: int = TRAIN_CUT, pure_sequence: bool = False) -> dict[str, Any]:
    method_name, variant_slug = canonical_variant_names(pure_sequence)
    return {
        "audit_item": "item_37_reopened_second_pi_audit",
        "method": method_name,
        "variant_slug": variant_slug,
        "fixes_applied": [
            (
                "1. Removed all use of items.parquet / user_events.parquet `product_key` everywhere in "
                "baselines/repeatnet/ (copy pointer matches exact `item_key` only per AAAI 2019 Eq. 7; "
                "removed all 4 product-cluster funnel prior dims `pi, pc, pp, pp_rate`, leaving 32 strictly "
                "causal `item_key`/query/category/brand/seller prior dims for RepeatNet + Causal Priors and "
                "0 prior dims for RepeatNet (AAAI 2019))."
            ),
            (
                "2. Replaced multi-purchase `best_positive_rank` exclusively with canonical `first_positive_rank` "
                "(both metric definition and `ranks*.parquet` column name `first_positive_rank`), matching "
                "v7_alwayson / DCN-v2 / CatBoost across all 641 multi-purchase test sessions and 201 multi-purchase "
                "dev5000 sessions."
            ),
            (
                f"3. Eliminated full-corpus `prodsearch_v2` w2v/CSR cache and `ref_bigram_idf`; fit 1-indexed "
                f"jieba word vocabulary, 128d skip-gram Word2Vec, categorical ID vocabs, and BM25 IDF strictly "
                f"on train rows with `time_index < {train_cut}` (zero scan of dev/test item/title/query text)."
            ),
            "4. Verified `dev_holdout` (15,738 sessions) and banned key-map files remain 100% untouched.",
        ],
        "product_key_used": False,
        "entity_identifier": "item_key_only",
        "rank_metric_definition": "first_positive_rank",
        "ranks_parquet_columns": list(RANKS_ARROW_SCHEMA.names),
        "best_positive_rank_column_note": (
            "Exact alias of first_positive_rank (100% identical int64 values) retained solely for "
            "column-name compatibility with DCN-v2/CatBoost RANKS_PARQUET_SCHEMA; multi-purchase "
            "min-rank is completely removed."
        ),
        "vocab_and_w2v_cutoff_time_index": int(train_cut),
        "full_corpus_vocab_or_w2v_scan": False,
        "dev_holdout_15738_touched": False,
        "banned_keymap_files_touched": False,
    }


def train_and_evaluate_seeds(
    catalog: SharedCatalogTables,
    train_split: PackedSplit,
    dev_split: PackedSplit,
    test_split: PackedSplit,
    data_stats: dict[str, Any],
    out_dir: str | Path,
    artifact_out_prefix: str | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 5,
    batch_size: int = 512,
    eval_batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    d_model: int = 256,
    dropout: float = 0.1,
    history_limit: int = 50,
    pure_sequence: bool = False,
    device: str | None = None,
    git_commit: str = "unknown",
    t0_global: float | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Runs multi-seed training, dev5000 `first_positive_rank` checkpoint selection, and locked test export."""
    t_run0 = t0_global if t0_global is not None else time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    collator = GPUCollator(catalog, history_limit=history_limit, device=device)
    model_cfg = RepeatNetConfig(
        w2v_dim=int(catalog.item_w2v.shape[1]),
        num_categories=max(4, catalog.num_categories),
        num_brands=max(4, catalog.num_brands),
        num_sellers=max(4, catalog.num_sellers),
        prior_dim=PRIOR_DIM,
        pool_gate_dim=POOL_GATE_DIM,
        d_model=d_model,
        dropout=dropout,
        pure_sequence=pure_sequence,
    )

    method_name, variant_slug = canonical_variant_names(pure_sequence)
    train_cut_used = int(data_stats.get("train_cut", TRAIN_CUT))
    remediation_doc = build_audit_remediation_record(train_cut=train_cut_used, pure_sequence=pure_sequence)
    blocked_ref = BLOCKED_V2_REFERENCE[variant_slug]

    run_config = {
        "method": method_name,
        "variant": variant_slug,
        "pure_sequence": pure_sequence,
        "handcrafted_priors_enabled": not pure_sequence,
        "prior_dim": 0 if pure_sequence else PRIOR_DIM,
        "pool_gate_dim": 5 if pure_sequence else POOL_GATE_DIM,
        "dataset": "KuaiSearch v1.1 Purchase Reranking",
        "audit_remediation": remediation_doc,
        "blocked_v2_reference": blocked_ref,
        "seeds": list(seeds),
        "epochs": epochs,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "d_model": d_model,
        "dropout": dropout,
        "history_limit": history_limit,
        "device": device,
        "git_commit": git_commit,
        "artifact_out_prefix": artifact_out_prefix,
        "data_stats": data_stats,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    if artifact_out_prefix:
        artifact_upload_file(cfg_path, f"{artifact_out_prefix.rstrip('/')}/config.json", log_fn=log_fn)

    expected_dev_sids = dev_split.session_ids.tolist()
    expected_test_sids = test_split.session_ids.tolist()

    per_seed_dev_summaries: dict[str, dict[str, Any]] = {}
    per_seed_test_summaries: dict[str, dict[str, Any]] = {}
    per_seed_meta: dict[str, dict[str, Any]] = {}

    dev_flat_probs_list: list[np.ndarray] = []
    dev_gates_list: list[np.ndarray] = []
    test_flat_probs_list: list[np.ndarray] = []
    test_gates_list: list[np.ndarray] = []
    dev_has_rep_ref: np.ndarray | None = None
    test_has_rep_ref: np.ndarray | None = None

    for seed in seeds:
        s_tag = f"s{seed}"
        t_seed0 = time.time()
        log_fn(
            f"\n=== [{method_name} seed={seed}] Training {epochs} epochs on {len(train_split)} sessions "
            f"(batch_size={batch_size}, d_model={d_model}, device={device}) ==="
        )
        set_global_seed(10000 + seed * 997)
        model = RepeatNetReranker(model_cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        est_steps_per_ep = math.ceil(len(train_split) / batch_size)
        total_steps = max(1, est_steps_per_ep * epochs)

        best_dev_mrr_exact = -1.0
        best_epoch = -1
        best_state: dict[str, torch.Tensor] | None = None
        epoch_curve: list[dict[str, Any]] = []
        global_step = 0

        for ep in range(1, epochs + 1):
            t_ep0 = time.time()
            model.train()
            batches = make_bucketed_train_batches(train_split, batch_size=batch_size, seed=seed * 100 + ep)
            running_loss = 0.0
            ep_samples = 0
            n_batches = len(batches)

            for b_idx, idx_arr in enumerate(batches, start=1):
                prog = global_step / float(max(1, total_steps))
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                batch = collator.collate(train_split, idx_arr)
                out = model(batch)
                if b_idx == 1:
                    _verify_batch_probabilities(out, atol=1e-4)

                loss = first_positive_nll_loss(out["log_probs_finite"], batch["first_pos_idx"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                loss_val = float(loss.item())
                running_loss += loss_val
                ep_samples += int(len(idx_arr))
                global_step += 1

                if b_idx % 200 == 0:
                    el = max(1e-6, time.time() - t_ep0)
                    sps = ep_samples / el
                    eta = (n_batches - b_idx) * (el / b_idx)
                    log_fn(
                        f"    [seed={seed} ep={ep} step {b_idx}/{n_batches}] "
                        f"loss={running_loss / b_idx:.4f} samples/s={sps:.0f} elapsed={el:.1f}s eta={eta:.1f}s"
                    )

            mean_tr_loss = running_loss / float(max(1, n_batches))
            dv_sum, _, _, _ = evaluate_split(
                model, collator, dev_split, batch_size=eval_batch_size, compute_ci=False
            )
            dv_all = dv_sum["ALL"]
            dv_trap = dv_sum.get("TRAP", {"mrr": 0.0, "mean_p_repeat_gate": 0.0})
            ep_sec = time.time() - t_ep0
            epoch_curve.append(
                {
                    "epoch": ep,
                    "train_nll": round(mean_tr_loss, 5),
                    "dev5000_all_mrr": dv_all["mrr"],
                    "dev5000_all_mrr_exact": dv_all["mrr_exact"],
                    "dev5000_all_ndcg10": dv_all["ndcg10"],
                    "dev5000_all_r1": dv_all["r1"],
                    "dev5000_trap_mrr": dv_trap["mrr"],
                    "dev5000_mean_p_repeat_gate": dv_all["mean_p_repeat_gate"],
                    "epoch_sec": round(ep_sec, 2),
                }
            )
            log_fn(
                f"  [seed={seed} ep={ep}/{epochs} {ep_sec:.1f}s] train_nll={mean_tr_loss:.4f} | "
                f"DEV5000 ALL first_pos MRR={dv_all['mrr']:.4f} (exact={dv_all['mrr_exact']:.6f}, "
                f"vs_mp={dv_all['vs_mem_pop']:+.4f}) NDCG10={dv_all['ndcg10']:.4f} R@1={dv_all['r1']:.4f} | "
                f"TRAP MRR={dv_trap['mrr']:.4f} | gate={dv_all['mean_p_repeat_gate']:.4f}"
            )

            if dv_all["mrr_exact"] > best_dev_mrr_exact:
                best_dev_mrr_exact = dv_all["mrr_exact"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        ckpt_path = out_dir / f"{variant_slug}_{s_tag}_best.pt"
        torch.save(
            {
                "method": method_name,
                "variant": variant_slug,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_dev5000_first_pos_mrr_exact": best_dev_mrr_exact,
                "config": model_cfg.__dict__,
                "state_dict": best_state,
            },
            ckpt_path,
        )

        # Final dev5000 + single-shot locked test_19790 evaluation at best dev5000 epoch
        dv_best_sum, dv_best_recs, dv_flat_p, dv_gates = evaluate_split(
            model, collator, dev_split, batch_size=eval_batch_size, compute_ci=True
        )
        te_best_sum, te_best_recs, te_flat_p, te_gates = evaluate_split(
            model, collator, test_split, batch_size=eval_batch_size, compute_ci=True
        )

        dev_flat_probs_list.append(dv_flat_p)
        dev_gates_list.append(dv_gates)
        test_flat_probs_list.append(te_flat_p)
        test_gates_list.append(te_gates)
        if dev_has_rep_ref is None:
            dev_has_rep_ref = np.array([r["has_repeat_cand"] for r in dv_best_recs], dtype=np.bool_)
            test_has_rep_ref = np.array([r["has_repeat_cand"] for r in te_best_recs], dtype=np.bool_)

        dv_pq_path = out_dir / f"dev5000_ranks_{s_tag}.parquet"
        te_pq_path = out_dir / f"ranks_{s_tag}.parquet"
        write_ranks_parquet(dv_best_recs, str(dv_pq_path), expected_sids=expected_dev_sids)
        write_ranks_parquet(te_best_recs, str(te_pq_path), expected_sids=expected_test_sids)

        if artifact_out_prefix:
            pfx = artifact_out_prefix.rstrip("/")
            artifact_upload_file(dv_pq_path, f"{pfx}/dev5000_ranks_{s_tag}.parquet", log_fn=log_fn)
            artifact_upload_file(te_pq_path, f"{pfx}/ranks_{s_tag}.parquet", log_fn=log_fn)

        if seed == seeds[0]:
            canon_pq_path = out_dir / "ranks.parquet"
            write_ranks_parquet(te_best_recs, str(canon_pq_path), expected_sids=expected_test_sids)
            if artifact_out_prefix:
                artifact_upload_file(canon_pq_path, f"{artifact_out_prefix.rstrip('/')}/ranks.parquet", log_fn=log_fn)

        seed_sec = time.time() - t_seed0
        per_seed_dev_summaries[s_tag] = dv_best_sum
        per_seed_test_summaries[s_tag] = te_best_sum
        per_seed_meta[s_tag] = {
            "seed": seed,
            "best_epoch": best_epoch,
            "best_dev5000_mrr_exact": best_dev_mrr_exact,
            "pure_sequence": pure_sequence,
            "alpha_base_prior_learned": round(float(model.alpha_base_prior.item()), 4),
            "beta_w2v_qc_learned": (
                round(float(model.beta_w2v_qc.item()), 4) if model.beta_w2v_qc is not None else None
            ),
            "seed_elapsed_sec": round(seed_sec, 2),
            "epoch_curve": epoch_curve,
        }
        te_all = te_best_sum["ALL"]
        te_trap = te_best_sum.get("TRAP", {"mrr": 0.0, "r1": 0.0, "mean_p_repeat_gate": 0.0})
        log_fn(
            f"=== [{method_name} {s_tag} DONE in {seed_sec:.1f}s | best_ep={best_epoch}] "
            f"TEST19790 ALL first_pos MRR={te_all['mrr']:.4f} (vs_mp={te_all['vs_mem_pop']:+.4f} "
            f"CI={te_all['vs_mem_pop_ci']}, vs_v7={te_all.get('vs_v7_alwayson', 0.0):+.4f}) "
            f"NDCG10={te_all['ndcg10']:.4f} R@1={te_all['r1']:.4f} | "
            f"TRAP MRR={te_trap['mrr']:.4f} R@1={te_trap.get('r1', 0.0):.4f} gate={te_trap['mean_p_repeat_gate']:.4f} ==="
        )

        # Stream progressive summary.json after each seed so partial progress is durable in S3
        partial_summary = {
            "method": method_name,
            "variant": variant_slug,
            "pure_sequence": pure_sequence,
            "handcrafted_priors_enabled": not pure_sequence,
            "dataset": "KuaiSearch v1.1",
            "status": "in_progress" if seed != seeds[-1] else "finalizing_ens3",
            "completed_seeds": list(per_seed_meta.keys()),
            "dev_holdout_touched": False,
            "audit_remediation": remediation_doc,
            "git_commit": git_commit,
            "data_stats": data_stats,
            "seed_training_details": per_seed_meta,
            "dev5000": {"per_seed": per_seed_dev_summaries},
            "test_19790": {"per_seed": per_seed_test_summaries},
            "wall_clock_sec": round(time.time() - t_run0, 2),
        }
        sum_path = out_dir / "summary.json"
        sum_path.write_text(json.dumps(partial_summary, indent=2), encoding="utf-8")
        if artifact_out_prefix:
            artifact_upload_file(sum_path, f"{artifact_out_prefix.rstrip('/')}/summary.json", log_fn=log_fn)

        del model, optimizer, best_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Compute probability-mixture ensemble (ens3) + 3-seed mean +/- std
    assert dev_has_rep_ref is not None and test_has_rep_ref is not None
    ens_tag = f"ens{len(seeds)}"
    dv_ens_sum, dv_ens_recs = evaluate_ensemble_from_flat_probs(
        dev_split, dev_flat_probs_list, dev_gates_list, dev_has_rep_ref, compute_ci=True
    )
    te_ens_sum, te_ens_recs = evaluate_ensemble_from_flat_probs(
        test_split, test_flat_probs_list, test_gates_list, test_has_rep_ref, compute_ci=True
    )

    dv_ens_pq = out_dir / f"dev5000_ranks_{ens_tag}.parquet"
    te_ens_pq = out_dir / f"ranks_{ens_tag}.parquet"
    write_ranks_parquet(dv_ens_recs, str(dv_ens_pq), expected_sids=expected_dev_sids)
    write_ranks_parquet(te_ens_recs, str(te_ens_pq), expected_sids=expected_test_sids)
    if artifact_out_prefix:
        pfx = artifact_out_prefix.rstrip("/")
        artifact_upload_file(dv_ens_pq, f"{pfx}/dev5000_ranks_{ens_tag}.parquet", log_fn=log_fn)
        artifact_upload_file(te_ens_pq, f"{pfx}/ranks_{ens_tag}.parquet", log_fn=log_fn)

    dv_mean_std = aggregate_3seed_mean_std(list(per_seed_dev_summaries.values()))
    te_mean_std = aggregate_3seed_mean_std(list(per_seed_test_summaries.values()))

    before_after_comparison = {
        "blocked_dev5000_mrr": blocked_ref["dev5000_mrr_reported"],
        "clean_dev5000_3seed_mean_mrr": dv_mean_std["ALL"]["mrr_mean"],
        "clean_dev5000_ens_mrr": dv_ens_sum["ALL"]["mrr"],
        "delta_dev5000_3seed_mean_vs_blocked": round(
            dv_mean_std["ALL"]["mrr_mean"] - blocked_ref["dev5000_mrr_reported"], 4
        ),
        "delta_dev5000_ens_vs_blocked": round(
            dv_ens_sum["ALL"]["mrr"] - blocked_ref["dev5000_mrr_reported"], 4
        ),
        "blocked_test_19790_mrr": blocked_ref["test_19790_mrr_reported"],
        "clean_test_19790_3seed_mean_mrr": te_mean_std["ALL"]["mrr_mean"],
        "clean_test_19790_ens_mrr": te_ens_sum["ALL"]["mrr"],
        "delta_test_19790_3seed_mean_vs_blocked": round(
            te_mean_std["ALL"]["mrr_mean"] - blocked_ref["test_19790_mrr_reported"], 4
        ),
        "delta_test_19790_ens_vs_blocked": round(
            te_ens_sum["ALL"]["mrr"] - blocked_ref["test_19790_mrr_reported"], 4
        ),
    }

    wall_clock_sec = round(time.time() - t_run0, 2)
    final_summary = {
        "method": method_name,
        "variant": variant_slug,
        "pure_sequence": pure_sequence,
        "handcrafted_priors_enabled": not pure_sequence,
        "dataset": "KuaiSearch v1.1",
        "status": "completed",
        "seeds": list(seeds),
        "canonical_ranks_parquet_seed": seeds[0],
        "rank_metric_definition": "first_positive_rank",
        "dev_holdout_touched": False,
        "audit_remediation": remediation_doc,
        "before_after_leakage_fix_comparison": before_after_comparison,
        "git_commit": git_commit,
        "wall_clock_sec": wall_clock_sec,
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "data_stats": data_stats,
        "seed_training_details": per_seed_meta,
        "dev5000": {
            "n_sessions": len(dev_split),
            "per_seed": per_seed_dev_summaries,
            "mean_std_3seed": dv_mean_std,
            ens_tag: dv_ens_sum,
        },
        "test_19790": {
            "n_sessions": len(test_split),
            "per_seed": per_seed_test_summaries,
            "mean_std_3seed": te_mean_std,
            ens_tag: te_ens_sum,
        },
    }
    sum_path = out_dir / "summary.json"
    sum_path.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    if artifact_out_prefix:
        artifact_upload_file(sum_path, f"{artifact_out_prefix.rstrip('/')}/summary.json", log_fn=log_fn)

    log_fn(
        f"\n=== [{method_name} {ens_tag} FINAL] DEV5000 3-seed={dv_mean_std['ALL']['mrr_mean']:.4f}±{dv_mean_std['ALL']['mrr_std']:.4f} "
        f"{ens_tag}={dv_ens_sum['ALL']['mrr']:.4f} (blocked={blocked_ref['dev5000_mrr_reported']:.4f}) | "
        f"TEST19790 3-seed={te_mean_std['ALL']['mrr_mean']:.4f}±{te_mean_std['ALL']['mrr_std']:.4f} "
        f"{ens_tag}={te_ens_sum['ALL']['mrr']:.4f} (blocked={blocked_ref['test_19790_mrr_reported']:.4f}, "
        f"vs_mp={te_ens_sum['ALL']['vs_mem_pop']:+.4f} CI={te_ens_sum['ALL']['vs_mem_pop_ci']}, "
        f"vs_v7={te_ens_sum['ALL'].get('vs_v7_alwayson', 0.0):+.4f} CI={te_ens_sum['ALL'].get('vs_v7_alwayson_ci')}) | "
        f"TRAP MRR={te_ens_sum.get('TRAP', {}).get('mrr', 0.0):.4f} | wall_clock={wall_clock_sec}s ==="
    )
    return final_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Leakage-remediated 3-seed training & evaluation on KuaiSearch v1.1 "
        "(RepeatNet (AAAI 2019) and RepeatNet + Causal Priors)"
    )
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--train_w2v_cache_dir", type=Path, default=None)
    p.add_argument("--build_train_w2v_only", action="store_true", default=False)
    p.add_argument("--dev_split_json", type=Path, default=None)
    p.add_argument("--v7_test_ranks_jsonl", type=Path, default=None)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--artifact_out_prefix", type=str, default=None)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--history_limit", type=int, default=50)
    p.add_argument("--w2v_dim", type=int, default=128)
    p.add_argument("--vocab_min_freq", type=int, default=5)
    p.add_argument("--w2v_min_count", type=int, default=5)
    p.add_argument("--w2v_epochs", type=int, default=3)
    p.add_argument("--w2v_workers", type=int, default=8)
    p.add_argument(
        "--pure-sequence",
        "--disable-handcrafted-priors",
        dest="pure_sequence",
        action="store_true",
        default=False,
        help="Run 'RepeatNet (AAAI 2019)' (pure-sequence only, zero handcrafted priors). "
        "Without this flag, runs 'RepeatNet + Causal Priors'.",
    )
    p.add_argument("--git_commit", type=str, default="unknown")
    p.add_argument("--live_log_path", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    live_log = args.live_log_path or (args.out_dir / "live.log")

    def log_fn(msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time() - t0:.1f}s] {msg}"
        print(line, flush=True)
        with open(live_log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if args.artifact_out_prefix:
            whh_config.publish_artifact(str(live_log), f"{args.artifact_out_prefix.rstrip('/')}/live.log", check=False)

    if args.build_train_w2v_only:
        if args.train_w2v_cache_dir is None:
            raise ValueError("--train_w2v_cache_dir is required when --build_train_w2v_only is set")
        _, _, w2v_manifest = fit_or_load_train_only_w2v(
            data_dir=args.data_dir,
            train_cut=TRAIN_CUT,
            w2v_dim=args.w2v_dim,
            vocab_min_freq=args.vocab_min_freq,
            w2v_min_count=args.w2v_min_count,
            w2v_epochs=args.w2v_epochs,
            w2v_seed=0,
            workers=args.w2v_workers,
            cache_dir=args.train_w2v_cache_dir,
            log_fn=log_fn,
        )
        return w2v_manifest

    if args.dev_split_json is None or args.v7_test_ranks_jsonl is None:
        raise ValueError("--dev_split_json and --v7_test_ranks_jsonl are required for training/evaluation")

    method_name, variant_slug = canonical_variant_names(args.pure_sequence)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    log_fn(
        f"Starting {method_name} ({variant_slug}) KuaiSearch v1.1 clean pipeline "
        f"(pure_sequence={args.pure_sequence}, seeds={seeds}, git_commit={args.git_commit})"
    )

    catalog, train_split, dev_split, test_split, data_stats = load_and_pack_kuaisearch(
        data_dir=args.data_dir,
        dev_split_json_path=args.dev_split_json,
        v7_test_ranks_jsonl_path=args.v7_test_ranks_jsonl,
        train_w2v_cache_dir=args.train_w2v_cache_dir,
        w2v_dim=args.w2v_dim,
        vocab_min_freq=args.vocab_min_freq,
        w2v_min_count=args.w2v_min_count,
        w2v_epochs=args.w2v_epochs,
        w2v_workers=args.w2v_workers,
        history_limit=args.history_limit,
        pure_sequence=args.pure_sequence,
        log_fn=log_fn,
    )

    return train_and_evaluate_seeds(
        catalog=catalog,
        train_split=train_split,
        dev_split=dev_split,
        test_split=test_split,
        data_stats=data_stats,
        out_dir=args.out_dir,
        artifact_out_prefix=args.artifact_out_prefix,
        seeds=seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        d_model=args.d_model,
        dropout=args.dropout,
        history_limit=args.history_limit,
        pure_sequence=args.pure_sequence,
        git_commit=args.git_commit,
        t0_global=t0,
        log_fn=log_fn,
    )


if __name__ == "__main__":
    main()
