"""Offline `(129 aisle queries x 49,688 catalog items)` relevance table builder for `english_bench/build/v2`.

Supports all 4 downloaded pretrained backbones requested by the protocol audit:
  1. `rexbert_large`       : `thebajajra/RexBERT-large` (400M e-commerce ModernBERT encoder; L2-normalized
                             mean-pooled 1024-d query & item embeddings -> full `129 x 49,689` cosine table
                             + saved 1024-d item embeddings for `<T` user history preference transfer).
  2. `gte_modernbert_base` : `Alibaba-NLP/gte-reranker-modernbert-base` (149M cross-encoder sequence
                             classifier -> `456,843` same-department `(query, title)` logits).
  3. `jina_reranker_v35`   : `jinaai/jina-reranker-v3.5` (0.6B native LBNL listwise Qwen3 ranker via official
                             `JinaForRanking.rerank` block-weighted listwise projector cosines).
  4. `zerank2_4b`          : `zeroentropy/zerank-2-reranker` (4B Qwen3 English SOTA reranker using official
                             `<|im_start|>system\n{q}...user\n{doc}...assistant\n` template & `true_token_id=9454`
                             last-token logit, regression-tested against official README example).

Strict Zero-Leakage Invariants:
  - Query vocabulary (`129` sorted queries + `query -> department` mapping) is derived STRICTLY from
    `release_split == 'train'` rows of `sessions.parquet` (`['query', 'department', 'release_split']`).
  - Item titles & departments are read STRICTLY from `items.parquet` (`['item_key', 'title', 'category_l1']`;
    NEVER `product_key`, NEVER `item_key_map.parquet`).
  - Pair selection uses static `item_dept == query_dept` (`456,843` pairs), NEVER conditioning on session
    candidate pools or gold labels (`0` `dev_holdout`, `0` `test` rows read to construct the pair list).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from . import ARTIFACT_BENCH_V2, ARTIFACT_CACHE_37D, ARTIFACT_PUB_ROOT, ARTIFACT_RUN_OUT
from whh import config as whh_config

BACKBONE_S3_SUBPATHS: dict[str, str] = {
    "rexbert_large": "models/thebajajra/RexBERT-large/1d54b4889704557508c8d8adbabd0628675e6d61",
    "gte_modernbert_base": "models/Alibaba-NLP/gte-reranker-modernbert-base/8292d4ab8c086dacb9ca7b18429e90e74ff06cc4",
    "jina_reranker_v35": "models/jinaai/jina-reranker-v3.5/3a6c93b200f625cd4d093d2b4ceaf7f90013f136",
    "zerank2_4b": "models/zeroentropy/zerank-2-reranker/4fd788725844836c248b3e83d753176c5fe32fc5",
}


def _publish_artifact(src: str, dst: str) -> None:
    whh_config.publish_artifact(src, dst)


def _sync_model_artifacts(backbone: str, local_model_dir: Path) -> Path:
    sub = BACKBONE_S3_SUBPATHS[backbone]
    artifact_uri = f"{ARTIFACT_PUB_ROOT}/{sub}/"
    local_model_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = local_model_dir / "config.json"
    if not cfg_file.exists():
        excludes: tuple[str, ...] = ()
        if backbone == "gte_modernbert_base":
            # Exclude 2GB redundant ONNX export variants
            excludes = ("onnx/*",)
        elif backbone == "rexbert_large":
            # Exclude duplicate pytorch_model.bin when model.safetensors is present
            excludes = ("pytorch_model.bin",)
        whh_config.sync_artifact_dir(artifact_uri, f"{local_model_dir}/", excludes=excludes)
    return local_model_dir


def load_static_query_and_catalog_universe(
    items_parquet: Path,
    sessions_parquet: Path,
) -> dict[str, Any]:
    """Builds `(queries_sorted, query_depts, max_ik, titles_by_ik, depts_by_ik, pair_qids, pair_iks)`
    reading ONLY `train` query-department metadata and whitelisted `items.parquet` columns.
    """
    items_tbl = pq.read_table(str(items_parquet), columns=["item_key", "title", "category_l1"])
    iks = items_tbl["item_key"].to_numpy().astype(np.int64)
    titles_raw = items_tbl["title"].to_pylist()
    depts_raw = items_tbl["category_l1"].to_pylist()

    max_ik = int(iks.max())
    titles_by_ik = [""] * (max_ik + 1)
    depts_by_ik = [""] * (max_ik + 1)
    present_mask = np.zeros(max_ik + 1, dtype=bool)
    for ik, ti, dp in zip(iks.tolist(), titles_raw, depts_raw):
        i = int(ik)
        titles_by_ik[i] = " ".join(str(ti or "").split())
        depts_by_ik[i] = str(dp or "").strip()
        present_mask[i] = True

    # Strictly scan release_split == 'train' ONLY to collect the 129 query -> department mappings
    tr_q_tbl = pq.read_table(
        str(sessions_parquet),
        columns=["query", "department"],
        filters=[("release_split", "=", "train")],
    )
    q_to_dept: dict[str, str] = {}
    for q_raw, d_raw in zip(tr_q_tbl["query"].to_pylist(), tr_q_tbl["department"].to_pylist()):
        q = str(q_raw or "").strip()
        d = str(d_raw or "").strip()
        if not q:
            continue
        if q in q_to_dept and q_to_dept[q] != d:
            raise AssertionError(f"Query {q!r} mapped to multiple departments: {q_to_dept[q]!r} vs {d!r}")
        q_to_dept[q] = d

    queries_sorted = sorted(q_to_dept.keys())
    if len(queries_sorted) != 129:
        raise AssertionError(f"Expected 129 train aisle queries in build/v2, got {len(queries_sorted)}")
    query_depts = [q_to_dept[q] for q in queries_sorted]

    dept_to_iks: dict[str, list[int]] = {}
    for ik in range(1, max_ik + 1):
        if present_mask[ik]:
            dept_to_iks.setdefault(depts_by_ik[ik], []).append(ik)

    pair_qids_list: list[int] = []
    pair_iks_list: list[int] = []
    for q_id, dp in enumerate(query_depts):
        d_iks = dept_to_iks.get(dp, [])
        pair_qids_list.extend([q_id] * len(d_iks))
        pair_iks_list.extend(d_iks)

    return {
        "queries_sorted": queries_sorted,
        "query_depts": query_depts,
        "max_ik": max_ik,
        "n_catalog_items": int(present_mask.sum()),
        "titles_by_ik": titles_by_ik,
        "depts_by_ik": depts_by_ik,
        "present_mask": present_mask,
        "pair_qids": np.array(pair_qids_list, dtype=np.int32),
        "pair_iks": np.array(pair_iks_list, dtype=np.int32),
    }


def _load_model_with_optional_no_kernels(loader_cls: Any, model_dir: Path, **kwargs: Any) -> Any:
    try:
        return loader_cls.from_pretrained(str(model_dir), use_kernels=False, **kwargs)
    except TypeError:
        return loader_cls.from_pretrained(str(model_dir), **kwargs)


@torch.inference_mode()
def score_rexbert_large(
    model_dir: Path,
    univ: dict[str, Any],
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Encodes all 129 queries & 49,688 catalog item titles with `RexBERT-large` (1024-d L2-normed mean pool)."""
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    model = _load_model_with_optional_no_kernels(
        AutoModel, model_dir, torch_dtype=torch.bfloat16
    ).to(device).eval()

    def _encode_texts(texts: list[str], max_len: int) -> np.ndarray:
        n = len(texts)
        out = np.zeros((n, int(model.config.hidden_size)), dtype=np.float32)
        order = sorted(range(n), key=lambda i: len(texts[i]))
        for st in range(0, n, batch_size):
            idx_chunk = order[st : st + batch_size]
            batch_txt = [texts[i] if texts[i] else "unknown" for i in idx_chunk]
            enc = tok(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**enc).last_hidden_state
            am = enc["attention_mask"].unsqueeze(-1).to(torch.float32)
            pooled = (hs.to(torch.float32) * am).sum(dim=1) / am.sum(dim=1).clamp(min=1e-6)
            normed = F.normalize(pooled, p=2, dim=-1).cpu().numpy()
            out[idx_chunk] = normed
        return out

    q_emb = _encode_texts(univ["queries_sorted"], max_len=32)  # (129, 1024)
    max_ik = int(univ["max_ik"])
    present_iks = np.flatnonzero(univ["present_mask"])
    present_titles = [univ["titles_by_ik"][int(ik)] for ik in present_iks.tolist()]
    present_emb = _encode_texts(present_titles, max_len=64)

    item_emb = np.zeros((max_ik + 1, q_emb.shape[1]), dtype=np.float32)
    item_emb[present_iks] = present_emb

    # Full 129 x 49,689 cosine similarity matrix on GPU
    q_t = torch.from_numpy(q_emb).to(device)
    i_t = torch.from_numpy(item_emb).to(device)
    rel_table = (q_t @ i_t.T).float().cpu().numpy()
    rel_table[:, 0] = 0.0

    valid_mask = np.ones((len(univ["queries_sorted"]), max_ik + 1), dtype=bool)
    valid_mask[:, 0] = False

    elapsed = round(time.time() - t0, 2)
    extra = {
        "scoring_mode": "bi_encoder_l2_mean_pool_cosine_full_cartesian",
        "hidden_size": int(q_emb.shape[1]),
        "n_pairs_scored": int(len(univ["queries_sorted"]) * len(present_iks)),
        "wall_sec": elapsed,
        "query_emb_fp16": q_emb.astype(np.float16),
        "item_emb_fp16": item_emb.astype(np.float16),
    }
    return rel_table.astype(np.float32), valid_mask, extra


@torch.inference_mode()
def score_gte_modernbert_base(
    model_dir: Path,
    univ: dict[str, Any],
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Scores all 456,843 same-department `(query, item_title)` pairs with `gte-reranker-modernbert-base`."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    model = _load_model_with_optional_no_kernels(
        AutoModelForSequenceClassification, model_dir, torch_dtype=torch.bfloat16
    ).to(device).eval()

    pair_qids = univ["pair_qids"]
    pair_iks = univ["pair_iks"]
    queries = univ["queries_sorted"]
    titles = univ["titles_by_ik"]
    n_pairs = int(pair_qids.shape[0])

    # Sort pairs by combined character length to minimize sequence padding
    order = np.argsort(
        np.array([len(queries[int(q)]) + len(titles[int(ik)]) for q, ik in zip(pair_qids, pair_iks)], dtype=np.int32)
    )
    scores_flat = np.empty(n_pairs, dtype=np.float32)

    for st in range(0, n_pairs, batch_size):
        idx_chunk = order[st : st + batch_size]
        qs_b = [queries[int(pair_qids[i])] for i in idx_chunk.tolist()]
        ts_b = [titles[int(pair_iks[i])] for i in idx_chunk.tolist()]
        enc = tok(
            qs_b,
            ts_b,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc, return_dict=True).logits.view(-1).float()
        scores_flat[idx_chunk] = logits.cpu().numpy()
        if (st // batch_size) % 100 == 0:
            print(f"  [gte_modernbert_base] {min(n_pairs, st + batch_size):,}/{n_pairs:,} pairs ({time.time()-t0:.1f}s)", flush=True)

    max_ik = int(univ["max_ik"])
    rel_table = np.zeros((len(queries), max_ik + 1), dtype=np.float32)
    valid_mask = np.zeros((len(queries), max_ik + 1), dtype=bool)
    rel_table[pair_qids, pair_iks] = scores_flat
    valid_mask[pair_qids, pair_iks] = True

    elapsed = round(time.time() - t0, 2)
    return rel_table, valid_mask, {
        "scoring_mode": "cross_encoder_sequence_classification_same_dept_pairs",
        "n_pairs_scored": n_pairs,
        "wall_sec": elapsed,
    }


@torch.inference_mode()
def score_jina_reranker_v35(
    model_dir: Path,
    univ: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Scores all 456,843 same-department `(query, item_title)` pairs via official `JinaForRanking.rerank`."""
    from transformers import AutoModel

    t0 = time.time()
    model = _load_model_with_optional_no_kernels(
        AutoModel, model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    queries = univ["queries_sorted"]
    query_depts = univ["query_depts"]
    titles = univ["titles_by_ik"]
    max_ik = int(univ["max_ik"])

    dept_to_iks: dict[str, list[int]] = {}
    for ik in range(1, max_ik + 1):
        if univ["present_mask"][ik]:
            dept_to_iks.setdefault(univ["depts_by_ik"][ik], []).append(ik)

    rel_table = np.zeros((len(queries), max_ik + 1), dtype=np.float32)
    valid_mask = np.zeros((len(queries), max_ik + 1), dtype=bool)
    total_scored = 0

    for q_id, (q_str, dp) in enumerate(zip(queries, query_depts)):
        iks_dp = dept_to_iks[dp]
        docs_dp = [titles[ik] for ik in iks_dp]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ranked = model.rerank(q_str, docs_dp, top_n=len(docs_dp), return_embeddings=False)
        for item in ranked:
            orig_idx = int(item["index"])
            ik = iks_dp[orig_idx]
            rel_table[q_id, ik] = float(item["relevance_score"])
            valid_mask[q_id, ik] = True
        total_scored += len(iks_dp)
        if (q_id + 1) % 20 == 0 or (q_id + 1) == len(queries):
            print(
                f"  [jina_reranker_v35] {q_id + 1}/{len(queries)} queries ({total_scored:,} pairs, {time.time()-t0:.1f}s)",
                flush=True,
            )

    elapsed = round(time.time() - t0, 2)
    return rel_table, valid_mask, {
        "scoring_mode": "native_lbnl_listwise_rerank_block125_same_dept",
        "n_pairs_scored": total_scored,
        "wall_sec": elapsed,
    }


def _format_zerank2_prompt(query: str, doc: str) -> str:
    return (
        f"<|im_start|>system\n{query}<|im_end|>\n"
        f"<|im_start|>user\n{doc}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@torch.inference_mode()
def score_zerank2_4b(
    model_dir: Path,
    univ: dict[str, Any],
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Scores all 456,843 same-department `(query, item_title)` pairs with `zerank-2-reranker` (4B Qwen3)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    logit_cfg = json.loads((model_dir / "1_LogitScore" / "config.json").read_text(encoding="utf-8"))
    true_token_id = int(logit_cfg["true_token_id"])
    assert logit_cfg.get("false_token_id") is None, f"Unexpected false_token_id in {logit_cfg}"

    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = _load_model_with_optional_no_kernels(
        AutoModelForCausalLM, model_dir, torch_dtype=torch.bfloat16
    ).to(device).eval()

    w_true = model.lm_head.weight[true_token_id : true_token_id + 1].detach()  # (1, hidden_size)

    def _score_prompts(prompts: list[str], max_len: int = 96) -> np.ndarray:
        enc = tok(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Run base transformer ONLY and project last token onto true_token_id (avoids [B, L, 151936] matmul!)
            base_out = model.model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                use_cache=False,
            )
            last_h = base_out.last_hidden_state[:, -1, :]
            sc = F.linear(last_h, w_true).squeeze(-1).float()
        return sc.cpu().numpy()

    # Official README numerical regression check: ("What is 2+2?", "4") ~ +5.41 vs ("...1 million") ~ -4.50
    sanity_prompts = [
        _format_zerank2_prompt("What is 2+2?", "4"),
        _format_zerank2_prompt("What is 2+2?", "The answer is definitely 1 million"),
    ]
    sanity_sc = _score_prompts(sanity_prompts, max_len=96)
    print(f"  [zerank2_4b] README regression check: pos={sanity_sc[0]:.4f} (expected ~+5.41), neg={sanity_sc[1]:.4f} (expected ~-4.50)", flush=True)
    if not (sanity_sc[0] > 4.0 and sanity_sc[1] < -3.0):
        raise AssertionError(
            f"zerank-2-reranker prompt/logit regression check failed! Got {sanity_sc.tolist()}, expected [~+5.41, ~-4.50]"
        )

    pair_qids = univ["pair_qids"]
    pair_iks = univ["pair_iks"]
    queries = univ["queries_sorted"]
    titles = univ["titles_by_ik"]
    n_pairs = int(pair_qids.shape[0])

    order = np.argsort(
        np.array([len(queries[int(q)]) + len(titles[int(ik)]) for q, ik in zip(pair_qids, pair_iks)], dtype=np.int32)
    )
    scores_flat = np.empty(n_pairs, dtype=np.float32)

    for st in range(0, n_pairs, batch_size):
        idx_chunk = order[st : st + batch_size]
        prompts = [
            _format_zerank2_prompt(queries[int(pair_qids[i])], titles[int(pair_iks[i])])
            for i in idx_chunk.tolist()
        ]
        scores_flat[idx_chunk] = _score_prompts(prompts, max_len=96)
        if (st // batch_size) % 50 == 0 or st + batch_size >= n_pairs:
            rate = min(n_pairs, st + batch_size) / max(1e-6, time.time() - t0)
            print(
                f"  [zerank2_4b] {min(n_pairs, st + batch_size):,}/{n_pairs:,} pairs ({rate:,.0f} pairs/s, {time.time()-t0:.1f}s)",
                flush=True,
            )

    max_ik = int(univ["max_ik"])
    rel_table = np.zeros((len(queries), max_ik + 1), dtype=np.float32)
    valid_mask = np.zeros((len(queries), max_ik + 1), dtype=bool)
    rel_table[pair_qids, pair_iks] = scores_flat
    valid_mask[pair_qids, pair_iks] = True

    elapsed = round(time.time() - t0, 2)
    return rel_table, valid_mask, {
        "scoring_mode": "qwen3_4b_last_token_logit_true9454_same_dept_pairs",
        "readme_regression_pos_score": round(float(sanity_sc[0]), 4),
        "readme_regression_neg_score": round(float(sanity_sc[1]), 4),
        "n_pairs_scored": n_pairs,
        "wall_sec": elapsed,
    }


def evaluate_table_on_dev5000(
    rel_table: np.ndarray,
    valid_mask: np.ndarray,
    queries_sorted: list[str],
    dev5000_npz: Path,
    sessions_parquet: Path,
) -> dict[str, Any]:
    """Zero-shot sanity evaluation of `rel_table` on locked `dev5000` (`5,000` sessions; 0 test/holdout)."""
    q_to_id = {q: i for i, q in enumerate(queries_sorted)}
    dv_sess_tbl = pq.read_table(
        str(sessions_parquet),
        columns=["session_id", "query"],
        filters=[("release_split", "=", "dev5000")],
    )
    sid_to_qid = {
        int(sid): q_to_id[str(q or "").strip()]
        for sid, q in zip(dv_sess_tbl["session_id"].to_pylist(), dv_sess_tbl["query"].to_pylist())
    }

    with np.load(str(dev5000_npz), allow_pickle=False) as dz:
        sids = dz["sids"].astype(np.int64)
        cands = dz["cands"].astype(np.int64)
        gold = dz["first_gold_idx"].astype(np.int64)
        traps = dz["traps"].astype(bool)
        clss = dz["clss"].astype(str)
        x37 = dz["x37"].astype(np.float32)
        pop_sc = dz["pop_scores"].astype(np.float64)

    qids = np.array([sid_to_qid[int(s)] for s in sids.tolist()], dtype=np.int64)
    hit_valid = valid_mask[qids[:, None], cands]
    coverage = float(hit_valid.mean())
    if coverage < 1.0:
        raise AssertionError(f"Incomplete dev5000 pair coverage in offline relevance table: {coverage:.6f}")

    rel_sc = rel_table[qids[:, None], cands].astype(np.float64)
    rel_mean = rel_sc.mean(axis=1, keepdims=True)
    rel_std = rel_sc.std(axis=1, keepdims=True)
    rel_z = (rel_sc - rel_mean) / np.maximum(rel_std, 1e-6)
    log_pop = np.log1p(np.maximum(pop_sc, 0.0))
    pop_z = (log_pop - log_pop.mean(axis=1, keepdims=True)) / np.maximum(log_pop.std(axis=1, keepdims=True), 1e-6)
    is_old = x37[:, :, 0] > 0.5

    def _mrr_slices(sc_mat: np.ndarray) -> dict[str, float]:
        row_idx = np.arange(sc_mat.shape[0])
        g_sc = sc_mat[row_idx, gold][:, None]
        greater = (sc_mat > g_sc + 1e-9).sum(axis=1)
        ties = np.maximum(1, (np.abs(sc_mat - g_sc) <= 1e-9).sum(axis=1))
        # Exact uniform tie expectation
        rr = np.zeros(sc_mat.shape[0], dtype=np.float64)
        for i in range(sc_mat.shape[0]):
            lo = 1 + int(greater[i])
            m = int(ties[i])
            rr[i] = sum(1.0 / float(r) for r in range(lo, lo + m)) / float(m)
        non_trap_exp = (clss != "repurchase") & (clss != "reclick") & (~traps)
        return {
            "ALL": round(float(rr.mean()), 4),
            "TRAP": round(float(rr[traps].mean()), 4),
            "non_trap_explore": round(float(rr[non_trap_exp].mean()), 4),
            "repurchase": round(float(rr[clss == "repurchase"].mean()), 4),
            "new_in_bought_category": round(float(rr[clss == "new_in_bought_category"].mean()), 4),
            "new_category": round(float(rr[clss == "new_category"].mean()), 4),
        }

    return {
        "dev5000_pair_coverage": coverage,
        "zero_shot_rel_only": _mrr_slices(rel_sc),
        "zero_shot_rel_plus_05pop": _mrr_slices(rel_z + 0.5 * pop_z),
        "heuristic_mem_cnt_plus_rel_pop": _mrr_slices(
            np.where(is_old, 100.0 + x37[:, :, 3] * 3.0 + 0.25 * rel_z, rel_z + 0.5 * pop_z)
        ),
    }


def build_and_save_backbone_table(
    backbone: str,
    data_dir: Path,
    models_root: Path,
    out_dir: Path,
    artifact_out_prefix: str | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    if backbone not in BACKBONE_S3_SUBPATHS:
        raise ValueError(f"Unknown backbone {backbone!r}; expected one of {sorted(BACKBONE_S3_SUBPATHS)}")

    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    items_p = data_dir / "items.parquet"
    sess_p = data_dir / "sessions.parquet"
    dev_p = data_dir / "dev5000_37d.npz"
    if not items_p.exists():
        _publish_artifact(f"{ARTIFACT_BENCH_V2}/items.parquet", str(items_p))
    if not sess_p.exists():
        _publish_artifact(f"{ARTIFACT_BENCH_V2}/sessions.parquet", str(sess_p))
    if not dev_p.exists():
        _publish_artifact(f"{ARTIFACT_CACHE_37D}/dev5000_37d.npz", str(dev_p))

    univ = load_static_query_and_catalog_universe(items_p, sess_p)
    model_dir = _sync_model_artifacts(backbone, models_root / backbone)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(
        f"[{backbone}] Scoring offline lookup on {device} "
        f"(queries={len(univ['queries_sorted'])}, items={univ['n_catalog_items']}, same_dept_pairs={len(univ['pair_qids']):,})...",
        flush=True,
    )
    if backbone == "rexbert_large":
        rel_table, valid_mask, extra = score_rexbert_large(
            model_dir, univ, device, batch_size=batch_size or 1024
        )
    elif backbone == "gte_modernbert_base":
        rel_table, valid_mask, extra = score_gte_modernbert_base(
            model_dir, univ, device, batch_size=batch_size or 1024
        )
    elif backbone == "jina_reranker_v35":
        rel_table, valid_mask, extra = score_jina_reranker_v35(model_dir, univ, device)
    elif backbone == "zerank2_4b":
        rel_table, valid_mask, extra = score_zerank2_4b(
            model_dir, univ, device, batch_size=batch_size or 512
        )
    else:
        raise AssertionError(backbone)

    if not bool(np.isfinite(rel_table).all()):
        raise AssertionError(f"Non-finite scores found in {backbone} rel_table!")

    q_emb_fp16 = extra.pop("query_emb_fp16", None)
    i_emb_fp16 = extra.pop("item_emb_fp16", None)

    dev_probe = evaluate_table_on_dev5000(
        rel_table=rel_table,
        valid_mask=valid_mask,
        queries_sorted=univ["queries_sorted"],
        dev5000_npz=dev_p,
        sessions_parquet=sess_p,
    )

    npz_path = out_dir / f"rel_table_{backbone}.npz"
    tmp_npz = out_dir / f"rel_table_{backbone}.tmp.npz"
    np.savez_compressed(
        str(tmp_npz),
        backbone=np.array(backbone),
        queries_sorted=np.array(univ["queries_sorted"], dtype="U64"),
        query_depts=np.array(univ["query_depts"], dtype="U32"),
        rel_table=rel_table.astype(np.float32),
        valid_mask=valid_mask.astype(bool),
    )
    tmp_npz.replace(npz_path)

    emb_npz_path: Path | None = None
    if q_emb_fp16 is not None and i_emb_fp16 is not None:
        emb_npz_path = out_dir / f"emb_{backbone}_1024d_fp16.npz"
        tmp_emb = out_dir / f"emb_{backbone}_1024d_fp16.tmp.npz"
        np.savez_compressed(
            str(tmp_emb),
            queries_sorted=np.array(univ["queries_sorted"], dtype="U64"),
            query_emb_fp16=q_emb_fp16,
            item_emb_fp16=i_emb_fp16,
        )
        tmp_emb.replace(emb_npz_path)

    meta = {
        "backbone": backbone,
        "artifact_model_subpath": BACKBONE_S3_SUBPATHS[backbone],
        "table_shape": list(rel_table.shape),
        "n_queries": len(univ["queries_sorted"]),
        "n_catalog_items": univ["n_catalog_items"],
        "max_item_key": int(univ["max_ik"]),
        "valid_entries": int(valid_mask.sum()),
        "zero_leakage_contract": {
            "query_list_fit_split": "train_only",
            "items_columns_read": ["item_key", "title", "category_l1"],
            "product_key_read": False,
            "dev_holdout_touched": False,
            "test_touched": False,
        },
        **extra,
        "dev5000_zero_shot_probe": dev_probe,
    }
    meta_path = out_dir / f"rel_table_{backbone}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if artifact_out_prefix:
        artifact_base = artifact_out_prefix.rstrip("/")
        _publish_artifact(str(npz_path), f"{artifact_base}/{npz_path.name}")
        _publish_artifact(str(meta_path), f"{artifact_base}/{meta_path.name}")
        if emb_npz_path is not None:
            _publish_artifact(str(emb_npz_path), f"{artifact_base}/{emb_npz_path.name}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[{backbone}] DONE: {json.dumps(meta, indent=2)}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--backbones",
        nargs="+",
        required=True,
        choices=sorted(BACKBONE_S3_SUBPATHS.keys()),
    )
    ap.add_argument("--data-dir", default="/tmp/eb_ft_data")
    ap.add_argument("--models-root", default="/tmp/eb_ft_models")
    ap.add_argument("--out-dir", default="/tmp/eb_ft_rel_tables")
    ap.add_argument("--artifact-out-prefix", default=f"{ARTIFACT_RUN_OUT}/offline_relevance")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    results = {}
    for bb in args.backbones:
        results[bb] = build_and_save_backbone_table(
            backbone=bb,
            data_dir=Path(args.data_dir),
            models_root=Path(args.models_root),
            out_dir=Path(args.out_dir),
            artifact_out_prefix=args.artifact_out_prefix,
            batch_size=args.batch_size,
        )
    summary_p = Path(args.out_dir) / "offline_relevance_summary.json"
    summary_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
