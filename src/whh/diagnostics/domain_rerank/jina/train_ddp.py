"""8x L40S DDP Native Listwise Fine-Tuner, 15-Min `dev5000` Evaluator, & 2-Fold User-Disjoint OOF Exporter for `jina-reranker-v3.5`."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from . import cgroup_mem_gb, format_cst_eta, publish_artifact, artifact_sync, verify_artifact_nonempty
from .data_788k import MmapPureTextCache
from .metrics_oof import (
    build_records_from_flat_scores,
    first_positive_rank_from_scores,
    run_w0plus_5fold_user_oof_fusion,
    summarize_dev5000_records,
    write_dev5000_ranks_parquet,
)
from .modeling_jina_ddp import (
    JinaListwiseDomainReranker,
    compute_masked_multipos_listwise_ce,
    format_jina_listwise_prompt,
    inject_lora_r32_all_linear,
    remap_positives_after_label_blind_slice,
    select_label_blind_candidates,
)


def _identity_collate(batch: list[Any]) -> Any:
    return batch[0]


class PreTokenizedStepDataset(Dataset):
    """CPU DataLoader worker pre-formatting & pre-tokenizing each DDP rank's `sessions_per_gpu_step` sessions."""

    def __init__(
        self,
        cache_dir: str | Path,
        tokenizer_dir: str | Path,
        step_row_matrix: np.ndarray,
        epoch: int,
        seed: int,
        max_train_cands: int = 250,
        block_size: int = 125,
        use_batched_prompts: bool = True,
        max_batch_cands: int = 128,
        max_batch_sessions: int = 4,
    ) -> None:
        self.cache_dir = str(cache_dir)
        self.tokenizer_dir = str(tokenizer_dir)
        self.step_row_matrix = np.asarray(step_row_matrix, dtype=np.int64)  # [n_steps, sess_per_gpu]
        self.epoch = int(epoch)
        self.seed = int(seed)
        self.max_train_cands = int(max_train_cands)
        self.block_size = int(block_size)
        self.use_batched_prompts = bool(use_batched_prompts)
        self.max_batch_cands = int(max_batch_cands)
        self.max_batch_sessions = int(max_batch_sessions)
        self._cache: MmapPureTextCache | None = None
        self._tok: Any = None

    def _lazy_init(self) -> None:
        if self._cache is None:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            self._cache = MmapPureTextCache(self.cache_dir)
            self._tok = AutoTokenizer.from_pretrained(self.tokenizer_dir, trust_remote_code=True)
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self._tok.padding_side = "left"

    def __len__(self) -> int:
        return int(self.step_row_matrix.shape[0])

    def __getitem__(self, step_idx: int) -> dict[str, Any]:
        self._lazy_init()
        assert self._cache is not None and self._tok is not None
        row_ids = self.step_row_matrix[step_idx].tolist()

        items: list[tuple[int, str, list[str], np.ndarray, float]] = []
        for r_i in row_ids:
            sid, q_str, docs, pos_idx, weight = self._cache.get_train_session_texts_and_labels(int(r_i))
            sel_cands = select_label_blind_candidates(
                n_cands=len(docs),
                max_cands=self.max_train_cands,
                seed=self.seed,
                epoch=self.epoch,
                session_id=sid,
            )
            if sel_cands is not None:
                docs = [docs[int(ci)] for ci in sel_cands.tolist()]
                pos_idx = remap_positives_after_label_blind_slice(pos_idx, sel_cands)
            items.append((len(docs), q_str, docs, pos_idx, weight))

        # Sort by candidate count so packed microbatches have minimal left-padding
        items.sort(key=lambda x: x[0])

        sub_batches: list[dict[str, Any]] = []
        tot_tokens = 0
        cur_group: list[tuple[int, str, list[str], np.ndarray, float]] = []
        cur_cands = 0

        def _flush_single_block_group(grp: list[tuple[int, str, list[str], np.ndarray, float]]) -> None:
            nonlocal tot_tokens
            if not grp:
                return
            prompts = [format_jina_listwise_prompt(q, d) for _, q, d, _, _ in grp]
            enc = self._tok(text=prompts, padding=(len(prompts) > 1), return_tensors="pt")
            tot_tokens += int(enc["input_ids"].numel())
            sub_batches.append(
                {
                    "multi_block": False,
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "doc_counts": [nc for nc, _, _, _, _ in grp],
                    "pos_list": [p for _, _, _, p, _ in grp],
                    "weights": [w for _, _, _, _, w in grp],
                }
            )

        for entry in items:
            nc, q_str, docs, pos_idx, weight = entry
            if nc > self.block_size:
                _flush_single_block_group(cur_group)
                cur_group, cur_cands = [], 0
                chunks_inp = []
                chunks_att = []
                chunks_nc = []
                for st in range(0, nc, self.block_size):
                    ch_docs = docs[st : st + self.block_size]
                    pr = format_jina_listwise_prompt(q_str, ch_docs)
                    enc = self._tok(text=[pr], return_tensors="pt")
                    tot_tokens += int(enc["input_ids"].numel())
                    chunks_inp.append(enc["input_ids"])
                    chunks_att.append(enc["attention_mask"])
                    chunks_nc.append(len(ch_docs))
                sub_batches.append(
                    {
                        "multi_block": True,
                        "chunks_inp": chunks_inp,
                        "chunks_att": chunks_att,
                        "chunks_nc": chunks_nc,
                        "pos_idx": pos_idx,
                        "weight": weight,
                    }
                )
            elif not self.use_batched_prompts:
                _flush_single_block_group([entry])
            else:
                if cur_group and (
                    len(cur_group) >= self.max_batch_sessions or (cur_cands + nc) > self.max_batch_cands
                ):
                    _flush_single_block_group(cur_group)
                    cur_group, cur_cands = [], 0
                cur_group.append(entry)
                cur_cands += nc

        _flush_single_block_group(cur_group)
        return {
            "sub_batches": sub_batches,
            "n_sessions": len(items),
            "total_tokens": tot_tokens,
        }


class PreTokenizedEvalShardDataset(Dataset):
    """CPU DataLoader worker pre-tokenizing evaluation sessions (100% uncapped candidates!) for parallel 8-GPU inference."""

    def __init__(
        self,
        cache_dir: str | Path,
        tokenizer_dir: str | Path,
        row_indices: np.ndarray,
        split: str = "dev5000",
        block_size: int = 125,
        use_batched_prompts: bool = True,
        max_batch_cands: int = 160,
        max_batch_sessions: int = 4,
    ) -> None:
        self.cache_dir = str(cache_dir)
        self.tokenizer_dir = str(tokenizer_dir)
        self.split = split
        self.block_size = int(block_size)
        self.use_batched_prompts = bool(use_batched_prompts)
        self.max_batch_cands = int(max_batch_cands)
        self.max_batch_sessions = int(max_batch_sessions)
        self._cache: MmapPureTextCache | None = None
        self._tok: Any = None

        # Pre-group row_indices by candidate count in small windows of 128 for fast padded batching
        tmp_cache = MmapPureTextCache(cache_dir)
        indptr = tmp_cache.dev5000.cand_indptr if split == "dev5000" else tmp_cache.train_cand_indptr
        rows_list = np.asarray(row_indices, dtype=np.int64).tolist()
        batches: list[list[int]] = []
        win = 128
        for w_st in range(0, len(rows_list), win):
            sub_rows = rows_list[w_st : w_st + win]
            sub_rows.sort(key=lambda r: int(indptr[r + 1] - indptr[r]))
            cur: list[int] = []
            cur_c = 0
            for r in sub_rows:
                nc = int(indptr[r + 1] - indptr[r])
                if nc > self.block_size or not self.use_batched_prompts:
                    if cur:
                        batches.append(cur)
                        cur, cur_c = [], 0
                    batches.append([r])
                else:
                    if cur and (len(cur) >= self.max_batch_sessions or (cur_c + nc) > self.max_batch_cands):
                        batches.append(cur)
                        cur, cur_c = [], 0
                    cur.append(r)
                    cur_c += nc
            if cur:
                batches.append(cur)
        self.batches = batches

    def _lazy_init(self) -> None:
        if self._cache is None:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            self._cache = MmapPureTextCache(self.cache_dir)
            self._tok = AutoTokenizer.from_pretrained(self.tokenizer_dir, trust_remote_code=True)
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self._tok.padding_side = "left"

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, b_idx: int) -> dict[str, Any]:
        self._lazy_init()
        assert self._cache is not None and self._tok is not None
        r_list = self.batches[b_idx]
        entries = []
        for r in r_list:
            if self.split == "dev5000":
                _, q_str, docs = self._cache.get_dev5000_session_texts(r)
            else:
                _, q_str, docs, _, _ = self._cache.get_train_session_texts_and_labels(r)
            entries.append((r, q_str, docs))

        if len(entries) == 1 and len(entries[0][2]) > self.block_size:
            r0, q0, docs0 = entries[0]
            nc0 = len(docs0)
            if nc0 == 0:
                raise ValueError(f"Empty candidate list on row {r0}")
            chunks_inp, chunks_att, chunks_nc = [], [], []
            for st in range(0, nc0, self.block_size):
                ch = docs0[st : st + self.block_size]
                pr = format_jina_listwise_prompt(q0, ch)
                enc = self._tok(text=[pr], return_tensors="pt")
                chunks_inp.append(enc["input_ids"])
                chunks_att.append(enc["attention_mask"])
                chunks_nc.append(len(ch))
            return {
                "multi_block": True,
                "row_id": r0,
                "chunks_inp": chunks_inp,
                "chunks_att": chunks_att,
                "chunks_nc": chunks_nc,
            }

        prompts = [format_jina_listwise_prompt(q, d) for _, q, d in entries]
        enc = self._tok(text=prompts, padding=(len(prompts) > 1), return_tensors="pt")
        return {
            "multi_block": False,
            "row_ids": [r for r, _, _ in entries],
            "doc_counts": [len(d) for _, _, d in entries],
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }


def _load_fresh_jina_reranker(
    model_dir: str | Path,
    ft_mode: str = "full",
    inv_temp: float = 20.0,
) -> tuple[JinaListwiseDomainReranker, dict[str, Any]]:
    base_jina = AutoModel.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float32 if ft_mode == "full" else torch.bfloat16,
        trust_remote_code=True,
        use_kernels=False,
    )
    n_lora = 0
    if ft_mode == "lora32":
        n_lora = inject_lora_r32_all_linear(base_jina, r=32, alpha=64)
    elif ft_mode != "full":
        raise ValueError(f"Unknown ft_mode={ft_mode!r}; expected 'full' or 'lora32'")

    wrapper = JinaListwiseDomainReranker(base_jina, inv_temp=inv_temp, block_size=125)
    n_total = sum(p.numel() for p in wrapper.parameters())
    n_trainable = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    info = {
        "ft_mode": ft_mode,
        "n_total_params": int(n_total),
        "n_trainable_params": int(n_trainable),
        "n_lora_modules": int(n_lora),
        "inv_temp": float(inv_temp),
    }
    return wrapper, info


def _run_startup_probes_rank0(
    wrapper: JinaListwiseDomainReranker,
    tokenizer: Any,
    cache: MmapPureTextCache,
    device: torch.device,
) -> tuple[bool, bool, dict[str, Any]]:
    """Benchmarks left-padded `B=4` parity/speed vs `B=1`, and probes worst-case 250-cand backward VRAM."""
    wrapper.eval()
    sample_prompts = []
    sample_counts = []
    single_scores = []
    with torch.inference_mode():
        for r_i in range(4):
            _, q_s, docs = cache.get_dev5000_session_texts(r_i)
            docs_sub = docs[: min(len(docs), 80)]
            pr = format_jina_listwise_prompt(q_s, docs_sub)
            sample_prompts.append(pr)
            sample_counts.append(len(docs_sub))
            enc1 = tokenizer(text=[pr], return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                sc1 = wrapper(enc1["input_ids"], enc1["attention_mask"], expected_doc_counts=[len(docs_sub)])[0]
            single_scores.append(sc1.float().cpu())

        enc4 = tokenizer(text=sample_prompts, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            sc4_list = wrapper(enc4["input_ids"], enc4["attention_mask"], expected_doc_counts=sample_counts)
        max_diff = max(
            float(torch.max(torch.abs(s1 - s4.float().cpu())).item())
            for s1, s4 in zip(single_scores, sc4_list)
        )

        # Speed micro-benchmark (5x repeat)
        torch.cuda.synchronize()
        t1_0 = time.time()
        for _ in range(5):
            for pr, nc in zip(sample_prompts, sample_counts):
                e1 = tokenizer(text=[pr], return_tensors="pt").to(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = wrapper(e1["input_ids"], e1["attention_mask"], expected_doc_counts=[nc])
        torch.cuda.synchronize()
        dt_b1 = time.time() - t1_0

        t4_0 = time.time()
        for _ in range(5):
            e4 = tokenizer(text=sample_prompts, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = wrapper(e4["input_ids"], e4["attention_mask"], expected_doc_counts=sample_counts)
        torch.cuda.synchronize()
        dt_b4 = time.time() - t4_0

    use_batched = bool(max_diff < 5e-3 and dt_b4 < dt_b1 * 0.95)

    # Worst-case 2-block (250 candidates) forward + backward VRAM probe
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    wrapper.train()
    synth_docs_125 = ["华为 Mate60 Pro 5G智能手机 12GB+512GB 雅川青 | 品牌:华为 | 类目:手机" for _ in range(125)]
    pr_125 = format_jina_listwise_prompt("华为mate60pro手机", synth_docs_125)
    enc_125 = tokenizer(text=[pr_125], return_tensors="pt").to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _, d_p0, q_p0 = wrapper(enc_125["input_ids"], enc_125["attention_mask"], expected_doc_counts=[125], return_projections=True)
        _, d_p1, q_p1 = wrapper(enc_125["input_ids"], enc_125["attention_mask"], expected_doc_counts=[125], return_projections=True)
        all_d = torch.cat([d_p0, d_p1], dim=0)
        avg_q = 0.5 * (q_p0 + q_p1)
        sc_250 = torch.nn.functional.cosine_similarity(all_d, avg_q.expand_as(all_d), dim=-1)
        loss_probe = compute_masked_multipos_listwise_ce(sc_250, [0], inv_temp=wrapper.inv_temp)
    assert loss_probe is not None
    loss_probe.backward()
    wrapper.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    peak_250_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
    torch.cuda.empty_cache()

    # Enable non-reentrant gradient checkpointing only if worst-case 250-cand backward + 4.8GB AdamW exceeds 34GB
    need_grad_ckpt = bool((peak_250_gb + 5.5) > 34.0)
    probe_stats = {
        "batched_b4_vs_b1_max_abs_diff": round(max_diff, 6),
        "b1_20sess_sec": round(dt_b1, 3),
        "b4_20sess_sec": round(dt_b4, 3),
        "use_batched_prompts": use_batched,
        "worst_case_250cand_no_ckpt_vram_gb": peak_250_gb,
        "enable_grad_checkpointing": need_grad_ckpt,
    }
    return use_batched, need_grad_ckpt, probe_stats


@torch.inference_mode()
def evaluate_split_distributed(
    ddp_or_raw_model: nn.Module,
    cache: MmapPureTextCache,
    cache_dir: str | Path,
    tokenizer_dir: str | Path,
    row_indices: np.ndarray,
    split: str,
    device: torch.device,
    rank: int,
    world_size: int,
    use_batched_prompts: bool,
    tmp_shard_dir: Path,
    num_workers: int = 2,
    log_fn=None,
) -> np.ndarray | None:
    """Scores `row_indices` of `split` (`dev5000` or `train`) in parallel across all `world_size` GPUs (ZERO truncation!)."""
    t0 = time.time()
    raw_mod: JinaListwiseDomainReranker = (
        ddp_or_raw_model.module if hasattr(ddp_or_raw_model, "module") else ddp_or_raw_model  # type: ignore[assignment]
    )
    raw_mod.eval()

    all_rows = np.asarray(row_indices, dtype=np.int64)
    my_rows = all_rows[rank::world_size]
    indptr = cache.dev5000.cand_indptr if split == "dev5000" else cache.train_cand_indptr

    ds = PreTokenizedEvalShardDataset(
        cache_dir=cache_dir,
        tokenizer_dir=tokenizer_dir,
        row_indices=my_rows,
        split=split,
        block_size=raw_mod.block_size,
        use_batched_prompts=use_batched_prompts,
    )
    dl = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_identity_collate,
        pin_memory=(device.type == "cuda"),
    )

    my_row_to_scores: dict[int, np.ndarray] = {}
    done_sess = 0
    n_my = len(my_rows)
    for item in dl:
        if item["multi_block"]:
            r0 = int(item["row_id"])
            doc_embs, q_embs, weights = [], [], []
            for inp_t, att_t, nc_i in zip(item["chunks_inp"], item["chunks_att"], item["chunks_nc"]):
                inp = inp_t.to(device, non_blocking=True)
                att = att_t.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    sc_b, d_p, q_p = raw_mod.forward_token_batch(inp, att, expected_doc_counts=[int(nc_i)])
                doc_embs.append(d_p)
                q_embs.append(q_p[0])
                weights.append(((1.0 + sc_b[0]) / 2.0).max())
            all_d = torch.cat(doc_embs, dim=0)
            w_t = torch.stack(weights)
            w_t = w_t / w_t.sum().clamp(min=1e-6)
            avg_q = (torch.stack(q_embs, dim=0) * w_t.unsqueeze(1)).sum(dim=0, keepdim=True)
            sc_full = torch.nn.functional.cosine_similarity(all_d, avg_q.expand_as(all_d), dim=-1)
            my_row_to_scores[r0] = sc_full.float().cpu().numpy().astype(np.float32)
            done_sess += 1
        else:
            inp = item["input_ids"].to(device, non_blocking=True)
            att = item["attention_mask"].to(device, non_blocking=True)
            d_cnts = [int(x) for x in item["doc_counts"]]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sc_list, _, _ = raw_mod.forward_token_batch(inp, att, expected_doc_counts=d_cnts)
            for r_id, sc_t in zip(item["row_ids"], sc_list):
                my_row_to_scores[int(r_id)] = sc_t.float().cpu().numpy().astype(np.float32)
            done_sess += len(d_cnts)

        if log_fn is not None and rank == 0 and split == "train" and (done_sess % 5000 < 5 or done_sess == n_my):
            el = max(1e-6, time.time() - t0)
            rate_1g = done_sess / el
            rem = (n_my - done_sess) / max(1e-6, rate_1g)
            log_fn(
                f"[oof-infer {split}] rank0={done_sess:,}/{n_my:,} "
                f"(global={rate_1g*world_size:.1f} sess/s | ETA={format_cst_eta(rem)})",
                push=True,
            )

    # Pack my_rows in canonical my_rows order and gather across all DDP ranks via NCCL GPU tensors (multi-node safe!)
    my_lens = np.array([int(indptr[r + 1] - indptr[r]) for r in my_rows.tolist()], dtype=np.int64)
    my_ptr = np.zeros(len(my_rows) + 1, dtype=np.int64)
    np.cumsum(my_lens, out=my_ptr[1:])
    my_flat = np.empty(int(my_ptr[-1]), dtype=np.float32)
    for k, r in enumerate(my_rows.tolist()):
        arr = my_row_to_scores[int(r)]
        s_i, e_i = int(my_ptr[k]), int(my_ptr[k + 1])
        if len(arr) != (e_i - s_i):
            raise AssertionError(f"Eval length mismatch on row {r}: {len(arr)} vs {e_i - s_i}")
        my_flat[s_i:e_i] = arr

    if not dist.is_initialized() or world_size == 1:
        gathered_shards = [(my_rows, my_ptr, my_flat)]
    else:
        sz_local = torch.tensor([len(my_rows), len(my_flat)], dtype=torch.int64, device=device)
        sz_list = [torch.zeros(2, dtype=torch.int64, device=device) for _ in range(world_size)]
        dist.all_gather(sz_list, sz_local)
        max_n = int(max(int(x[0].item()) for x in sz_list))
        max_c = int(max(int(x[1].item()) for x in sz_list))

        rows_pad = torch.zeros(max_n, dtype=torch.int64, device=device)
        lens_pad = torch.zeros(max_n, dtype=torch.int64, device=device)
        flat_pad = torch.zeros(max_c, dtype=torch.float32, device=device)
        if len(my_rows) > 0:
            rows_pad[: len(my_rows)] = torch.from_numpy(my_rows).to(device)
            lens_pad[: len(my_lens)] = torch.from_numpy(my_lens).to(device)
        if len(my_flat) > 0:
            flat_pad[: len(my_flat)] = torch.from_numpy(my_flat).to(device)

        all_rows_pad = [torch.zeros(max_n, dtype=torch.int64, device=device) for _ in range(world_size)]
        all_lens_pad = [torch.zeros(max_n, dtype=torch.int64, device=device) for _ in range(world_size)]
        all_flat_pad = [torch.zeros(max_c, dtype=torch.float32, device=device) for _ in range(world_size)]
        dist.all_gather(all_rows_pad, rows_pad)
        dist.all_gather(all_lens_pad, lens_pad)
        dist.all_gather(all_flat_pad, flat_pad)

        if rank != 0:
            return None

        gathered_shards = []
        for rk_i in range(world_size):
            n_k = int(sz_list[rk_i][0].item())
            c_k = int(sz_list[rk_i][1].item())
            r_arr = all_rows_pad[rk_i][:n_k].cpu().numpy()
            l_arr = all_lens_pad[rk_i][:n_k].cpu().numpy()
            p_arr = np.zeros(n_k + 1, dtype=np.int64)
            np.cumsum(l_arr, out=p_arr[1:])
            s_arr = all_flat_pad[rk_i][:c_k].cpu().numpy()
            gathered_shards.append((r_arr, p_arr, s_arr))

    if split == "dev5000":
        out_flat = np.empty(int(indptr[-1]), dtype=np.float32)
        seen = np.zeros(len(indptr) - 1, dtype=np.bool_)
        for r_arr, p_arr, s_arr in gathered_shards:
            for k, r in enumerate(r_arr.tolist()):
                seen[r] = True
                out_flat[int(indptr[r]) : int(indptr[r + 1])] = s_arr[int(p_arr[k]) : int(p_arr[k + 1])]
        if not np.all(seen) or not np.all(np.isfinite(out_flat)):
            raise AssertionError(f"Incomplete or non-finite merged dev5000 scores: seen={int(seen.sum())}/5000")
        return out_flat

    # For partial train fold (`all_rows`), pack in exact `all_rows` order
    row_to_pos = {int(r): idx for idx, r in enumerate(all_rows.tolist())}
    all_lens = np.array([int(indptr[r + 1] - indptr[r]) for r in all_rows.tolist()], dtype=np.int64)
    all_ptr = np.zeros(len(all_rows) + 1, dtype=np.int64)
    np.cumsum(all_lens, out=all_ptr[1:])
    out_flat = np.empty(int(all_ptr[-1]), dtype=np.float32)
    seen = np.zeros(len(all_rows), dtype=np.bool_)
    for r_arr, p_arr, s_arr in gathered_shards:
        for k, r in enumerate(r_arr.tolist()):
            pos_i = row_to_pos[int(r)]
            seen[pos_i] = True
            out_flat[int(all_ptr[pos_i]) : int(all_ptr[pos_i + 1])] = s_arr[int(p_arr[k]) : int(p_arr[k + 1])]
    if not np.all(seen) or not np.all(np.isfinite(out_flat)):
        raise AssertionError(f"Incomplete or non-finite merged train OOF shard: seen={int(seen.sum())}/{len(all_rows)}")
    return out_flat


def _build_optimizer(raw_mod: JinaListwiseDomainReranker, ft_mode: str, lr_backbone: float, lr_proj: float) -> torch.optim.Optimizer:
    if ft_mode == "lora32":
        lora_ab = [p for n, p in raw_mod.backbone.named_parameters() if p.requires_grad and "lora_" in n]
        norm_p = [p for n, p in raw_mod.backbone.named_parameters() if p.requires_grad and "lora_" not in n]
        proj_p = [p for p in raw_mod.projector.parameters() if p.requires_grad]
        groups_l = [
            {"params": lora_ab, "lr": lr_backbone * 4.0, "peak_lr": lr_backbone * 4.0, "weight_decay": 0.01},
            {"params": norm_p, "lr": lr_backbone, "peak_lr": lr_backbone, "weight_decay": 0.0},
            {"params": proj_p, "lr": lr_proj * 2.0, "peak_lr": lr_proj * 2.0, "weight_decay": 0.01},
        ]
        return torch.optim.AdamW([g for g in groups_l if len(g["params"]) > 0], betas=(0.9, 0.95), eps=1e-8)

    embed_decay, embed_nodecay = [], []
    layer_decay, layer_nodecay = [], []
    for name, p in raw_mod.backbone.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = p.ndim < 2 or "norm" in name.lower() or name.endswith(".bias")
        if "embed_tokens" in name:
            (embed_nodecay if is_nd else embed_decay).append(p)
        else:
            (layer_nodecay if is_nd else layer_decay).append(p)
    proj_p = [p for p in raw_mod.projector.parameters() if p.requires_grad]

    groups = [
        {"params": embed_decay, "lr": lr_backbone * 0.5, "peak_lr": lr_backbone * 0.5, "weight_decay": 0.01},
        {"params": embed_nodecay, "lr": lr_backbone * 0.5, "peak_lr": lr_backbone * 0.5, "weight_decay": 0.0},
        {"params": layer_decay, "lr": lr_backbone, "peak_lr": lr_backbone, "weight_decay": 0.01},
        {"params": layer_nodecay, "lr": lr_backbone, "peak_lr": lr_backbone, "weight_decay": 0.0},
        {"params": proj_p, "lr": lr_proj, "peak_lr": lr_proj, "weight_decay": 0.01},
    ]
    return torch.optim.AdamW([g for g in groups if len(g["params"]) > 0], betas=(0.9, 0.95), eps=1e-8)


def run_train_fold_ddp(args: argparse.Namespace) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t_job0 = time.time()
    out_p = Path(args.out_dir)
    fold_p = out_p / f"fold_{args.fold}"
    tmp_shards_p = fold_p / "_tmp_shards"
    if rank == 0:
        fold_p.mkdir(parents=True, exist_ok=True)
        tmp_shards_p.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    live_log_p = fold_p / "live.log"
    artifact_base = args.artifact_out_dir.rstrip("/") if args.artifact_out_dir else None

    def log(msg: str, push: bool = False) -> None:
        if rank != 0:
            return
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts} | +{time.time()-t_job0:.1f}s | fold={args.fold}] {msg}"
        print(line, flush=True)
        with open(live_log_p, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if push and artifact_base:
            publish_artifact(live_log_p, f"{artifact_base}/fold_{args.fold}/live.log", check=False)

    seed = int(args.seed) + int(args.fold) * 1000
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)

    cache = MmapPureTextCache(args.data_cache_dir)
    v12_anchor_lp = np.load(args.v12_anchor_lp)
    assert v12_anchor_lp.shape == (int(cache.dev5000.cand_indptr[-1]),)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    raw_mod, mod_info = _load_fresh_jina_reranker(args.model_dir, ft_mode=args.ft_mode, inv_temp=args.inv_temp)
    raw_mod = raw_mod.to(device)

    # Synchronize startup probes from Rank 0 across all 8 GPUs
    probe_flags = torch.zeros(2, dtype=torch.int64, device=device)
    probe_stats: dict[str, Any] = {}
    if rank == 0:
        use_batched, need_ckpt, probe_stats = _run_startup_probes_rank0(raw_mod, tokenizer, cache, device)
        probe_flags[0] = int(use_batched)
        probe_flags[1] = int(need_ckpt)
    if dist.is_initialized():
        dist.broadcast(probe_flags, src=0)
    use_batched_prompts = bool(probe_flags[0].item())
    need_grad_ckpt = bool(probe_flags[1].item()) or bool(args.force_grad_ckpt)

    if need_grad_ckpt and hasattr(raw_mod.backbone, "gradient_checkpointing_enable"):
        raw_mod.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ddp_mod: nn.Module = (
        DDP(raw_mod, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if world_size > 1
        else raw_mod
    )

    opt = _build_optimizer(raw_mod, ft_mode=args.ft_mode, lr_backbone=args.lr_backbone, lr_proj=args.lr_proj)
    trainable_params = [p for p in raw_mod.parameters() if p.requires_grad]

    fold_arr = np.asarray(cache.train_user_fold)
    train_rows = np.flatnonzero(fold_arr == int(args.fold)).astype(np.int64)
    heldout_rows = np.flatnonzero(fold_arr != int(args.fold)).astype(np.int64)

    sess_per_gpu = int(args.sessions_per_gpu_step)
    global_batch = sess_per_gpu * world_size
    steps_per_epoch = len(train_rows) // global_batch
    total_planned_steps = steps_per_epoch * int(args.epochs)
    warmup_steps = min(250, max(20, total_planned_steps // 20))

    log(
        f"=== Launching 8xL40S Native Listwise DDP Fine-Tuning (fold={args.fold}, world_size={world_size}) ===\n"
        f"    model_info={json.dumps(mod_info)}\n"
        f"    startup_probes={json.dumps(probe_stats)} (grad_ckpt={need_grad_ckpt})\n"
        f"    train_fold_sessions={len(train_rows):,} | heldout_oof_sessions={len(heldout_rows):,} | "
        f"global_batch={global_batch} ({sess_per_gpu}/gpu) | steps_per_epoch={steps_per_epoch:,} | "
        f"planned_epochs={args.epochs} ({total_planned_steps:,} steps) | eval_every={args.eval_every_sec}s",
        push=True,
    )

    eval_history: list[dict[str, Any]] = []
    best_mrr_exact = -1.0
    best_step = 0
    best_ckpt_path = fold_p / f"best_fold{args.fold}.pt"
    no_improve_evals = 0

    def _run_dev5000_checkpoint_eval(tag: str, step: int, epoch: int, train_wall_sec: float, save_ckpt: bool) -> float:
        nonlocal best_mrr_exact, best_step, no_improve_evals
        t_ev0 = time.time()
        dv_scores = evaluate_split_distributed(
            ddp_or_raw_model=ddp_mod,
            cache=cache,
            cache_dir=args.data_cache_dir,
            tokenizer_dir=args.model_dir,
            row_indices=np.arange(5000, dtype=np.int64),
            split="dev5000",
            device=device,
            rank=rank,
            world_size=world_size,
            use_batched_prompts=use_batched_prompts,
            tmp_shard_dir=tmp_shards_p,
            num_workers=2,
        )
        mrr_bcast = torch.zeros(1, dtype=torch.float64, device=device)
        if rank == 0:
            assert dv_scores is not None
            dv = cache.dev5000
            recs = build_records_from_flat_scores(
                dv.session_ids, dv.user_keys, dv.cls_list, dv.trap,
                dv.cand_indptr, dv.gold_idx, dv.mp_rk, dv.pb_rk, dv_scores,
            )
            slices = summarize_dev5000_records(recs, compute_ci=False, verify_anchors=True)
            oof_fus = run_w0plus_5fold_user_oof_fusion(
                anchor_name="v12_arm1b_abc",
                anchor_log_probs=v12_anchor_lp,
                jina_cosine_scores=dv_scores,
                session_ids=dv.session_ids,
                user_keys=dv.user_keys,
                cls_list=dv.cls_list,
                trap=dv.trap,
                cand_indptr=dv.cand_indptr,
                gold_idx=dv.gold_idx,
                mp_rk=dv.mp_rk,
                pb_rk=dv.pb_rk,
                learned_inv_temp=raw_mod.inv_temp,
                compute_ci=False,
                verify_anchors=True,
            )
            ev_dt = round(time.time() - t_ev0, 2)
            mrr_ex = float(slices["ALL"]["mrr_exact"])
            mrr_bcast[0] = mrr_ex

            np.save(fold_p / f"ckpt_{tag}_dev5000_scores.npy", dv_scores)
            improved = mrr_ex > (best_mrr_exact + 1e-4)
            if mrr_ex > best_mrr_exact:
                best_mrr_exact = mrr_ex
                best_step = step
                np.save(fold_p / f"best_fold{args.fold}_dev5000_scores.npy", dv_scores)
                if save_ckpt or not best_ckpt_path.exists():
                    state = (
                        {k: v.cpu().to(torch.bfloat16) for k, v in raw_mod.state_dict().items()}
                        if args.ft_mode == "full"
                        else {k: v.cpu() for k, v in raw_mod.state_dict().items() if "lora_" in k or "projector" in k or "norm" in k.lower()}
                    )
                    torch.save({"ft_mode": args.ft_mode, "step": step, "tag": tag, "state_dict": state}, best_ckpt_path)
                    if artifact_base:
                        publish_artifact(best_ckpt_path, f"{artifact_base}/fold_{args.fold}/best_fold{args.fold}.pt", check=False)
                        publish_artifact(
                            fold_p / f"best_fold{args.fold}_dev5000_scores.npy",
                            f"{artifact_base}/fold_{args.fold}/best_fold{args.fold}_dev5000_scores.npy",
                            check=False,
                        )

            if step > 0:
                if improved:
                    no_improve_evals = 0
                else:
                    no_improve_evals += 1

            entry = {
                "tag": tag,
                "fold": int(args.fold),
                "epoch": epoch,
                "step": step,
                "train_wall_min": round(train_wall_sec / 60.0, 2),
                "eval_elapsed_sec": ev_dt,
                "bare_dev5000_all_mrr": slices["ALL"]["mrr"],
                "bare_dev5000_all_mrr_exact": mrr_ex,
                "bare_dev5000_trap_mrr": slices["TRAP"]["mrr"],
                "bare_dev5000_new_cat_mrr": slices["new_category"]["mrr"],
                "bare_dev5000_ndcg10": slices["ALL"]["ndcg10"],
                "bare_dev5000_r1": slices["ALL"]["r1"],
                "bare_slices": slices,
                "oof_fusion_vs_v12_arm1b_abc": {
                    "anchor_all_mrr_exact": oof_fus["anchor_all_mrr_exact"],
                    "canonical_z22_oof_all_mrr": oof_fus["canonical_log_prob_z22_oof"]["oof_all_mrr"],
                    "canonical_z22_oof_all_mrr_exact": oof_fus["canonical_log_prob_z22_oof"]["oof_all_mrr_exact"],
                    "canonical_z22_oof_trap_mrr": oof_fus["canonical_log_prob_z22_oof"]["oof_trap_mrr"],
                    "canonical_z22_delta_exact": oof_fus["canonical_log_prob_z22_oof"]["delta_all_mrr_exact"],
                    "canonical_z22_weights": oof_fus["canonical_log_prob_z22_oof"]["fold_weights"],
                    "nested_5fold_oof_all_mrr": oof_fus["nested_5fold_oof"]["oof_all_mrr"],
                    "nested_5fold_oof_all_mrr_exact": oof_fus["nested_5fold_oof"]["oof_all_mrr_exact"],
                    "nested_5fold_oof_trap_mrr": oof_fus["nested_5fold_oof"]["oof_trap_mrr"],
                    "nested_5fold_delta_exact": oof_fus["nested_5fold_oof"]["delta_all_mrr_exact"],
                    "best_fixed_family": oof_fus["best_fixed_family_5fold_oof"],
                },
                "best_so_far_mrr_exact": best_mrr_exact,
                "best_so_far_step": best_step,
                "no_improve_evals": no_improve_evals,
            }
            eval_history.append(entry)
            (fold_p / "eval_history.json").write_text(json.dumps(eval_history, indent=2), encoding="utf-8")
            if artifact_base:
                publish_artifact(fold_p / "eval_history.json", f"{artifact_base}/fold_{args.fold}/eval_history.json", check=False)
                publish_artifact(
                    fold_p / f"ckpt_{tag}_dev5000_scores.npy",
                    f"{artifact_base}/fold_{args.fold}/ckpt_{tag}_dev5000_scores.npy",
                    check=False,
                )
            log(
                f"[CHECKPOINT {tag} | train_min={entry['train_wall_min']:.1f}m | eval={ev_dt:.1f}s] "
                f"BARE dev5000 ALL={slices['ALL']['mrr']:.4f} ({mrr_ex:.6f}) TRAP={slices['TRAP']['mrr']:.4f} "
                f"new_cat={slices['new_category']['mrr']:.4f} NDCG@10={slices['ALL']['ndcg10']:.4f} R@1={slices['ALL']['r1']:.4f} | "
                f"5-fold OOF + v12_arm1b_abc(0.3820): z22={oof_fus['canonical_log_prob_z22_oof']['oof_all_mrr']:.4f} "
                f"({oof_fus['canonical_log_prob_z22_oof']['oof_all_mrr_exact']:.6f}, "
                f"delta={oof_fus['canonical_log_prob_z22_oof']['delta_all_mrr_exact']:+.6f}) "
                f"best_fam={oof_fus['best_fixed_family_5fold_oof']['family']}:"
                f"{oof_fus['best_fixed_family_5fold_oof']['oof_all_mrr_exact']:.6f}",
                push=True,
            )
        if dist.is_initialized():
            dist.broadcast(mrr_bcast, src=0)
            dist.barrier()
        return float(mrr_bcast[0].item())

    # Step 0 zero-shot baseline evaluation (always run on fold 0; optional on fold 1 to save 10s, let's run on fold 0!)
    if int(args.fold) == 0 or not best_ckpt_path.exists():
        _run_dev5000_checkpoint_eval(tag="step0_zeroshot", step=0, epoch=0, train_wall_sec=0.0, save_ckpt=True)

    global_step = 0
    cum_train_wall = 0.0
    last_eval_train_wall = 0.0
    ckpt_counter = 0
    cum_sessions = 0
    cum_tokens = 0
    stop_training = False

    for epoch in range(1, int(args.epochs) + 1):
        if stop_training:
            break
        rng_ep = np.random.default_rng(seed + epoch * 7919)
        perm_rows = train_rows[rng_ep.permutation(len(train_rows))[: steps_per_epoch * global_batch]]
        # Shape: [steps_per_epoch, world_size, sess_per_gpu] -> slice rank's [steps_per_epoch, sess_per_gpu]
        rank_step_mat = perm_rows.reshape(steps_per_epoch, world_size, sess_per_gpu)[:, rank, :]

        step_ds = PreTokenizedStepDataset(
            cache_dir=args.data_cache_dir,
            tokenizer_dir=args.model_dir,
            step_row_matrix=rank_step_mat,
            epoch=epoch,
            seed=seed,
            max_train_cands=args.max_train_cands,
            block_size=raw_mod.block_size,
            use_batched_prompts=use_batched_prompts,
            max_batch_cands=args.max_batch_cands,
            max_batch_sessions=args.max_batch_sessions,
        )
        step_dl = DataLoader(
            step_ds,
            batch_size=1,
            shuffle=False,
            num_workers=3,
            collate_fn=_identity_collate,
            pin_memory=True,
            prefetch_factor=4,
        )

        t_seg0 = time.time()
        running_loss = 0.0
        running_count = 0

        for step_item in step_dl:
            t_st0 = time.time()
            global_step += 1
            ddp_mod.train()

            # Linear warmup + cosine decay
            if global_step <= warmup_steps:
                lr_mult = float(global_step) / float(max(1, warmup_steps))
            else:
                prog = float(global_step - warmup_steps) / float(max(1, total_planned_steps - warmup_steps))
                lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = pg["peak_lr"] * lr_mult

            opt.zero_grad(set_to_none=True)
            sub_batches = step_item["sub_batches"]
            n_sub = len(sub_batches)
            norm_denom = float(sess_per_gpu)
            step_loss_val = 0.0

            for sb_i, sb in enumerate(sub_batches):
                is_last_sb = sb_i == (n_sub - 1)
                ctx = (
                    ddp_mod.no_sync()  # type: ignore[operator]
                    if (not is_last_sb and hasattr(ddp_mod, "no_sync"))
                    else contextlib.nullcontext()
                )
                if sb["multi_block"]:
                    c_inp = [t.to(device, non_blocking=True) for t in sb["chunks_inp"]]
                    c_att = [t.to(device, non_blocking=True) for t in sb["chunks_att"]]
                    c_nc = [int(x) for x in sb["chunks_nc"]]
                    with ctx:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            sc_full = ddp_mod(multiblock_chunks=(c_inp, c_att, c_nc))
                        ce = compute_masked_multipos_listwise_ce(sc_full, sb["pos_idx"], inv_temp=raw_mod.inv_temp)
                        if ce is not None and torch.isfinite(ce):
                            loss_sb = (float(sb["weight"]) * ce) / norm_denom
                            step_loss_val += float(loss_sb.detach().item())
                        else:
                            loss_sb = sc_full.sum() * 0.0
                        loss_sb.backward()
                else:
                    inp = sb["input_ids"].to(device, non_blocking=True)
                    att = sb["attention_mask"].to(device, non_blocking=True)
                    d_cnts = [int(x) for x in sb["doc_counts"]]
                    with ctx:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            sc_list = ddp_mod(inp, att, expected_doc_counts=d_cnts, return_projections=False)
                        terms = []
                        for sc_t, p_idx, w_s in zip(sc_list, sb["pos_list"], sb["weights"]):
                            ce = compute_masked_multipos_listwise_ce(sc_t, p_idx, inv_temp=raw_mod.inv_temp)
                            if ce is not None and torch.isfinite(ce):
                                terms.append((float(w_s) * ce) / norm_denom)
                        if terms:
                            loss_sb = torch.stack(terms).sum()
                            step_loss_val += float(loss_sb.detach().item())
                        else:
                            loss_sb = sum(s.sum() for s in sc_list) * 0.0
                        loss_sb.backward()

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()

            dt_step = time.time() - t_st0
            cum_train_wall += dt_step
            cum_sessions += global_batch
            cum_tokens += int(step_item["total_tokens"]) * world_size
            running_loss += step_loss_val
            running_count += 1

            if global_step == 25 or global_step % 100 == 0:
                avg_l = running_loss / max(1, running_count)
                running_loss, running_count = 0.0, 0
                sess_rate = cum_sessions / max(1e-6, cum_train_wall)
                tok_rate = cum_tokens / max(1e-6, cum_train_wall)
                rem_steps = max(0, total_planned_steps - global_step)
                rem_sec = rem_steps * (cum_train_wall / max(1, global_step))
                vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                log(
                    f"[ep={epoch}/{args.epochs} step={global_step:,}/{total_planned_steps:,}] "
                    f"loss={avg_l:.4f} lr={opt.param_groups[-1]['lr']:.2e} | "
                    f"throughput={sess_rate:.1f} sess/s ({sess_rate/world_size:.1f}/gpu, {tok_rate/1000.0:.1f}k tok/s) | "
                    f"vram={vram_gb}GB mem={cgroup_mem_gb()}GB | fold_ETA={format_cst_eta(rem_sec)}",
                    push=(global_step == 25 or global_step % 200 == 0),
                )

            # Lockstep broadcast from Rank 0 for 15-minute wall-clock checkpointing & plateau stopping
            ctrl = torch.zeros(2, dtype=torch.int64, device=device)
            if rank == 0:
                if (cum_train_wall - last_eval_train_wall) >= float(args.eval_every_sec):
                    ctrl[0] = 1
                if args.max_train_minutes > 0 and (cum_train_wall / 60.0) >= float(args.max_train_minutes):
                    ctrl[0] = 1
                    ctrl[1] = 1
            if dist.is_initialized():
                dist.broadcast(ctrl, src=0)

            if int(ctrl[0].item()) == 1:
                ckpt_counter += 1
                last_eval_train_wall = cum_train_wall
                tag = f"min{int(round(cum_train_wall/60.0)):02d}_ep{epoch}_st{global_step}"
                _run_dev5000_checkpoint_eval(
                    tag=tag, step=global_step, epoch=epoch, train_wall_sec=cum_train_wall, save_ckpt=True
                )
                stop_bcast = torch.zeros(1, dtype=torch.int64, device=device)
                if rank == 0:
                    min_steps_for_plateau = max(steps_per_epoch, 200)
                    if int(ctrl[1].item()) == 1:
                        log(f"[fold={args.fold}] Reached max_train_minutes={args.max_train_minutes}; stopping fold cleanly.", push=True)
                        stop_bcast[0] = 1
                    elif global_step >= min_steps_for_plateau and no_improve_evals >= int(args.patience_evals):
                        log(
                            f"[fold={args.fold}] Plateau detected on dev5000 after {global_step:,} steps "
                            f"({no_improve_evals} consecutive 15-min checkpoints without >=1e-4 gain; "
                            f"best={best_mrr_exact:.6f} at step={best_step}). Stopping fold cleanly.",
                            push=True,
                        )
                        stop_bcast[0] = 1
                if dist.is_initialized():
                    dist.broadcast(stop_bcast, src=0)
                if int(stop_bcast[0].item()) == 1:
                    stop_training = True
                    break
                t_seg0 = time.time()
                _ = t_seg0

    # Final end-of-fold evaluation if > 120s elapsed since last checkpoint
    end_flag = torch.zeros(1, dtype=torch.int64, device=device)
    if rank == 0 and (cum_train_wall - last_eval_train_wall) >= 120.0:
        end_flag[0] = 1
    if dist.is_initialized():
        dist.broadcast(end_flag, src=0)
    if int(end_flag[0].item()) == 1:
        _run_dev5000_checkpoint_eval(
            tag=f"final_ep{args.epochs}_st{global_step}",
            step=global_step,
            epoch=int(args.epochs),
            train_wall_sec=cum_train_wall,
            save_ckpt=True,
        )

    # Reload best checkpoint across all 8 GPUs and score held-out OOF train fold (user_fold != fold)
    if dist.is_initialized():
        dist.barrier()
    log(
        f"[fold={args.fold}] Reloading best checkpoint (step={best_step}, dev5000_ALL={best_mrr_exact:.6f}) "
        f"to score {len(heldout_rows):,} strictly user-disjoint held-out train sessions across {world_size} GPUs...",
        push=True,
    )
    ckpt_obj = torch.load(best_ckpt_path, map_location="cpu")
    sd_loaded = ckpt_obj["state_dict"]
    if args.ft_mode == "full":
        raw_mod.load_state_dict({k: v.to(dtype=torch.float32) for k, v in sd_loaded.items()}, strict=True)
    else:
        cur_sd = raw_mod.state_dict()
        for k, v in sd_loaded.items():
            cur_sd[k] = v.to(dtype=cur_sd[k].dtype)
        raw_mod.load_state_dict(cur_sd, strict=True)
    if dist.is_initialized():
        dist.barrier()

    heldout_oof_scores = evaluate_split_distributed(
        ddp_or_raw_model=raw_mod,
        cache=cache,
        cache_dir=args.data_cache_dir,
        tokenizer_dir=args.model_dir,
        row_indices=heldout_rows,
        split="train",
        device=device,
        rank=rank,
        world_size=world_size,
        use_batched_prompts=use_batched_prompts,
        tmp_shard_dir=tmp_shards_p,
        num_workers=3,
        log_fn=log,
    )
    if rank == 0:
        assert heldout_oof_scores is not None
        target_fold = 1 - int(args.fold)
        oof_p = out_p / f"oof_for_fold{target_fold}_scores.npy"
        oof_rows_p = out_p / f"oof_for_fold{target_fold}_rows.npy"
        np.save(oof_p, heldout_oof_scores)
        np.save(oof_rows_p, heldout_rows)
        best_dv_src = fold_p / f"best_fold{args.fold}_dev5000_scores.npy"
        best_dv_dst = out_p / f"dev5000_fold{args.fold}_jina_scores.npy"
        np.save(best_dv_dst, np.load(best_dv_src))
        if artifact_base:
            publish_artifact(best_dv_dst, f"{artifact_base}/dev5000_fold{args.fold}_jina_scores.npy", check=True)
            publish_artifact(fold_p / "eval_history.json", f"{artifact_base}/fold_{args.fold}/eval_history.json", check=True)
        log(
            f"[fold={args.fold} COMPLETE] Saved held-out OOF scores for fold {target_fold} "
            f"({len(heldout_rows):,} sessions, {len(heldout_oof_scores):,} candidates).",
            push=True,
        )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def run_finalize_export(args: argparse.Namespace) -> dict[str, Any]:
    """Assembles 2-fold user-disjoint OOF train scores + 2-fold `dev5000` ensemble + `w->0+` 5-fold fusion & syncs to S3."""
    t0 = time.time()
    out_p = Path(args.out_dir)
    cache = MmapPureTextCache(args.data_cache_dir)
    v12_anchor_lp = np.load(args.v12_anchor_lp)

    dv0 = np.load(out_p / "dev5000_fold0_jina_scores.npy").astype(np.float64)
    dv1 = np.load(out_p / "dev5000_fold1_jina_scores.npy").astype(np.float64)
    dv_ens = (0.5 * (dv0 + dv1)).astype(np.float32)

    dv = cache.dev5000
    recs_f0 = build_records_from_flat_scores(
        dv.session_ids, dv.user_keys, dv.cls_list, dv.trap, dv.cand_indptr, dv.gold_idx, dv.mp_rk, dv.pb_rk, dv0
    )
    recs_f1 = build_records_from_flat_scores(
        dv.session_ids, dv.user_keys, dv.cls_list, dv.trap, dv.cand_indptr, dv.gold_idx, dv.mp_rk, dv.pb_rk, dv1
    )
    recs_ens = build_records_from_flat_scores(
        dv.session_ids, dv.user_keys, dv.cls_list, dv.trap, dv.cand_indptr, dv.gold_idx, dv.mp_rk, dv.pb_rk, dv_ens
    )

    sm_f0 = summarize_dev5000_records(recs_f0, compute_ci=True, verify_anchors=True)
    sm_f1 = summarize_dev5000_records(recs_f1, compute_ci=True, verify_anchors=True)
    sm_ens = summarize_dev5000_records(recs_ens, compute_ci=True, verify_anchors=True)

    np.save(out_p / "dev5000_jina_scores.npy", dv_ens)
    write_dev5000_ranks_parquet(recs_ens, str(out_p / "dev5000_ranks.parquet"), expected_sids=dv.session_ids.tolist())

    oof_fus = run_w0plus_5fold_user_oof_fusion(
        anchor_name="v12_arm1b_abc",
        anchor_log_probs=v12_anchor_lp,
        jina_cosine_scores=dv_ens,
        session_ids=dv.session_ids,
        user_keys=dv.user_keys,
        cls_list=dv.cls_list,
        trap=dv.trap,
        cand_indptr=dv.cand_indptr,
        gold_idx=dv.gold_idx,
        mp_rk=dv.mp_rk,
        pb_rk=dv.pb_rk,
        learned_inv_temp=float(args.inv_temp),
        compute_ci=True,
        verify_anchors=True,
    )
    np.save(out_p / "oof_fused_dev5000_scores.npy", oof_fus["oof_flat_scores"])
    write_dev5000_ranks_parquet(
        oof_fus["oof_records"], str(out_p / "oof_fused_dev5000_ranks.parquet"), expected_sids=dv.session_ids.tolist()
    )
    oof_fus_json = {k: v for k, v in oof_fus.items() if k not in ("oof_flat_scores", "oof_records")}
    (out_p / "oof_fusion_v12_arm1b_abc.json").write_text(
        json.dumps(oof_fus_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Stitch 100% user-disjoint 2-fold OOF train scores across all post-warmup train sessions
    indptr = np.asarray(cache.train_cand_indptr, dtype=np.int64)
    n_train = len(cache.train_session_ids)
    tot_tr_cands = int(indptr[-1])
    full_train_oof = np.full(tot_tr_cands, np.nan, dtype=np.float32)
    seen_train = np.zeros(n_train, dtype=np.bool_)

    for target_fold in (0, 1):
        rows_f = np.load(out_p / f"oof_for_fold{target_fold}_rows.npy")
        sc_f = np.load(out_p / f"oof_for_fold{target_fold}_scores.npy")
        cur = 0
        for r in rows_f.tolist():
            r_i = int(r)
            if seen_train[r_i]:
                raise AssertionError(f"Duplicate OOF score assignment on train row {r_i}")
            seen_train[r_i] = True
            cs, ce = int(indptr[r_i]), int(indptr[r_i + 1])
            nc = ce - cs
            full_train_oof[cs:ce] = sc_f[cur : cur + nc]
            cur += nc
        if cur != len(sc_f):
            raise AssertionError(f"OOF score cursor mismatch on fold {target_fold}: {cur} != {len(sc_f)}")

    if not np.all(seen_train) or not np.all(np.isfinite(full_train_oof)):
        raise AssertionError("Train OOF stitching incomplete or non-finite!")

    np.save(out_p / "train_full_854k_oof_scores.npy", full_train_oof)
    np.savez_compressed(
        out_p / "train_full_854k_meta.npz",
        session_ids=np.asarray(cache.train_session_ids),
        cand_indptr=indptr,
        is_purchase=np.asarray(cache.train_is_purchase),
        user_fold=np.asarray(cache.train_user_fold),
    )

    # Extract byte-aligned 138,261 purchase (splits_core.pkl["train"]) & 650,000 click (shared_click_cache) + 788,261 union!
    pur_rows = np.load(Path(args.data_cache_dir) / "pur138k_to_train_row.npy")
    clk_rows = np.load(Path(args.data_cache_dir) / "click650k_to_train_row.npy")

    def _slice_rows_flat(row_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sids_out = np.asarray(cache.train_session_ids)[row_arr]
        lens = indptr[row_arr + 1] - indptr[row_arr]
        ptr_out = np.zeros(len(row_arr) + 1, dtype=np.int64)
        np.cumsum(lens, out=ptr_out[1:])
        flat_out = np.empty(int(ptr_out[-1]), dtype=np.float32)
        for k, r in enumerate(row_arr.tolist()):
            flat_out[int(ptr_out[k]) : int(ptr_out[k + 1])] = full_train_oof[int(indptr[r]) : int(indptr[r + 1])]
        return sids_out, ptr_out, flat_out

    pur_sids, pur_ptr, pur_oof = _slice_rows_flat(pur_rows)
    clk_sids, clk_ptr, clk_oof = _slice_rows_flat(clk_rows)
    np.save(out_p / "train_purchase_138k_oof_scores.npy", pur_oof)
    np.save(out_p / "train_click_650k_oof_scores.npy", clk_oof)

    union_788k_rows = np.concatenate([pur_rows, clk_rows])
    # Sort chronologically by train row index (which is sorted by (time_index, session_id))
    union_788k_rows.sort()
    u788_sids, u788_ptr, u788_oof = _slice_rows_flat(union_788k_rows)
    np.save(out_p / "train_788k_oof_scores.npy", u788_oof)
    np.savez_compressed(
        out_p / "train_788k_meta.npz",
        session_ids=u788_sids,
        cand_indptr=u788_ptr,
        is_purchase=np.asarray(cache.train_is_purchase)[union_788k_rows],
        user_fold=np.asarray(cache.train_user_fold)[union_788k_rows],
    )

    # Compute genuine user-disjoint OOF purchase-138k MRR diagnostic
    pos_ptr = np.asarray(cache.train_pos_indptr)
    pos_cidx = np.asarray(cache.train_pos_cand_idx)
    pur_oof_rrs = []
    for k, r in enumerate(pur_rows.tolist()):
        sc = pur_oof[int(pur_ptr[k]) : int(pur_ptr[k + 1])]
        g0 = int(pos_cidx[int(pos_ptr[r])])
        rk = first_positive_rank_from_scores(sc, g0)
        pur_oof_rrs.append(1.0 / float(rk))
    pur_oof_mrr = round(float(np.mean(pur_oof_rrs)), 6)

    hist_f0 = json.loads((out_p / "fold_0" / "eval_history.json").read_text(encoding="utf-8"))
    hist_f1 = json.loads((out_p / "fold_1" / "eval_history.json").read_text(encoding="utf-8"))

    metrics_payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": "jinaai/jina-reranker-v3.5",
        "ft_mode": args.ft_mode,
        "modality": "PURE_TEXT_ONLY (query, candidate title + brand + category; ZERO tabular/history/popularity/product_key)",
        "oof_scheme": "2-fold strictly user_key-disjoint cross-fitting (zero in-sample train score leakage)",
        "zero_shot_title_only_reference_dev5000_mrr": 0.2971,
        "dev5000_bare_pure_text": {
            "fold0_best": sm_f0,
            "fold1_best": sm_f1,
            "ens_2fold": sm_ens,
        },
        "train_user_disjoint_oof_diagnostics": {
            "purchase_138k_oof_mrr_exact": pur_oof_mrr,
            "purchase_138k_sessions": int(len(pur_sids)),
            "purchase_138k_candidates": int(len(pur_oof)),
            "click_650k_sessions": int(len(clk_sids)),
            "click_650k_candidates": int(len(clk_oof)),
            "union_788k_sessions": int(len(u788_sids)),
            "union_788k_candidates": int(len(u788_oof)),
            "full_postwarmup_854k_sessions": int(n_train),
            "full_postwarmup_854k_candidates": int(tot_tr_cands),
        },
        "oof_5fold_fusion_vs_v12_arm1b_abc": {
            "anchor_all_mrr": oof_fus["anchor_all_mrr"],
            "anchor_all_mrr_exact": oof_fus["anchor_all_mrr_exact"],
            "canonical_log_prob_z22_oof": oof_fus["canonical_log_prob_z22_oof"],
            "nested_5fold_oof": oof_fus["nested_5fold_oof"],
            "best_fixed_family_5fold_oof": oof_fus["best_fixed_family_5fold_oof"],
            "w0plus_invariance_proofs": oof_fus["w0plus_invariance_proofs"],
        },
        "checkpoint_trajectories_15min": {
            "fold_0": hist_f0,
            "fold_1": hist_f1,
        },
        "data_audit": cache.audit,
        "finalize_elapsed_sec": round(time.time() - t0, 2),
    }
    (out_p / "dev5000_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_p / "export_manifest.json").write_text(
        json.dumps(
            {
                "artifact_target": args.artifact_out_dir,
                "files": [
                    "dev5000_jina_scores.npy",
                    "dev5000_fold0_jina_scores.npy",
                    "dev5000_fold1_jina_scores.npy",
                    "dev5000_ranks.parquet",
                    "dev5000_metrics.json",
                    "oof_fusion_v12_arm1b_abc.json",
                    "oof_fused_dev5000_scores.npy",
                    "oof_fused_dev5000_ranks.parquet",
                    "train_788k_oof_scores.npy",
                    "train_788k_meta.npz",
                    "train_purchase_138k_oof_scores.npy",
                    "train_click_650k_oof_scores.npy",
                    "train_full_854k_oof_scores.npy",
                    "train_full_854k_meta.npz",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Clean intermediate fold stitch files before S3 sync so S3 stays tidy
    for tf in (0, 1):
        (out_p / f"oof_for_fold{tf}_scores.npy").unlink(missing_ok=True)
        (out_p / f"oof_for_fold{tf}_rows.npy").unlink(missing_ok=True)

    if args.artifact_out_dir:
        s3_b = args.artifact_out_dir.rstrip("/")
        artifact_sync(out_p, f"{s3_b}/", excludes=("*.tmp", "_tmp_shards/*"), check=True)
        for req_fn in (
            "dev5000_jina_scores.npy",
            "dev5000_ranks.parquet",
            "dev5000_metrics.json",
            "oof_fusion_v12_arm1b_abc.json",
            "train_788k_oof_scores.npy",
            "train_788k_meta.npz",
            "train_purchase_138k_oof_scores.npy",
            "train_click_650k_oof_scores.npy",
            "export_manifest.json",
        ):
            sz = verify_artifact_nonempty(f"{s3_b}/{req_fn}")
            print(f"[finalize-verified] {s3_b}/{req_fn} ({sz:,} bytes)", flush=True)

    print(
        f"[FINALIZE COMPLETE] 2-fold bare dev5000 ALL={sm_ens['ALL']['mrr']:.4f} ({sm_ens['ALL']['mrr_exact']:.6f}) "
        f"TRAP={sm_ens['TRAP']['mrr']:.4f} new_cat={sm_ens['new_category']['mrr']:.4f} | "
        f"train_pur138k_OOF={pur_oof_mrr:.6f} | "
        f"5-fold OOF + v12_arm1b_abc(0.3820): z22={oof_fus['canonical_log_prob_z22_oof']['oof_all_mrr']:.4f} "
        f"({oof_fus['canonical_log_prob_z22_oof']['oof_all_mrr_exact']:.6f}) "
        f"nested={oof_fus['nested_5fold_oof']['oof_all_mrr']:.4f} ({oof_fus['nested_5fold_oof']['oof_all_mrr_exact']:.6f})",
        flush=True,
    )
    return metrics_payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["train_fold", "finalize_export"])
    ap.add_argument("--data-cache-dir", required=True)
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--v12-anchor-lp", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default="")
    ap.add_argument("--fold", type=int, default=0, choices=[0, 1])
    ap.add_argument("--ft-mode", default="full", choices=["full", "lora32"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--sessions-per-gpu-step", type=int, default=8)
    ap.add_argument("--max-train-cands", type=int, default=250)
    ap.add_argument("--max-batch-cands", type=int, default=128)
    ap.add_argument("--max-batch-sessions", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=2.0e-5)
    ap.add_argument("--lr-proj", type=float, default=5.0e-5)
    ap.add_argument("--inv-temp", type=float, default=20.0)
    ap.add_argument("--eval-every-sec", type=int, default=900)
    ap.add_argument("--patience-evals", type=int, default=2)
    ap.add_argument("--max-train-minutes", type=float, default=50.0)
    ap.add_argument("--force-grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args(argv)

    if args.mode == "train_fold":
        if not args.model_dir:
            raise ValueError("--model-dir is required for --mode train_fold")
        run_train_fold_ddp(args)
    else:
        run_finalize_export(args)


if __name__ == "__main__":
    main()
