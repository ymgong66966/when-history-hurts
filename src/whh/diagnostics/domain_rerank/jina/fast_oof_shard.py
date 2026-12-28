"""Merged-LoRA unpadded FlashAttention sharded OOF scorer & shard merger for `jina-reranker-v3.5`."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from . import cgroup_mem_gb, format_cst_eta, publish_artifact
from .data_788k import MmapPureTextCache
from .modeling_jina_ddp import JinaListwiseDomainReranker, LoRALinear, format_jina_listwise_prompt
from .train_ddp import _identity_collate, _load_fresh_jina_reranker


def merge_lora_into_base_inplace(module: nn.Module) -> int:
    """Fuses all `LoRALinear` adapters (`W + scale * B @ A`) back into plain `nn.Linear` weights in-place."""
    merged = 0
    for _, child in list(module.named_modules()):
        for attr_name, sub in list(child.named_children()):
            if isinstance(sub, LoRALinear):
                base = sub.base
                with torch.no_grad():
                    delta = (sub.lora_b.data.float() @ sub.lora_a.data.float()) * float(sub.scale)
                    w_fused = base.weight.data.float() + delta
                    base.weight.data = w_fused.to(dtype=base.weight.dtype)
                setattr(child, attr_name, base)
                merged += 1
    return merged


class UnpaddedShardEvalDataset(Dataset):
    """Pre-tokenizes unpadded `B=1` FlashAttention prompts across DataLoader CPU workers."""

    def __init__(
        self,
        cache_dir: str | Path,
        tokenizer_dir: str | Path,
        row_indices: np.ndarray,
        split: str = "train",
        block_size: int = 125,
    ) -> None:
        self.cache_dir = str(cache_dir)
        self.tokenizer_dir = str(tokenizer_dir)
        self.rows = np.asarray(row_indices, dtype=np.int64)
        self.split = split
        self.block_size = int(block_size)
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
        return int(len(self.rows))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        self._lazy_init()
        assert self._cache is not None and self._tok is not None
        r = int(self.rows[idx])
        if self.split == "dev5000":
            _, q_str, docs = self._cache.get_dev5000_session_texts(r)
        else:
            _, q_str, docs, _, _ = self._cache.get_train_session_texts_and_labels(r)
        nc = len(docs)
        if nc <= self.block_size:
            pr = format_jina_listwise_prompt(q_str, docs)
            enc = self._tok(text=[pr], return_tensors="pt")
            return {
                "multi_block": False,
                "row_id": r,
                "nc": nc,
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            }
        c_inp, c_att, c_nc = [], [], []
        for st in range(0, nc, self.block_size):
            ch = docs[st : st + self.block_size]
            pr = format_jina_listwise_prompt(q_str, ch)
            enc = self._tok(text=[pr], return_tensors="pt")
            c_inp.append(enc["input_ids"])
            c_att.append(enc["attention_mask"])
            c_nc.append(len(ch))
        return {
            "multi_block": True,
            "row_id": r,
            "nc": nc,
            "chunks_inp": c_inp,
            "chunks_att": c_att,
            "chunks_nc": c_nc,
        }


@torch.inference_mode()
def run_score_oof_shard(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cache = MmapPureTextCache(args.data_cache_dir)
    target_fold = 1 - int(args.source_fold)
    fold_arr = np.asarray(cache.train_user_fold)
    heldout_rows = np.flatnonzero(fold_arr == target_fold).astype(np.int64)
    my_rows = heldout_rows[int(args.shard_id) :: int(args.num_shards)]

    raw_mod, _ = _load_fresh_jina_reranker(args.model_dir, ft_mode=args.ft_mode, inv_temp=20.0)
    ckpt_obj = torch.load(args.ckpt_path, map_location="cpu")
    sd_loaded = ckpt_obj["state_dict"]
    if args.ft_mode == "full":
        raw_mod.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in sd_loaded.items()}, strict=True)
        raw_mod = raw_mod.to(dtype=torch.bfloat16)
    else:
        cur_sd = raw_mod.state_dict()
        for k, v in sd_loaded.items():
            cur_sd[k] = v.to(dtype=cur_sd[k].dtype)
        raw_mod.load_state_dict(cur_sd, strict=True)
        n_merged = merge_lora_into_base_inplace(raw_mod)
        raw_mod = raw_mod.to(dtype=torch.bfloat16)
        print(f"[fast-oof] Merged {n_merged} LoRA-r32 linear adapters into bf16 base weights.", flush=True)

    raw_mod = raw_mod.to(device).eval()

    indptr = cache.train_cand_indptr
    my_lens = np.array([int(indptr[r + 1] - indptr[r]) for r in my_rows.tolist()], dtype=np.int64)
    my_ptr = np.zeros(len(my_rows) + 1, dtype=np.int64)
    np.cumsum(my_lens, out=my_ptr[1:])
    my_flat = np.empty(int(my_ptr[-1]), dtype=np.float32)

    ds = UnpaddedShardEvalDataset(
        cache_dir=args.data_cache_dir,
        tokenizer_dir=args.model_dir,
        row_indices=my_rows,
        split="train",
        block_size=raw_mod.block_size,
    )
    dl = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=3,
        collate_fn=_identity_collate,
        pin_memory=(device.type == "cuda"),
        prefetch_factor=6,
    )

    t_loop0 = time.time()
    n_my = len(my_rows)
    for k, item in enumerate(dl):
        r_i = int(item["row_id"])
        if r_i != int(my_rows[k]):
            raise AssertionError(f"Row order drift at {k}: {r_i} != {my_rows[k]}")
        if item["multi_block"]:
            c_inp = [t.to(device, non_blocking=True) for t in item["chunks_inp"]]
            c_att = [t.to(device, non_blocking=True) for t in item["chunks_att"]]
            c_nc = [int(x) for x in item["chunks_nc"]]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sc = raw_mod.forward_multiblock_chunks(c_inp, c_att, c_nc)
        else:
            inp = item["input_ids"].to(device, non_blocking=True)
            att = item["attention_mask"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sc = raw_mod(inp, att, expected_doc_counts=[int(item["nc"])])[0]

        s_i, e_i = int(my_ptr[k]), int(my_ptr[k + 1])
        my_flat[s_i:e_i] = sc.float().cpu().numpy().astype(np.float32)

        done = k + 1
        if done == 200 or done % 2500 == 0 or done == n_my:
            el = max(1e-6, time.time() - t_loop0)
            rate = done / el
            rem = (n_my - done) / max(1e-6, rate)
            print(
                f"[fast-oof src_f={args.source_fold}->tgt_f={target_fold} sh={args.shard_id}/{args.num_shards}] "
                f"{done:,}/{n_my:,} ({rate:.1f} sess/s | ETA={format_cst_eta(rem)} | mem={cgroup_mem_gb()}GB)",
                flush=True,
            )

    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    fn = f"oof_tgt_fold{target_fold}_shard_{args.shard_id}_of_{args.num_shards}.npz"
    np.savez(out_p / fn, rows=my_rows, indptr=my_ptr, scores=my_flat)
    if args.artifact_staging_dir:
        publish_artifact(out_p / fn, f"{args.artifact_staging_dir.rstrip('/')}/{fn}", check=True)
    meta = {
        "source_fold": int(args.source_fold),
        "target_fold": target_fold,
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "n_sessions": n_my,
        "n_candidates": int(len(my_flat)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"[fast-oof DONE] {json.dumps(meta)}", flush=True)
    return meta


def merge_oof_shards_for_target_fold(
    data_cache_dir: str | Path,
    shard_dir: str | Path,
    target_fold: int,
    num_shards: int,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Merges `num_shards` `.npz` files into canonical `oof_for_fold{target_fold}_{scores,rows}.npy`."""
    cache = MmapPureTextCache(data_cache_dir)
    fold_arr = np.asarray(cache.train_user_fold)
    heldout_rows = np.flatnonzero(fold_arr == int(target_fold)).astype(np.int64)
    row_to_pos = {int(r): idx for idx, r in enumerate(heldout_rows.tolist())}

    indptr = cache.train_cand_indptr
    all_lens = np.array([int(indptr[r + 1] - indptr[r]) for r in heldout_rows.tolist()], dtype=np.int64)
    all_ptr = np.zeros(len(heldout_rows) + 1, dtype=np.int64)
    np.cumsum(all_lens, out=all_ptr[1:])
    out_flat = np.empty(int(all_ptr[-1]), dtype=np.float32)
    seen = np.zeros(len(heldout_rows), dtype=np.bool_)

    sp = Path(shard_dir)
    for sh in range(num_shards):
        fn = sp / f"oof_tgt_fold{target_fold}_shard_{sh}_of_{num_shards}.npz"
        with np.load(fn) as zs:
            r_arr = zs["rows"]
            p_arr = zs["indptr"]
            s_arr = zs["scores"]
        for k, r in enumerate(r_arr.tolist()):
            pos_i = row_to_pos[int(r)]
            if seen[pos_i]:
                raise AssertionError(f"Duplicate row {r} across shards")
            seen[pos_i] = True
            out_flat[int(all_ptr[pos_i]) : int(all_ptr[pos_i + 1])] = s_arr[int(p_arr[k]) : int(p_arr[k + 1])]

    if not np.all(seen) or not np.all(np.isfinite(out_flat)):
        raise AssertionError(f"Incomplete or non-finite merged shards for fold {target_fold}")

    op = Path(out_dir)
    op.mkdir(parents=True, exist_ok=True)
    sc_p = op / f"oof_for_fold{target_fold}_scores.npy"
    rw_p = op / f"oof_for_fold{target_fold}_rows.npy"
    np.save(sc_p, out_flat)
    np.save(rw_p, heldout_rows)
    return sc_p, rw_p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["score_shard", "merge_fold"])
    ap.add_argument("--data-cache-dir", required=True)
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--ckpt-path", default="")
    ap.add_argument("--ft-mode", default="lora32", choices=["full", "lora32"])
    ap.add_argument("--source-fold", type=int, default=0, choices=[0, 1])
    ap.add_argument("--target-fold", type=int, default=1, choices=[0, 1])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--shard-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-staging-dir", default="")
    args = ap.parse_args(argv)

    if args.mode == "score_shard":
        run_score_oof_shard(args)
    else:
        merge_oof_shards_for_target_fold(
            data_cache_dir=args.data_cache_dir,
            shard_dir=args.shard_dir or args.out_dir,
            target_fold=args.target_fold,
            num_shards=args.num_shards,
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()
