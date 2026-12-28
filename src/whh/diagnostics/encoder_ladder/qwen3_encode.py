"""Line B: 4xL40S sharded offline encoder & 7d causal similarity builder for `Qwen3-Embedding-{4B,8B}`."""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from .data_cache import compute_train_matrix_zscore, load_clean_shared_cache
from .metrics import cgroup_mem_gb
from .paths import format_cst_eta
from .text_cache import CausalHistoryItemsCSR, compute_split_dense7_from_banks
from whh import config as whh_config

QWEN3_QUERY_TASK = "Given a web search query, retrieve relevant passages that answer the query"


def format_qwen3_query(query: str, task_description: str = QWEN3_QUERY_TASK) -> str:
    """Official Qwen3-Embedding query instruction wrapper (documents use raw text without prefix)."""
    return f"Instruct: {task_description}\nQuery:{query}"


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Official Qwen3-Embedding `last_token_pool` supporting both left-padding and right-padding."""
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    bsz = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(bsz, device=last_hidden_states.device), seq_lens]


class _StringDataset(Dataset):
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


def encode_qwen3_texts_shard(
    texts: list[str],
    model_dir: str | Path,
    out_dir: str | Path,
    prefix_tag: str,  # e.g. "item_qwen3_4b" or "query_qwen3_4b"
    is_query: bool,
    shard_id: int = 0,
    num_shards: int = 4,
    batch_size: int = 256,
    max_length: int = 96,
    bench_count: int = 1000,
    device: str = "cuda",
    log_fn=print,
) -> dict[str, Any]:
    """Encodes slice `[shard_id::num_shards]` of `texts` in bf16 with deduplication + length-sorted batching."""
    t0 = time.time()
    op = Path(out_dir)
    op.mkdir(parents=True, exist_ok=True)
    n_tot = len(texts)
    sh_indices = np.arange(shard_id, n_tot, num_shards, dtype=np.int64)
    n_sh = len(sh_indices)

    tok = AutoTokenizer.from_pretrained(str(model_dir), padding_side="left", trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    mod = AutoModel.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16 if use_cuda else torch.float32,
        trust_remote_code=True,
    ).to(device).eval()
    dim = int(mod.config.hidden_size)

    sh_out = np.zeros((n_sh, dim), dtype=np.float16)
    uniq_map: dict[str, int] = {}
    uniq_texts: list[str] = []
    local_to_uid = np.full(n_sh, -1, dtype=np.int32)

    for loc_i, glob_i in enumerate(sh_indices.tolist()):
        s = texts[glob_i]
        if not s:
            continue
        uid = uniq_map.get(s)
        if uid is None:
            uid = len(uniq_texts)
            uniq_map[s] = uid
            uniq_texts.append(format_qwen3_query(s) if is_query else s)
        local_to_uid[loc_i] = uid
    del uniq_map

    n_uniq = len(uniq_texts)
    bench_stats: dict[str, Any] = {}
    if n_uniq > 0:
        order = sorted(range(n_uniq), key=lambda i: len(uniq_texts[i]))
        sorted_texts = [uniq_texts[i] for i in order]
        uniq_embs = np.zeros((n_uniq, dim), dtype=np.float16)

        def _collate(batch_s: list[str]):
            return tok(batch_s, padding=True, truncation=True, max_length=max_length, return_tensors="pt")

        loader = DataLoader(
            _StringDataset(sorted_texts),
            batch_size=batch_size,
            shuffle=False,
            num_workers=4 if use_cuda else 0,
            collate_fn=_collate,
            pin_memory=use_cuda,
        )
        t_enc0 = time.time()
        cursor = 0
        bench_logged = False
        with torch.inference_mode():
            for b_i, enc in enumerate(loader, start=1):
                bsz = int(enc["input_ids"].shape[0])
                inp = enc["input_ids"].to(device, non_blocking=True)
                am = enc["attention_mask"].to(device, non_blocking=True)
                if use_cuda:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        hs = mod(input_ids=inp, attention_mask=am).last_hidden_state
                else:
                    hs = mod(input_ids=inp, attention_mask=am).last_hidden_state
                vec = F.normalize(last_token_pool(hs, am).float(), p=2, dim=-1)
                orig_u = order[cursor : cursor + bsz]
                uniq_embs[np.array(orig_u, dtype=np.int64)] = vec.cpu().numpy().astype(np.float16)
                cursor += bsz

                if (not bench_logged and cursor >= min(bench_count, n_uniq)) or b_i % 50 == 0 or cursor == n_uniq:
                    el = max(1e-6, time.time() - t_enc0)
                    rate = cursor / el
                    rem = (n_uniq - cursor) / max(1e-6, rate)
                    if not bench_logged and cursor >= min(bench_count, n_uniq):
                        bench_logged = True
                        bench_stats = {
                            "bench_unique_texts": cursor,
                            "texts_per_sec_1gpu": round(rate, 1),
                            "shard_total_unique": n_uniq,
                            "est_shard_remaining_min": round(rem / 60.0, 2),
                            "shard_eta_cst": format_cst_eta(rem),
                        }
                    log_fn(
                        f"[{prefix_tag} sh={shard_id}/{num_shards}] {cursor}/{n_uniq} uniq "
                        f"({rate:.0f} txt/s | ETA={format_cst_eta(rem)} | mem={cgroup_mem_gb()}GB)"
                    )

        valid_m = local_to_uid >= 0
        sh_out[valid_m] = uniq_embs[local_to_uid[valid_m]]
        del uniq_embs, sorted_texts

    del mod, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fn_base = f"{prefix_tag}_shard_{shard_id}_of_{num_shards}"
    np.save(op / f"{fn_base}.npy", sh_out)
    meta = {
        "prefix_tag": prefix_tag,
        "shard_id": shard_id,
        "num_shards": num_shards,
        "n_total_rows": n_tot,
        "n_shard_rows": n_sh,
        "n_unique_nonempty": n_uniq,
        "dim": dim,
        "elapsed_sec": round(time.time() - t0, 2),
        "bench": bench_stats,
    }
    (op / f"{fn_base}_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def merge_qwen3_shards_and_build_7d(
    tier: str,  # "qwen3_4b" | "qwen3_8b"
    shard_dir: str | Path,
    num_shards: int,
    cache_dir: str | Path,
    text_cache_dir: str | Path,
    out_dir: str | Path,
    mrl_dim: int = 256,
    log_fn=print,
) -> dict[str, Any]:
    """Merges item & query shards via disk memmap (low RAM!), exports MRL-256d, and computes full-dim 7d causal cosines."""
    t0 = time.time()
    sd = Path(shard_dir)
    op = Path(out_dir)
    op.mkdir(parents=True, exist_ok=True)

    tr_sp, dv_sp, _, banks, _ = load_clean_shared_cache(cache_dir, use_id=False, use_w2v=False, dense_mode="none")
    n_items_plus1 = len(banks.item_raw_key)
    with open(Path(text_cache_dir) / "text_banks.pkl", "rb") as fh:
        tb = pickle.load(fh)
    n_queries = len(tb["query_texts"])
    del tb

    sample_q = np.load(sd / f"query_{tier}_shard_0_of_{num_shards}.npy", mmap_mode="r")
    dim = int(sample_q.shape[1])
    del sample_q

    log_fn(f"[merge-{tier}] Assembling query_{tier}.npy [{n_queries}, {dim}] & item_{tier}.npy [{n_items_plus1}, {dim}] via memmap...")
    q_full = np.lib.format.open_memmap(str(op / f"query_{tier}.npy"), mode="w+", dtype=np.float16, shape=(n_queries, dim))
    q_mrl = np.zeros((n_queries, min(mrl_dim, dim)), dtype=np.float16)
    q_full[0] = 0.0
    for sh in range(num_shards):
        arr = np.load(sd / f"query_{tier}_shard_{sh}_of_{num_shards}.npy")
        q_full[sh::num_shards] = arr
        sub_m = arr[:, : min(mrl_dim, dim)].astype(np.float32)
        nrm = np.maximum(np.linalg.norm(sub_m, axis=1, keepdims=True), 1e-6)
        nz = np.linalg.norm(sub_m, axis=1) > 1e-6
        sub_m[nz] = sub_m[nz] / nrm[nz]
        q_mrl[sh::num_shards] = sub_m.astype(np.float16)
    q_full[0] = 0.0
    q_mrl[0] = 0.0
    q_full.flush()
    np.save(op / f"query_{tier}_mrl{min(mrl_dim, dim)}.npy", q_mrl)
    del q_mrl

    i_full = np.lib.format.open_memmap(str(op / f"item_{tier}.npy"), mode="w+", dtype=np.float16, shape=(n_items_plus1, dim))
    i_mrl = np.lib.format.open_memmap(str(op / f"item_{tier}_mrl{min(mrl_dim, dim)}.npy"), mode="w+", dtype=np.float16, shape=(n_items_plus1, min(mrl_dim, dim)))
    i_full[0] = 0.0
    i_mrl[0] = 0.0
    for sh in range(num_shards):
        sh_p = sd / f"item_{tier}_shard_{sh}_of_{num_shards}.npy"
        arr = np.load(sh_p, mmap_mode="r")
        target_rows = np.arange(sh, n_items_plus1, num_shards, dtype=np.int64)
        chunk = 100_000
        for st in range(0, len(target_rows), chunk):
            en = min(len(target_rows), st + chunk)
            seg = np.asarray(arr[st:en])
            i_full[target_rows[st:en]] = seg
            sub_m = seg[:, : min(mrl_dim, dim)].astype(np.float32)
            nrm = np.maximum(np.linalg.norm(sub_m, axis=1, keepdims=True), 1e-6)
            nz = np.linalg.norm(sub_m, axis=1) > 1e-6
            sub_m[nz] = sub_m[nz] / nrm[nz]
            i_mrl[target_rows[st:en]] = sub_m.astype(np.float16)
        del arr
        if sd.resolve() != op.resolve() and sh_p.exists():
            sh_p.unlink()
    i_full[0] = 0.0
    i_mrl[0] = 0.0
    i_full.flush()
    i_mrl.flush()
    del i_mrl

    log_fn(f"[merge-{tier}] Computing full-{dim}d 7d strictly causal similarity features (cgroup={cgroup_mem_gb()}GB)...")
    with np.load(Path(text_cache_dir) / "causal_history_items.npz") as zh:
        tr_hist = CausalHistoryItemsCSR(
            zh["train_session_ids"], zh["train_buy_indptr"], zh["train_buy_local_item"],
            zh["train_buy_raw_key"], zh["train_clk_indptr"], zh["train_clk_local_item"],
        )
        dv_hist = CausalHistoryItemsCSR(
            zh["dev_session_ids"], zh["dev_buy_indptr"], zh["dev_buy_local_item"],
            zh["dev_buy_raw_key"], zh["dev_clk_indptr"], zh["dev_clk_local_item"],
        )

    tr_d7 = compute_split_dense7_from_banks(tr_sp, banks.item_raw_key, i_full, q_full, tr_hist)
    dv_d7 = compute_split_dense7_from_banks(dv_sp, banks.item_raw_key, i_full, q_full, dv_hist)
    mean_d7, std_d7 = compute_train_matrix_zscore(tr_d7)

    np.savez_compressed(
        op / f"{tier}_7d_features.npz",
        train_session_ids=tr_sp.session_ids,
        dev_session_ids=dv_sp.session_ids,
        train_dense7=tr_d7,
        dev_dense7=dv_d7,
        mean_dense7=mean_d7,
        std_dense7=std_d7,
    )
    meta = {
        "tier": tier,
        "dim": dim,
        "mrl_dim": min(mrl_dim, dim),
        "n_items": n_items_plus1 - 1,
        "n_queries": n_queries,
        "elapsed_sec": round(time.time() - t0, 2),
        "product_key_used": False,
        "hard_test_lock": True,
    }
    (op / f"{tier}_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log_fn(f"[merge-{tier}] Completed in {meta['elapsed_sec']}s! Saved {tier}_7d_features.npz")
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", required=True, choices=["qwen3_4b", "qwen3_8b"])
    ap.add_argument("--text-cache-dir", required=True)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-length", type=int, default=96)
    ap.add_argument("--merge-and-build-7d", action="store_true")
    ap.add_argument("--shard-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    args = ap.parse_args(argv)

    op = Path(args.out_dir)
    op.mkdir(parents=True, exist_ok=True)
    if args.merge_and_build_7d:
        merge_qwen3_shards_and_build_7d(
            tier=args.tier,
            shard_dir=args.shard_dir or args.out_dir,
            num_shards=args.num_shards,
            cache_dir=args.cache_dir,
            text_cache_dir=args.text_cache_dir,
            out_dir=args.out_dir,
        )
        if args.artifact_out_dir:
            base = args.artifact_out_dir.rstrip("/")
            for fn in (
                f"{args.tier}_7d_features.npz",
                f"{args.tier}_manifest.json",
                f"query_{args.tier}.npy",
                f"query_{args.tier}_mrl256.npy",
                f"item_{args.tier}_mrl256.npy",
                f"item_{args.tier}.npy",
            ):
                if (op / fn).exists():
                    whh_config.publish_artifact(str(op / fn), f"{base}/{fn}", check=True)
        return

    with open(Path(args.text_cache_dir) / "text_banks.pkl", "rb") as fh:
        tb = pickle.load(fh)
    for prefix_t, texts_l, is_q in (
        (f"query_{args.tier}", tb["query_texts"], True),
        (f"item_{args.tier}", tb["item_titles"], False),
    ):
        encode_qwen3_texts_shard(
            texts=texts_l, model_dir=args.model_dir, out_dir=args.out_dir, prefix_tag=prefix_t,
            is_query=is_q, shard_id=args.shard_id, num_shards=args.num_shards,
            batch_size=args.batch_size, max_length=args.max_length,
        )
    if args.artifact_out_dir:
        whh_config.sync_artifact_dir(str(op) + "/", args.artifact_out_dir.rstrip("/") + "/", check=True)


if __name__ == "__main__":
    main()
