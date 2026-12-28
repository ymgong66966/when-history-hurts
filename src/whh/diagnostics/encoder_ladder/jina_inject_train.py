"""Step A2: Builds 8d strictly causal Jina listwise + history cosine features & trains `E1-noID + Jina` Logit-Space MoE."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .data_cache import CleanCSRSplit, compute_train_matrix_zscore, load_clean_shared_cache
from .models import ARM_SPECS
from .text_cache import CausalHistoryItemsCSR
from .train_eval import aggregate_3seed_arm_dir, run_single_arm_seed
from whh import config as whh_config


def _accumulate_train_item_jina_bank(
    train_split: CleanCSRSplit,
    train_jina_embs: np.ndarray,
    n_items: int,
) -> np.ndarray:
    """Pools mean L2-normalized 512d Jina contextual embeddings strictly over `< TRAIN_CUT` `train_split` items."""
    dim = int(train_jina_embs.shape[1])
    sums = np.zeros((n_items + 1, dim), dtype=np.float32)
    counts = np.zeros(n_items + 1, dtype=np.int32)
    chunk = 250_000
    c_tot = int(train_split.cand_indptr[-1])
    for st in range(0, c_tot, chunk):
        en = min(c_tot, st + chunk)
        lids = train_split.cand_local_item[st:en]
        vecs = np.asarray(train_jina_embs[st:en], dtype=np.float32)
        np.add.at(sums, lids, vecs)
        np.add.at(counts, lids, 1)
    nz = counts > 0
    norms = np.maximum(np.linalg.norm(sums[nz], axis=1, keepdims=True), 1e-6)
    out = np.zeros((n_items + 1, dim), dtype=np.float16)
    out[nz] = (sums[nz] / norms).astype(np.float16)
    return out


def compute_split_jina8_features(
    split: CleanCSRSplit,
    item_raw_key: np.ndarray,
    flat_jina_scores: np.ndarray,
    flat_jina_embs: np.ndarray | None,
    item_jina_bank: np.ndarray | None,
    hist_csr: CausalHistoryItemsCSR | None,
) -> np.ndarray:
    """Computes 8d strictly causal Jina listwise features:
    [0] jina_score, [1] jina_score_z, [2] jina_score_vs_max, [3] jina_score_vs_old,
    [4] jina_cos_pool, [5] jina_max_cos_buy, [6] jina_max_cos_clk, [7] jina_cross_cos_buy.
    """
    c_tot = int(split.cand_indptr[-1])
    if flat_jina_scores.shape != (c_tot,):
        raise ValueError(f"{split.name} flat_jina_scores shape {flat_jina_scores.shape} != ({c_tot},)")
    out = np.zeros((c_tot, 8), dtype=np.float16)

    for r_i in range(len(split)):
        cs, ce = int(split.cand_indptr[r_i]), int(split.cand_indptr[r_i + 1])
        sc = flat_jina_scores[cs:ce].astype(np.float32)
        x37_seg = split.cand_x37[cs:ce]
        is_old = (x37_seg[:, 0] > 0.5) | (x37_seg[:, 1] > 0.5)

        mu = float(sc.mean())
        sd = float(sc.std()) + 1e-6
        sc_z = (sc - mu) / sd
        sc_vs_max = sc - float(sc.max())
        sc_vs_old = (sc - float(sc[is_old].max())) if bool(is_old.any()) else np.zeros_like(sc)

        feat = np.zeros((ce - cs, 8), dtype=np.float32)
        feat[:, 0] = sc
        feat[:, 1] = sc_z
        feat[:, 2] = sc_vs_max
        feat[:, 3] = sc_vs_old

        if flat_jina_embs is not None:
            ce_u = np.asarray(flat_jina_embs[cs:ce], dtype=np.float32)
            pool_v = ce_u.mean(axis=0)
            p_nrm = float(np.linalg.norm(pool_v))
            if p_nrm > 1e-6:
                feat[:, 4] = ce_u @ (pool_v / p_nrm)

            if item_jina_bank is not None and hist_csr is not None:
                c_raw = item_raw_key[split.cand_local_item[cs:ce]]
                bs, be = int(hist_csr.buy_indptr[r_i]), int(hist_csr.buy_indptr[r_i + 1])
                ks, ke = int(hist_csr.clk_indptr[r_i]), int(hist_csr.clk_indptr[r_i + 1])
                if be > bs:
                    buy_u = item_jina_bank[hist_csr.buy_local_item[bs:be]].astype(np.float32)
                    buy_nz = np.linalg.norm(buy_u, axis=1) > 1e-5
                    if np.any(buy_nz):
                        sim_b = ce_u @ buy_u[buy_nz].T
                        feat[:, 5] = sim_b.max(axis=1)
                        same_m = c_raw[:, None] == hist_csr.buy_raw_key[bs:be][buy_nz][None, :]
                        feat[:, 7] = np.maximum(0.0, np.where(same_m, -1.0, sim_b).max(axis=1))
                if ke > ks:
                    clk_u = item_jina_bank[hist_csr.clk_local_item[ks:ke]].astype(np.float32)
                    clk_nz = np.linalg.norm(clk_u, axis=1) > 1e-5
                    if np.any(clk_nz):
                        feat[:, 6] = (ce_u @ clk_u[clk_nz].T).max(axis=1)

        out[cs:ce] = feat.astype(np.float16)
    return out


def build_jina8_feature_cache(
    cache_dir: str | Path,
    text_cache_dir: str | Path,
    jina_dir: str | Path,
    out_dir: str | Path | None = None,
    log_fn=print,
) -> dict[str, Any]:
    """Builds `jina_8d_features.npz` (with strict train-only z-score stats) from encoded Jina scores & embeddings."""
    t0 = time.time()
    jp = Path(jina_dir)
    op = Path(out_dir) if out_dir is not None else jp
    op.mkdir(parents=True, exist_ok=True)

    tr_sp, dv_sp, _, banks, _ = load_clean_shared_cache(cache_dir, use_id=False, use_w2v=False, dense_mode="none")
    tr_sc = np.load(jp / "train_jina_scores.npy")
    dv_sc = np.load(jp / "dev5000_jina_scores.npy")

    tr_emb_p = jp / "train_jina_cand_embs.npy"
    dv_emb_p = jp / "dev5000_jina_cand_embs.npy"
    has_embs = tr_emb_p.exists() and dv_emb_p.exists()
    tr_em = np.load(tr_emb_p, mmap_mode="r") if has_embs else None
    dv_em = np.load(dv_emb_p) if has_embs else None

    tr_hist = dv_hist = None
    item_j_bank = None
    hist_npz = Path(text_cache_dir) / "causal_history_items.npz"
    if has_embs and tr_em is not None and hist_npz.exists():
        log_fn("[jina-8d] Pooling train-only 512d item Jina contextual bank & loading <T history CSRs...")
        item_j_bank = _accumulate_train_item_jina_bank(tr_sp, tr_em, n_items=len(banks.item_raw_key) - 1)
        with np.load(hist_npz) as zh:
            tr_hist = CausalHistoryItemsCSR(
                zh["train_session_ids"],
                zh["train_buy_indptr"],
                zh["train_buy_local_item"],
                zh["train_buy_raw_key"],
                zh["train_clk_indptr"],
                zh["train_clk_local_item"],
            )
            dv_hist = CausalHistoryItemsCSR(
                zh["dev_session_ids"],
                zh["dev_buy_indptr"],
                zh["dev_buy_local_item"],
                zh["dev_buy_raw_key"],
                zh["dev_clk_indptr"],
                zh["dev_clk_local_item"],
            )

    log_fn("[jina-8d] Computing 8d causal Jina features for train (138,261) & locked dev5000 (5,000)...")
    tr_j8 = compute_split_jina8_features(tr_sp, banks.item_raw_key, tr_sc, tr_em, item_j_bank, tr_hist)
    dv_j8 = compute_split_jina8_features(dv_sp, banks.item_raw_key, dv_sc, dv_em, item_j_bank, dv_hist)
    mean_j8, std_j8 = compute_train_matrix_zscore(tr_j8)

    np.savez_compressed(
        op / "jina_8d_features.npz",
        train_session_ids=tr_sp.session_ids,
        dev_session_ids=dv_sp.session_ids,
        train_jina8=tr_j8,
        dev_jina8=dv_j8,
        mean_jina8=mean_j8,
        std_jina8=std_j8,
    )
    meta = {
        "elapsed_sec": round(time.time() - t0, 2),
        "has_contextual_512d_embeddings": has_embs,
        "train_shape": list(tr_j8.shape),
        "dev_shape": list(dv_j8.shape),
        "product_key_used": False,
        "hard_test_lock": True,
    }
    (op / "jina_8d_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log_fn(f"[jina-8d] Saved jina_8d_features.npz in {meta['elapsed_sec']}s (has_embs={has_embs})")
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-features-only", action="store_true")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--text-cache-dir", default="")
    ap.add_argument("--supplement-dir", default=None)
    ap.add_argument("--jina-cache-dir", required=True)
    ap.add_argument("--dense-tier", default="e5_small", choices=["e5_small", "qwen3_4b", "qwen3_8b"])
    ap.add_argument("--dense-cache-dir", default=None)
    ap.add_argument("--arm", default="arm_e1_noid_jina", choices=sorted(ARM_SPECS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--aggregate-3seed", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--git-commit", default="unknown")
    args = ap.parse_args(argv)

    j8_path = Path(args.jina_cache_dir) / "jina_8d_features.npz"
    if args.build_features_only or not j8_path.exists():
        build_jina8_feature_cache(
            cache_dir=args.cache_dir,
            text_cache_dir=args.text_cache_dir,
            jina_dir=args.jina_cache_dir,
        )
        if args.build_features_only:
            if args.artifact_out_dir:
                for fn in ("jina_8d_features.npz", "jina_8d_manifest.json"):
                    whh_config.publish_artifact(str(Path(args.jina_cache_dir) / fn), f"{args.artifact_out_dir.rstrip('/')}/{fn}", check=True)
            return

    spec = ARM_SPECS[args.arm]
    tr_sp, dv_sp, norm, banks, manifest = load_clean_shared_cache(
        cache_dir=args.cache_dir,
        use_id=bool(spec["use_id"]),
        use_w2v=bool(spec["use_w2v"]),
        dense_mode=str(spec["dense_mode"]),
        dense_tier=args.dense_tier,
        dense_cache_dir=args.dense_cache_dir,
        supplement_dir=args.supplement_dir,
        use_e1=bool(spec["use_e1"]),
        jina_cache_dir=args.jina_cache_dir,
        use_jina=bool(spec["use_jina"]),
        use_jina_emb=bool(spec["use_jina_emb"]),
    )
    if args.aggregate_3seed:
        aggregate_3seed_arm_dir(args.out_dir, dv_sp)
        return

    run_single_arm_seed(
        arm=args.arm,
        seed=args.seed,
        train_split=tr_sp,
        dev_split=dv_sp,
        norm=norm,
        banks=banks,
        cache_manifest=manifest,
        out_dir=args.out_dir,
        artifact_out_dir=args.artifact_out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_steps=args.max_steps,
        git_commit=args.git_commit,
    )


if __name__ == "__main__":
    main()
