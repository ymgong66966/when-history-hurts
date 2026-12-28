"""Single-file entrypoint building strict `ev_t < T & ev_sid != sid` signed event-stream + query-trajectory cache
for `train_138k`, locked `dev5000`, and `click_650k` (+ train-only V99-T repeat anchor distillation targets).

Hard Locks:
  - ZERO `dev_holdout_15738` / `test_19790` training or evaluation touch.
  - ZERO `product_key`, `item_key_map.parquet`, `seller_key_map.parquet`, or raw ID embeddings.
  - Tokens carry ONLY frozen `Qwen3-8B-MRL256`, `action_type in {SKIP, CLICK_NO_BUY, BUY}`, `log(1+dt)`,
    and 5 raw boolean equality indicators (`same_item/cat/brand/seller/query`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


from whh.models.components.event_stream import (  # noqa: E402
    L_EV_DEFAULT,
    L_Q_DEFAULT,
    ARTIFACT_V14_URI,
    TEST_CUT,
    TRAIN_CUT,
    iter_parquet_batches_safe,
    publish_artifact,
    verify_artifact_nonempty,
)
from whh.models.components.event_stream.market_prior import _SafeCoreUnpickler  # noqa: E402
from whh.models.components.event_stream.stream_cache import build_shared_stream_cache  # noqa: E402


def derive_locked_dev_split_json(splits_core_pkl: Path, sessions_parquet: Path, out_json: Path) -> Path:
    """Derives `dev5000` + `dev_holdout` ID sets strictly for disjointness guard (ZERO holdout target usage)."""
    with open(splits_core_pkl, "rb") as fh:
        raw_core = _SafeCoreUnpickler(fh).load()
    dv_d = raw_core["dev5000"].__dict__ if hasattr(raw_core["dev5000"], "__dict__") else dict(raw_core["dev5000"])
    dv_sids = [int(x) for x in np.asarray(dv_d["session_ids"], dtype=np.int64).tolist()]
    if len(dv_sids) != 5000:
        raise AssertionError(f"Expected 5,000 locked dev5000 sessions, got {len(dv_sids)}")
    dv_set = set(dv_sids)
    del raw_core, dv_d

    holdout_sids: list[int] = []
    for batch in iter_parquet_batches_safe(
        sessions_parquet, columns=["session_id", "time_index", "part", "purchased"], batch_size=500_000
    ):
        for sid_r, t_r, p_r, pur_r in zip(
            batch.column("session_id").to_pylist(),
            batch.column("time_index").to_pylist(),
            batch.column("part").to_pylist(),
            batch.column("purchased").to_pylist(),
        ):
            t = int(t_r)
            if TRAIN_CUT <= t < TEST_CUT and p_r != "test" and pur_r and len(pur_r) > 0:
                s = int(sid_r)
                if s not in dv_set:
                    holdout_sids.append(s)
    if len(holdout_sids) != 15738:
        raise AssertionError(f"Expected 15,738 dev_holdout sessions for exclusion lock, got {len(holdout_sids)}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"dev5000": dv_sids, "dev_holdout": holdout_sids}), encoding="utf-8")
    return out_json


def precompute_and_save_v99t_train_priors(
    teacher_ckpt: Path,
    cache_dir: Path,
    supp_dir: Path,
    qwen3_dir: Path,
    jina_dir: Path,
    out_dir: Path,
    artifact_out_dir: str | None,
) -> dict[str, float]:
    """Computes frozen V99-T repeat teacher priors strictly on `train_138k` (NEVER stored on `dev5000`)."""
    import torch
    from whh.models.components.listwise_core.data import load_clean_shared_cache
    from whh.models.components.listwise_core.evaluation import precompute_v99t_teacher_on_train

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_sp, dv_sp, norm, banks, _ = load_clean_shared_cache(
        cache_dir=cache_dir,
        dense_tier="qwen3_8b",
        dense_cache_dir=qwen3_dir,
        supplement_dir=supp_dir,
        use_e1=True,
        jina_cache_dir=jina_dir,
        use_jina=True,
        use_jina_emb=True,
        use_w2v=True,
    )
    t_mrr = precompute_v99t_teacher_on_train(teacher_ckpt, tr_sp, dv_sp, banks, norm, device=dev, verify_anchors=True)
    assert tr_sp.teacher_log_probs is not None and tr_sp.teacher_gate_probs is not None
    out_npz = out_dir / "v99t_train138k_teacher.npz"
    np.savez_compressed(
        out_npz,
        train_session_ids=tr_sp.session_ids,
        train_teacher_log_probs=tr_sp.teacher_log_probs.astype(np.float32),
        train_teacher_gate_probs=tr_sp.teacher_gate_probs.astype(np.float32),
    )
    if artifact_out_dir:
        uri = f"{artifact_out_dir.rstrip('/')}/v99t_train138k_teacher.npz"
        publish_artifact(out_npz, uri, check=True)
        sz = verify_artifact_nonempty(uri)
        print(f"[v99t-cache] Uploaded & verified {uri} ({sz:,} bytes; teacher dev5000 MRR={t_mrr:.4f})", flush=True)
    return {"teacher_dev5000_mrr": round(float(t_mrr), 4), "train_repeat_sessions": int(tr_sp.is_repeat_sess.sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-root", default="/tmp/cache")
    ap.add_argument("--out-dir", default="/tmp/cache/stream_cache")
    ap.add_argument("--artifact-out-dir", default=f"{ARTIFACT_V14_URI}/stream_cache")
    ap.add_argument("--l-ev", type=int, default=L_EV_DEFAULT)
    ap.add_argument("--l-q", type=int, default=L_Q_DEFAULT)
    ap.add_argument("--skip-teacher", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    cr = Path(args.cache_root)
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    dev_json = derive_locked_dev_split_json(
        splits_core_pkl=cr / "core" / "splits_core.pkl",
        sessions_parquet=cr / "kuaisearch" / "sessions.parquet",
        out_json=out_p / "_locked_dev_exclusion.json",
    )
    manifest = build_shared_stream_cache(
        ks_dir=cr / "kuaisearch",
        cache_dir=cr / "core",
        click_cache_dir=cr / "shared_click_cache",
        text_cache_dir=cr / "text",
        qwen3_cache_dir=cr / "qwen3_8b",
        dev_split_json_path=dev_json,
        out_dir=out_p,
        artifact_out_dir=args.artifact_out_dir,
        l_ev=args.l_ev,
        l_q=args.l_q,
    )
    teacher_ckpt = cr / "anchors" / "teacher_s0.pt"
    if not args.skip_teacher and teacher_ckpt.exists():
        v99_info = precompute_and_save_v99t_train_priors(
            teacher_ckpt=teacher_ckpt,
            cache_dir=cr / "core",
            supp_dir=cr / "v12_supp",
            qwen3_dir=cr / "qwen3_8b",
            jina_dir=cr / "jina_v35",
            out_dir=out_p,
            artifact_out_dir=args.artifact_out_dir,
        )
        manifest["v99t_train_priors"] = v99_info
        (out_p / "stream_cache_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if args.artifact_out_dir:
            publish_artifact(out_p / "stream_cache_manifest.json", f"{args.artifact_out_dir.rstrip('/')}/stream_cache_manifest.json")
            verify_artifact_nonempty(f"{args.artifact_out_dir.rstrip('/')}/stream_cache_manifest.json")

    print(f"[dpsest_cache] DONE in {time.time() - t0:.1f}s -> {args.artifact_out_dir}", flush=True)


if __name__ == "__main__":
    main()
