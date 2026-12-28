"""Signed event-stream components: collators, loaders, stream caches, and market priors.

The data path behind `USRP-Signed`. Events carry one of four polarities (`BUY`, active
clicked-not-bought, stale clicked-not-bought, `SKIP`) so that fulfilled loyalty and rejected
curiosity never share a value vector, and every feature is built strictly `< t` for user events and
strictly `< t_cut` for corpus statistics.

Core ML Methodology & Hard Compliance Locks:
  1. HARD SEAL LOCK: Train strictly on `time_index < TRAIN_CUT = 1,546,477` (`part == 'train'`).
     Evaluate strictly on locked `dev5000` (`n = 5,000`, `mem+pop == 0.3424`, `pop+bm25 == 0.3197`).
     ZERO touch of `dev_holdout_15738` or `test_19790` (`time_index >= 1,738,470`).
  2. ZERO LEAKAGE & ZERO ID EMBEDDINGS:
     Prohibited access to `product_key`, `item_key_map.parquet`, `seller_key_map.parquet`,
     or any raw `item_key` / `seller_key` / `cat_key` / `brand_key` ID embedding.
  3. PURE NEURAL RED LINE FOR ARMS S0 / S1 / S2 / S3:
     Zero handcrafted personalized, memory, persona, negative-fatigue, or query-reformulation features.
     Only strictly non-personalized `< bucket` market priors + BM25 + frozen Jina/Qwen3 relevance + 2L listwise TF.
  4. CAUSAL EVENT STREAM:
     Hard assertions `ev_t < T` and `ev_sid != sid` across `train_138k`, `dev5000`, and `click_650k`.
"""
from __future__ import annotations

import datetime
import os
import subprocess
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
WARMUP_CUT = 296_285

L_EV_DEFAULT = 80
L_Q_DEFAULT = 16
MRL_DIM = 256
JINA_EMB_DIM = 512

ORIG_N_ITEMS = 2_192_637
ORIG_N_QUERIES = 282_286

ACT_PAD = 0
ACT_SKIP = 1
ACT_CLICK_NOBUY = 2
ACT_BUY = 3

BLOCK_A_DIM = 16
BLOCK_B_DIM = 18
BLOCK_C_DIM = 12
PERSONA_DIM = 12

CLOSED_DPSEST_ARMS: tuple[str, ...] = (
    "dp_s0_market_only",
    "dp_s1_pos_attn",
    "dp_s2_mixed_signed",
    "dp_s3_dpsest",
    "dp_s4_plus_v12",
)

PURE_NEURAL_ARMS: frozenset[str] = frozenset(
    {
        "dp_s0_market_only",
        "dp_s1_pos_attn",
        "dp_s2_mixed_signed",
        "dp_s3_dpsest",
    }
)

ARTIFACT_ROOT_URI = str(whh_config.output_dir())
ARTIFACT_STEP1_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_STEP2_SUPP_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_trap_e123/shared_supplement"
ARTIFACT_JQ_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/jina_qwen3_ladder"
ARTIFACT_MT_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_boost_multitask"
ARTIFACT_CLICK_CACHE_URI = f"{ARTIFACT_MT_ROOT_URI}/shared_click_cache"
ARTIFACT_TRACK1_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_signals/track1"
ARTIFACT_V12_CHAMP_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_champion"
ARTIFACT_V14_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v14_dpsest"
ARTIFACT_STREAM_CACHE_URI = f"{ARTIFACT_V14_URI}/shared_stream_cache"

BANNED_FILENAMES = frozenset({"item_key_map.parquet", "seller_key_map.parquet"})
BANNED_PARQUET_COLUMNS = frozenset(
    {"product_key", "purchase_product_key", "target_class_product", "raw_item_id", "raw_seller_id"}
)
CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def cgroup_mem_gb() -> float:
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    return round(int(fh.read().strip()) / (1024**3), 2)
            except Exception:
                pass
    return -1.0


def format_cst_eta(remaining_seconds: float, now_utc: datetime.datetime | None = None) -> str:
    base = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=datetime.timezone.utc)
    eta = base.astimezone(CST_TZ) + datetime.timedelta(seconds=max(0.0, float(remaining_seconds)))
    return eta.strftime("%Y-%m-%d %H:%M:%S CST")


def publish_artifact(local_path: str | Path, artifact_uri: str | None, check: bool = True, profile: str | None = None) -> None:
    whh_config.publish_artifact(local_path, artifact_uri, check=check)


def verify_artifact_nonempty(artifact_uri: str, profile: str | None = None) -> int:
    return whh_config.verify_artifact_nonempty(artifact_uri)


def assert_not_banned_file(path: str | Path) -> Path:
    p = Path(path)
    if p.name in BANNED_FILENAMES:
        raise PermissionError(f"Prohibited access to banned key-map file: {p}")
    return p


def assert_permitted_parquet_columns(path: str | Path, columns: Sequence[str] | None) -> list[str]:
    assert_not_banned_file(path)
    if columns is None:
        raise PermissionError(f"Wildcard Parquet read (columns=None) is prohibited on {path}")
    col_list = [str(c) for c in columns]
    forbidden = BANNED_PARQUET_COLUMNS.intersection(col_list)
    if forbidden:
        raise PermissionError(f"Prohibited column(s) {sorted(forbidden)} requested from {path}")
    for c in col_list:
        if "product_key" in c.lower():
            raise PermissionError(f"product_key-derived column {c!r} requested from {path}")
    return col_list


def read_parquet_safe(path: str | Path, columns: Sequence[str]) -> pa.Table:
    p = assert_not_banned_file(path)
    cols = assert_permitted_parquet_columns(p, columns)
    return pq.read_table(p, columns=cols)


def iter_parquet_batches_safe(path: str | Path, columns: Sequence[str], batch_size: int = 500_000):
    p = assert_not_banned_file(path)
    cols = assert_permitted_parquet_columns(p, columns)
    pf = pq.ParquetFile(p)
    yield from pf.iter_batches(columns=cols, batch_size=batch_size)


def assert_strict_train_cut_w2v_manifest(manifest: dict[str, Any]) -> None:
    ok = (
        manifest.get("strict_train_cut_w2v") is True
        or (isinstance(manifest.get("w2v_128d_audit"), dict) and manifest["w2v_128d_audit"].get("strict_train_cut_w2v") is True)
        or (isinstance(manifest.get("hard_locks"), dict) and manifest["hard_locks"].get("strict_train_cut_w2v") is True)
    )
    if not ok:
        raise RuntimeError(f"W2V compliance lock failed: `strict_train_cut_w2v == true` missing in {sorted(manifest.keys())}")
