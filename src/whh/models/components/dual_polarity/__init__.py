"""Dual-polarity signed evidence: semantic negative repulsion, clickbait trap rates, action timeline.

The orthogonal attraction/rejection subspaces of Section 4.2. Appending signed events to one
target-attention stream makes the convex attention simplex cancel the two polarities (-51 bps ALL);
splitting them here lifts TRAP MRR by +308 bps [+195, +421] over positive-only attention.

Hard Protocol & Integrity Locks:
  1. HARD SEAL LOCK: Train strictly on `time_index < TRAIN_CUT = 1,546,477` (`part == 'train'`).
     Evaluate & select strictly on locked `dev5000` (`n = 5,000`, canonical `mem+pop == 0.3424`, `pop+bm25 == 0.3197`).
     ZERO touch of `dev_holdout_15738`, `test_19790` (`time_index >= 1,738,470`), or `product_key`.
  2. ZERO access to `item_key_map.parquet` or `seller_key_map.parquet`.
  3. Closed 4-arm x 3-seed matrix, sealed in one round (no post-hoc arm chasing).
"""
from __future__ import annotations

import datetime
import subprocess
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
WARMUP_CUT = 296_285
N_CAUSAL_BUCKETS = 64

ARTIFACT_ROOT_URI = str(whh_config.output_dir())
ARTIFACT_STEP1_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_STEP2_SUPP_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_trap_e123/shared_supplement"
ARTIFACT_JQ_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/jina_qwen3_ladder"
ARTIFACT_MT_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_boost_multitask"
ARTIFACT_CLICK_CACHE_URI = f"{ARTIFACT_MT_ROOT_URI}/shared_click_cache"
ARTIFACT_TRACK1_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_signals/track1"
ARTIFACT_TRACK2_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_signals/track2"
ARTIFACT_V12_CHAMP_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_champion"
ARTIFACT_V13_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v13_neg_sem"
ARTIFACT_V13_APLUS_CACHE_URI = f"{ARTIFACT_V13_URI}/shared_aplus_cache"

BLOCK_A_DIM = 16
BLOCK_B_DIM = 18
BLOCK_C_DIM = 12
BLOCK_E_DIM = 18
SESS_DEMO_DIM = 12

BLOCK_A1_NAMES: tuple[str, ...] = (
    "has_bought_hist",
    "has_rejected_nobuy_hist",
    "has_skipped_hist",
    "has_clicked_hist",
    "max_cos_rejected_nobuy",
    "mean_cos_rejected_nobuy",
    "max_cos_skipped",
    "mean_cos_skipped",
    "max_cos_bought",
    "max_cos_clicked",
    "diff_bought_minus_rejected",
    "diff_bought_minus_skipped",
    "diff_clicked_minus_skipped",
    "max_cos_rejected_sess_z",
    "max_cos_skipped_sess_z",
    "net_sem_pref_sess_z",
)

BLOCK_A2_NAMES: tuple[str, ...] = (
    "item_clk_nobuy_rate",
    "qi_clk_nobuy_rate",
    "seller_clk_nobuy_rate",
    "item_skip_rate",
    "item_clk_nobuy_sess_z",
    "qi_clk_nobuy_sess_z",
    "seller_clk_nobuy_sess_z",
    "item_skip_sess_z",
    "item_clk_nobuy_rank_pct",
    "qi_clk_nobuy_rank_pct",
    "seller_clk_nobuy_rank_pct",
    "item_skip_rank_pct",
)

BLOCK_A1_DIM = len(BLOCK_A1_NAMES)  # 16
BLOCK_A2_DIM = len(BLOCK_A2_NAMES)  # 12
A3_TIMELINE_LEN = 16
A3_OUT_DIM = 24

CLOSED_V13_ARMS: tuple[str, ...] = (
    "v13_sem_neg",
    "v13_clickbait",
    "v13_all_a_plus",
    "v13_e12c_a_plus",
)

BANNED_FILENAMES = frozenset({"item_key_map.parquet", "seller_key_map.parquet"})
BANNED_PARQUET_COLUMNS = frozenset(
    {"product_key", "purchase_product_key", "target_class_product", "raw_item_id", "raw_seller_id"}
)
CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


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


def is_strict_train_cut_w2v_manifest(manifest: dict[str, Any]) -> bool:
    if manifest.get("strict_train_cut_w2v") is True:
        return True
    if isinstance(manifest.get("w2v_128d_audit"), dict) and manifest["w2v_128d_audit"].get("strict_train_cut_w2v") is True:
        return True
    if isinstance(manifest.get("hard_locks"), dict) and manifest["hard_locks"].get("strict_train_cut_w2v") is True:
        return True
    return False


def assert_strict_train_cut_w2v_manifest(manifest: dict[str, Any]) -> None:
    if not is_strict_train_cut_w2v_manifest(manifest):
        raise RuntimeError(f"W2V compliance lock failed: `strict_train_cut_w2v == true` missing in {sorted(manifest.keys())}")
