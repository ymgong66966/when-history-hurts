"""Line 1 Pure-Text Domain-Adapted Listwise Reranker: `jinaai/jina-reranker-v3.5` on Full `< 1,546,477` KuaiSearch v1.1.

Hard Protocol & Leakage Guardrails:
  1. GPU Pool: strictly `gpu-general-v2` (`karpenter.k8s.aws/instance-family: g6e`, 8x L40S 48GB, memory requests == limits).
  2. Strict Eval Lock: `dev5000` ONLY (`n = 5,000`, canonical `mem+pop == 0.3424`, `pop+bm25 == 0.3197`).
     ZERO touch of `test` (19,790) or `dev_holdout` (15,738).
  3. Zero Modality Starvation: plain text `(query, candidate title + brand + category)` ONLY; zero tabular/popularity/history features.
  4. Zero `product_key`: `items.parquet` read ONLY for `item_key`, `title`, `brand_name`, `category_key` (`seller_key` optional audit).
     `product_key`, `item_key_map.parquet`, and `seller_key_map.parquet` are hard-banned.
  5. Strict Causal Cutoff: training sessions strictly `time_index < 1,546,477` (`DEV_CUT`).
  6. Label-Blind Candidate Pools: candidate lists are NEVER filtered, truncated, or gold-injected using `gold_idx`/`trap`/`purchase` labels.
  7. `use_kernels=False` when loading HuggingFace `JinaForRanking`.
"""
from __future__ import annotations

import datetime
import os
import subprocess
from pathlib import Path
from typing import Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
WARMUP_CUT = 296_285
N_BUCKETS = 10
WARMUP_BUCKETS = 2

PURCHASE_LOSS_WEIGHT = 2.0
CLICK_LOSS_WEIGHT = 1.0

ARTIFACT_ROOT_URI = str(whh_config.output_dir())
ARTIFACT_KS_V11_URI = f"{ARTIFACT_ROOT_URI}/kuaisearch/build/v1.1"
ARTIFACT_DEV_SPLIT_JSON_URI = f"{ARTIFACT_ROOT_URI}/runs/prereg_post_v7/dev_split_sids.json"
ARTIFACT_STEP1_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_CLICK_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_boost_multitask/shared_click_cache"
ARTIFACT_V12_ARM1B_ABC_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_champion/runs/v12_arm1b_abc"
ARTIFACT_JINA_MODEL_URI = f"{ARTIFACT_ROOT_URI}/models/jinaai/jina-reranker-v3.5/3a6c93b200f625cd4d093d2b4ceaf7f90013f136"
ARTIFACT_OUT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v13_domain_rerank/jina_v35_788k"

BANNED_FILENAMES = frozenset({"item_key_map.parquet", "seller_key_map.parquet"})
BANNED_PARQUET_COLUMNS = frozenset(
    {
        "product_key",
        "purchase_product_key",
        "target_class_product",
        "raw_item_id",
        "raw_seller_id",
    }
)
PERMITTED_ITEMS_COLUMNS = frozenset({"item_key", "title", "brand_name", "category_key", "seller_key"})

CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def format_cst_eta(remaining_seconds: float, now_utc: datetime.datetime | None = None) -> str:
    base = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=datetime.timezone.utc)
    eta = base.astimezone(CST_TZ) + datetime.timedelta(seconds=max(0.0, float(remaining_seconds)))
    return eta.strftime("%Y-%m-%d %H:%M:%S CST")


def cgroup_mem_gb() -> float:
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    return round(int(fh.read().strip()) / (1024**3), 2)
            except Exception:
                pass
    return -1.0


def assert_not_banned_file(path: str | Path) -> Path:
    p = Path(path)
    if p.name in BANNED_FILENAMES:
        raise PermissionError(f"Prohibited access to banned key-map file: {p}")
    return p


def assert_permitted_parquet_columns(path: str | Path, columns: Sequence[str] | None) -> list[str]:
    p = assert_not_banned_file(path)
    if columns is None:
        raise PermissionError(f"Wildcard Parquet read (columns=None) is prohibited on {p}")
    col_list = [str(c) for c in columns]
    if not col_list:
        raise ValueError(f"Empty column list passed for {p}")
    forbidden = BANNED_PARQUET_COLUMNS.intersection(col_list)
    if forbidden:
        raise PermissionError(f"Prohibited column(s) {sorted(forbidden)} requested from {p}")
    for c in col_list:
        if "product_key" in c.lower():
            raise PermissionError(f"product_key-derived column {c!r} requested from {p}")
    if p.name == "items.parquet":
        disallowed_items = set(col_list) - PERMITTED_ITEMS_COLUMNS
        if disallowed_items:
            raise PermissionError(
                f"items.parquet read restricted to {sorted(PERMITTED_ITEMS_COLUMNS)}; got disallowed {sorted(disallowed_items)}"
            )
    return col_list


def iter_parquet_batches_safe(
    path: str | Path,
    columns: Sequence[str],
    batch_size: int = 500_000,
) -> Iterator[pa.RecordBatch]:
    cols = assert_permitted_parquet_columns(path, columns)
    pf = pq.ParquetFile(str(path))
    yield from pf.iter_batches(columns=cols, batch_size=batch_size)


def read_parquet_safe(
    path: str | Path,
    columns: Sequence[str],
    filters: list[tuple] | None = None,
) -> pa.Table:
    cols = assert_permitted_parquet_columns(path, columns)
    return pq.read_table(str(path), columns=cols, filters=filters)


def publish_artifact(local_path: str | Path, artifact_uri: str | None, check: bool = True, profile: str | None = None) -> None:
    whh_config.publish_artifact(local_path, artifact_uri, check=check)


def artifact_sync(
    src: str | Path,
    dst: str | Path,
    excludes: Sequence[str] = ("*.tmp",),
    check: bool = True,
    profile: str | None = None,
) -> None:
    whh_config.sync_artifact_dir(src, dst, excludes=excludes, check=check)


def verify_artifact_nonempty(artifact_uri: str, profile: str | None = None) -> int:
    return whh_config.verify_artifact_nonempty(artifact_uri)
