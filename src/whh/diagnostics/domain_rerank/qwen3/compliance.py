"""Hard compliance locks (`product_key` ban, items.parquet strict column allowlist, test/holdout lock, S3 verifiers)."""
from __future__ import annotations

import datetime
import os
import subprocess
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from whh import config as whh_config

BANNED_FILENAMES = frozenset(
    {
        "item_key_map.parquet",
        "seller_key_map.parquet",
        "user_key_map.parquet",
        "dev_holdout_15738.parquet",
        "test_19790.parquet",
    }
)
BANNED_PATH_SUBSTRINGS: tuple[str, ...] = (
    "_key_map.parquet",
    "dev_holdout_15738",
    "test_19790",
)
BANNED_PARQUET_COLUMNS = frozenset(
    {
        "product_key",
        "purchase_product_key",
        "target_class_product",
        "raw_item_id",
        "raw_seller_id",
    }
)
# Requirement #4: items.parquet must ONLY be read for these 5 columns — never product_key or any derived column.
PERMITTED_ITEMS_PARQUET_COLUMNS = frozenset(
    {
        "item_key",
        "title",
        "brand_name",
        "category_key",
        "seller_key",
    }
)

CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def now_utc_str() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def now_cst_str() -> str:
    return datetime.datetime.now(CST_TZ).strftime("%Y-%m-%d %H:%M:%S CST")


def format_cst_eta(remaining_seconds: float, now_utc: datetime.datetime | None = None) -> str:
    base = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=datetime.timezone.utc)
    eta = base.astimezone(CST_TZ) + datetime.timedelta(seconds=max(0.0, float(remaining_seconds)))
    return eta.strftime("%Y-%m-%d %H:%M:%S CST")


def cgroup_mem_gb() -> float:
    for p in (
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
    ):
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    return round(int(fh.read().strip()) / (1024**3), 2)
            except Exception:
                pass
    return -1.0


def assert_not_banned_file(path: str | Path) -> Path:
    p = Path(path)
    s = str(p)
    if p.name in BANNED_FILENAMES or any(sub in s for sub in BANNED_PATH_SUBSTRINGS):
        raise PermissionError(f"HARD INTEGRITY LOCK: Prohibited access to banned file/split: {p}")
    return p


def assert_permitted_parquet_columns(path: str | Path, columns: Sequence[str] | None) -> list[str]:
    p = assert_not_banned_file(path)
    if columns is None:
        raise PermissionError(
            f"Wildcard Parquet read (columns=None) is prohibited on {p}; pass explicit product_key-free columns"
        )
    col_list = [str(c) for c in columns]
    if not col_list:
        raise ValueError(f"Empty columns list passed for {p}")
    forbidden = BANNED_PARQUET_COLUMNS.intersection(col_list)
    if forbidden:
        raise PermissionError(
            f"HARD COMPLIANCE VIOLATION: Prohibited column(s) {sorted(forbidden)} requested from {p}"
        )
    for c in col_list:
        if "product_key" in c.lower():
            raise PermissionError(
                f"HARD COMPLIANCE VIOLATION: product_key-derived column {c!r} requested from {p}"
            )
    if p.name == "items.parquet":
        disallowed = set(col_list) - PERMITTED_ITEMS_PARQUET_COLUMNS
        if disallowed:
            raise PermissionError(
                f"HARD ITEMS.PARQUET ALLOWLIST VIOLATION: Only {sorted(PERMITTED_ITEMS_PARQUET_COLUMNS)} "
                f"are permitted on items.parquet; got disallowed {sorted(disallowed)}"
            )
    return col_list


def read_parquet_safe(
    path: str | Path,
    columns: Sequence[str],
    filters: list[Any] | None = None,
) -> pa.Table:
    p = assert_not_banned_file(path)
    cols = assert_permitted_parquet_columns(p, columns)
    return pq.read_table(p, columns=cols, filters=filters)


def iter_parquet_batches_safe(
    path: str | Path,
    columns: Sequence[str],
    batch_size: int = 500_000,
):
    p = assert_not_banned_file(path)
    cols = assert_permitted_parquet_columns(p, columns)
    pf = pq.ParquetFile(p)
    yield from pf.iter_batches(columns=cols, batch_size=batch_size)


def assert_clean_cache_manifest(manifest: dict[str, Any]) -> None:
    hl = manifest.get("hard_locks", {})
    if hl.get("test_19790_touched") is not False or hl.get("dev_holdout_15738_touched") is not False:
        raise AssertionError(f"HARD TEST/HOLDOUT LOCK violation in cache_manifest.json: {hl}")


def publish_artifact(local_path: str | Path, artifact_uri: str | None, check: bool = True) -> None:
    whh_config.publish_artifact(local_path, artifact_uri, check=check)


def verify_artifact_nonempty(artifact_uri: str) -> int:
    return whh_config.verify_artifact_nonempty(artifact_uri)
