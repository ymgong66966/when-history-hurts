"""S3 helpers, hard compliance guards (`product_key` & W2V `< 1,546,477`), and CST ETA formatter."""
from __future__ import annotations

import datetime
import subprocess
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from whh import config as whh_config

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

CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def format_cst_eta(remaining_seconds: float, now_utc: datetime.datetime | None = None) -> str:
    """Formats an empirical ETA timestamp in UTC-6 CST given remaining seconds."""
    base = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=datetime.timezone.utc)
    eta = base.astimezone(CST_TZ) + datetime.timedelta(seconds=max(0.0, float(remaining_seconds)))
    return eta.strftime("%Y-%m-%d %H:%M:%S CST")


def publish_artifact(local_path: str | Path, artifact_uri: str | None, check: bool = True, profile: str | None = None) -> None:
    """Uploads or downloads a single file via AWS CLI."""
    whh_config.publish_artifact(local_path, artifact_uri, check=check)


def verify_artifact_nonempty(artifact_uri: str, profile: str | None = None) -> int:
    """Verifies an artifact exists and has size > 0 bytes; returns byte size."""
    return whh_config.verify_artifact_nonempty(artifact_uri)


def assert_not_banned_file(path: str | Path) -> Path:
    """Blocks access to raw key-map files that leak file-order popularity."""
    p = Path(path)
    if p.name in BANNED_FILENAMES:
        raise PermissionError(f"Prohibited access to banned key-map file: {p}")
    return p


def assert_permitted_parquet_columns(path: str | Path, columns: Sequence[str] | None) -> list[str]:
    """Enforces explicit column allowlist and hard-bans reading `product_key*` from any Parquet."""
    assert_not_banned_file(path)
    if columns is None:
        raise PermissionError(
            f"Wildcard Parquet read (columns=None) is prohibited on {path}; pass explicit product_key-free columns"
        )
    col_list = [str(c) for c in columns]
    forbidden = BANNED_PARQUET_COLUMNS.intersection(col_list)
    if forbidden:
        raise PermissionError(
            f"HARD COMPLIANCE VIOLATION: Prohibited column(s) {sorted(forbidden)} requested from {path}"
        )
    for c in col_list:
        if "product_key" in c.lower():
            raise PermissionError(f"HARD COMPLIANCE VIOLATION: product_key-derived column {c!r} requested from {path}")
    return col_list


def read_parquet_safe(
    path: str | Path,
    columns: Sequence[str],
    filters: list[Any] | None = None,
) -> pa.Table:
    """Safe wrapper around `pyarrow.parquet.read_table` enforcing banned-file & `product_key` guards."""
    p = assert_not_banned_file(path)
    cols = assert_permitted_parquet_columns(p, columns)
    return pq.read_table(p, columns=cols, filters=filters)


def iter_parquet_batches_safe(
    path: str | Path,
    columns: Sequence[str],
    batch_size: int = 500_000,
):
    """Safe wrapper around `ParquetFile.iter_batches` enforcing banned-file & `product_key` guards."""
    p = assert_not_banned_file(path)
    cols = assert_permitted_parquet_columns(p, columns)
    pf = pq.ParquetFile(p)
    yield from pf.iter_batches(columns=cols, batch_size=batch_size)


def is_strict_train_cut_w2v_manifest(manifest: dict[str, Any]) -> bool:
    """Checks whether `cache_manifest.json` certifies `strict_train_cut_w2v == True`."""
    if manifest.get("strict_train_cut_w2v") is True:
        return True
    if isinstance(manifest.get("w2v_128d_audit"), dict) and manifest["w2v_128d_audit"].get("strict_train_cut_w2v") is True:
        return True
    if isinstance(manifest.get("hard_locks"), dict) and manifest["hard_locks"].get("strict_train_cut_w2v") is True:
        return True
    return False


def assert_strict_train_cut_w2v_manifest(manifest: dict[str, Any]) -> None:
    """Hard gate required before running any W2V-dependent arm."""
    if not is_strict_train_cut_w2v_manifest(manifest):
        raise RuntimeError(
            "W2V compliance lock failed: `strict_train_cut_w2v == true` not found in cache_manifest.json! "
            f"Got keys={sorted(manifest.keys())}"
        )
