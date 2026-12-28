"""Hard compliance guards: test-set lock, `product_key` & key-map bans, W2V `< 1,546,477` gate, and CST/cgroup helpers."""
from __future__ import annotations

import datetime
import os
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

BANNED_FILENAMES: frozenset[str] = frozenset(
    {
        "item_key_map.parquet",
        "seller_key_map.parquet",
        "dev_holdout_15738.parquet",
        "test_19790.parquet",
    }
)
BANNED_PATH_TOKENS: tuple[str, ...] = (
    "item_key_map",
    "seller_key_map",
    "dev_holdout_15738",
    "test_19790",
)
BANNED_PARQUET_COLUMNS: frozenset[str] = frozenset({"product_key"})

CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def now_utc_str() -> str:
    """Formats current timestamp in UTC (`YYYY-MM-DD HH:MM:SS UTC`)."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def now_cst_str() -> str:
    """Formats current timestamp in UTC-6 CST (`YYYY-MM-DD HH:MM:SS CST`)."""
    return datetime.datetime.now(CST_TZ).strftime("%Y-%m-%d %H:%M:%S CST")


def format_cst_eta(remaining_seconds: float, now_utc: datetime.datetime | None = None) -> str:
    """Formats an empirical ETA timestamp in UTC-6 CST given remaining seconds."""
    base = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=datetime.timezone.utc)
    eta = base.astimezone(CST_TZ) + datetime.timedelta(seconds=max(0.0, float(remaining_seconds)))
    return eta.strftime("%Y-%m-%d %H:%M:%S CST")


def cgroup_mem_gb() -> float:
    """Reads current container cgroup memory usage in GiB (cgroups v2 and v1 compatible)."""
    for p in (
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
    ):
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    return round(int(fh.read().strip()) / (1024 ** 3), 2)
            except Exception:
                pass
    return -1.0


def assert_not_banned_file(path: str | Path) -> Path:
    """Blocks access to raw key-map files and locked holdout/test artifacts."""
    p = Path(path)
    p_str = str(p)
    if p.name in BANNED_FILENAMES or any(tok in p_str for tok in BANNED_PATH_TOKENS):
        raise PermissionError(f"HARD COMPLIANCE LOCK: Prohibited access to banned file/path: {p}")
    return p


def assert_permitted_parquet_columns(path: str | Path, columns: Sequence[str] | None) -> list[str]:
    """Enforces explicit column allowlist and hard-bans reading `product_key` from any Parquet."""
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
    """Hard gate verifying `< 1,546,477` W2V provenance and zero holdout/test touch."""
    if not is_strict_train_cut_w2v_manifest(manifest):
        raise RuntimeError(
            "W2V compliance lock failed: `strict_train_cut_w2v == true` not found in cache_manifest.json! "
            f"Got keys={sorted(manifest.keys())}"
        )
    hl = manifest.get("hard_locks", {})
    if hl.get("test_19790_touched") is not False or hl.get("dev_holdout_15738_touched") is not False:
        raise AssertionError(f"HARD TEST-SET LOCK violation in cache_manifest.json: {hl}")
