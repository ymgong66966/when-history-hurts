"""Compliance guards (`product_key` ban, raw-ID ban, `< 1,546,477` W2V check, deterministic `user_key` hash)."""
from __future__ import annotations

import datetime
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

BANNED_KEYMAP_FILENAMES = frozenset({"item_key_map.parquet", "seller_key_map.parquet"})
BANNED_PARQUET_COLUMNS = frozenset({"product_key"})
BANNED_RAW_ID_FEATURE_NAMES = frozenset({"item_id", "raw_item_id", "seller_id", "raw_seller_id", "user_id", "product_key"})

CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def format_cst_eta(remaining_seconds: float, now_utc: datetime.datetime | None = None) -> str:
    """Formats an empirical ETA timestamp in UTC-6 CST given remaining seconds."""
    base = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=datetime.timezone.utc)
    eta = base.astimezone(CST_TZ) + datetime.timedelta(seconds=max(0.0, float(remaining_seconds)))
    return eta.strftime("%Y-%m-%d %H:%M:%S CST")


def user_id_to_user_key(user_id: int | str) -> str:
    """Exact KuaiSearch v1/v1.1 DATASHEET formula: `sha256('ks-v1:' + str(user_id))[:16]`."""
    return hashlib.sha256(f"ks-v1:{user_id}".encode("utf-8")).hexdigest()[:16]


def assert_not_banned_keymap(path: str | Path) -> Path:
    """Blocks general Parquet readers from touching raw key-map files."""
    p = Path(path)
    if p.name in BANNED_KEYMAP_FILENAMES:
        raise PermissionError(
            f"Prohibited direct access to key-map file {p}; only Block F's isolated seller_name text join may map item_id->item_key."
        )
    return p


def assert_permitted_parquet_columns(path: str | Path, columns: Sequence[str] | None) -> list[str]:
    """Enforces explicit column allowlist and hard-bans reading `product_key` from any Parquet."""
    assert_not_banned_keymap(path)
    if columns is None:
        raise PermissionError(
            f"Wildcard Parquet read (columns=None) is prohibited on {path}; pass explicit product_key-free columns."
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
    p = assert_not_banned_keymap(path)
    cols = assert_permitted_parquet_columns(p, columns)
    return pq.read_table(p, columns=cols, filters=filters)


def iter_parquet_batches_safe(
    path: str | Path,
    columns: Sequence[str],
    batch_size: int = 500_000,
):
    """Safe wrapper around `ParquetFile.iter_batches` enforcing banned-file & `product_key` guards."""
    p = assert_not_banned_keymap(path)
    cols = assert_permitted_parquet_columns(p, columns)
    pf = pq.ParquetFile(p)
    yield from pf.iter_batches(columns=cols, batch_size=batch_size)


def assert_strict_train_cut_w2v_manifest(manifest: Mapping[str, Any]) -> None:
    """Hard gate verifying `strict_train_cut_w2v == True` in `cache_manifest.json`."""
    ok = (
        manifest.get("strict_train_cut_w2v") is True
        or (isinstance(manifest.get("w2v_128d_audit"), dict) and manifest["w2v_128d_audit"].get("strict_train_cut_w2v") is True)
        or (isinstance(manifest.get("hard_locks"), dict) and manifest["hard_locks"].get("strict_train_cut_w2v") is True)
    )
    if not ok:
        raise RuntimeError(
            f"W2V compliance lock failed: `strict_train_cut_w2v == true` missing in cache_manifest.json! Keys={sorted(manifest.keys())}"
        )


def assert_feature_names_clean(feature_names: Sequence[str]) -> None:
    """Asserts that zero raw IDs or `product_key` ever enter any feature vector."""
    for fn in feature_names:
        low = str(fn).strip().lower()
        if low in BANNED_RAW_ID_FEATURE_NAMES or "raw_item" in low or "raw_seller" in low or "product_key" in low:
            raise AssertionError(f"RAW ID / PRODUCT_KEY BAN VIOLATION in feature name: {fn!r}")


def assert_seller_name_map_clean(
    item_key_to_seller_name: Mapping[int, str],
    allowed_item_keys: set[int],
) -> None:
    """Verifies extracted `item_key -> seller_name` map retains ONLY valid `item_key` ints and pure `str` names."""
    for k, v in item_key_to_seller_name.items():
        if not isinstance(k, int) or k not in allowed_item_keys:
            raise AssertionError(f"Unexpected or unpermitted item_key={k!r} in seller_name map")
        if not isinstance(v, str):
            raise AssertionError(f"Non-string value {type(v)} retained in seller_name map (raw ID leak check)")
