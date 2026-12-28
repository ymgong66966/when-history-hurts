"""Modality gradient starvation: unfrozen history-conditioned `jina-reranker-v3.5` (0.56B).

Section 7.1. Jointly fine-tuning a language backbone with a fast tabular head yields a 0.0000
scaling slope from 24M to 14B parameters: the densely supervised, nearly linear tabular branch
drives the shared loss down within a few hundred steps while the text path must still traverse a
LoRA bottleneck and a freshly initialised probe, so its gradients are starved. Trained here with
5-fold user-disjoint out-of-fold prior-anchored residual supervision on KuaiSearch v1.1 Dev-Diag.
"""
from __future__ import annotations

import datetime
import os
import subprocess
from pathlib import Path
from typing import Any, Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470

CANONICAL_DEV5000_MEM_POP_MRR = 0.3424
CANONICAL_DEV5000_POP_BM25_MRR = 0.3197
CANONICAL_DEV5000_NO_HIST_MEM_POP_MRR = 0.3173
NO_HISTORY_TRAP_MRR_ANCHOR = 0.2185

ARTIFACT_ROOT_URI = str(whh_config.output_dir())
ARTIFACT_OUT_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v14_unfrozen_jina"

BANNED_FILENAMES = frozenset(
    {
        "item_key_map.parquet",
        "seller_key_map.parquet",
        "user_key_map.parquet",
        "dev_holdout_15738.parquet",
        "test_19790.parquet",
    }
)
BANNED_PATH_SUBSTRINGS = (
    "_key_map.parquet",
    "dev_holdout_15738",
    "test_19790",
)
BANNED_PARQUET_COLUMNS = frozenset({"product_key"})

CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def now_utc_str() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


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


def iter_parquet_batches_safe(
    path: str | Path,
    columns: Sequence[str],
    batch_size: int = 500_000,
) -> Iterator[pa.RecordBatch]:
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


def assert_strict_cache_manifest(manifest: dict[str, Any], require_w2v: bool = False) -> None:
    if require_w2v and not is_strict_train_cut_w2v_manifest(manifest):
        raise RuntimeError(f"W2V compliance lock failed in cache_manifest.json: keys={sorted(manifest.keys())}")
    hl = manifest.get("hard_locks", {})
    if hl.get("test_19790_touched") is not False or hl.get("dev_holdout_15738_touched") is not False:
        raise AssertionError(f"HARD TEST-SET LOCK violation in cache_manifest.json: {hl}")


def publish_artifact(src: str | Path, dst: str | Path, check: bool = True, profile: str | None = None) -> None:
    whh_config.publish_artifact(src, dst, check=check)


def artifact_sync(
    src_dir: str | Path,
    dst_uri: str,
    check: bool = True,
    profile: str | None = None,
    excludes: Sequence[str] = ("*.tmp", "_tmp_shards/*"),
) -> None:
    whh_config.sync_artifact_dir(src_dir, dst_uri, excludes=excludes, check=check)
