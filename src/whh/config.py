"""Environment-driven data and artifact roots for every pipeline in this repository.

No module in ``whh`` hard-codes a cluster, bucket, or absolute machine path. Two environment
variables decide where everything lives, and both have sane repo-relative defaults so a fresh
clone runs end-to-end without configuration:

================  ==================  =========================================================
Variable          Default             Contents
================  ==================  =========================================================
``WHH_DATA_DIR``  ``./data``          Read-only benchmark releases: ``kuaisearch/build/v1.1/``,
                                      ``jdsearch/build/v1/``, ``english_bench/build/v2/``, plus
                                      frozen encoder caches (``Qwen3-Embedding-8B``,
                                      ``jina-reranker-v3.5``) and model snapshots.
``WHH_OUTPUT_DIR``  ``./outputs``     Everything a run produces: feature caches, checkpoints,
                                      ``*_ranks.parquet``, metric JSON, and figures.
================  ==================  =========================================================

Every training and evaluation entrypoint also accepts ``--data-dir`` / ``--out-dir`` style flags
that override these defaults, and the artifact helpers below accept any URI string, so the same
code path works against a local directory (the default) or an object store without edits.

Typical layout::

    $WHH_DATA_DIR/
      kuaisearch/build/v1.1/{sessions,items,user_events,pairs}.parquet
      jdsearch/build/v1/{sessions,items,user_events}.parquet
      english_bench/build/v2/{sessions,items,user_events}.parquet
    $WHH_OUTPUT_DIR/
      runs/<experiment>/seed_<k>/{metrics.json,ranks.parquet}
      figures/
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
import shutil
from pathlib import Path
from typing import Iterable

__all__ = [
    "DATA_DIR_ENV",
    "OUTPUT_DIR_ENV",
    "DEFAULT_DATA_DIR",
    "DEFAULT_OUTPUT_DIR",
    "data_dir",
    "output_dir",
    "data_path",
    "output_path",
    "is_remote_uri",
    "publish_artifact",
    "try_publish_artifact",
    "sync_artifact_dir",
    "head_artifact",
    "verify_artifact_nonempty",
]

DATA_DIR_ENV = "WHH_DATA_DIR"
OUTPUT_DIR_ENV = "WHH_OUTPUT_DIR"
DEFAULT_DATA_DIR = "./data"
DEFAULT_OUTPUT_DIR = "./outputs"


def data_dir() -> Path:
    """Root of the read-only benchmark releases (``$WHH_DATA_DIR``, default ``./data``)."""
    return Path(os.environ.get(DATA_DIR_ENV, DEFAULT_DATA_DIR))


def output_dir() -> Path:
    """Root for run artifacts (``$WHH_OUTPUT_DIR``, default ``./outputs``)."""
    return Path(os.environ.get(OUTPUT_DIR_ENV, DEFAULT_OUTPUT_DIR))


def data_path(*parts: str) -> Path:
    """Join ``parts`` under :func:`data_dir` without creating anything."""
    return data_dir().joinpath(*parts)


def output_path(*parts: str, create_parent: bool = False) -> Path:
    """Join ``parts`` under :func:`output_dir`, optionally creating the parent directory."""
    p = output_dir().joinpath(*parts)
    if create_parent:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


def is_remote_uri(uri: str | os.PathLike[str]) -> bool:
    """True when ``uri`` names an object store rather than a local directory."""
    s = str(uri)
    return "://" in s and not s.startswith("file://")


def _reject_remote(uri: str) -> None:
    if is_remote_uri(uri):
        raise NotImplementedError(
            f"Object-store artifact I/O is not configured in this repository ({uri!r}). "
            f"Point the artifact flags at a local directory under ${OUTPUT_DIR_ENV}, or plug an "
            f"object-store client into whh.config."
        )


def publish_artifact(src: str | os.PathLike[str], dst: str | os.PathLike[str] | None, check: bool = True) -> None:
    """Copy one artifact file between the working directory and the artifact root.

    Direction-agnostic on purpose: run scripts both stage inputs in (cache -> work dir) and publish
    outputs out (work dir -> ``$WHH_OUTPUT_DIR``). A falsy ``dst`` disables publishing. ``check``
    turns a missing source into an error instead of a silent no-op.
    """
    if not dst:
        return
    _reject_remote(str(dst))
    _reject_remote(str(src))
    s = Path(src)
    if not s.is_file():
        if check:
            raise FileNotFoundError(f"Refusing to publish missing artifact: {s}")
        return
    d = Path(dst)
    if d.is_dir() or str(dst).endswith("/"):
        d.mkdir(parents=True, exist_ok=True)
        d = d / s.name
    else:
        d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(s, d)


def try_publish_artifact(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> bool:
    """Best-effort :func:`publish_artifact`; returns False instead of raising when the copy fails.

    Mirrors the staging step of the original cluster runners, which tolerated a missing cached
    artifact and recomputed it, so callers keep their ``if fetched:`` control flow.
    """
    try:
        publish_artifact(src, dst, check=True)
    except (FileNotFoundError, NotImplementedError, OSError):
        return False
    return True


def sync_artifact_dir(
    src_dir: str | os.PathLike[str],
    dst_dir: str | os.PathLike[str],
    excludes: Iterable[str] = (),
    check: bool = True,
) -> int:
    """Mirror every file under ``src_dir`` into ``dst_dir``; returns the number of files copied."""
    _reject_remote(str(src_dir))
    _reject_remote(str(dst_dir))
    src, dst = Path(src_dir), Path(dst_dir)
    if not src.is_dir():
        if check:
            raise FileNotFoundError(f"Artifact source directory does not exist: {src}")
        return 0
    n = 0
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        if any(fnmatch.fnmatch(str(rel), pat) for pat in excludes):
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, out)
        n += 1
    return n


def head_artifact(uri: str) -> dict[str, object]:
    """Size, mtime, and SHA-256 digest of one artifact; the local analogue of an object HEAD."""
    _reject_remote(uri)
    p = Path(uri)
    if not p.is_file():
        raise FileNotFoundError(f"Artifact {uri} does not exist")
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    size = p.stat().st_size
    if size <= 0:
        raise AssertionError(f"Zero-byte artifact: {uri}")
    return {
        "artifact_uri": str(uri),
        "size_bytes": size,
        "sha256": h.hexdigest(),
        "mtime": p.stat().st_mtime,
    }


def verify_artifact_nonempty(uri: str) -> int:
    """Assert that a published artifact exists and is non-empty; returns its size in bytes."""
    _reject_remote(uri)
    p = Path(uri)
    if not p.exists():
        raise FileNotFoundError(f"Artifact {uri} does not exist")
    size = p.stat().st_size
    if size <= 0:
        raise RuntimeError(f"Artifact {uri} is empty (0 bytes)!")
    return size
