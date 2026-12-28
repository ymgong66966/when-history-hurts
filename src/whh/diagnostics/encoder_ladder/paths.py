"""Artifact paths, hard compliance guards (`product_key` & W2V `< 1,546,477`), model weight checker, and CST ETA helper."""
from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from . import ARTIFACT_EXP_ROOT_URI, ARTIFACT_ROOT_URI, MODEL_ROOT

ARTIFACT_STEP1_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_STEP2_SUPP_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_trap_e123/shared_supplement"
ARTIFACT_TEXT_CACHE_URI = f"{ARTIFACT_EXP_ROOT_URI}/shared_text_cache"
ARTIFACT_MODELS_PREFIX = MODEL_ROOT

BANNED_FILENAMES = frozenset({"item_key_map.parquet", "seller_key_map.parquet"})
BANNED_PARQUET_COLUMNS = frozenset({"product_key"})

MODEL_CANDIDATE_PREFIXES: dict[str, tuple[str, ...]] = {
    "jina_v35": (
        f"{ARTIFACT_MODELS_PREFIX}/jinaai/jina-reranker-v3.5",
        f"{ARTIFACT_MODELS_PREFIX}/jina-reranker-v3.5",
        f"{ARTIFACT_MODELS_PREFIX}/jinaai/jina-reranker-v3",
        f"{ARTIFACT_MODELS_PREFIX}/jina-reranker-v3",
    ),
    "qwen3_emb_4b": (
        f"{ARTIFACT_MODELS_PREFIX}/Qwen/Qwen3-Embedding-4B",
        f"{ARTIFACT_MODELS_PREFIX}/Qwen3-Embedding-4B",
    ),
    "qwen3_emb_8b": (
        f"{ARTIFACT_MODELS_PREFIX}/Qwen/Qwen3-Embedding-8B",
        f"{ARTIFACT_MODELS_PREFIX}/Qwen3-Embedding-8B",
    ),
}

CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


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


def assert_not_banned_file(path: str | Path) -> Path:
    """Blocks access to raw key-map files that leak file-order popularity."""
    p = Path(path)
    if p.name in BANNED_FILENAMES:
        raise PermissionError(f"Prohibited access to banned key-map file: {p}")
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


@dataclass
class ModelWeightStatus:
    model_tag: str
    ready: bool
    artifact_prefix: str | None
    artifact_uri: str | None
    total_safetensors_bytes: int
    n_safetensors_files: int
    reason: str


def verify_model_folder_objects(
    objects_by_rel_key: dict[str, int],
    index_json_payload: dict[str, Any] | None = None,
    require_modeling_py: bool = False,
    min_shard_bytes: int = 10_000_000,
) -> tuple[bool, int, int, str]:
    """Validates that one flat model directory contains complete config, tokenizer, and safetensors."""
    if "config.json" not in objects_by_rel_key or objects_by_rel_key["config.json"] < 100:
        return False, 0, 0, "missing_or_empty_config.json"

    has_tok = any(
        k in objects_by_rel_key and objects_by_rel_key[k] > 50
        for k in ("tokenizer.json", "tokenizer_config.json")
    )
    if not has_tok:
        return False, 0, 0, "missing_tokenizer_files"

    if require_modeling_py:
        has_custom_py = any(k.endswith(".py") and sz > 500 for k, sz in objects_by_rel_key.items())
        if not has_custom_py:
            return False, 0, 0, "missing_custom_modeling_py"

    # Reject active lock/temp files if sizes are 0 while shards may still be uploading
    if "model.safetensors.index.json" in objects_by_rel_key:
        if objects_by_rel_key["model.safetensors.index.json"] < 100:
            return False, 0, 0, "empty_safetensors_index_json"
        if index_json_payload is None:
            return False, 0, 0, "unreadable_safetensors_index_json"
        weight_map = index_json_payload.get("weight_map", {})
        expected_shards = sorted({str(v) for v in weight_map.values()})
        if not expected_shards:
            return False, 0, 0, "empty_weight_map_in_index"
        tot_bytes = 0
        for sh in expected_shards:
            sz = objects_by_rel_key.get(sh, 0)
            if sz < min_shard_bytes:
                return False, tot_bytes, len(expected_shards), f"missing_or_incomplete_shard:{sh}({sz}B)"
            tot_bytes += sz
        return True, tot_bytes, len(expected_shards), "ok_sharded"

    single_sz = objects_by_rel_key.get("model.safetensors", 0)
    if single_sz >= min_shard_bytes:
        return True, single_sz, 1, "ok_single"

    return False, 0, 0, "missing_safetensors"


def discover_model_weights(
    model_tag: str,
    model_root: str | Path = MODEL_ROOT,
    min_shard_bytes: int = 10_000_000,
) -> ModelWeightStatus:
    """Scans candidate local model prefixes (including nested commit-SHA subfolders) for full weights."""
    if model_tag not in MODEL_CANDIDATE_PREFIXES:
        raise ValueError(f"Unknown model_tag={model_tag!r}; expected one of {sorted(MODEL_CANDIDATE_PREFIXES)}")
    require_py = model_tag == "jina_v35"
    last_reason = "prefix_not_found"
    root = Path(model_root)

    for base_pfx in MODEL_CANDIDATE_PREFIXES[model_tag]:
        base = Path(base_pfx)
        if not base.is_dir():
            continue
        all_objs: dict[str, int] = {
            str(f.relative_to(base)): f.stat().st_size for f in base.rglob("*") if f.is_file()
        }
        if not all_objs:
            continue

        # Candidate directories are any folder containing `config.json` (never inside `.cache/`).
        config_dirs = sorted(
            {
                k[: -len("config.json")]
                for k, sz in all_objs.items()
                if k.endswith("config.json") and "/.cache/" not in k and "/1_" not in k and sz >= 100
            }
        )
        for cdir in config_dirs:
            rel_map = {
                k[len(cdir):]: sz
                for k, sz in all_objs.items()
                if k.startswith(cdir) and "/" not in k[len(cdir):]
            }
            idx_payload: dict[str, Any] | None = None
            if rel_map.get("model.safetensors.index.json", 0) >= 100:
                idx_payload = json.loads(
                    (base / cdir / "model.safetensors.index.json").read_text(encoding="utf-8")
                )
            ok, tot_b, n_f, reason = verify_model_folder_objects(
                rel_map,
                index_json_payload=idx_payload,
                require_modeling_py=require_py,
                min_shard_bytes=min_shard_bytes,
            )
            cdir_clean = str(base / cdir).rstrip("/")
            if ok:
                return ModelWeightStatus(
                    model_tag=model_tag,
                    ready=True,
                    artifact_prefix=cdir_clean,
                    artifact_uri=str(root / cdir_clean),
                    total_safetensors_bytes=tot_b,
                    n_safetensors_files=n_f,
                    reason=reason,
                )
            last_reason = f"{cdir_clean}:{reason}"

    return ModelWeightStatus(
        model_tag=model_tag,
        ready=False,
        artifact_prefix=None,
        artifact_uri=None,
        total_safetensors_bytes=0,
        n_safetensors_files=0,
        reason=last_reason,
    )
