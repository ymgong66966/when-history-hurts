"""Frozen encoder ladder: `jina-reranker-v3.5` listwise + `Qwen3-Embedding-{4B,8B}` bi-encoders.

Section 7.3, the one role where large models pay unconditionally. Semantics read from frozen
encoders improve monotonically with encoder quality (`E5-small` -> `Qwen3-4B` -> `Qwen3-8B` ->
`+Jina-v3.5`) and precomputed embeddings keep the whole gain inside the sub-3ms budget. Nothing is
fine-tuned, so there is no high-variance residual to shrink: the model supplies a coordinate
system, not a score.

Hard Protocol Locks:
  1. HARD TEST-SET LOCK: Train strictly on `part == "train"` (`time_index < 1,546,477`);
     evaluate & 5-fold `user_key` OOF CV strictly on locked `dev5000` (5,000 sessions).
     ZERO access to `19,790 TEST` or `dev_holdout_15738`.
  2. ZERO `product_key` usage and ZERO access to `item_key_map.parquet` / `seller_key_map.parquet`.
  3. Strict `< 1,546,477` 128d Domain Word2Vec (`strict_train_cut_w2v == True` verified).
  4. Canonical `first_positive_rank` (`mem+pop == 0.3424`, `pop+bm25 == 0.3197`, `no_history == 0.3173`).
"""
from __future__ import annotations
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470

ARTIFACT_ROOT_URI = str(whh_config.output_dir())
ARTIFACT_EXP_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/jina_qwen3_ladder"
MODEL_ROOT = str(whh_config.data_path("models"))

__all__ = [
    "TRAIN_CUT",
    "TEST_CUT",
    "ARTIFACT_ROOT_URI",
    "MODEL_ROOT",
    "ARTIFACT_EXP_ROOT_URI",
]
