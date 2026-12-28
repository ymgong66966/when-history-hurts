"""Full-660d feature-parity baselines (`CatBoost YetiRank`, `DCN-v2`) on locked Dev-Diag.

Feature parity is the load-bearing control of Section 6.1: upgrading both tabular families from
Core-37d to the exact Full-660d matrix that feeds `USRP-Signed` buys each roughly a full point of
MRR, so an architectural claim stated without it is uninterpretable. What survives parity is the
architectural residual (`+69` bps ALL, `+134` bps TRAP on Blind-Test against same-feature
`DCN-v2`).

Strict Invariants:
  1. Trains ONLY on `train_138k` (`time_index < TRAIN_CUT = 1,546,477`) and evaluates ONLY on locked `dev5000`.
  2. ZERO touch of `dev_holdout_15738`, `test_19790`, `product_key`, `item_key_map.parquet`, or `seller_key_map.parquet`.
  3. Consumes the EXACT 660-dimensional V12 feature matrix loaded directly from audited feature caches:
       - `cand_x37` (37d) + `cand_feat_w2v8` (8d) from `runs/moe_w2v_id_e5/shared_cache/splits_core.pkl`
       - `sess_persona12` (12d, broadcast to candidates) from `runs/moe_trap_e123/shared_supplement/e1_e3_arrays.npz`
       - `cand_feat_dense7` (7d Qwen3-8B) from `runs/jina_qwen3_ladder/qwen3_8b_cache/qwen3_8b_7d_features.npz`
       - `cand_feat_jina8` (8d) + `cand_jina_emb` (512d) from `runs/jina_qwen3_ladder/jina_v35_cache/`
       - Block A `neg_fatigue.npz` (16d), Block B `temp_velocity.npz` (18d), Block C `q_reform.npz` (12d) from `runs/rl_v12_signals/track1/`
       - Block E `user_demo.npz` (`cand_demo` 18d + `sess_demo` 12d broadcast to candidates) from `runs/rl_v12_signals/track2/`
  4. Enforces row-for-row `session_ids` and candidate count (`4,155,847` train, `154,443` dev5000) parity,
     strict `train_138k`-only z-score standardization, and canonical `first_positive_rank` evaluation.
"""
from __future__ import annotations
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
WARMUP_CUT = 296_285

ARTIFACT_ROOT_URI = str(whh_config.output_dir())

ARTIFACT_SHARED_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_SUPPLEMENT_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_trap_e123/shared_supplement"
ARTIFACT_JQ_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/jina_qwen3_ladder"
ARTIFACT_TRACK1_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_signals/track1"
ARTIFACT_TRACK2_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_signals/track2"
ARTIFACT_DEV_SPLIT_SIDS_URI = f"{ARTIFACT_ROOT_URI}/runs/prereg_post_v7/dev_split_sids.json"
ARTIFACT_OUT_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_baselines_parity"

STRUCTURED_DIM = 148
JINA_EMB_DIM = 512
TOTAL_FEATURE_DIM = STRUCTURED_DIM + JINA_EMB_DIM  # 660

__all__ = [
    "TRAIN_CUT",
    "TEST_CUT",
    "WARMUP_CUT",
    "ARTIFACT_BUCKET",
    "ARTIFACT_PUB_PREFIX",
    "ARTIFACT_ROOT_URI",
    "ARTIFACT_SHARED_CACHE_URI",
    "ARTIFACT_SUPPLEMENT_URI",
    "ARTIFACT_JQ_ROOT_URI",
    "ARTIFACT_TRACK1_URI",
    "ARTIFACT_TRACK2_URI",
    "ARTIFACT_DEV_SPLIT_SIDS_URI",
    "ARTIFACT_OUT_ROOT_URI",
    "STRUCTURED_DIM",
    "JINA_EMB_DIM",
    "TOTAL_FEATURE_DIM",
]
