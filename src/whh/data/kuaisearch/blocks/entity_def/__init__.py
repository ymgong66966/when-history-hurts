"""Blocks D/E/F: `< t_cut` behavioural graph, user demographics, and seller semantics.

Block D is the `< t_cut` co-click / co-purchase bipartite graph; Block E is the 30d demographic
block that the Full-660d tabular baselines receive and `USRP-Signed` never does; Block F is seller
semantics. Block E is also the one the Pass-4 blind evaluator re-derives and parity-checks against
Dev-Diag to `max_abs_err < 1e-4` before any blind split is touched.

Hard Protocol & Integrity Locks:
  1. HARD SEAL LOCK: Fit strictly on `part == "train"` (`time_index < TRAIN_CUT = 1,546,477`).
     Evaluate strictly on locked `dev5000` (`n = 5,000`, `mem+pop == 0.3424`, `first_positive_rank`).
     ZERO access to `dev_holdout_15738`, `test_19790`, or `product_key`.
  2. RAW ID BAN: `item_key_map.parquet` opened ONLY inside an isolated join helper to map
     `items_train.jsonl` `item_id -> item_key` for `seller_name` text extraction, immediately discarding
     `raw_item_id` / `raw_seller_id` with a hard zero-raw-ID assertion. `users_train.jsonl` joined
     deterministically via `user_key = sha256("ks-v1:" + str(user_id))[:16]`.
"""
from __future__ import annotations
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
WARMUP_CUT = 296_285
N_BUCKETS = 10
WARMUP_BUCKETS = 2

ARTIFACT_ROOT_URI = str(whh_config.output_dir())

USERS_RAW_SHA256 = "cea7c7048ac9bb756c74a891ca07b21e68a3d8ac67ecde6161df8cdf42136ffc"
ITEMS_RAW_SHA256 = "312d9d404327990dad9d852dc900d31cb7103e86c2d1398c832778d7c3979e00"

ARTIFACT_USERS_RAW_URI = f"{ARTIFACT_ROOT_URI}/kuaisearch/raw/{USERS_RAW_SHA256}/users_train.jsonl"
ARTIFACT_ITEMS_RAW_URI = f"{ARTIFACT_ROOT_URI}/kuaisearch/raw/{ITEMS_RAW_SHA256}/items_train.jsonl"
ARTIFACT_KS_V11_URI = f"{ARTIFACT_ROOT_URI}/kuaisearch/build/v1.1"

ARTIFACT_WHEELHOUSE_URI = f"{ARTIFACT_ROOT_URI}/runs/scale_v10/shared_cache/wheelhouse.tar"
ARTIFACT_STEP1_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_STEP2_SUPP_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_trap_e123/shared_supplement"
ARTIFACT_JQ_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/jina_qwen3_ladder"
ARTIFACT_MT_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_boost_multitask"

ARTIFACT_V12_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_signals"
ARTIFACT_TRACK1_URI = f"{ARTIFACT_V12_ROOT_URI}/track1"
ARTIFACT_TRACK2_URI = f"{ARTIFACT_V12_ROOT_URI}/track2"

BLOCK_D_DIM = 16
BLOCK_E_CAND_DIM = 18
BLOCK_E_SESS_DIM = 12
BLOCK_F_DIM = 10

__all__ = [
    "TRAIN_CUT",
    "TEST_CUT",
    "WARMUP_CUT",
    "N_BUCKETS",
    "WARMUP_BUCKETS",
    "ARTIFACT_BUCKET",
    "ARTIFACT_PUB_PREFIX",
    "ARTIFACT_ROOT_URI",
    "USERS_RAW_SHA256",
    "ITEMS_RAW_SHA256",
    "ARTIFACT_USERS_RAW_URI",
    "ARTIFACT_ITEMS_RAW_URI",
    "ARTIFACT_KS_V11_URI",
    "ARTIFACT_WHEELHOUSE_URI",
    "ARTIFACT_STEP1_CACHE_URI",
    "ARTIFACT_STEP2_SUPP_URI",
    "ARTIFACT_JQ_ROOT_URI",
    "ARTIFACT_MT_ROOT_URI",
    "ARTIFACT_V12_ROOT_URI",
    "ARTIFACT_TRACK1_URI",
    "ARTIFACT_TRACK2_URI",
    "BLOCK_D_DIM",
    "BLOCK_E_CAND_DIM",
    "BLOCK_E_SESS_DIM",
    "BLOCK_F_DIM",
]
