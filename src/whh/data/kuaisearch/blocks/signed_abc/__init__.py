"""Blocks A/B/C: signed fatigue (16d), conversion velocity (18d), query-shift trajectory (12d).

The three strictly causal dynamic blocks that turn `USRP-Click` into `USRP-Signed` (Section 5.2).
Block A carries exact `< t` impressions, skip rates, streaks, recency, within-session skip and
unbought-click z-scores, and net signed fatigue; Block B carries short/medium/long-window
`< t_cut` click and purchase rates plus first-order velocity and second-order acceleration at item,
query-item, seller, and category level; Block C carries query bigram Jaccard, inter-query gap,
`Qwen3-Embedding-8B` alignment to the query-shift vector, and differential shift affinity against
in-slate old distractors.

Hard Protocol & Integrity Locks:
  1. HARD SEAL LOCK: Train strictly on `time_index < TRAIN_CUT = 1,546,477` (`train_138k` purchases + optional `650k` clicks).
     Evaluate & select strictly on locked `dev5000` (`n = 5,000`, canonical `mem+pop == 0.3424`, `first_positive_rank`).
     ZERO touch of `dev_holdout_15738`, `test_19790` (`time_index >= 1,738,470`), or `product_key`.
  2. ZERO access to `item_key_map.parquet` or `seller_key_map.parquet`.
"""
from __future__ import annotations
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
WARMUP_CUT = 296_285
N_TIME_SLICES = 64

ARTIFACT_ROOT_URI = str(whh_config.output_dir())
ARTIFACT_STEP1_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_STEP2_SUPP_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_trap_e123/shared_supplement"
ARTIFACT_JQ_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/jina_qwen3_ladder"
ARTIFACT_MT_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_boost_multitask"
ARTIFACT_CLICK_CACHE_URI = f"{ARTIFACT_MT_ROOT_URI}/shared_click_cache"
ARTIFACT_TRACK1_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_signals/track1"

BLOCK_A_NAMES: tuple[str, ...] = (
    "u_item_imp_cnt",
    "u_item_skip_cnt",
    "u_item_clk_nobuy_cnt",
    "u_item_skip_rate",
    "u_item_clk_nobuy_rate",
    "u_item_last_imp_gap",
    "u_item_last_skip_gap",
    "u_item_consec_skips",
    "u_seller_imp_cnt",
    "u_seller_skip_rate",
    "u_cat_imp_cnt",
    "u_cat_skip_rate",
    "u_brand_skip_rate",
    "u_session_skip_fatigue_z",
    "u_session_clknobuy_fatigue_z",
    "u_item_net_fatigue",
)

BLOCK_B_NAMES: tuple[str, ...] = (
    "item_pur_short",
    "item_clk_short",
    "item_cvr_short",
    "item_ctr_short",
    "item_pur_med",
    "item_pur_long",
    "item_pur_velocity",
    "item_pur_accel",
    "item_pur_med_vel",
    "item_clk_velocity",
    "item_imp_velocity",
    "qi_pur_short",
    "qi_velocity",
    "seller_pur_short",
    "seller_velocity",
    "cat_velocity",
    "item_pur_short_sess_z",
    "item_pur_velocity_sess_z",
)

BLOCK_C_NAMES: tuple[str, ...] = (
    "has_prev_q",
    "is_same_query_prev1",
    "char_bigram_jaccard",
    "q_reform_time_gap",
    "cos_q_prev1_cand",
    "delta_q_cos",
    "delta_q_cos_sess_z",
    "delta_q_vs_old",
    "q_drift",
    "max_prev_q_cos",
    "same_session_chain_len",
    "prev1_clicked_overlap",
)

BLOCK_A_DIM = len(BLOCK_A_NAMES)  # 16
BLOCK_B_DIM = len(BLOCK_B_NAMES)  # 18
BLOCK_C_DIM = len(BLOCK_C_NAMES)  # 12

__all__ = [
    "TRAIN_CUT",
    "TEST_CUT",
    "WARMUP_CUT",
    "N_TIME_SLICES",
    "ARTIFACT_BUCKET",
    "ARTIFACT_PUB_PREFIX",
    "ARTIFACT_ROOT_URI",
    "ARTIFACT_STEP1_CACHE_URI",
    "ARTIFACT_STEP2_SUPP_URI",
    "ARTIFACT_JQ_ROOT_URI",
    "ARTIFACT_MT_ROOT_URI",
    "ARTIFACT_CLICK_CACHE_URI",
    "ARTIFACT_TRACK1_URI",
    "BLOCK_A_NAMES",
    "BLOCK_B_NAMES",
    "BLOCK_C_NAMES",
    "BLOCK_A_DIM",
    "BLOCK_B_DIM",
    "BLOCK_C_DIM",
]
