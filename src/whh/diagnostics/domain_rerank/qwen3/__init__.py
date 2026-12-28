"""Line 2 Domain Adaptation: Pure-Text Qwen3-Reranker-8B (intact yes/no lm_head) on ~788k KuaiSearch v1.1 Sessions (< 1,546,477).

Hard Protocol & Integrity Invariants:
  1. GPU Pool: `gpu-general-v2` (`g6e` L40S 48GB nodes ONLY; 8xL40S single pod, memory requests == limits).
  2. Strict Eval Lock: `dev5000` ONLY (`n = 5,000`, canonical `mem_pop == 0.3424`, `pop_bm25 == 0.3197`).
     ZERO touch of `test_19790` (`time_index >= 1,738,470`) or `dev_holdout_15738`.
  3. Zero Modality Starvation: ONLY `(query, candidate title + brand_name + category_key)` via official
     Qwen3-Reranker yes/no chat template (`<think>\\n\\n</think>\\n\\n`, `score = logit("yes") - logit("no")`).
     ZERO tabular, popularity, or user-history features fed to the reranker.
  4. Zero `product_key`: `items.parquet` is strictly restricted to `{item_key, title, brand_name, category_key, seller_key}`.
  5. Training Data Cutoff: strictly `part == 'train'` and `time_index < 1,546,477` from KuaiSearch v1.1.
  6. Hard Negatives vs Eval Candidate Selection:
     - Eval / export Top-24 selection (`dev5000` and `train_138k`) is 100% LABEL-BLIND (`select_blind_top24`
       uses Stage-1 OOF logits ONLY; `gold_idx`/`trap` are forbidden in pool selection).
     - Within-session training loss (< 1,546,477 ONLY) contrasts engaged positive(s) against same-session
       unengaged candidates (neither clicked nor purchased) from the untruncated session candidate pool.
  7. `use_kernels=False` when loading `AutoModelForCausalLM`.
"""
from __future__ import annotations
from whh import config as whh_config

ARTIFACT_ROOT_URI = str(whh_config.output_dir())

ARTIFACT_KUAISEARCH_V11_URI = f"{ARTIFACT_ROOT_URI}/kuaisearch/build/v1.1"
ARTIFACT_DEV_SPLIT_SIDS_URI = f"{ARTIFACT_ROOT_URI}/runs/prereg_post_v7/dev_split_sids.json"
ARTIFACT_STEP1_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_OOF_STAGE1_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_diy_ab/oof_stage1"
ARTIFACT_V12_CHAMP_ARM1B_ABC_URI = (
    f"{ARTIFACT_ROOT_URI}/runs/rl_v12_champion/runs/v12_arm1b_abc/dev5000_log_probs_ens3_prob.npy"
)
ARTIFACT_WHEELHOUSE_URI = f"{ARTIFACT_ROOT_URI}/runs/scale_v10/shared_cache/wheelhouse.tar"

ARTIFACT_QWEN8B_MODEL_URI = (
    f"{ARTIFACT_ROOT_URI}/models/Qwen/Qwen3-Reranker-8B/42a9da5473f5e8d788b72735e8171639aa1ecc61"
)
ARTIFACT_DOMAIN_OUT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v13_domain_rerank/qwen3_reranker_domain"

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
WARMUP_CUT = 296_285
TOP_K_PREFILTER = 24
