"""IC-Arbiter: behaviour-grounded in-context listwise residual arbitration over the Stage-1 Top-12.

Section 7.3. A FIRST-style two-pass prompt over the query, the prior history, and the Stage-1 Top-12
lets the model read a seen distractor and a new candidate side by side. `IC-Arbiter-7B (Blind)`,
which receives no repeat-versus-new badges, lifts out-of-fold TRAP MRR by +99 bps [+61, +138] atop
`USRP-Sem` and keeps +102 bps [+54, +154] atop the stronger `USRP-Click`, for only +15 bps [+1, +30]
on ALL: escalation earns its latency exactly where the behavioural posterior is ambiguous.
Backbones: `Qwen2.5-7B-Instruct` and `Qwen2.5-14B-Instruct`.

Hard Scientific & Engineering Locks:
  1. HARD TEST-SET LOCK: Train strictly on `part == "train"` (`time_index < 1,546,477`) atop 5-fold
     user-disjoint OOF Stage-1 `arm_e1_noid_jina_qwen3_8b` (`s_1^{oof}`, 0 user overlap across folds);
     evaluate strictly on locked `dev5000` (5,000 uncapped sessions, `mem+pop == 0.3424`).
     ZERO access to `dev_holdout_15738`, `test_19790`, `product_key`, or `*_key_map.parquet`.
  2. Innovation 1 — Behavior-Grounded Joint Prompt Serialization (`< T` & `< TRAIN_CUT` causal badges,
     100% blind Top-12 by `s_1^{oof}`, random `[A]..[L]` permutation in training, 2-pass forward + reverse at eval).
  3. Innovation 2 — Dual-Readout Permutation-Equivariant Seen-vs-New Contrastive Span Head:
     `s_llm = (s_first - s_first.mean()) + beta * (s_span - s_span.mean())`, fused with frozen `s_1^{oof}` via
     `alpha` (`alpha_init = 0.20`, `lr_alpha = 5e-3`, LoRA `r=32, alpha=64`, cosine LR `5e-5 -> 5e-6`).
  4. Innovation 3 — 100% FULL Unbiased Eligible Data (~105k+ sessions, 1x natural prior) + `0.12` Calibrated
     TRAP Wrongful-Displacement Hinge + `0.30` V99-T Repeat Teacher-Anchor (`smooth_l1` on repeat sessions).
  5. Evaluation & Save Contract: Evaluate `dev5000` at `step0`, `25%`, `50%`, `75%`, `100%`; unconditionally save
     `<tag>_top12_llm_scores.npy` to S3; compute strict `w -> 0+` continuous 5-fold user-disjoint OOF
     (`eval(w=1e-9) == eval(w=0.0)` hard-asserted) over `s_1^{oof}`, `arm_e1_noid_jina_qwen3_8b (0.3716)`,
     and `Arm 1b (0.3753)` with 1,000x user-clustered bootstrap 95% CIs.
"""
from __future__ import annotations
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470

ARTIFACT_ROOT_URI = str(whh_config.output_dir())

ARTIFACT_STEP1_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_STEP2_SUPP_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_trap_e123/shared_supplement"
ARTIFACT_LADDER_URI = f"{ARTIFACT_ROOT_URI}/runs/jina_qwen3_ladder"
ARTIFACT_QWEN8B_CACHE_URI = f"{ARTIFACT_LADDER_URI}/qwen3_8b_cache"
ARTIFACT_JINA_CACHE_URI = f"{ARTIFACT_LADDER_URI}/jina_v35_cache"
ARTIFACT_TEXT_CACHE_URI = f"{ARTIFACT_LADDER_URI}/shared_text_cache"
ARTIFACT_WHEELHOUSE_URI = f"{ARTIFACT_ROOT_URI}/runs/scale_v10/shared_cache/wheelhouse.tar"

ARTIFACT_FRONTIER_03716_URI = (
    f"{ARTIFACT_LADDER_URI}/moe_runs/arm_e1_noid_jina_qwen3_8b/dev5000_log_probs_ens3_logit.npy"
)
ARTIFACT_FRONTIER_03753_URI = (
    f"{ARTIFACT_ROOT_URI}/runs/rl_boost_multitask/runs/arm1b_ep2_v99t050_jina/dev5000_log_probs_ens3_prob.npy"
)

ARTIFACT_EXP_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_bgicl_full"
ARTIFACT_OOF_STAGE1_URI = f"{ARTIFACT_EXP_ROOT_URI}/oof_stage1_jina_q8b"

QWEN25_7B_S3_URI = (
    f"{ARTIFACT_ROOT_URI}/models/Qwen/Qwen2.5-7B-Instruct/90beb66f987871c31bb111a7671f74423570b547"
)
QWEN25_14B_S3_URI = (
    f"{ARTIFACT_ROOT_URI}/models/Qwen/Qwen2.5-14B-Instruct/7a4ddf2c393db83e1f1a0aae5615ff0cdda1bc9d"
)

NO_HISTORY_TRAP_MRR_ANCHOR = 0.2185
CANONICAL_DEV5000_MEM_POP_MRR = 0.3424
CANONICAL_DEV5000_POP_BM25_MRR = 0.3197
CANONICAL_DEV5000_NO_HIST_MEM_POP_MRR = 0.3173

__all__ = [
    "TRAIN_CUT",
    "TEST_CUT",
    "ARTIFACT_BUCKET",
    "ARTIFACT_PUB_PREFIX",
    "ARTIFACT_ROOT_URI",
    "ARTIFACT_STEP1_CACHE_URI",
    "ARTIFACT_STEP2_SUPP_URI",
    "ARTIFACT_LADDER_URI",
    "ARTIFACT_QWEN8B_CACHE_URI",
    "ARTIFACT_JINA_CACHE_URI",
    "ARTIFACT_TEXT_CACHE_URI",
    "ARTIFACT_WHEELHOUSE_URI",
    "ARTIFACT_FRONTIER_03716_URI",
    "ARTIFACT_FRONTIER_03753_URI",
    "ARTIFACT_EXP_ROOT_URI",
    "ARTIFACT_OOF_STAGE1_URI",
    "QWEN25_7B_S3_URI",
    "QWEN25_14B_S3_URI",
    "NO_HISTORY_TRAP_MRR_ANCHOR",
    "CANONICAL_DEV5000_MEM_POP_MRR",
    "CANONICAL_DEV5000_POP_BM25_MRR",
    "CANONICAL_DEV5000_NO_HIST_MEM_POP_MRR",
]
