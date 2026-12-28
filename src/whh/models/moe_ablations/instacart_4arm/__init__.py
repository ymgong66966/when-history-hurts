"""Fast-track 4-arm 3-seed comparison on Instacart English Benchmark v2 (`english_bench/build/v2`).

Arms:
  1. `no_hist`      : Shared trunk + listwise Transformer with all user-history features strictly zeroed.
  2. `single_list`  : Shared trunk + listwise Transformer with single global softmax (no MoE partition gate).
  3. `separate_moe` : Separate-Simplex Probability-Space MoE (negative-control ablation demonstrating
                      log(|New|/|Old|) partition-cardinality bias).
  4. `logit_moe`    : Unified Global-Softmax Logit-Space Gated MoE (fuses Old/New expert logits before a
                      single unified global softmax, eliminating simplex cardinality bias).
"""
from __future__ import annotations
from whh import config as whh_config

ARM_NAMES: tuple[str, ...] = (
    "no_hist",
    "single_list",
    "separate_moe",
    "logit_moe",
)

ARTIFACT_PUB_ROOT = str(whh_config.output_dir())
ARTIFACT_BENCH_V2 = f"{ARTIFACT_PUB_ROOT}/english_bench/build/v2"
ARTIFACT_CACHE_37D = f"{ARTIFACT_PUB_ROOT}/runs/baselines_v2_instacart_v2/_cache_v2"
ARTIFACT_W2V_128D = (
    f"{ARTIFACT_PUB_ROOT}/runs/baselines_v2_instacart_v2/sim/cache/"
    "instacart_train_only_sppmi_w2v_128d_clean_v2.npz"
)
ARTIFACT_RUN_OUT = f"{ARTIFACT_PUB_ROOT}/runs/instacart_v2_4arm_fasttrack"
