"""JDsearch exact_mem24 39-dim OOU causal feature evaluation & symmetric 4-arm MoE suite."""
from __future__ import annotations

ARM_NAMES: tuple[str, ...] = (
    "no_hist",
    "single_list",
    "separate_simplex_moe",
    "logit_space_moe",
)

__all__ = ["ARM_NAMES"]
