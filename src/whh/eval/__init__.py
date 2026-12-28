"""Canonical evaluation protocol (see :mod:`whh.eval.metrics`)."""
from __future__ import annotations

from .metrics import (
    ALL_SLICES,
    BEHAVIOUR_CLASSES,
    METRIC_KEYS,
    SessionRank,
    evaluate_sessions,
    first_positive_rank,
    is_trap_session,
    paired_user_bootstrap_ci,
    rank_metrics,
    score_session,
    user_clustered_bootstrap_ci,
)

__all__ = [
    "ALL_SLICES", "BEHAVIOUR_CLASSES", "METRIC_KEYS", "SessionRank", "evaluate_sessions",
    "first_positive_rank", "is_trap_session", "paired_user_bootstrap_ci", "rank_metrics",
    "score_session", "user_clustered_bootstrap_ci",
]
