"""Strictly causal KuaiSearch feature-block extractors.

``signed_abc``  Block A (signed fatigue, 16d), Block B (conversion velocity, 18d),
                Block C (query-shift trajectory, 12d) — the three blocks that make USRP-Signed
``entity_def``  Block D (``< t_cut`` behavioural graph), Block E (30d demographics, baseline-only),
                Block F (seller semantics)
"""
from __future__ import annotations
