"""Mechanistic 24M--14B LLM scaling and long-slate diagnostics (all on KuaiSearch Dev-Diag).

``modality_starvation/``  joint CausalLM + tabular fine-tuning: the 0.0000 scaling slope
``domain_rerank/``        2-fold OOF jina-v3.5 and Qwen3-Reranker-8B LoRA residual shrinkage (gamma -> 0)
``ic_arbiter/``           IC-Arbiter-7B (blind) and Top-4 14B in-context TRAP arbiters
``encoder_ladder/``       frozen-encoder extraction ladder (E5-small -> Qwen3-4B -> Qwen3-8B -> +Jina-v3.5)

The common finding: a LoRA residual estimated from a few hundred thousand noisy text pairs is a
high-variance estimator of a signal that million-impression causal funnels already explain with low
variance, so held-out risk minimisation correctly shrinks it to zero. Large models pay only as
decoupled frozen encoders or as selective arbiters on ambiguous conflict slates.
"""
from __future__ import annotations

__all__ = ["modality_starvation", "domain_rerank", "ic_arbiter", "encoder_ladder"]
