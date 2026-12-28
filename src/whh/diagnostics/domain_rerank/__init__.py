"""Residual reranker fine-tuning atop a frozen USRP-Signed stage-1 score.

``jina/``   2-fold out-of-fold ``jina-reranker-v3.5`` cross-encoder fine-tuning over 788k sessions
``qwen3/``  ``Qwen3-Reranker-8B`` LoRA fine-tuning and blind Top-24 arbitration

Both lift standalone text ranking (``+154`` bps ALL for the 8B LoRA) and both shrink to
``w in [0, 0.005]`` once fused out-of-fold onto USRP-Signed.
"""
from __future__ import annotations

__all__ = ["jina", "qwen3"]
