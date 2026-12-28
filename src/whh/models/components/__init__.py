"""Shared research components behind the trainers.

``listwise_core``   the click-pretrained shared trunk, logit-space MoE head, losses, metrics,
                    out-of-fold machinery, and deconfounding used by every KuaiSearch arm
``dual_polarity``   the orthogonal attraction/rejection subspaces and signed feature builders that
                    avoid polarity cancellation
``event_stream``    the signed event-stream collators, loaders, stream caches, and market priors
"""
from __future__ import annotations

__all__ = ["listwise_core", "dual_polarity", "event_stream"]
