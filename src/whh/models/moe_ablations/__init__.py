"""Four-arm ablation suites isolating the partition-denominator effect.

Every suite shares one trunk and one feature matrix and differs only in the personalization /
partition mechanism:

1. ``no_hist``              all user-history features strictly zeroed
2. ``single_list``          one unified global softmax over the whole slate (USRP-Listwise)
3. ``separate_simplex_moe`` separate softmaxes over seen and unseen, blended by a session gate
   (the negative control that carries the ``log(|N_s| / |O_s|)`` bias)
4. ``logit_space_moe``      the gate applied in logit space inside one shared denominator (USRP-Gate)

``jdsearch_39d``    JDsearch Core-39d / Rich-133d LOUO suite
``instacart_4arm``  Instacart-v2 suite over the 37d Stage-0 cache plus 128d SPPMI-W2V
``instacart_bge``   Instacart-v2 suite over a ``bge-reranker-v2-m3`` cross-encoder backbone
"""
from __future__ import annotations

__all__ = ["jdsearch_39d", "instacart_4arm", "instacart_bge"]
