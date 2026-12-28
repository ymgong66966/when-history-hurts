"""Unfrozen `jinaai/jina-reranker-v3.5` (0.56B) Native Listwise Cross-Encoder Wrapper & Prior-Anchored Residual Loss."""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import clean_compact_text


def format_jina_listwise_prompt(
    query: str,
    docs: Sequence[str],
    doc_emb_tok: str = "<|embed_token|>",
    query_emb_tok: str = "<|rerank_token|>",
    max_query_chars: int = 320,
    max_doc_chars: int = 64,
) -> str:
    """Exact LBNL listwise prompt matching `jinaai/jina-reranker-v3.5/modeling.py:format_docs_prompts_func`."""
    q_clean = clean_compact_text(query, max_query_chars) or "商品推荐"
    docs_clean = [clean_compact_text(d, max_doc_chars) or "商品" for d in docs]

    prefix = (
        "<|im_start|>system\n"
        "You are a search relevance expert who can determine a ranking of the passages based on how relevant they are to the query. "
        "If the query is a question, how relevant a passage is depends on how well it answers the question. "
        "If not, try to analyze the intent of the query and assess how well each passage satisfies the intent. "
        "If an instruction is provided, you should follow the instruction when determining the ranking."
        "<|im_end|>\n<|im_start|>user\n"
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    body = (
        f"I will provide you with {len(docs_clean)} passages, each indicated by a numerical identifier. "
        f"Rank the passages based on their relevance to query: {q_clean}\n"
    )
    doc_lines = [f'<passage id="{i}">\n{d}{doc_emb_tok}\n</passage>' for i, d in enumerate(docs_clean)]
    return prefix + body + "\n".join(doc_lines) + f"\n<query>\n{q_clean}{query_emb_tok}\n</query>" + suffix


def compute_plain_listwise_ce(
    delta_logits: torch.Tensor,
    gold_sub: int,
) -> torch.Tensor:
    """Plain listwise cross-entropy (Arms C1 & C2):
      `-log( exp(Delta_theta(y)) / sum_{c in Top20} exp(Delta_theta(c)) )`
    """
    z = delta_logits.float()
    if z.ndim != 1 or not (0 <= int(gold_sub) < int(z.shape[0])) or int(z.shape[0]) < 2:
        raise ValueError(f"Invalid delta_logits shape={tuple(z.shape)} or gold_sub={gold_sub}")
    return -F.log_softmax(z, dim=-1)[int(gold_sub)]


def compute_prior_anchored_residual_ce(
    delta_logits: torch.Tensor,
    s1_oof_top: torch.Tensor,
    tau: torch.Tensor | float,
    gold_sub: int,
) -> torch.Tensor:
    """Prior-Anchored Residual Listwise Loss (Arm C3, Anti-Redundancy Supervision):
      `L(theta) = -log( exp(tau * s1_oof(y) + Delta_theta(y)) / sum_{c in Top20} exp(tau * s1_oof(c) + Delta_theta(c)) )`
    where `s1_oof_top` is strictly detached 5-fold user-disjoint OOF Stage-1 logits.
    """
    z_delta = delta_logits.float()
    s1 = s1_oof_top.detach().float()
    if z_delta.shape != s1.shape or z_delta.ndim != 1 or int(z_delta.shape[0]) < 2:
        raise ValueError(f"Shape mismatch in prior-anchored loss: delta={tuple(z_delta.shape)} vs s1={tuple(s1.shape)}")
    if not (0 <= int(gold_sub) < int(z_delta.shape[0])):
        raise ValueError(f"Invalid gold_sub={gold_sub} for K={int(z_delta.shape[0])}")
    tau_f = tau.float() if isinstance(tau, torch.Tensor) else float(tau)
    anchored_logits = tau_f * s1 + z_delta
    return -F.log_softmax(anchored_logits, dim=-1)[int(gold_sub)]


class JinaUnfrozenListwiseReranker(nn.Module):
    """DDP-safe unfrozen `jina-reranker-v3.5` (0.56B) native listwise cross-encoder returning `float32` cosine scores."""

    def __init__(
        self,
        jina_model: Any,
        init_beta: float = 12.0,
        init_tau: float = 1.0,
        prior_anchored: bool = False,
        learn_tau: bool = True,
        block_size: int = 100,
    ) -> None:
        super().__init__()
        # Replace unused tied `lm_head` once BEFORE DDP wrapping so forward() never mutates module attributes
        jina_model.lm_head = nn.Identity()
        self.backbone = jina_model.model
        self.projector = jina_model.projector

        for p in self.backbone.parameters():
            p.requires_grad_(True)
        for p in self.projector.parameters():
            p.requires_grad_(True)

        self.doc_embed_token_id = int(getattr(jina_model, "doc_embed_token_id", 151670))
        self.query_embed_token_id = int(getattr(jina_model, "query_embed_token_id", 151671))
        self.special_tokens = getattr(
            jina_model,
            "special_tokens",
            {"query_embed_token": "<|rerank_token|>", "doc_embed_token": "<|embed_token|>"},
        )
        self.block_size = int(block_size)
        self.prior_anchored = bool(prior_anchored)

        self.log_beta = nn.Parameter(torch.tensor(math.log(float(init_beta)), dtype=torch.float32))
        self.log_tau = nn.Parameter(
            torch.tensor(math.log(float(init_tau)), dtype=torch.float32),
            requires_grad=bool(prior_anchored and learn_tau),
        )

    @property
    def beta(self) -> torch.Tensor:
        return self.log_beta.float().exp().clamp(0.1, 50.0)

    @property
    def tau(self) -> torch.Tensor:
        if not self.prior_anchored:
            return self.log_tau.new_zeros(())
        return self.log_tau.float().exp().clamp(0.25, 4.0)

    def cosine_to_centered_delta(self, cos_scores: torch.Tensor) -> torch.Tensor:
        """Maps 1D `[K]` or 2D `[B, K]` `float32` cosine similarity scores to zero-mean `Delta_theta = beta * (cos - mean)`."""
        c = cos_scores.float()
        centered = c - c.mean(dim=-1, keepdim=True)
        return self.beta * centered

    def enable_non_reentrant_gradient_checkpointing(self) -> bool:
        enabled = False
        if hasattr(self.backbone, "enable_input_require_grads"):
            self.backbone.enable_input_require_grads()
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.backbone.gradient_checkpointing_enable()
            enabled = True
        return enabled

    def forward_token_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        expected_doc_counts: Sequence[int] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Single listwise cross-attention forward pass for `B >= 1` tokenized prompts; returns `float32` cosine scores."""
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        last_h = outputs.last_hidden_state  # [B, L, D]
        bsz = int(input_ids.shape[0])

        doc_mask = torch.eq(input_ids, self.doc_embed_token_id)  # [B, L]
        q_mask = torch.eq(input_ids, self.query_embed_token_id)  # [B, L]

        doc_counts = [int(x) for x in doc_mask.sum(dim=1).tolist()]
        q_counts = [int(x) for x in q_mask.sum(dim=1).tolist()]
        if any(qc != 1 for qc in q_counts):
            raise AssertionError(f"Expected exactly 1 <|rerank_token|> per prompt, got {q_counts}")
        if expected_doc_counts is not None and doc_counts != [int(x) for x in expected_doc_counts]:
            raise AssertionError(f"<|embed_token|> count mismatch: got {doc_counts}, expected {list(expected_doc_counts)}")

        # Cast projector outputs to float32 BEFORE cosine similarity to guarantee zero bf16 quantization ties!
        all_doc_proj = self.projector(last_h[doc_mask]).float()  # [sum(K_b), 512] float32
        all_q_proj = self.projector(last_h[q_mask]).float()  # [B, 512] float32

        if bsz == 1:
            q_exp = all_q_proj.expand_as(all_doc_proj)
            sc = F.cosine_similarity(all_doc_proj, q_exp, dim=-1).float()
            return [sc], all_doc_proj, all_q_proj

        counts_t = torch.tensor(doc_counts, dtype=torch.long, device=input_ids.device)
        q_exp = torch.repeat_interleave(all_q_proj, counts_t, dim=0)
        all_sc = F.cosine_similarity(all_doc_proj, q_exp, dim=-1).float()
        return list(torch.split(all_sc, doc_counts, dim=0)), all_doc_proj, all_q_proj

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        expected_doc_counts: Sequence[int] | None = None,
        return_projections: bool = False,
    ) -> Any:
        scores_list, all_doc_proj, all_q_proj = self.forward_token_batch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            expected_doc_counts=expected_doc_counts,
        )
        if return_projections:
            return scores_list, all_doc_proj, all_q_proj
        return scores_list
