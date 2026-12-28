"""Differentiable LoRA, LBNL prompt formatter, HT subsampler, and residual calibrator for `jina-reranker-v3.5`."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-rank adapter keeping base 0.6B Qwen3 weights frozen in bf16."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        dx = F.linear(F.linear(self.drop(x.float()), self.lora_a), self.lora_b) * self.scale
        return base_out + dx.to(base_out.dtype)


def inject_lora_into_jina_backbone(
    jina_model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    target_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> int:
    """Freezes `jina_model` backbone, injects LoRA on attention projections, and keeps `projector` trainable."""
    for p in jina_model.parameters():
        p.requires_grad_(False)
    replaced = 0
    for _, module in jina_model.named_modules():
        for t_name in target_names:
            if hasattr(module, t_name) and isinstance(getattr(module, t_name), nn.Linear):
                setattr(module, t_name, LoRALinear(getattr(module, t_name), r=r, alpha=alpha))
                replaced += 1
    if hasattr(jina_model, "projector"):
        for p in jina_model.projector.parameters():
            p.requires_grad_(True)
    return replaced


class ResidualListwiseCalibrator(nn.Module):
    """Combines frozen Stage-1 `E1-noID` prior `log_prob` with differentiable `jina-reranker-v3.5` listwise scores."""

    def __init__(self, init_new_scale: float = 0.20, init_old_scale: float = 0.08) -> None:
        super().__init__()
        self.prior_temp = nn.Parameter(torch.tensor(1.0))
        self.w_new_raw = nn.Parameter(torch.tensor(init_new_scale))
        self.w_new_z = nn.Parameter(torch.tensor(init_new_scale))
        self.w_old_raw = nn.Parameter(torch.tensor(init_old_scale))
        self.w_old_z = nn.Parameter(torch.tensor(init_old_scale))
        self.gate_mod = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 2))
        nn.init.zeros_(self.gate_mod[-1].weight)
        nn.init.zeros_(self.gate_mod[-1].bias)

    def forward(
        self,
        prior_lp: torch.Tensor,
        jina_cos: torch.Tensor,
        is_old: torch.Tensor,
        p_repeat_gate: float,
    ) -> torch.Tensor:
        mu = jina_cos.mean()
        sd = jina_cos.std(unbiased=False) + 1e-5
        jina_z = (jina_cos - mu) / sd
        n_c = float(prior_lp.shape[0])
        has_old = float(bool(is_old.any().item()))
        ctx = torch.tensor(
            [float(p_repeat_gate), has_old, math.log1p(n_c) / 4.0, float((jina_cos.max() - mu).detach().item())],
            dtype=torch.float32,
            device=prior_lp.device,
        )
        mod = torch.tanh(self.gate_mod(ctx))
        delta_new = (1.0 + 0.5 * mod[0]) * (self.w_new_raw * jina_cos + self.w_new_z * jina_z)
        delta_old = (1.0 + 0.5 * mod[1]) * (self.w_old_raw * jina_cos + self.w_old_z * jina_z)
        logits = self.prior_temp.clamp(0.4, 2.5) * prior_lp + torch.where(is_old, delta_old, delta_new)
        return F.log_softmax(logits, dim=-1)


def format_jina_listwise_prompt(
    query: str,
    docs: list[str],
    doc_emb_tok: str = "<|embed_token|>",
    query_emb_tok: str = "<|rerank_token|>",
) -> str:
    """Exact LBNL listwise prompt matching `jinaai/jina-reranker-v3.5/modeling.py:format_docs_prompts_func`."""
    q_clean = (query if query else "商品推荐").replace(doc_emb_tok, "").replace(query_emb_tok, "")
    docs_clean = [(d if d else "商品").replace(doc_emb_tok, "").replace(query_emb_tok, "")[:180] for d in docs]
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


def forward_jina_session_differentiable(
    jina_model: Any,
    tokenizer: Any,
    query: str,
    docs: list[str],
    device: torch.device,
    chunk_size: int = 96,
) -> torch.Tensor:
    """Differentiable LBNL forward returning `[N_docs]` float32 cosine relevance scores."""
    special = getattr(
        jina_model, "special_tokens", {"query_embed_token": "<|rerank_token|>", "doc_embed_token": "<|embed_token|>"}
    )
    d_tok, q_tok = special["doc_embed_token"], special["query_embed_token"]
    n_c = len(docs)
    if n_c <= chunk_size:
        prompt = format_jina_listwise_prompt(query, docs, doc_emb_tok=d_tok, query_emb_tok=q_tok)
        enc = tokenizer(text=[prompt], return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = jina_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        return out.scores.view(-1).float()

    doc_embs, q_embs, weights = [], [], []
    for st in range(0, n_c, chunk_size):
        prompt = format_jina_listwise_prompt(query, docs[st : st + chunk_size], doc_emb_tok=d_tok, query_emb_tok=q_tok)
        enc = tokenizer(text=[prompt], return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = jina_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        doc_embs.append(out.doc_embeds[0].float())
        q_embs.append(out.query_embeds[0, 0].float())
        weights.append(((1.0 + out.scores.view(-1).float().detach()) / 2.0).max())
    all_d = torch.cat(doc_embs, dim=0)
    w_t = torch.stack(weights)
    w_t = w_t / w_t.sum().clamp(min=1e-6)
    avg_q = (torch.stack(q_embs, dim=0) * w_t.unsqueeze(1)).sum(dim=0, keepdim=True)
    return F.cosine_similarity(all_d, avg_q.expand_as(all_d), dim=-1)


def subsample_long_train_session(
    n_c: int,
    gold_idx: int,
    prior_lp: np.ndarray,
    max_k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Subsamples `> max_k` training sessions keeping `gold_idx` + hard/random negatives with HT log-offset."""
    if n_c <= max_k:
        return np.arange(n_c, dtype=np.int64), gold_idx, prior_lp
    n_hard = (max_k - 1) // 2
    n_rand = max_k - 1 - n_hard
    other = [j for j in np.argsort(-prior_lp) if int(j) != gold_idx]
    hard, pool = other[:n_hard], other[n_hard:]
    picked_rand = rng.choice(pool, size=n_rand, replace=False).tolist() if len(pool) > n_rand else pool
    ht_w = float(len(pool)) / float(max(1, len(picked_rand)))
    chosen = [gold_idx] + [int(x) for x in hard] + [int(x) for x in picked_rand]
    adj_lp = prior_lp[np.array(chosen, dtype=np.int64)].copy()
    if ht_w > 1.0:
        adj_lp[1 + len(hard) :] += math.log(ht_w)
    perm = rng.permutation(len(chosen))
    sel_idx = np.array([chosen[int(p)] for p in perm], dtype=np.int64)
    return sel_idx, int(np.flatnonzero(sel_idx == gold_idx)[0]), adj_lp[perm]
