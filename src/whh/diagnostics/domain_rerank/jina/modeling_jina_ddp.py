"""Native listwise `jinaai/jina-reranker-v3.5` (0.6B) DDP domain-adaptation wrapper, label-blind sampler, & listwise CE loss."""
from __future__ import annotations

import contextlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def format_jina_listwise_prompt(
    query: str,
    docs: list[str],
    doc_emb_tok: str = "<|embed_token|>",
    query_emb_tok: str = "<|rerank_token|>",
) -> str:
    """Exact LBNL listwise prompt matching `jinaai/jina-reranker-v3.5/modeling.py:format_docs_prompts_func`."""
    q_clean = (query if query else "商品推荐").replace(doc_emb_tok, " ").replace(query_emb_tok, " ")
    docs_clean = [(d if d else "商品").replace(doc_emb_tok, " ").replace(query_emb_tok, " ") for d in docs]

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


def select_label_blind_candidates(
    n_cands: int,
    max_cands: int,
    seed: int,
    epoch: int,
    session_id: int,
) -> np.ndarray | None:
    """Strictly label-blind candidate window selector for ultra-long training sessions (`> max_cands`).

    CRITICAL GUARDRAIL: This function intentionally accepts NO `gold_idx`, `pos_indices`, `trap`, or `purchase` argument.
    When `n_cands <= max_cands` (98.02% of KuaiSearch sessions at `max_cands=250`), returns `None` (100% uncapped).
    When `n_cands > max_cands`, draws a deterministic uniform subset seeded ONLY by `(seed, epoch, session_id)`.
    """
    if n_cands <= max_cands:
        return None
    mix_seed = (int(seed) * 1_000_003 + int(epoch) * 100_003 + int(session_id)) & 0xFFFFFFFFFFFFFFFF
    rng = np.random.default_rng(mix_seed)
    chosen = rng.choice(n_cands, size=max_cands, replace=False)
    chosen.sort()
    return chosen.astype(np.int64)


def remap_positives_after_label_blind_slice(
    pos_indices: np.ndarray,
    selected_cands: np.ndarray | None,
) -> np.ndarray:
    """Maps original candidate positive indices into the label-blind slice (may be empty if none landed in slice)."""
    if selected_cands is None:
        return np.asarray(pos_indices, dtype=np.int64)
    pos_arr = np.asarray(pos_indices, dtype=np.int64)
    if pos_arr.size == 0:
        return np.empty(0, dtype=np.int64)
    idx_pos = np.searchsorted(selected_cands, pos_arr)
    valid = (idx_pos < len(selected_cands)) & (selected_cands[np.minimum(idx_pos, len(selected_cands) - 1)] == pos_arr)
    return idx_pos[valid].astype(np.int64)


def compute_masked_multipos_listwise_ce(
    scores: torch.Tensor,
    pos_indices: np.ndarray | list[int],
    inv_temp: float = 20.0,
) -> torch.Tensor | None:
    """Listwise cross-entropy over cosine relevance scores scaled by `inv_temp` (`1 / tau`, default `20.0` -> `tau=0.05`).

    - For single-positive sessions (`|P| == 1`): exact standard listwise cross-entropy `-log softmax(scores * inv_temp)[g]`.
    - For multi-positive sessions (`|P| > 1`): conflict-free masked multi-positive InfoNCE
      `- (1 / |P|) * sum_{p in P} log( exp(z_p) / (exp(z_p) + sum_{n not in P} exp(z_n)) )`
      so multiple clicked/purchased items do not penalize each other in the denominator.
    - Returns `None` if `len(scores) < 2` or `len(pos_indices) == 0` or `len(pos_indices) >= len(scores)`.
    """
    n_c = int(scores.shape[0])
    pos_arr = np.asarray(pos_indices, dtype=np.int64)
    if n_c < 2 or pos_arr.size == 0 or pos_arr.size >= n_c:
        return None

    logits = scores.float() * float(inv_temp)
    if pos_arr.size == 1:
        g = int(pos_arr[0])
        return -F.log_softmax(logits, dim=-1)[g]

    pos_t = torch.as_tensor(pos_arr, dtype=torch.long, device=scores.device)
    neg_mask = torch.ones(n_c, dtype=torch.bool, device=scores.device)
    neg_mask[pos_t] = False
    neg_logits = logits[neg_mask]  # [N_neg]
    neg_lse = torch.logsumexp(neg_logits, dim=0)  # scalar
    pos_logits = logits[pos_t]  # [|P|]
    denom = torch.logaddexp(pos_logits, neg_lse.expand_as(pos_logits))
    return -(pos_logits - denom).mean()


class LoRALinear(nn.Module):
    """Optional rank-`r` LoRA adapter keeping base Qwen3 linear layer frozen."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: int = 64, dropout: float = 0.05) -> None:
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


def inject_lora_r32_all_linear(
    jina_model: nn.Module,
    r: int = 32,
    alpha: int = 64,
    target_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
) -> int:
    for p in jina_model.parameters():
        p.requires_grad_(False)
    replaced = 0
    for mod_name, module in jina_model.named_modules():
        for t_name in target_names:
            if hasattr(module, t_name) and isinstance(getattr(module, t_name), nn.Linear):
                setattr(module, t_name, LoRALinear(getattr(module, t_name), r=r, alpha=alpha))
                replaced += 1
        if "norm" in mod_name.lower():
            for p in module.parameters(recurse=False):
                p.requires_grad_(True)
    if hasattr(jina_model, "projector"):
        for p in jina_model.projector.parameters():
            p.requires_grad_(True)
    return replaced


class JinaListwiseDomainReranker(nn.Module):
    """DDP-safe native listwise wrapper around `JinaForRanking` (`use_kernels=False`, `lm_head=Identity()` pre-DDP)."""

    def __init__(
        self,
        jina_model: Any,
        inv_temp: float = 20.0,
        block_size: int = 125,
    ) -> None:
        super().__init__()
        # Replace unused tied `lm_head` BEFORE DDP wrapping so forward() never mutates module attributes!
        jina_model.lm_head = nn.Identity()
        self.backbone = jina_model.model
        self.projector = jina_model.projector
        self.doc_embed_token_id = int(getattr(jina_model, "doc_embed_token_id", 151670))
        self.query_embed_token_id = int(getattr(jina_model, "query_embed_token_id", 151671))
        self.special_tokens = getattr(
            jina_model,
            "special_tokens",
            {"query_embed_token": "<|rerank_token|>", "doc_embed_token": "<|embed_token|>"},
        )
        self.block_size = int(block_size)
        self.inv_temp = float(inv_temp)

    def forward_token_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        expected_doc_counts: list[int] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Single listwise forward pass for `B >= 1` tokenized prompts (supports variable `N_docs` across `B`!)."""
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        last_h = outputs.last_hidden_state  # [B, L, D]
        bsz = int(input_ids.shape[0])

        doc_mask = torch.eq(input_ids, self.doc_embed_token_id)  # [B, L]
        q_mask = torch.eq(input_ids, self.query_embed_token_id)  # [B, L]

        doc_counts = doc_mask.sum(dim=1).tolist()
        q_counts = q_mask.sum(dim=1).tolist()
        if any(qc != 1 for qc in q_counts):
            raise AssertionError(f"Expected exactly 1 <|rerank_token|> per prompt, got {q_counts}")
        if expected_doc_counts is not None and doc_counts != expected_doc_counts:
            raise AssertionError(f"<|embed_token|> count mismatch: got {doc_counts}, expected {expected_doc_counts}")

        all_doc_proj = self.projector(last_h[doc_mask]).float()  # [sum(N_docs), 512]
        all_q_proj = self.projector(last_h[q_mask]).float()  # [B, 512]

        if bsz == 1:
            q_exp = all_q_proj.expand_as(all_doc_proj)
            sc = F.cosine_similarity(all_doc_proj, q_exp, dim=-1)
            return [sc], all_doc_proj, all_q_proj

        counts_t = torch.tensor(doc_counts, dtype=torch.long, device=input_ids.device)
        q_exp = torch.repeat_interleave(all_q_proj, counts_t, dim=0)
        all_sc = F.cosine_similarity(all_doc_proj, q_exp, dim=-1)
        return list(torch.split(all_sc, doc_counts, dim=0)), all_doc_proj, all_q_proj

    def forward_multiblock_chunks(
        self,
        chunks_inp: list[torch.Tensor],
        chunks_att: list[torch.Tensor],
        chunks_nc: list[int],
    ) -> torch.Tensor:
        """Runs all chunks of a `> block_size` session inside a single `DDP.forward` call so `Reducer` hooks see the full DAG."""
        doc_embs: list[torch.Tensor] = []
        q_embs: list[torch.Tensor] = []
        weights: list[torch.Tensor] = []
        for inp, att, nc_i in zip(chunks_inp, chunks_att, chunks_nc):
            sc_b, d_p, q_p = self.forward_token_batch(inp, att, expected_doc_counts=[int(nc_i)])
            doc_embs.append(d_p)
            q_embs.append(q_p[0])
            weights.append(((1.0 + sc_b[0].detach()) / 2.0).max())
        all_d = torch.cat(doc_embs, dim=0)
        w_t = torch.stack(weights)
        w_t = w_t / w_t.sum().clamp(min=1e-6)
        avg_q = (torch.stack(q_embs, dim=0) * w_t.unsqueeze(1)).sum(dim=0, keepdim=True)
        return F.cosine_similarity(all_d, avg_q.expand_as(all_d), dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        expected_doc_counts: list[int] | None = None,
        return_projections: bool = False,
        multiblock_chunks: tuple[list[torch.Tensor], list[torch.Tensor], list[int]] | None = None,
    ) -> Any:
        if multiblock_chunks is not None:
            c_inp, c_att, c_nc = multiblock_chunks
            return self.forward_multiblock_chunks(c_inp, c_att, c_nc)
        assert input_ids is not None
        scores_list, all_doc_proj, all_q_proj = self.forward_token_batch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            expected_doc_counts=expected_doc_counts,
        )
        if return_projections:
            return scores_list, all_doc_proj, all_q_proj
        return scores_list


def score_session_multiblock(
    ddp_or_raw_model: nn.Module,
    tokenizer: Any,
    query: str,
    docs: list[str],
    device: torch.device,
    block_size: int = 125,
    use_autocast: bool = True,
    allow_final_ddp_sync: bool = True,
) -> torch.Tensor:
    """Scores a single session of arbitrary candidate count (`1 .. 2500+`), matching `JinaForRanking.rerank` block pooling.

    Every chunk invokes `ddp_or_raw_model(...)` directly so PyTorch DDP reducer hooks always fire cleanly.
    When `n_c > block_size` and training under DDP, non-final chunks run inside `no_sync()` so DDP syncs at most once.
    """
    raw_mod: JinaListwiseDomainReranker = (
        ddp_or_raw_model.module if hasattr(ddp_or_raw_model, "module") else ddp_or_raw_model  # type: ignore[assignment]
    )
    d_tok = raw_mod.special_tokens["doc_embed_token"]
    q_tok = raw_mod.special_tokens["query_embed_token"]
    n_c = len(docs)

    if n_c <= block_size:
        prompt = format_jina_listwise_prompt(query, docs, doc_emb_tok=d_tok, query_emb_tok=q_tok)
        enc = tokenizer(text=[prompt], return_tensors="pt")
        inp = enc["input_ids"].to(device, non_blocking=True)
        att = enc["attention_mask"].to(device, non_blocking=True)
        ctx = (
            ddp_or_raw_model.no_sync()  # type: ignore[operator]
            if (not allow_final_ddp_sync and hasattr(ddp_or_raw_model, "no_sync"))
            else contextlib.nullcontext()
        )
        with ctx, torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(use_autocast and device.type == "cuda")
        ):
            sc_list = ddp_or_raw_model(inp, att, expected_doc_counts=[n_c], return_projections=False)
        return sc_list[0]

    starts = list(range(0, n_c, block_size))
    doc_embs: list[torch.Tensor] = []
    q_embs: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for b_idx, st in enumerate(starts):
        is_last_block = b_idx == (len(starts) - 1)
        need_sync_here = allow_final_ddp_sync and is_last_block
        ctx = (
            ddp_or_raw_model.no_sync()  # type: ignore[operator]
            if (not need_sync_here and hasattr(ddp_or_raw_model, "no_sync"))
            else contextlib.nullcontext()
        )
        chunk = docs[st : st + block_size]
        prompt = format_jina_listwise_prompt(query, chunk, doc_emb_tok=d_tok, query_emb_tok=q_tok)
        enc = tokenizer(text=[prompt], return_tensors="pt")
        inp = enc["input_ids"].to(device, non_blocking=True)
        att = enc["attention_mask"].to(device, non_blocking=True)
        with ctx, torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(use_autocast and device.type == "cuda")
        ):
            sc_b, d_proj, q_proj = ddp_or_raw_model(
                inp, att, expected_doc_counts=[len(chunk)], return_projections=True
            )
        doc_embs.append(d_proj)
        q_embs.append(q_proj[0])
        weights.append(((1.0 + sc_b[0].detach()) / 2.0).max())

    all_d = torch.cat(doc_embs, dim=0)  # [n_c, 512]
    w_t = torch.stack(weights)
    w_t = w_t / w_t.sum().clamp(min=1e-6)
    avg_q = (torch.stack(q_embs, dim=0) * w_t.unsqueeze(1)).sum(dim=0, keepdim=True)
    return F.cosine_similarity(all_d, avg_q.expand_as(all_d), dim=-1)
