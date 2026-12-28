"""ZAM and TEM model definitions.

Both models share:
  - a single term embedding table (`term_emb`), optionally word2vec
    initialized by `w2v_init.py`, dim = `embedding_size` (128, per
    ARMS.md);
  - item representation = masked mean of its term embeddings (the task
    spec: "商品表示 = 其 term id 的平均");
  - query representation = masked mean of its query-term embeddings
    (same averaging convention, standard in the AEM/ZAM/TEM line of
    papers).

They differ in how the user's history is turned into a personalization
vector:
  - ZAM (Ai et al., CIKM 2019): attention over {history items, a
    learned "zero vector"}. All attention mass can fall on the zero
    vector, which makes the personalization term contribute nothing
    query-independent, i.e. "zero attention" to any real history item
    -- this is the behavior ARMS.md and the unit tests check for
    directly (attention weight on the zero vector -> 1 as history
    becomes uninformative/absent).
  - TEM: a single Transformer self-attention layer over the history
    sequence (masked to valid positions), mean-pooled -- the "simple
    attention/embedding" baseline this family of papers calls TEM, as
    opposed to ZAM's explicit zero-attention gate.

Final score for a candidate item = dot(query_repr + user_repr, item_repr).
This additive fusion of query and personalization vectors is the
convention both papers use; see ARMS.md "score_fusion" for the
confirmed/possible note.
"""
from __future__ import annotations

import torch
from torch import nn


def masked_mean(emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """emb: [..., L, D], mask: [..., L] (1 = valid). Returns [..., D]."""
    mask = mask.unsqueeze(-1)
    summed = (emb * mask).sum(dim=-2)
    count = mask.sum(dim=-2).clamp(min=1.0)
    return summed / count


class ItemQueryEncoder(nn.Module):
    """Shared term embedding + masked-mean item/query representation."""

    def __init__(self, vocab_size: int, embedding_size: int, pretrained: torch.Tensor | None = None):
        super().__init__()
        self.term_emb = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        if pretrained is not None:
            with torch.no_grad():
                self.term_emb.weight.copy_(pretrained)

    def encode(self, term_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return masked_mean(self.term_emb(term_ids), mask)


class ZAM(nn.Module):
    """Zero-Attention Model."""

    def __init__(self, vocab_size: int, embedding_size: int = 128, pretrained: torch.Tensor | None = None):
        super().__init__()
        self.encoder = ItemQueryEncoder(vocab_size, embedding_size, pretrained)
        self.embedding_size = embedding_size
        self.zero_vector = nn.Parameter(torch.zeros(embedding_size))
        self.attn_w = nn.Linear(2 * embedding_size, embedding_size)
        self.attn_v = nn.Linear(embedding_size, 1, bias=False)

    def _attention_scores(self, query_repr: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """query_repr: [B, D], keys: [B, H, D] -> scores [B, H]."""
        q = query_repr.unsqueeze(1).expand(-1, keys.size(1), -1)
        feat = torch.cat([q, keys], dim=-1)
        return self.attn_v(torch.tanh(self.attn_w(feat))).squeeze(-1)

    def user_representation(
        self, query_repr: torch.Tensor, hist_repr: torch.Tensor, hist_valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (user_repr [B, D], zero_attention_weight [B])."""
        batch = query_repr.size(0)
        zero_key = self.zero_vector.unsqueeze(0).expand(batch, -1).unsqueeze(1)  # [B, 1, D]
        keys = torch.cat([hist_repr, zero_key], dim=1)  # [B, H+1, D]

        scores = self._attention_scores(query_repr, keys)  # [B, H+1]
        valid = torch.cat([hist_valid, torch.ones(batch, 1, device=hist_valid.device)], dim=1)
        scores = scores.masked_fill(valid == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # [B, H+1]

        values = torch.cat([hist_repr, zero_key], dim=1)
        user_repr = (weights.unsqueeze(-1) * values).sum(dim=1)
        zero_weight = weights[:, -1]
        return user_repr, zero_weight

    def forward(self, batch: dict) -> torch.Tensor:
        query_repr = self.encoder.encode(batch["query_terms"], batch["query_mask"])  # [B, D]

        B, H, L = batch["hist_terms"].shape
        hist_flat = self.encoder.encode(
            batch["hist_terms"].view(B * H, L), batch["hist_mask"].view(B * H, L)
        )
        hist_repr = hist_flat.view(B, H, -1)

        user_repr, self.last_zero_weight = self.user_representation(query_repr, hist_repr, batch["hist_valid"])
        combined = query_repr + user_repr  # [B, D]

        B2, N, L2 = batch["item_terms"].shape
        item_flat = self.encoder.encode(
            batch["item_terms"].view(B2 * N, L2), batch["item_mask"].view(B2 * N, L2)
        )
        item_repr = item_flat.view(B2, N, -1)

        return torch.einsum("bd,bnd->bn", combined, item_repr)


class TEM(nn.Module):
    """Transformer-based Embedding Model: self-attention over history,
    mean-pooled, additively fused with the query representation.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_size: int = 128,
        pretrained: torch.Tensor | None = None,
        num_heads: int = 4,
        ff_size: int = 256,
    ):
        super().__init__()
        self.encoder = ItemQueryEncoder(vocab_size, embedding_size, pretrained)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=embedding_size,
            nhead=num_heads,
            dim_feedforward=ff_size,
            batch_first=True,
        )

    def user_representation(self, hist_repr: torch.Tensor, hist_valid: torch.Tensor) -> torch.Tensor:
        key_padding_mask = hist_valid == 0  # True = ignore
        all_masked = key_padding_mask.all(dim=1)
        safe_mask = key_padding_mask.clone()
        safe_mask[all_masked, 0] = False  # avoid NaN from an all-True row
        encoded = self.transformer(hist_repr, src_key_padding_mask=safe_mask)
        pooled = masked_mean(encoded, hist_valid)
        pooled = torch.where(all_masked.unsqueeze(-1), torch.zeros_like(pooled), pooled)
        return pooled

    def forward(self, batch: dict) -> torch.Tensor:
        query_repr = self.encoder.encode(batch["query_terms"], batch["query_mask"])

        B, H, L = batch["hist_terms"].shape
        hist_flat = self.encoder.encode(
            batch["hist_terms"].view(B * H, L), batch["hist_mask"].view(B * H, L)
        )
        hist_repr = hist_flat.view(B, H, -1)

        user_repr = self.user_representation(hist_repr, batch["hist_valid"])
        combined = query_repr + user_repr

        B2, N, L2 = batch["item_terms"].shape
        item_flat = self.encoder.encode(
            batch["item_terms"].view(B2 * N, L2), batch["item_mask"].view(B2 * N, L2)
        )
        item_repr = item_flat.view(B2, N, -1)

        return torch.einsum("bd,bnd->bn", combined, item_repr)


def build_model(name: str, vocab_size: int, embedding_size: int = 128, pretrained: torch.Tensor | None = None):
    if name == "zam":
        return ZAM(vocab_size, embedding_size, pretrained)
    if name == "tem":
        return TEM(vocab_size, embedding_size, pretrained)
    raise ValueError(f"unknown model name {name!r}, expected 'zam' or 'tem'")
