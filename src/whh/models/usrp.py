"""Unified Global-Softmax Residual Personalization (USRP) — canonical reference implementation.

Read this file first. It is a self-contained, dependency-light statement of the architecture and
the loss that the paper claims, written so the math is visible without the cluster-scale data
plumbing. The production trainers that produced every number in the tables live alongside it and
share the same math:

===================================  ===================================================
``whh.models.signed_dynamics``       4-polarity signed event-stream trainer (USRP-Signed)
``whh.models.esmm``                  entire-space CTR x CVR factorization head
``whh.models.pairformer``            pairwise-bias attention + SoftMRR surrogate
``whh.models.hyperslate``            uncapped O(M.K) ISAB routing + hypergraph + MMR grid
``whh.models.components.*``          collators, loaders, market priors, losses, metrics
``whh.models.moe_ablations.*``       the 4-arm no-hist / single-list / MoE control suites
===================================  ===================================================

The design in one paragraph
---------------------------
Every candidate in a slate is scored inside **one** softmax that is anchored on a strictly causal,
non-personalised conversion prior:

.. math::
    P(c \\mid s) = \\frac{\\exp(\\ell_s(c))}{\\sum_{c' \\in \\mathcal{C}_s} \\exp(\\ell_s(c'))},
    \\qquad \\ell_s(c) = \\alpha_{\\text{base}}\\, b_s(c) + \\Delta_\\theta(c \\mid s)

``Delta_theta`` is **zero-initialised at its output projection**, so training starts exactly at the
empirical-Bayes funnel prior and personalization can only be recruited if it pays. Candidates
interact across the full uncapped slate through a 2-layer permutation-equivariant bidirectional
Set Transformer, ``h_ctx = h_pt + lambda_ctx * TF(h_pt)``, so multi-attribute dominance is computed
across all ``M`` items at once instead of from pre-digested within-slate means and z-scores.

On mixed slates (at least one seen and one unseen candidate) a **logit-space** gate modulates the
two populations *inside the shared normaliser*:

.. math::
    \\ell_s(c) = \\begin{cases}
      \\ell_{\\text{rep}}(c) + \\lambda_g(\\sigma(\\gamma_s) - \\tfrac{1}{2}), & c \\in \\mathcal{O}_s \\\\
      \\ell_{\\text{exp}}(c) - \\lambda_g(\\sigma(\\gamma_s) - \\tfrac{1}{2}), & c \\in \\mathcal{N}_s
    \\end{cases}

Because both branches divide by the same denominator, the
``log(|N_s| / |O_s|)`` partition bias of a disjoint-simplex mixture is removed *by construction*.
:class:`DisjointSimplexMoE` is the negative control that still carries it, and
:func:`disjoint_simplex_log_odds_bias` states the bias in closed form; ``tests/test_usrp_smoke.py``
checks the two against each other numerically.

Variants
--------
``USRP-Sem``
    ID-free decoupled semantics only: causal funnels, train-only lexical similarity, and frozen
    ``Qwen3-Embedding-8B`` / ``jina-reranker-v3.5`` features. No learnable ID tables at all, which
    cuts parameters 4.8x (9.1M -> 1.9M) and removes 7--56% OOV memorization.
``USRP-Click``
    ``USRP-Sem`` plus two-stage training: 2 epochs of click-only pretraining on the shared trunk,
    then purchase fine-tuning with the **Residual Purchase Bypass** (purchase-only cross-encoder and
    signed features enter through a zero-initialised branch, so the pretrained trunk is not shifted)
    and the **Repeat Teacher Anchor** (a KL pull towards a frozen repeat teacher on repeat sessions,
    so protecting exploration never costs a true repurchase).
``USRP-Signed``
    ``USRP-Click`` plus the three polarity-separated dynamic blocks of
    :mod:`whh.models.signed_dynamics`: signed fatigue (16d), conversion velocity (18d), and
    query-shift trajectory (12d).
``USRP-Listwise``
    The same unified global-softmax Set Transformer deployed where impression-skip and
    query-reformulation logs do not exist (JDsearch, Instacart-v2): no click pretraining, no signed
    dynamics, no gate. ``USRP-Gate`` adds the logit-space gate back on those benchmarks.

Shapes
------
``B`` sessions per batch, ``M`` candidate slots (padded), ``d_model`` channels. Every tensor keyed
by candidate is ``(B, M, ...)`` and masked by ``cand_valid``; padded slots receive ``-inf`` logits
before the softmax so they can never take probability mass.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "USRPConfig",
    "USRP",
    "DisjointSimplexMoE",
    "disjoint_simplex_log_odds_bias",
    "masked_max",
    "masked_argmax",
    "unified_global_log_softmax",
    "usrp_loss",
    "repeat_teacher_anchor",
]


# --------------------------------------------------------------------------------------------
# Masked helpers (padded slots must never leak into a max, an argmax, or the normaliser)
# --------------------------------------------------------------------------------------------
def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Row-wise max over ``mask``; rows with no member return 0 rather than ``-inf``."""
    has_any = mask.any(dim=1, keepdim=True)
    safe = torch.where(has_any, mask, torch.ones_like(mask))
    out = torch.where(safe, x, torch.full_like(x, -1e9)).max(dim=1).values
    return torch.where(has_any.squeeze(1), out, torch.zeros_like(out))


def masked_argmax(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Row-wise argmax over ``mask``; empty rows fall back to index 0."""
    has_any = mask.any(dim=1, keepdim=True)
    safe = torch.where(has_any, mask, torch.ones_like(mask))
    return torch.where(safe, x, torch.full_like(x, -1e9)).argmax(dim=1)


def unified_global_log_softmax(logits: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
    """One log-softmax over the whole slate; padded slots get ``-inf`` then exactly 0 probability.

    The returned tensor is finite on valid slots (``-1e9`` on padding) so it can be indexed by the
    gold position without producing ``nan`` gradients.
    """
    masked = torch.where(cand_valid, logits, torch.full_like(logits, float("-inf")))
    log_probs = F.log_softmax(masked, dim=-1)
    return torch.where(cand_valid, log_probs, torch.full_like(log_probs, -1e9))


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------
@dataclass
class USRPConfig:
    """Hyperparameters of the reference model; defaults are the KuaiSearch ``USRP-Signed`` setting."""

    #: Width of the per-candidate feature matrix fed to the trunk (Full-660d on KuaiSearch,
    #: Rich-133d on JDsearch, 61d on Instacart-v2).
    cand_dim: int
    #: Width of the purchase-only features routed through the zero-shift Residual Purchase Bypass
    #: (purchase cross-encoder scores plus the signed dynamic blocks). 0 disables the bypass.
    bypass_dim: int = 0
    #: Width of the session-level buyer repeat/entropy profile conditioning the gate.
    session_dim: int = 12
    d_model: int = 256
    nhead: int = 8
    tf_layers: int = 2
    dropout: float = 0.15
    #: ``lambda_ctx``: residual weight on the Set Transformer update.
    ctx_scale: float = 0.25
    #: ``lambda_g``: how far the logit-space gate may move the two populations apart.
    gate_scale: float = 2.0
    #: Enable the logit-space gate. ``USRP-Listwise`` runs with it off.
    use_gate: bool = True


# --------------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------------
class USRP(nn.Module):
    """Unified global-softmax residual ranker with a logit-space repeat/explore gate.

    ``forward`` consumes one batch dict and returns the log-probabilities plus every intermediate
    the loss and the diagnostics need::

        batch = {
            "cand_feats":  (B, M, cand_dim)  float   # causal funnels + frozen semantics + dynamics
            "cand_valid":  (B, M)            bool    # padding mask
            "cand_prior":  (B, M)            float   # b_s(c), the non-personalised causal prior
            "cand_is_old": (B, M)            bool    # c in O_s (previously interacted)
            "bypass_feats":(B, M, bypass_dim) float  # optional, purchase-only residual bypass
            "sess_feats":  (B, session_dim)  float   # optional, buyer repeat/entropy profile
        }
    """

    def __init__(self, cfg: USRPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # --- pointwise trunk: per-candidate features -> d_model tokens -------------------
        self.pt_trunk = nn.Sequential(
            nn.Linear(cfg.cand_dim, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(384, d), nn.LayerNorm(d), nn.GELU(),
        )

        # --- 2-layer bidirectional Set Transformer over the full uncapped slate ----------
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=2 * d, dropout=cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.listwise_tf = nn.TransformerEncoder(enc_layer, num_layers=cfg.tf_layers, enable_nested_tensor=False)
        self.ctx_scale = nn.Parameter(torch.tensor(float(cfg.ctx_scale)))

        # --- Residual Purchase Bypass: zero-initialised, so stage 2 starts at stage 1 ----
        if cfg.bypass_dim > 0:
            self.bypass_in = nn.Sequential(
                nn.Linear(d + cfg.bypass_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout),
            )
            bp_layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=cfg.nhead, dim_feedforward=2 * d, dropout=cfg.dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.bypass_tf = nn.TransformerEncoder(bp_layer, num_layers=1, enable_nested_tensor=False)
            self.bypass_out = nn.Linear(d, d)
            nn.init.zeros_(self.bypass_out.weight)
            nn.init.zeros_(self.bypass_out.bias)
            self.bypass_scale = nn.Parameter(torch.tensor(0.50))
        else:
            self.bypass_in = self.bypass_tf = self.bypass_out = None
            self.bypass_scale = None

        # --- heads: explore and repeat deltas, both zero-initialised --------------------
        self.exp_head = nn.Linear(d, 1)
        self.rep_head = nn.Linear(d, 1)
        #: ``alpha_base``: learned weight on the causal non-personalised prior anchor.
        self.alpha_base = nn.Parameter(torch.tensor(1.0))

        # --- logit-space gate, conditioned on the session profile and the strongest
        #     new/seen contrast [h_new*, h_old*, h_new* - h_old*] ------------------------
        if cfg.use_gate:
            self.gate_emb = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU())
            self.gate_net = nn.Sequential(
                nn.Linear(cfg.session_dim + 3 * 64, 128), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1),
            )
            self.gate_lambda = nn.Parameter(torch.tensor(float(cfg.gate_scale)))
        else:
            self.gate_emb = self.gate_net = None
            self.gate_lambda = None

        for lin in (self.exp_head, self.rep_head):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        if cfg.use_gate:
            nn.init.zeros_(self.gate_net[-1].weight)
            nn.init.zeros_(self.gate_net[-1].bias)

    # -------------------------------------------------------------------------------- #
    def encode_slate(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Project candidates and let them compete bidirectionally across the full slate."""
        cand_valid = batch["cand_valid"].bool()
        h_pt = self.pt_trunk(batch["cand_feats"].float()) * cand_valid.unsqueeze(-1).float()
        pad_mask = ~cand_valid
        # Rows that are entirely padding would make every key invalid; keep slot 0 alive.
        all_pad = pad_mask.all(dim=1, keepdim=True)
        pad_mask = torch.where(all_pad, torch.zeros_like(pad_mask), pad_mask)
        h_ctx = h_pt + self.ctx_scale * self.listwise_tf(h_pt, src_key_padding_mask=pad_mask)
        return h_ctx * cand_valid.unsqueeze(-1).float()

    def apply_purchase_bypass(
        self, h_ctx: torch.Tensor, batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Route purchase-only evidence through the zero-initialised residual bypass.

        At initialisation ``bypass_out`` is identically zero, so this is the identity and stage-2
        fine-tuning resumes exactly where click pretraining left the shared trunk.
        """
        if self.bypass_out is None or "bypass_feats" not in batch:
            return h_ctx
        cand_valid = batch["cand_valid"].bool()
        pad_mask = ~cand_valid
        all_pad = pad_mask.all(dim=1, keepdim=True)
        pad_mask = torch.where(all_pad, torch.zeros_like(pad_mask), pad_mask)
        fused = self.bypass_in(torch.cat([h_ctx, batch["bypass_feats"].float()], dim=-1))
        delta = self.bypass_out(self.bypass_tf(fused, src_key_padding_mask=pad_mask))
        return h_ctx + self.bypass_scale * delta * cand_valid.unsqueeze(-1).float()

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cand_valid = batch["cand_valid"].bool()
        is_old = cand_valid & batch["cand_is_old"].bool()
        is_new = cand_valid & (~is_old)
        is_mixed = is_old.any(dim=1) & is_new.any(dim=1)

        h = self.apply_purchase_bypass(self.encode_slate(batch), batch)

        # Anchored residual: optimization starts at the empirical-Bayes conversion prior.
        anchor = self.alpha_base * batch["cand_prior"].float()
        exp_l = anchor + self.exp_head(h).squeeze(-1)
        rep_l = exp_l + self.rep_head(h).squeeze(-1)

        if self.gate_net is None:
            gate_logit = torch.zeros(cand_valid.shape[0], device=cand_valid.device, dtype=exp_l.dtype)
            raw_logits = exp_l
        else:
            rows = torch.arange(cand_valid.shape[0], device=cand_valid.device)
            h_new = self.gate_emb(h[rows, masked_argmax(exp_l, is_new)])
            h_old = self.gate_emb(h[rows, masked_argmax(rep_l, is_old)])
            sess = batch.get("sess_feats")
            if sess is None:
                sess = torch.zeros(
                    cand_valid.shape[0], self.cfg.session_dim, device=cand_valid.device, dtype=h_new.dtype
                )
            gate_logit = self.gate_net(
                torch.cat([sess.float(), h_new, h_old, h_new - h_old], dim=-1)
            ).squeeze(-1)
            # Logit-space modulation inside one shared denominator.
            bonus = (self.gate_lambda * (torch.sigmoid(gate_logit) - 0.5)).unsqueeze(1)
            mixed = torch.where(is_old, rep_l + bonus, exp_l - bonus)
            raw_logits = torch.where(is_mixed.unsqueeze(1), mixed, exp_l)

        log_probs = unified_global_log_softmax(raw_logits, cand_valid)
        return {
            "log_probs": log_probs,
            "raw_logits": torch.where(cand_valid, raw_logits, torch.zeros_like(raw_logits)),
            "explore_logits": exp_l,
            "repeat_logits": rep_l,
            "gate_logit": gate_logit,
            "p_repeat_gate": torch.where(is_mixed, torch.sigmoid(gate_logit), torch.zeros_like(gate_logit)),
            "is_old": is_old,
            "is_new": is_new,
            "is_mixed": is_mixed,
        }


# --------------------------------------------------------------------------------------------
# Negative control: the disjoint-simplex copy/explore mixture the paper diagnoses
# --------------------------------------------------------------------------------------------
class DisjointSimplexMoE(nn.Module):
    """Two-branch copy-explore mixture: separate softmaxes over ``O_s`` and ``N_s``, blended by a gate.

    This is the architecture family of RepeatNet-style copy mechanisms and of two-branch MoE
    rankers. It is included so the failure mode is executable, not just argued: scoring the same
    logits through :class:`USRP` and through this module and comparing the old-vs-new log-odds
    reproduces the additive ``log(|N_s| / |O_s|)`` term of Proposition 1.
    """

    def forward(
        self,
        repeat_logits: torch.Tensor,
        explore_logits: torch.Tensor,
        is_old: torch.Tensor,
        is_new: torch.Tensor,
        gate_logit: torch.Tensor,
    ) -> torch.Tensor:
        """Returns log-probabilities over the slate (zero mass on padded / absent branches)."""
        neg_inf = torch.full_like(repeat_logits, float("-inf"))
        lp_old = F.log_softmax(torch.where(is_old, repeat_logits, neg_inf), dim=-1)
        lp_new = F.log_softmax(torch.where(is_new, explore_logits, neg_inf), dim=-1)
        log_g = F.logsigmoid(gate_logit).unsqueeze(1)
        log_1mg = F.logsigmoid(-gate_logit).unsqueeze(1)
        out = torch.where(is_old, log_g + lp_old, log_1mg + lp_new)
        return torch.where(is_old | is_new, out, torch.full_like(out, -1e9))


def disjoint_simplex_log_odds_bias(
    repeat_logits: torch.Tensor,
    explore_logits: torch.Tensor,
    is_old: torch.Tensor,
    is_new: torch.Tensor,
) -> torch.Tensor:
    """Closed form of the partition-normalizer ratio in Proposition 1, per session.

    .. math::
        \\log \\frac{\\sum_{c' \\in \\mathcal{N}_s} e^{z_{\\text{new}}(c')}}
                     {\\sum_{c' \\in \\mathcal{O}_s} e^{z_{\\text{old}}(c')}}
        \\;\\approx\\; \\log\\!\\big(|\\mathcal{N}_s| / |\\mathcal{O}_s|\\big)

    With equal logits inside each pool this is exactly ``log(|N_s| / |O_s|)``: the bias is a pure
    pool-size artefact that no amount of gate calibration can remove, because calibrating
    ``g_s`` fixes the *session* mass while ranking needs the *item* log-odds.
    """
    neg_inf = torch.full_like(explore_logits, float("-inf"))
    lse_new = torch.logsumexp(torch.where(is_new, explore_logits, neg_inf), dim=-1)
    lse_old = torch.logsumexp(torch.where(is_old, repeat_logits, neg_inf), dim=-1)
    return lse_new - lse_old


# --------------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------------
def repeat_teacher_anchor(
    log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    cand_valid: torch.Tensor,
    is_repeat_session: torch.Tensor,
) -> torch.Tensor:
    """``KL(teacher || student)`` restricted to repeat sessions — the Repeat Teacher Anchor.

    Protecting exploration (a TRAP penalty, signed fatigue, a gate pushed towards exploring) can
    silently demote genuine repurchases. Anchoring the student to a frozen repeat teacher on exactly
    the sessions where repeating is correct is what lets USRP recover 75--77% of the TRAP collapse
    *without* losing rank-1 repurchases.
    """
    t_lp = torch.where(cand_valid, teacher_log_probs.float(), torch.zeros_like(log_probs))
    t_p = torch.where(cand_valid, torch.exp(t_lp), torch.zeros_like(log_probs))
    kl = (t_p * (t_lp - log_probs)).sum(dim=1).clamp(min=0.0)
    mass = is_repeat_session.to(log_probs.dtype)
    return (kl * mass).sum() / mass.sum().clamp(min=1.0)


def usrp_loss(
    out: dict[str, torch.Tensor],
    cand_valid: torch.Tensor,
    gold_idx: torch.Tensor,
    is_trap: torch.Tensor | None = None,
    teacher_log_probs: torch.Tensor | None = None,
    is_repeat_session: torch.Tensor | None = None,
    gate_weight: float = 0.08,
    hard_negative_weight: float = 0.05,
    teacher_weight: float = 0.0,
    delta_l2: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single-global-softmax NLL + hard-negative margin + gate calibration + teacher anchor.

    * **NLL** on the canonical target under the one global softmax — the only term that moves the
      ranking directly.
    * **Hard-negative margin** a softplus hinge against the top-3 negatives by raw logit, which
      sharpens the head of the list without the variance of a full pairwise objective.
    * **Gate calibration** binary cross-entropy of ``sigma(gamma_s)`` against "this mixed session is
      *not* a TRAP", i.e. against the calibrated session repeat probability. Section 4.1 is exactly
      about what this term does to a *disjoint* model and cannot do to a unified one.
    * **Teacher anchor** see :func:`repeat_teacher_anchor`.
    * **delta_l2** a small L2 pull on the residual logits back towards the causal prior anchor.
    """
    log_probs = out["log_probs"]
    bsz, max_c = log_probs.shape
    rows = torch.arange(bsz, device=log_probs.device)

    nll = -log_probs[rows, gold_idx]
    loss = nll.mean()
    parts = {"nll": float(nll.mean().detach())}

    if hard_negative_weight > 0.0 and max_c > 1:
        raw = out["raw_logits"]
        pos = torch.zeros_like(cand_valid)
        pos[rows, gold_idx] = True
        neg = cand_valid & (~pos)
        gold_lg = raw[rows, gold_idx]
        k = min(3, max_c - 1)
        tk_v, tk_i = torch.topk(torch.where(neg, raw, torch.full_like(raw, -1e9)), k=k, dim=1)
        tk_ok = neg.gather(1, tk_i).to(raw.dtype)
        margins = F.softplus(0.35 - (gold_lg.unsqueeze(1) - tk_v)) * tk_ok
        hn = (margins.sum(dim=1) / tk_ok.sum(dim=1).clamp(min=1.0)).mean()
        loss = loss + hard_negative_weight * hn
        parts["hard_negative"] = float(hn.detach())

    if gate_weight > 0.0 and is_trap is not None and bool(out["is_mixed"].any()):
        mixed = out["is_mixed"]
        target = (~is_trap[mixed]).to(log_probs.dtype)
        gate_bce = F.binary_cross_entropy_with_logits(out["gate_logit"][mixed], target)
        loss = loss + gate_weight * gate_bce
        parts["gate_bce"] = float(gate_bce.detach())

    if teacher_weight > 0.0 and teacher_log_probs is not None and is_repeat_session is not None:
        anchor = repeat_teacher_anchor(log_probs, teacher_log_probs, cand_valid, is_repeat_session)
        loss = loss + teacher_weight * anchor
        parts["teacher_anchor"] = float(anchor.detach())

    if delta_l2 > 0.0:
        n_cand = cand_valid.to(log_probs.dtype).sum(dim=1).clamp(min=1.0)
        reg = (out["explore_logits"].square().sum(dim=1) / n_cand).mean()
        loss = loss + delta_l2 * reg
        parts["delta_l2"] = float(reg.detach())

    parts["loss"] = float(loss.detach())
    return loss, parts


def describe() -> dict[str, Any]:
    """Short machine-readable summary of the variants, for notebooks and sanity checks."""
    return {
        "variants": {
            "USRP-Sem": "ID-free decoupled semantics, unified global softmax, no gate supervision",
            "USRP-TRAP": "USRP-Sem + wrongful-displacement penalty + Repeat Teacher Anchor",
            "USRP-Click": "USRP-Sem + 650k-click pretraining + Residual Purchase Bypass + Teacher Anchor",
            "USRP-Signed": "USRP-Click + signed fatigue (16d) + conversion velocity (18d) + query shift (12d)",
            "USRP-Listwise": "unified global softmax without click pretraining or signed dynamics",
            "USRP-Gate": "USRP-Listwise + logit-space repeat/explore gate",
        },
        "serving": {"parameters_m": 2.7, "slate_latency_ms": "<3"},
    }
