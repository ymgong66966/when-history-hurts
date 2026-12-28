"""Innovations 2 & 3 — Dual-Readout Permutation-Equivariant Seen-vs-New Contrastive Head (`BG-ICL-7B` & `BG-ICL-14B`),
V99-T Repeat Teacher-Anchor + Calibrated TRAP Harm Loss, and 100% Label-Blind 2-Pass DDP Evaluator.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM

from .bgicl_prompt import (
    CausalFunnelQuantiles,
    TokenizedBGICLSession,
    build_and_tokenize_bgicl_session,
    collate_tokenized_bgicl_batch,
    extract_bgicl_session_prompt_inputs,
)
from .data import CleanCSRSplit, TextAndHistoryBanks

QWEN2_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Low-rank adapter keeping base `Qwen2.5-7B/14B-Instruct` linear weights frozen in bf16/fp32."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: int = 64, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=dev))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_enabled: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.lora_enabled:
            return base_out
        x_drop = self.drop(x)
        dx = F.linear(F.linear(x_drop, self.lora_a.to(x_drop.dtype)), self.lora_b.to(x_drop.dtype)) * self.scale
        return base_out + dx.to(base_out.dtype)


def enable_safe_gradient_checkpointing(model: nn.Module) -> None:
    """Enables non-reentrant gradient checkpointing + input require grads for frozen+LoRA backbones."""
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()


def load_qwen25_causal_lm(
    model_dir: str | Path,
    dtype: torch.dtype,
    local_rank: int = 0,
    world_size: int = 1,
) -> nn.Module:
    """Loads local `Qwen2.5-7B/14B-Instruct` strictly with `use_kernels=False` (`try/except TypeError`)
    and 2-wave DDP staggering so 8-rank `14B` loading has minimal CPU RSS spike.
    """
    is_ddp = world_size > 1 and dist.is_initialized()
    wave_size = 4

    def _do_load() -> nn.Module:
        common_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "local_files_only": True,
            "low_cpu_mem_usage": True,
        }
        try:
            m = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                dtype=dtype,
                use_kernels=False,
                **common_kwargs,
            )
        except TypeError:
            try:
                m = AutoModelForCausalLM.from_pretrained(
                    str(model_dir),
                    torch_dtype=dtype,
                    use_kernels=False,
                    **common_kwargs,
                )
            except TypeError:
                m = AutoModelForCausalLM.from_pretrained(
                    str(model_dir),
                    torch_dtype=dtype,
                    **common_kwargs,
                )
        for obj in (m, getattr(m, "model", None), getattr(m, "config", None)):
            if obj is not None:
                if hasattr(obj, "_use_kernels"):
                    setattr(obj, "_use_kernels", False)
                if hasattr(obj, "use_kernels"):
                    try:
                        setattr(obj, "use_kernels", False)
                    except Exception:
                        pass
        return m

    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    if not is_ddp or local_world_size <= wave_size:
        return _do_load()

    model: nn.Module | None = None
    n_waves = math.ceil(float(local_world_size) / float(wave_size))
    for w_idx in range(n_waves):
        lo = w_idx * wave_size
        hi = min(local_world_size, lo + wave_size)
        if lo <= local_rank < hi:
            model = _do_load()
        dist.barrier()
    assert model is not None
    return model


def inject_lora_into_qwen25(
    causal_lm: nn.Module,
    r: int = 32,
    alpha: int = 64,
    dropout: float = 0.05,
    target_names: tuple[str, ...] = QWEN2_LORA_TARGETS,
) -> int:
    """Freezes `Qwen2ForCausalLM` (keeping `lm_head` 100% intact & frozen) and injects LoRA (`r=32, alpha=64`)."""
    if not hasattr(causal_lm, "lm_head") or not isinstance(causal_lm.lm_head, nn.Linear):
        raise AssertionError(
            f"Expected intact nn.Linear lm_head on Qwen2ForCausalLM, got {type(getattr(causal_lm, 'lm_head', None))}"
        )
    for p in causal_lm.parameters():
        p.requires_grad_(False)
    replaced = 0
    for _, module in causal_lm.named_modules():
        for t_name in target_names:
            if hasattr(module, t_name) and isinstance(getattr(module, t_name), nn.Linear):
                setattr(module, t_name, LoRALinear(getattr(module, t_name), r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    for p in causal_lm.lm_head.parameters():
        p.requires_grad_(False)
    if replaced == 0:
        raise RuntimeError(f"No Qwen2 layers matched {target_names}")
    return replaced


def _masked_zero_center(scores: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    vf = valid_mask.to(scores.dtype)
    denom = vf.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (scores * vf).sum(dim=-1, keepdim=True) / denom
    return (scores - mean) * vf


def _masked_zscore(scores: torch.Tensor, valid_mask: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    centered = _masked_zero_center(scores, valid_mask)
    vf = valid_mask.to(scores.dtype)
    denom = vf.sum(dim=-1, keepdim=True).clamp(min=1.0)
    var = ((centered * centered) * vf).sum(dim=-1, keepdim=True) / denom
    std = torch.sqrt(var + eps)
    return (centered / std) * vf


class SeenVsNewContrastiveSpanHead(nn.Module):
    """Innovation 2(b) — Permutation-Equivariant Seen-vs-New Contrastive Span Head:
    Feeds `[h_k, h_old_mean, h_k - h_old_mean, is_old_k]` through a tiny zero-init MLP to produce `s_span [B, K]`.
    """

    def __init__(self, hidden_size: int, mlp_dim: int = 128, dropout: float = 0.10) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.h_norm = nn.LayerNorm(self.hidden_size)
        self.fc1 = nn.Linear(3 * self.hidden_size + 1, int(mlp_dim))
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(int(mlp_dim), 1)
        # Zero-init final readout layer so Step-0 zero-shot evaluation is 100% pure pretrained `lm_head` (`s_first`)
        # while `fc1` keeps Kaiming init so `fc2` receives non-zero gradients on Step 1!
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        h_cand: torch.Tensor,
        cand_valid: torch.Tensor,
        cand_is_old: torch.Tensor,
    ) -> torch.Tensor:
        """Computes `raw_span [B, K]` in canonical candidate order `0..K-1`."""
        valid_f = cand_valid.unsqueeze(-1).float()
        h_normed = self.h_norm(h_cand.float()) * valid_f  # [B, K, H]

        old_valid = (cand_valid & cand_is_old).unsqueeze(-1).float()  # [B, K, 1]
        n_old = old_valid.sum(dim=1, keepdim=True)  # [B, 1, 1]
        has_old = (n_old > 0.5).float()  # [B, 1, 1]
        # Mean hidden state of `[已购/已点]` candidates in Top-12 (exact 0 if none)
        h_old_mean = (h_normed * old_valid).sum(dim=1, keepdim=True) / n_old.clamp(min=1.0)
        h_old_mean = h_old_mean * has_old  # [B, 1, H]
        h_old_exp = h_old_mean.expand_as(h_normed)

        h_diff = h_normed - h_old_exp
        is_old_feat = (cand_is_old & cand_valid).unsqueeze(-1).float()
        feat = torch.cat([h_normed, h_old_exp, h_diff, is_old_feat], dim=-1)  # [B, K, 3*H + 1]

        out = self.fc2(self.drop(self.act(self.fc1(feat)))).squeeze(-1)  # [B, K]
        return out * cand_valid.float()


class BGICLDualReadoutReranker(nn.Module):
    """BG-ICL Dual-Readout Permutation-Equivariant Contrastive Listwise Reranker (`7B` & `14B`):
      `s_llm = (s_first - s_first.mean()) + beta * (s_span - s_span.mean())`
      `s_final[top12] = stop_grad(s_1^{oof}[top12]) + alpha * s_llm`
    """

    def __init__(
        self,
        qwen_causal_lm: nn.Module,
        letter_token_ids: Sequence[int],
        alpha_init: float = 0.20,
        beta_init: float = 1.0,
        max_k: int = 12,
        alpha_min: float = 0.10,
        alpha_max: float = 0.80,
    ) -> None:
        super().__init__()
        self.qwen = qwen_causal_lm
        self.max_k = int(max_k)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        hidden_size = int(qwen_causal_lm.config.hidden_size)
        self.register_buffer(
            "letter_token_ids",
            torch.tensor(list(letter_token_ids), dtype=torch.long),
            persistent=True,
        )
        self.span_head = SeenVsNewContrastiveSpanHead(hidden_size=hidden_size, mlp_dim=128, dropout=0.10)
        self.beta = nn.Parameter(torch.tensor(float(beta_init), dtype=torch.float32))
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def effective_alpha(self) -> torch.Tensor:
        return self.alpha.clamp(self.alpha_min, self.alpha_max)

    def effective_beta(self) -> torch.Tensor:
        return self.beta.clamp(0.05, 4.0)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Runs ONE backbone pass (skipping full-sequence 152k `lm_head` matmul) and computes Dual Readout."""
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        decision_pos = batch["decision_pos"]
        span_end_pos = batch["span_end_pos"]
        cand_valid = batch["cand_valid"].bool()
        cand_is_old = batch["cand_is_old"].bool()
        inv_perm = batch["inv_perm"]

        bsz = input_ids.shape[0]
        device = input_ids.device
        use_amp = device.type == "cuda"

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            base_model = self.qwen.model if hasattr(self.qwen, "model") else self.qwen
            pos_ids = torch.arange(input_ids.shape[1], device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
            base_out = base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=pos_ids,
                use_cache=False,
            )
            h_last = base_out.last_hidden_state  # [B, L, H]

        b_idx = torch.arange(bsz, device=device)

        # (a) FIRST decision-token single-token logits over A..L (`[B, 12]` matmul only!)
        h_dec = h_last[b_idx, decision_pos].float()
        w_letters = self.qwen.lm_head.weight.index_select(0, self.letter_token_ids).float()
        b_letters = (
            self.qwen.lm_head.bias.index_select(0, self.letter_token_ids).float()
            if self.qwen.lm_head.bias is not None
            else None
        )
        raw_first_slot = F.linear(h_dec, w_letters, b_letters)  # [B, 12] in permuted slot order [A..L]
        s_first_slot = _masked_zscore(raw_first_slot, cand_valid)
        s_first_unperm = _masked_zero_center(torch.gather(s_first_slot, dim=1, index=inv_perm), cand_valid)

        # (b) Candidate span hidden states un-permuted to canonical order `0..K-1`, then Seen-vs-New Contrastive Span Head
        h_spans_slot = h_last[b_idx.unsqueeze(1), span_end_pos].float()  # [B, 12, H] in slot order
        inv_exp = inv_perm.unsqueeze(-1).expand(-1, -1, h_spans_slot.shape[-1])
        h_cand_unperm = torch.gather(h_spans_slot, dim=1, index=inv_exp)  # [B, 12, H] in canonical order
        raw_span = self.span_head(h_cand_unperm, cand_valid=cand_valid, cand_is_old=cand_is_old)
        s_span_unperm = _masked_zero_center(raw_span, cand_valid)

        beta_eff = self.effective_beta()
        s_llm = _masked_zero_center(s_first_unperm + beta_eff * s_span_unperm, cand_valid)

        return {
            "s_llm": s_llm,
            "s_first": s_first_unperm,
            "s_span": s_span_unperm,
            "alpha": self.effective_alpha(),
            "beta": beta_eff,
        }


def compute_bgicl_loss(
    s1_top: torch.Tensor,
    s_llm: torch.Tensor,
    alpha: torch.Tensor,
    cand_valid: torch.Tensor,
    gold_sub: torch.Tensor,
    is_old_top: torch.Tensor,
    is_trap: torch.Tensor,
    is_repeat_session: torch.Tensor,
    lambda_trap: float = 0.12,
    trap_margin: float = 0.40,
    repeat_anchor_weight: float = 0.30,
    repeat_anchor_beta: float = 0.05,
    aux_llm_ce_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Innovation 3 Loss:
      `Listwise CE over blind Top-12`
      `+ 0.12 * TRAP wrongful-displacement hinge` (only on TRAP sessions)
      `+ 0.30 * V99-T Repeat Teacher-Anchor` (`smooth_l1(s_final[old], s_1^{oof}[old])` on `repurchase/reclick` sessions)
    """
    bsz = s1_top.shape[0]
    alpha_f = alpha.float()
    losses: list[torch.Tensor] = []
    ce_sum = 0.0
    trap_sum = 0.0
    anchor_sum = 0.0

    for b in range(bsz):
        k_b = int(cand_valid[b].sum().item())
        g_b = int(gold_sub[b].item())
        s1_b = s1_top[b, :k_b].detach().float()
        s_llm_b = s_llm[b, :k_b].float()
        s_llm_c = s_llm_b - s_llm_b.mean()
        s_top_b = s1_b + alpha_f * s_llm_c

        ce_fused = -F.log_softmax(s_top_b, dim=-1)[g_b]
        ce_llm = -F.log_softmax(s_llm_c, dim=-1)[g_b]
        loss_b = ce_fused + float(aux_llm_ce_weight) * ce_llm

        old_b = is_old_top[b, :k_b].bool()
        t_val = 0.0
        if float(lambda_trap) > 0.0 and bool(is_trap[b].item()):
            old_trap_mask = old_b.clone()
            if 0 <= g_b < k_b:
                old_trap_mask[g_b] = False
            if bool(old_trap_mask.any().item()):
                s_old = s_top_b[old_trap_mask]
                s_gold = s_top_b[g_b]
                w_disp = 1.0 + torch.sigmoid(s1_b[old_trap_mask] - s1_b[g_b])
                harm_vec = w_disp * F.relu(float(trap_margin) + s_old - s_gold)
                harm_fused = 0.70 * harm_vec.max() + 0.30 * harm_vec.mean()
                harm_llm = F.relu(float(trap_margin) + s_llm_c[old_trap_mask].max() - s_llm_c[g_b])
                trap_loss_b = harm_fused + 0.20 * harm_llm
                loss_b = loss_b + float(lambda_trap) * trap_loss_b
                t_val = float(trap_loss_b.detach().item())

        a_val = 0.0
        if (
            float(repeat_anchor_weight) > 0.0
            and bool(is_repeat_session[b].item())
            and (not bool(is_trap[b].item()))
            and bool(old_b.any().item())
        ):
            s_stage1_old = s1_b[old_b]
            s_old_final_for_anchor = s_stage1_old + alpha_f.detach() * s_llm_c[old_b]
            rep_anchor_b = F.smooth_l1_loss(
                s_old_final_for_anchor,
                s_stage1_old,
                beta=float(repeat_anchor_beta),
                reduction="mean",
            )
            loss_b = loss_b + float(repeat_anchor_weight) * rep_anchor_b
            a_val = float(rep_anchor_b.detach().item())

        losses.append(loss_b)
        ce_sum += float(ce_fused.detach().item())
        trap_sum += t_val
        anchor_sum += a_val

    tot = torch.stack(losses).mean()
    return tot, {
        "loss": float(tot.detach().item()),
        "ce": ce_sum / max(1, bsz),
        "trap_harm": trap_sum / max(1, bsz),
        "repeat_anchor": anchor_sum / max(1, bsz),
    }


@torch.inference_mode()
def score_split_uncapped_bgicl_twopass(
    reranker: nn.Module,
    tokenizer: Any,
    split: CleanCSRSplit,
    sel_indptr: np.ndarray,
    sel_global: np.ndarray,
    stage1_flat_logits: np.ndarray,
    banks: TextAndHistoryBanks,
    quantiles: CausalFunnelQuantiles,
    is_dev: bool,
    device: torch.device,
    pad_token_id: int,
    eval_batch_size: int = 24,
    max_k: int = 12,
    max_h: int = 5,
    rank: int = 0,
    world_size: int = 1,
    target_rows: Sequence[int] | None = None,
    num_passes: int = 2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """100% LABEL-BLIND 2-pass (forward + reverse order averaged) uncapped evaluation across `world_size` DDP ranks.

    CRITICAL INTEGRITY INVARIANT:
    `split.gold_idx`, `split.cand_is_pos`, `split.cls_list`, and `split.trap` are NEVER accessed anywhere here!
    """
    if num_passes not in (1, 2):
        raise ValueError(f"num_passes must be 1 or 2, got {num_passes}")
    raw_mod: BGICLDualReadoutReranker = (
        reranker.module if isinstance(reranker, DDP) else reranker  # type: ignore[assignment]
    )
    raw_mod.eval()
    alpha_val = float(raw_mod.effective_alpha().detach().cpu().item())

    n_sess = len(split)
    n_sel_tot = int(sel_indptr[-1])
    sel_scores_local = np.zeros(n_sel_tot, dtype=np.float32)
    sess_counts_local = np.zeros(n_sess, dtype=np.int32)

    all_target = list(range(n_sess)) if target_rows is None else [int(x) for x in target_rows]
    my_rows = all_target[rank::world_size]
    pass_w = 1.0 / float(num_passes)
    pending_prompts: list[TokenizedBGICLSession] = []
    pending_meta: list[tuple[int, int]] = []

    def flush_batch() -> None:
        if not pending_prompts:
            return
        batch = collate_tokenized_bgicl_batch(
            pending_prompts, pad_token_id=pad_token_id, max_k=max_k, device=device
        )
        out = raw_mod(batch)
        s_np = out["s_llm"].detach().cpu().numpy().astype(np.float32)
        for idx_b, (r_i, k_eff) in enumerate(pending_meta):
            ss, se = int(sel_indptr[r_i]), int(sel_indptr[r_i + 1])
            sel_scores_local[ss:se] += pass_w * s_np[idx_b, :k_eff]
            sess_counts_local[r_i] += 1
        pending_prompts.clear()
        pending_meta.clear()

    for r_i in my_rows:
        inp = extract_bgicl_session_prompt_inputs(
            split=split,
            row_i=r_i,
            sel_indptr=sel_indptr,
            sel_global=sel_global,
            banks=banks,
            quantiles=quantiles,
            is_dev=is_dev,
            max_h=max_h,
        )
        k_eff = len(inp.cand_titles)
        if k_eff <= 1:
            sess_counts_local[r_i] += num_passes
            continue
        fwd_order = list(range(k_eff))
        orders = (fwd_order,) if num_passes == 1 else (fwd_order, list(reversed(fwd_order)))
        for order in orders:
            tok_item = build_and_tokenize_bgicl_session(
                tokenizer=tokenizer,
                inp=inp,
                perm_order=order,
            )
            pending_prompts.append(tok_item)
            pending_meta.append((r_i, k_eff))
            if len(pending_prompts) >= eval_batch_size:
                flush_batch()
    flush_batch()

    if world_size > 1 and dist.is_initialized():
        t_sc = torch.from_numpy(sel_scores_local).to(device)
        t_cnt = torch.from_numpy(sess_counts_local).to(device)
        dist.all_reduce(t_sc, op=dist.ReduceOp.SUM)
        dist.all_reduce(t_cnt, op=dist.ReduceOp.SUM)
        sel_scores_all = t_sc.cpu().numpy()
        sess_counts_all = t_cnt.cpu().numpy()
    else:
        sel_scores_all = sel_scores_local
        sess_counts_all = sess_counts_local

    checked_counts = sess_counts_all[np.array(all_target, dtype=np.int64)]
    if not np.all(checked_counts == num_passes):
        raise AssertionError(
            f"DDP eval coverage mismatch: expected count=={num_passes} for {len(all_target)} sessions, "
            f"got min={checked_counts.min()} max={checked_counts.max()}"
        )

    s_final = np.asarray(stage1_flat_logits, dtype=np.float32).copy()
    for i in all_target:
        ss, se = int(sel_indptr[i]), int(sel_indptr[i + 1])
        if (se - ss) >= 2:
            g_idx = sel_global[ss:se]
            seg = sel_scores_all[ss:se].astype(np.float64)
            centered = (seg - float(seg.mean())).astype(np.float32)
            s_final[g_idx] = s_final[g_idx] + alpha_val * centered

    return s_final, sel_scores_all, alpha_val
