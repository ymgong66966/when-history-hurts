"""Official Qwen3-Reranker yes/no template, intact-frozen-`lm_head` LoRA injector, and listwise+pairwise rerank loss."""
from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# Official Qwen3-Reranker yes/no instruction chat template (Requirement #3)
QWEN3_RERANKER_SYSTEM_PREFIX = (
    "<|im_start|>system\n"
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
QWEN3_RERANKER_ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_ECOMMERCE_INSTRUCT = (
    "Given an e-commerce search query, retrieve relevant products that satisfy the user's search intent"
)

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class Qwen3YesNoTemplateTokenizer:
    """Left-padded pure-text tokenizer for Qwen3-Reranker (`score = logit('yes') - logit('no')`)."""

    def __init__(
        self,
        tokenizer: Any,
        max_body_tokens: int = 128,
        instruction: str = DEFAULT_ECOMMERCE_INSTRUCT,
    ) -> None:
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.pad_id = int(self.tokenizer.pad_token_id)
        self.max_body_tokens = int(max_body_tokens)
        self.instruction = instruction

        self.pos_id = int(self.tokenizer.convert_tokens_to_ids("yes"))
        self.neg_id = int(self.tokenizer.convert_tokens_to_ids("no"))
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if self.pos_id < 0 or self.neg_id < 0 or self.pos_id == self.neg_id:
            raise ValueError(f"Invalid yes/no token IDs: yes={self.pos_id}, no={self.neg_id}")
        if unk_id is not None and (self.pos_id == unk_id or self.neg_id == unk_id):
            raise ValueError(f"yes/no mapped to unk_token_id={unk_id}")

        self.prefix_ids = list(self.tokenizer.encode(QWEN3_RERANKER_SYSTEM_PREFIX, add_special_tokens=False))
        self.suffix_ids = list(self.tokenizer.encode(QWEN3_RERANKER_ASSISTANT_SUFFIX, add_special_tokens=False))

    def format_body(self, query: str, doc: str) -> str:
        q = (query if query else "商品").strip()
        d = (doc if doc else "商品").strip()[:260]
        return f"<Instruct>: {self.instruction}\n<Query>: {q}\n<Document>: {d}"

    def encode_pairs_unpadded(self, pairs: list[tuple[str, str]]) -> list[list[int]]:
        bodies = [self.format_body(q, d) for q, d in pairs]
        enc = self.tokenizer(
            bodies,
            padding=False,
            truncation=True,
            max_length=self.max_body_tokens,
            add_special_tokens=False,
            return_attention_mask=False,
        )
        p_ids, s_ids = self.prefix_ids, self.suffix_ids
        return [p_ids + list(b_ids) + s_ids for b_ids in enc["input_ids"]]

    def pad_token_lists(
        self,
        seqs: list[list[int]],
        device: torch.device,
        pad_multiple: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = len(seqs)
        raw_max = max(len(s) for s in seqs) if bsz > 0 else 1
        max_len = ((raw_max + pad_multiple - 1) // pad_multiple) * pad_multiple
        inp = torch.full((bsz, max_len), self.pad_id, dtype=torch.long)
        am = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            L = len(s)
            inp[i, max_len - L :] = torch.tensor(s, dtype=torch.long)
            am[i, max_len - L :] = 1
        return inp.to(device, non_blocking=True), am.to(device, non_blocking=True)


class LoRALinear(nn.Module):
    """Zero-initialized low-rank adapter around a frozen `nn.Linear` (`lora_B == 0` -> exact zero-shot step-0 parity)."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base_linear)}")
        if r < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r}")
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.lora_dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        dev = base_linear.weight.device
        # Keep trainable LoRA weights in fp32 for crisp AdamW updates while casting to activation dtype in forward
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        x_d = self.lora_dropout(x)
        a_cast = self.lora_A.to(dtype=x_d.dtype)
        b_cast = self.lora_B.to(dtype=x_d.dtype)
        delta = F.linear(F.linear(x_d, a_cast), b_cast) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype)


def assert_intact_frozen_lm_head(model: nn.Module, min_vocab_id: int) -> None:
    """Verifies `lm_head` is kept completely intact (`nn.Linear`, not discarded, not replaced, not LoRA-wrapped)."""
    raw = model.module if hasattr(model, "module") else model
    if not hasattr(raw, "lm_head") or type(raw.lm_head) is not nn.Linear:
        raise AssertionError(
            f"FATAL: `lm_head` must remain an intact `nn.Linear` (not discarded or wrapped)! "
            f"Got {type(getattr(raw, 'lm_head', None))}"
        )
    if int(raw.lm_head.out_features) <= int(min_vocab_id):
        raise AssertionError(f"FATAL: `lm_head.out_features` ({raw.lm_head.out_features}) <= {min_vocab_id}")
    if raw.lm_head.weight.requires_grad:
        raise AssertionError("FATAL: `lm_head.weight` must stay frozen to preserve yes/no scoring calibration!")


def inject_lora_adapters(
    model: nn.Module,
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    target_suffixes: tuple[str, ...] = DEFAULT_LORA_TARGETS,
) -> dict[str, Any]:
    """Freezes all base weights (including `lm_head`) and wraps matching decoder `nn.Linear` layers in `LoRALinear`."""
    for p in model.parameters():
        p.requires_grad_(False)

    replaced: list[str] = []
    for parent_name, parent_mod in list(model.named_modules()):
        for child_name, child_mod in list(parent_mod.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if child_name == "lm_head" or full_name == "lm_head":
                continue
            if isinstance(child_mod, nn.Linear) and child_name in target_suffixes:
                setattr(parent_mod, child_name, LoRALinear(child_mod, r=r, alpha=alpha, dropout=dropout))
                replaced.append(full_name)

    if not replaced:
        raise RuntimeError(f"No nn.Linear modules matched target_suffixes={target_suffixes}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "r": r,
        "alpha": alpha,
        "dropout": dropout,
        "target_suffixes": list(target_suffixes),
        "n_lora_modules": len(replaced),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
    }


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    raw = model.module if hasattr(model, "module") else model
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.named_parameters():
        if "lora_A" in k or "lora_B" in k:
            out[k] = v.detach().cpu().clone()
    if not out:
        raise RuntimeError("No LoRA parameters found in model when extracting state_dict")
    return out


def load_lora_state_dict(model: nn.Module, lora_state: dict[str, torch.Tensor]) -> None:
    raw = model.module if hasattr(model, "module") else model
    param_map = dict(raw.named_parameters())
    loaded = 0
    with torch.no_grad():
        for k, v in lora_state.items():
            if k not in param_map:
                raise KeyError(f"Unexpected LoRA key {k!r} not in model")
            param_map[k].copy_(v.to(device=param_map[k].device, dtype=param_map[k].dtype))
            loaded += 1
    expected = sum(1 for k in param_map if ("lora_A" in k or "lora_B" in k))
    if loaded != expected:
        raise RuntimeError(f"Loaded {loaded} LoRA tensors, expected {expected}")


def load_qwen3_reranker_for_domain_ft(
    model_dir: str | Path,
    device: torch.device,
    lora_r: int = 32,
    lora_alpha: float = 64.0,
    lora_dropout: float = 0.05,
    max_body_tokens: int = 128,
) -> tuple[nn.Module, Qwen3YesNoTemplateTokenizer, dict[str, Any]]:
    """Loads `Qwen3-Reranker` with `use_kernels=False` (Requirement #7), intact `lm_head`, and LoRA adapters."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), padding_side="left")
    helper = Qwen3YesNoTemplateTokenizer(tokenizer=tok, max_body_tokens=max_body_tokens)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    # CRITICAL Requirement #7: use_kernels=False
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        use_kernels=False,
    )
    model.config.use_cache = False
    model = model.to(device)
    lora_info = inject_lora_adapters(
        model,
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout,
    )
    assert_intact_frozen_lm_head(model, max(helper.pos_id, helper.neg_id))
    return model, helper, lora_info


def supports_logits_to_keep(model: nn.Module) -> bool:
    raw = model.module if hasattr(model, "module") else model
    try:
        return "logits_to_keep" in inspect.signature(raw.forward).parameters
    except (TypeError, ValueError):
        return False


def forward_yes_no_scores(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pos_id: int,
    neg_id: int,
    use_logits_to_keep: bool = True,
) -> torch.Tensor:
    """Computes `score = logit('yes') - logit('no')` (`[B]` float32) at the final assistant token."""
    kw: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
    }
    if use_logits_to_keep:
        kw["logits_to_keep"] = 1
    amp_enabled = input_ids.device.type == "cuda"
    with torch.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        out = model(**kw)
    last_logits = out.logits[:, -1, :].float()
    return last_logits[:, pos_id] - last_logits[:, neg_id]


def compute_session_rerank_loss(
    group_scores: torch.Tensor,
    is_purchase: torch.Tensor,
    tau: float = 2.0,
    listwise_weight: float = 0.70,
    pairwise_weight: float = 0.30,
    purchase_session_weight: float = 1.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """In-session temperature-calibrated listwise InfoNCE + pairwise Bradley-Terry loss on `s = logit('yes') - logit('no')`.

    `group_scores`: `[B_sess, 1 + K]` where index `0` is the positive item and `1..K` are same-session hard negatives.
    """
    if group_scores.ndim != 2 or group_scores.shape[1] < 2:
        raise ValueError(f"Expected [B_sess, 1+K] with K>=1, got {tuple(group_scores.shape)}")
    scaled = group_scores / float(tau)
    targets = torch.zeros(group_scores.shape[0], dtype=torch.long, device=group_scores.device)
    loss_list = F.cross_entropy(scaled, targets, reduction="none")

    pos_s = scaled[:, :1]
    neg_s = scaled[:, 1:]
    margins = pos_s - neg_s
    loss_pair = F.softplus(-margins).mean(dim=1)

    per_sess = float(listwise_weight) * loss_list + float(pairwise_weight) * loss_pair
    sess_w = torch.where(is_purchase > 0, float(purchase_session_weight), 1.0)
    loss = (per_sess * sess_w).sum() / sess_w.sum().clamp_min(1e-6)

    with torch.no_grad():
        acc_top1 = float((group_scores[:, 0] > group_scores[:, 1:].max(dim=1).values).float().mean().item())
        pair_acc = float((group_scores[:, :1] > group_scores[:, 1:]).float().mean().item())
        mean_margin = float((group_scores[:, :1] - group_scores[:, 1:]).mean().item())

    return loss, {
        "loss": float(loss.detach().item()),
        "top1_acc": acc_top1,
        "pair_acc": pair_acc,
        "mean_margin": mean_margin,
    }
