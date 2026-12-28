"""Training loop for ZAM / TEM.

Loss: negative-sampling log-sigmoid loss over the positive item (index
0 of each sample's item axis) and `num_negatives` uniformly-sampled
negatives, following the AEM/ZAM-family training objective:

    L = -log sigmoid(score_pos) - sum_j log sigmoid(-score_neg_j)

Optimizer: Adam. This loss/optimizer pairing is a *possible*, not
confirmed, match to the original ProdSearch training setup -- this
worker has no verified copy of the upstream source to diff against
(see README.md's vendor-vs-rewrite note). It is the standard choice in
both the ZAM and TEM papers' description of negative-sampling training
and is what ARMS.md freezes for this reproduction; flag this row if a
reviewer later confirms the exact upstream formula differs.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .data import JDsearchTorchDataset
from .model import build_model
from whh import config as whh_config


@dataclass
class TrainConfig:
    model_name: str  # "zam" or "tem"
    embedding_size: int = 128
    batch_size: int = 64
    lr: float = 5e-4
    epochs: int = 1
    max_steps: int | None = None  # for --smoke
    checkpoint_dir: Path | None = None  # if set, save model+metrics after each epoch
    checkpoint_artifact_prefix: str | None = None  # if set (needs checkpoint_dir too), upload there too


def _save_checkpoint(model, config: TrainConfig, epoch: int, step: int, loss: float | None, log_prefix: str) -> None:
    """Saves model.state_dict() + a small metrics json locally, and
    uploads both to `checkpoint_artifact_prefix` if set -- so a crash mid-run
    (or a run RL wants to inspect early) doesn't lose every epoch before
    it, and so progress is visible from outside the pod without exec'ing
    in. Best-effort: a checkpoint failure is logged, not fatal to
    training (losing one epoch's checkpoint is not worth killing the run
    over).
    """
    if config.checkpoint_dir is None:
        return
    try:
        config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = config.checkpoint_dir / f"{config.model_name}_epoch{epoch}.pt"
        torch.save(model.state_dict(), ckpt_path)
        metrics_path = config.checkpoint_dir / f"{config.model_name}_epoch{epoch}_metrics.json"
        metrics_path.write_text(json.dumps({"epoch": epoch, "step": step, "loss": loss}))
        print(f"{log_prefix}checkpoint saved: {ckpt_path}", flush=True)
        if config.checkpoint_artifact_prefix:
            prefix = config.checkpoint_artifact_prefix.rstrip("/")
            for local_path in (ckpt_path, metrics_path):
                if whh_config.try_publish_artifact(local_path, f"{prefix}/{local_path.name}"):
                    print(f"{log_prefix}checkpoint published: {prefix}/{local_path.name}", flush=True)
                else:
                    print(f"{log_prefix}checkpoint publish failed for {local_path.name}", flush=True)
    except Exception as e:  # noqa: BLE001 -- best-effort, never fatal to training
        print(f"{log_prefix}checkpoint save/upload failed (continuing training): {e}", flush=True)


def nce_loss(scores: torch.Tensor) -> torch.Tensor:
    """scores: [B, 1 + num_negatives], column 0 is the positive item."""
    pos = scores[:, 0]
    neg = scores[:, 1:]
    loss = -torch.log(torch.sigmoid(pos) + 1e-10).mean()
    loss = loss - torch.log(torch.sigmoid(-neg) + 1e-10).mean()
    return loss


def train(
    dataset: JDsearchTorchDataset,
    vocab_size: int,
    config: TrainConfig,
    pretrained_term_emb: torch.Tensor | None = None,
    device: str | None = None,
    log_every: int = 200,
    log_prefix: str = "",
) -> dict:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(config.model_name, vocab_size, config.embedding_size, pretrained_term_emb)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)

    n_samples = len(dataset)
    steps_per_epoch = (n_samples + config.batch_size - 1) // config.batch_size  # ceil, matches drop_last=False
    total_steps = (
        config.max_steps
        if config.max_steps is not None
        else steps_per_epoch * config.epochs
    )
    shuffle_rng = np.random.default_rng(0)

    print(
        f"{log_prefix}train start: device={device} total_steps={total_steps} "
        f"steps_per_epoch={steps_per_epoch} batch_size={config.batch_size}",
        flush=True,
    )
    model.train()
    start = time.time()
    last_log_time = start
    last_log_step = 0
    step = 0
    losses = []
    for epoch in range(config.epochs):
        order = shuffle_rng.permutation(n_samples)
        for batch_start in range(0, n_samples, config.batch_size):
            batch_indices = order[batch_start : batch_start + config.batch_size]
            # get_batch does the whole batch's lookups/padding/negative-
            # sampling in one vectorized numpy pass (no per-sample dict
            # lookups or torch.tensor(nested_list) calls) -- see
            # data.JDsearchTorchDataset.get_batch's docstring.
            batch = dataset.get_batch(batch_indices)
            batch = {k: v.to(device) for k, v in batch.items()}
            scores = model(batch)
            loss = nce_loss(scores)

            opt.zero_grad()
            loss.backward()
            opt.step()

            losses.append(loss.item())
            step += 1

            if step % log_every == 0 or step == total_steps:
                now = time.time()
                interval = now - last_log_time
                steps_done = step - last_log_step
                it_s = steps_done / interval if interval > 0 else float("inf")
                remaining = max(total_steps - step, 0)
                eta_sec = remaining / it_s if it_s > 0 else float("inf")
                print(
                    f"{log_prefix}step {step}/{total_steps} "
                    f"it/s={it_s:.2f} loss={loss.item():.4f} "
                    f"eta={eta_sec/60:.1f}min",
                    flush=True,
                )
                last_log_time = now
                last_log_step = step

            if config.max_steps is not None and step >= config.max_steps:
                break
        _save_checkpoint(model, config, epoch=epoch, step=step, loss=losses[-1] if losses else None, log_prefix=log_prefix)
        if config.max_steps is not None and step >= config.max_steps:
            break
    elapsed = time.time() - start

    return {
        "model": model,
        "device": device,
        "steps": step,
        "elapsed_sec": elapsed,
        "sec_per_step": elapsed / max(step, 1),
        "final_loss": losses[-1] if losses else None,
        "mean_loss": sum(losses) / len(losses) if losses else None,
    }
