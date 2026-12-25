"""Evaluation metrics for causal language models."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    device: str | torch.device | None = None,
) -> dict[str, float | int]:
    """Compute token-weighted cross-entropy loss and perplexity."""
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        for batch in dataloader:
            if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                raise ValueError("Each batch must contain (input_ids, targets)")
            input_ids, targets = (tensor.to(device, non_blocking=True) for tensor in batch)
            logits, _ = model(input_ids)
            if logits.shape[:-1] != targets.shape:
                raise ValueError("Model logits and targets have incompatible shapes")
            loss_sum = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
            if not torch.isfinite(loss_sum):
                raise FloatingPointError("Evaluation produced a non-finite loss")
            total_loss += loss_sum.item()
            total_tokens += targets.numel()
    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("Evaluation dataloader must contain at least one target token")
    mean_loss = total_loss / total_tokens
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError:
        perplexity = float("inf")
    return {"loss": mean_loss, "perplexity": perplexity, "tokens": total_tokens}
