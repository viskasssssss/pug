"""Training and checkpoint utilities for Pug."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from pug.training_config import TrainingConfig


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear-warmup, cosine-decay learning-rate schedule."""
    if total_steps <= 0:
        raise ValueError("total_steps must be greater than zero")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must not be negative")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in the range [0, 1]")

    def schedule(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


class Trainer:
    """Owns the optimizer, scheduler, training loop, and checkpoints."""

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        config: TrainingConfig,
        *,
        validation_dataloader: DataLoader | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if len(train_dataloader) == 0:
            raise ValueError("train_dataloader must contain at least one batch")

        self.config = config
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if config.mixed_precision == "fp16" and self.device.type != "cuda":
            raise ValueError("fp16 mixed precision requires a CUDA device")
        if config.mixed_precision == "bf16":
            supported = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            if self.device.type == "cpu":
                supported = True
            if not supported:
                raise ValueError(f"bf16 mixed precision is not supported on {self.device}")

        self.model = model.to(self.device)
        self.train_dataloader = train_dataloader
        self.validation_dataloader = validation_dataloader
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.adam_epsilon,
            weight_decay=config.weight_decay,
        )
        steps_per_epoch = math.ceil(
            len(train_dataloader) / config.gradient_accumulation_steps
        )
        self.total_steps = steps_per_epoch * config.epochs
        warmup_steps = min(config.warmup_steps, max(0, self.total_steps - 1))
        self.scheduler = build_scheduler(
            self.optimizer,
            warmup_steps=warmup_steps,
            total_steps=self.total_steps,
            min_lr_ratio=config.min_learning_rate / config.learning_rate,
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=config.mixed_precision == "fp16" and self.device.type == "cuda",
        )
        self.writer = (
            SummaryWriter(log_dir=config.log_dir) if config.log_dir is not None else None
        )
        self.epoch = 0
        self.global_step = 0
        self.best_validation_loss = float("inf")

    def _autocast(self):
        if self.config.mixed_precision == "none":
            return torch.autocast(device_type=self.device.type, enabled=False)
        dtype = (
            torch.bfloat16
            if self.config.mixed_precision == "bf16"
            else torch.float16
        )
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def _move_batch(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("Each batch must contain (input_ids, targets)")
        input_ids, targets = batch
        return (
            input_ids.to(self.device, non_blocking=True),
            targets.to(self.device, non_blocking=True),
        )

    def train_epoch(self) -> float:
        self.model.train()
        batch_count = len(self.train_dataloader)
        accumulation = self.config.gradient_accumulation_steps
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0

        for batch_index, batch in enumerate(self.train_dataloader):
            input_ids, targets = self._move_batch(batch)
            group_start = (batch_index // accumulation) * accumulation
            group_size = min(accumulation, batch_count - group_start)

            with self._autocast():
                _, loss = self.model(input_ids, targets)
            if loss is None:
                raise RuntimeError("Model did not return a loss for supplied targets")
            if not torch.isfinite(loss):
                self.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(f"Non-finite training loss: {loss.item()}")

            loss_value = loss.detach().float().item()
            total_loss += loss_value
            self.scaler.scale(loss / group_size).backward()

            update_step = (
                (batch_index + 1) % accumulation == 0
                or batch_index + 1 == batch_count
            )
            if not update_step:
                continue

            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_gradient_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1

            if self.writer is not None:
                self.writer.add_scalar(
                    "train/learning_rate",
                    self.optimizer.param_groups[0]["lr"],
                    self.global_step,
                )
                if self.global_step % self.config.log_interval == 0:
                    self.writer.add_scalar(
                        "train/step_loss", loss_value, self.global_step
                    )
            if self.config.checkpoint_interval_steps and (
                self.global_step % self.config.checkpoint_interval_steps == 0
            ):
                self.save_checkpoint(
                    Path(self.config.checkpoint_dir) / f"step-{self.global_step}.pt"
                )

        return total_loss / batch_count

    @torch.no_grad()
    def evaluate(self) -> float:
        if self.validation_dataloader is None:
            raise ValueError("No validation_dataloader was provided")
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        try:
            for batch in self.validation_dataloader:
                input_ids, targets = self._move_batch(batch)
                with self._autocast():
                    logits, _ = self.model(input_ids)
                if logits.shape[:-1] != targets.shape:
                    raise ValueError("Model logits and targets have incompatible shapes")
                loss_sum = torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    reduction="sum",
                )
                if not torch.isfinite(loss_sum):
                    raise FloatingPointError(f"Non-finite validation loss: {loss_sum.item()}")
                total_loss += loss_sum.item()
                total_tokens += targets.numel()
        finally:
            self.model.train(was_training)
        if total_tokens == 0:
            raise ValueError("validation_dataloader must contain at least one target token")
        return total_loss / total_tokens

    def train(self) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        try:
            for epoch_index in range(self.epoch, self.config.epochs):
                train_loss = self.train_epoch()
                self.epoch = epoch_index + 1
                metrics = {"epoch": float(self.epoch), "train_loss": train_loss}

                if self.validation_dataloader is not None:
                    validation_loss = self.evaluate()
                    metrics["validation_loss"] = validation_loss
                    if self.writer is not None:
                        self.writer.add_scalar(
                            "validation/loss", validation_loss, self.global_step
                        )
                    if validation_loss < self.best_validation_loss:
                        self.best_validation_loss = validation_loss
                        self.save_checkpoint(checkpoint_dir / "best.pt")

                if self.writer is not None:
                    self.writer.add_scalar("train/loss", train_loss, self.global_step)
                history.append(metrics)
                self.save_checkpoint(checkpoint_dir / "latest.pt")
        finally:
            if self.writer is not None:
                self.writer.flush()
                self.writer.close()
                self.writer = None
        return history

    def save_checkpoint(self, path: str | Path) -> None:
        """Atomically save all state required to resume at an epoch boundary."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_validation_loss": self.best_validation_loss,
            "torch_rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()

        temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        try:
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, checkpoint_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore model, optimizer, scheduler, scaler, counters, and RNG state."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.scaler.load_state_dict(checkpoint.get("scaler", {}))
        self.epoch = int(checkpoint["epoch"])
        self.global_step = int(checkpoint["global_step"])
        self.best_validation_loss = float(
            checkpoint.get("best_validation_loss", float("inf"))
        )
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
