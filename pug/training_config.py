"""Training configuration and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    epochs: int = 1
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    adam_epsilon: float = 1e-8
    warmup_steps: int = 100
    gradient_accumulation_steps: int = 1
    max_gradient_norm: float = 1.0
    mixed_precision: str = "none"
    log_interval: int = 10
    checkpoint_interval_steps: int = 0
    checkpoint_dir: str = "checkpoints"
    log_dir: str | None = "runs/pug"

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be greater than zero")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero")
        if not 0 <= self.min_learning_rate <= self.learning_rate:
            raise ValueError("min_learning_rate must be between zero and learning_rate")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must not be negative")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("Adam betas must be in the range [0, 1)")
        if self.adam_epsilon <= 0:
            raise ValueError("adam_epsilon must be greater than zero")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must not be negative")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be greater than zero")
        if self.max_gradient_norm <= 0:
            raise ValueError("max_gradient_norm must be greater than zero")
        if self.mixed_precision not in {"none", "bf16", "fp16"}:
            raise ValueError("mixed_precision must be 'none', 'bf16', or 'fp16'")
        if self.log_interval <= 0:
            raise ValueError("log_interval must be greater than zero")
        if self.checkpoint_interval_steps < 0:
            raise ValueError("checkpoint_interval_steps must not be negative")

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        """Load training settings from a YAML file."""
        with Path(path).open("r", encoding="utf-8") as file:
            data: Any = yaml.safe_load(file)
        if not isinstance(data, dict):
            raise ValueError("Training configuration root must be a YAML mapping")
        training_data = data.get("training")
        if not isinstance(training_data, dict):
            raise ValueError("Configuration must contain a 'training' mapping")
        try:
            return cls(**training_data)
        except TypeError as error:
            raise ValueError(f"Invalid training configuration: {error}") from error
