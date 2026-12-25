"""Model configuration and parameter-count estimation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    max_seq_len: int
    attention_dropout: float = 0.0
    embedding_dropout: float = 0.0
    tie_embeddings: bool = True
    normalization: str = "rmsnorm"
    activation: str = "swiglu"
    positional_encoding: str = "rope"

    def __post_init__(self) -> None:
        positive_fields = (
            "vocab_size",
            "hidden_size",
            "num_layers",
            "num_heads",
            "intermediate_size",
            "max_seq_len",
        )
        for field in positive_fields:
            if getattr(self, field) <= 0:
                raise ValueError(f"{field} must be greater than zero")

        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        for field in ("attention_dropout", "embedding_dropout"):
            value = getattr(self, field)
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{field} must be in the range [0.0, 1.0)")

        if self.normalization != "rmsnorm":
            raise ValueError("normalization must be 'rmsnorm'")
        if self.activation != "swiglu":
            raise ValueError("activation must be 'swiglu'")
        if self.positional_encoding != "rope":
            raise ValueError("positional_encoding must be 'rope'")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        """Load a model configuration from a YAML file."""
        with Path(path).open("r", encoding="utf-8") as file:
            data: Any = yaml.safe_load(file)

        if not isinstance(data, dict):
            raise ValueError("Configuration root must be a YAML mapping")

        model_data = data.get("model")
        if not isinstance(model_data, dict):
            raise ValueError("Configuration must contain a 'model' mapping")

        try:
            return cls(**model_data)
        except TypeError as error:
            raise ValueError(f"Invalid model configuration: {error}") from error

    @property
    def num_parameters(self) -> int:
        """Estimate parameters for Pug's planned decoder-only architecture.

        Assumes bias-free attention and SwiGLU projections, two RMSNorms per
        transformer block, one final RMSNorm, and optionally tied embeddings.
        """
        hidden = self.hidden_size
        attention = 4 * hidden * hidden
        mlp = 3 * hidden * self.intermediate_size
        block_norms = 2 * hidden

        embeddings = self.vocab_size * hidden
        if not self.tie_embeddings:
            embeddings += self.vocab_size * hidden

        transformer_blocks = self.num_layers * (
            attention + mlp + block_norms
        )
        final_norm = hidden

        return embeddings + transformer_blocks + final_norm
