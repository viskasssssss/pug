"""Decoder-only Transformer implementation for Pug."""

from __future__ import annotations

from collections.abc import Generator

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pug.config import ModelConfig


class RMSNorm(nn.Module):
    """Root-mean-square normalization with a learned scale."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        input_dtype = hidden_states.dtype
        normalized = hidden_states.float()
        normalized = normalized * torch.rsqrt(
            normalized.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.to(input_dtype) * self.weight


def rotate_half(hidden_states: Tensor) -> Tensor:
    first, second = hidden_states.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        frequencies = torch.outer(positions, inv_freq)
        angles = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)

    def forward(self, sequence_length: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        cosine = self.cosine[:sequence_length].to(dtype=dtype)[None, None, :, :]
        sine = self.sine[:sequence_length].to(dtype=dtype)[None, None, :, :]
        return cosine, sine

    @staticmethod
    def apply_rotary(hidden_states: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        return hidden_states * cosine + rotate_half(hidden_states) * sine


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        if self.head_dim % 2:
            raise ValueError("RoPE requires hidden_size / num_heads to be even")
        self.qkv_proj = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.output_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.attention_dropout = config.attention_dropout
        self.rotary_embedding = RotaryEmbedding(self.head_dim, config.max_seq_len)

    def forward(self, hidden_states: Tensor) -> Tensor:
        batch_size, sequence_length, hidden_size = hidden_states.shape
        qkv = self.qkv_proj(hidden_states).view(
            batch_size, sequence_length, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.unbind(dim=2)
        query, key, value = (
            tensor.transpose(1, 2) for tensor in (query, key, value)
        )
        cosine, sine = self.rotary_embedding(sequence_length, query.dtype)
        query = self.rotary_embedding.apply_rotary(query, cosine, sine)
        key = self.rotary_embedding.apply_rotary(key, cosine, sine)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, hidden_size
        )
        return self.output_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size)
        self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = hidden_states + self.attention(self.attention_norm(hidden_states))
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))


class PugModel(nn.Module):
    """A compact decoder-only causal language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        head_dim = config.hidden_size // config.num_heads
        if head_dim % 2:
            raise ValueError("RoPE requires hidden_size / num_heads to be even")
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embedding_dropout = nn.Dropout(config.embedding_dropout)
        self.layers = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.num_layers)
        )
        self.final_norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embeddings.weight
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        sequence_length = input_ids.shape[1]
        if sequence_length == 0:
            raise ValueError("input sequence must not be empty")
        if sequence_length > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {sequence_length} exceeds "
                f"max_seq_len {self.config.max_seq_len}"
            )
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("targets must have the same shape as input_ids")
        hidden_states = self.embedding_dropout(self.token_embeddings(input_ids))
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        logits = self.lm_head(self.final_norm(hidden_states))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
            )
        return logits, loss

    @staticmethod
    def _validate_generation_options(
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float,
        repetition_penalty: float,
    ) -> None:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must not be negative")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero or None")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in the range (0, 1]")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be greater than zero")

    @staticmethod
    def _sample_next_token(
        logits: Tensor,
        generated: Tensor,
        *,
        temperature: float,
        top_k: int | None,
        top_p: float,
        repetition_penalty: float,
        generator: torch.Generator | None,
    ) -> Tensor:
        logits = logits.float().clone()

        if repetition_penalty != 1.0:
            for batch_index in range(generated.shape[0]):
                token_ids = generated[batch_index].unique()
                token_logits = logits[batch_index, token_ids]
                logits[batch_index, token_ids] = torch.where(
                    token_logits < 0,
                    token_logits * repetition_penalty,
                    token_logits / repetition_penalty,
                )

        logits = logits / temperature

        if top_k is not None:
            count = min(top_k, logits.shape[-1])
            threshold = torch.topk(logits, count, dim=-1).values[..., -1, None]
            logits = logits.masked_fill(logits < threshold, float("-inf"))

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            sorted_remove = cumulative_probs - torch.softmax(
                sorted_logits, dim=-1
            ) >= top_p
            sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
            filtered_logits = torch.full_like(logits, float("-inf"))
            logits = filtered_logits.scatter(1, sorted_indices, sorted_logits)

        probabilities = torch.softmax(logits, dim=-1)
        return torch.multinomial(probabilities, num_samples=1, generator=generator)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 100,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Generate token IDs and return the prompt concatenated with new tokens."""
        self._validate_generation_options(
            max_new_tokens, temperature, top_k, top_p, repetition_penalty
        )
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a non-empty (batch, sequence) tensor")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("prompt length exceeds max_seq_len")
        if input_ids.device != next(self.parameters()).device:
            raise ValueError("input_ids and model must be on the same device")

        was_training = self.training
        self.eval()
        generated = input_ids.clone()
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        try:
            for _ in range(max_new_tokens):
                context = generated[:, -self.config.max_seq_len :]
                logits, _ = self(context)
                next_token = self._sample_next_token(
                    logits[:, -1, :],
                    generated,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    generator=generator,
                )
                if eos_token_id is not None:
                    eos_fill = torch.full_like(next_token, eos_token_id)
                    next_token = torch.where(finished[:, None], eos_fill, next_token)
                    finished |= next_token.squeeze(1).eq(eos_token_id)
                generated = torch.cat((generated, next_token), dim=1)
                if eos_token_id is not None and bool(finished.all()):
                    break
        finally:
            self.train(was_training)
        return generated

    @torch.inference_mode()
    def generate_stream(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 100,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Generator[Tensor, None, None]:
        """Yield each newly generated token as a (batch, 1) tensor."""
        self._validate_generation_options(
            max_new_tokens, temperature, top_k, top_p, repetition_penalty
        )
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a non-empty (batch, sequence) tensor")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("prompt length exceeds max_seq_len")
        if input_ids.device != next(self.parameters()).device:
            raise ValueError("input_ids and model must be on the same device")

        was_training = self.training
        self.eval()
        generated = input_ids.clone()
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        try:
            for _ in range(max_new_tokens):
                context = generated[:, -self.config.max_seq_len :]
                logits, _ = self(context)
                next_token = self._sample_next_token(
                    logits[:, -1, :],
                    generated,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    generator=generator,
                )
                if eos_token_id is not None:
                    next_token = torch.where(
                        finished[:, None], torch.full_like(next_token, eos_token_id), next_token
                    )
                    finished |= next_token.squeeze(1).eq(eos_token_id)
                generated = torch.cat((generated, next_token), dim=1)
                yield next_token
                if eos_token_id is not None and bool(finished.all()):
                    break
        finally:
            self.train(was_training)
