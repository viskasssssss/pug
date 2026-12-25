import pytest
import torch

from pug import ModelConfig, PugModel
from pug.model import RMSNorm, RotaryEmbedding, SwiGLU


@pytest.fixture
def config() -> ModelConfig:
    return ModelConfig(
        name="test",
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        intermediate_size=96,
        max_seq_len=16,
    )


def test_model_output_shape_and_loss(config: ModelConfig) -> None:
    model = PugModel(config)
    input_ids = torch.randint(0, config.vocab_size, (2, 8))
    targets = torch.randint(0, config.vocab_size, (2, 8))
    logits, loss = model(input_ids, targets)
    assert logits.shape == (2, 8, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)


def test_model_supports_backward(config: ModelConfig) -> None:
    model = PugModel(config)
    input_ids = torch.randint(0, config.vocab_size, (2, 8))
    _, loss = model(input_ids, input_ids)
    assert loss is not None
    loss.backward()
    assert model.token_embeddings.weight.grad is not None
    assert torch.isfinite(model.token_embeddings.weight.grad).all()


def test_causal_attention_does_not_see_future_tokens(config: ModelConfig) -> None:
    model = PugModel(config).eval()
    first = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed = first.clone()
    changed[:, 4:] = torch.tensor([[20, 21]])
    with torch.no_grad():
        first_logits, _ = model(first)
        changed_logits, _ = model(changed)
    torch.testing.assert_close(first_logits[:, :4], changed_logits[:, :4])


def test_embeddings_are_tied_when_configured(config: ModelConfig) -> None:
    model = PugModel(config)
    assert model.lm_head.weight is model.token_embeddings.weight


def test_parameter_count_matches_configuration(config: ModelConfig) -> None:
    model = PugModel(config)
    assert sum(parameter.numel() for parameter in model.parameters()) == config.num_parameters


def test_model_rejects_sequences_longer_than_context(config: ModelConfig) -> None:
    model = PugModel(config)
    input_ids = torch.zeros((1, config.max_seq_len + 1), dtype=torch.long)
    with pytest.raises(ValueError, match="max_seq_len"):
        model(input_ids)


def test_model_rejects_mismatched_targets(config: ModelConfig) -> None:
    model = PugModel(config)
    with pytest.raises(ValueError, match="same shape"):
        model(torch.zeros((1, 8), dtype=torch.long), torch.zeros((1, 7), dtype=torch.long))


def test_rope_rejects_odd_head_dimension() -> None:
    with pytest.raises(ValueError, match="even"):
        RotaryEmbedding(head_dim=3, max_seq_len=8)


def test_swiglu_output_shape() -> None:
    assert SwiGLU(32, 96)(torch.randn(2, 5, 32)).shape == (2, 5, 32)


def test_rmsnorm_preserves_shape_and_dtype() -> None:
    hidden_states = torch.randn(2, 5, 32)
    output = RMSNorm(32)(hidden_states)
    assert output.shape == hidden_states.shape
    assert output.dtype == hidden_states.dtype
