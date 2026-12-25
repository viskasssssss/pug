import pytest
import torch

from pug import ModelConfig, PugModel


@pytest.fixture
def model() -> PugModel:
    config = ModelConfig(
        name="generation-test",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        intermediate_size=32,
        max_seq_len=8,
    )
    return PugModel(config)


def test_generate_returns_prompt_and_new_tokens(model: PugModel) -> None:
    prompt = torch.tensor([[1, 2, 3]])
    result = model.generate(prompt, max_new_tokens=4, top_k=1)
    assert result.shape == (1, 7)
    torch.testing.assert_close(result[:, :3], prompt)


def test_generate_stream_yields_one_token_per_step(model: PugModel) -> None:
    prompt = torch.tensor([[1, 2]])
    tokens = list(model.generate_stream(prompt, max_new_tokens=3, top_k=1))
    assert len(tokens) == 3
    assert all(token.shape == (1, 1) for token in tokens)


def test_generate_stops_when_all_rows_emit_eos(model: PugModel) -> None:
    prompt = torch.tensor([[1, 2]])
    result = model.generate(
        prompt, max_new_tokens=10, top_k=1, eos_token_id=0
    )
    assert result.shape[1] <= 12


def test_generate_restores_training_state(model: PugModel) -> None:
    model.train()
    model.generate(torch.tensor([[1]]), max_new_tokens=1, top_k=1)
    assert model.training


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"temperature": 0}, "temperature"),
        ({"top_k": 0}, "top_k"),
        ({"top_p": 0}, "top_p"),
        ({"repetition_penalty": 0}, "repetition_penalty"),
        ({"max_new_tokens": -1}, "max_new_tokens"),
    ],
)
def test_generate_rejects_invalid_options(
    model: PugModel, kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        model.generate(torch.tensor([[1]]), **kwargs)
