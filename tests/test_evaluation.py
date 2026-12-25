import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pug import ModelConfig, PugModel
from pug.evaluation import evaluate_model


def make_model() -> PugModel:
    return PugModel(ModelConfig(
        name="evaluation-test", vocab_size=16, hidden_size=16,
        num_layers=1, num_heads=2, intermediate_size=32, max_seq_len=8,
    ))


def test_evaluation_returns_token_weighted_metrics() -> None:
    model = make_model()
    inputs = torch.randint(0, 16, (5, 8))
    targets = torch.randint(0, 16, (5, 8))
    metrics = evaluate_model(model, DataLoader(TensorDataset(inputs, targets), batch_size=2), device="cpu")
    assert metrics["tokens"] == 40
    assert metrics["loss"] > 0
    assert metrics["perplexity"] == pytest.approx(math.exp(metrics["loss"]))


def test_evaluation_restores_training_mode() -> None:
    model = make_model()
    model.train()
    data = torch.randint(0, 16, (2, 8))
    evaluate_model(model, DataLoader(TensorDataset(data, data)), device="cpu")
    assert model.training


def test_evaluation_rejects_empty_dataloader() -> None:
    model = make_model()
    empty = DataLoader(TensorDataset(torch.empty((0, 8), dtype=torch.long), torch.empty((0, 8), dtype=torch.long)))
    with pytest.raises(ValueError, match="at least one"):
        evaluate_model(model, empty, device="cpu")
