from pathlib import Path

import pytest

from pug import ModelConfig


CONFIG_PATH = Path(__file__).parents[1] / "configs" / "pug_15m.yaml"


def test_load_default_config() -> None:
    config = ModelConfig.from_yaml(CONFIG_PATH)

    assert config.name == "pug-15m"
    assert config.vocab_size == 16_384
    assert config.hidden_size == 384
    assert config.num_layers == 4
    assert config.num_heads == 6
    assert config.max_seq_len == 1024


def test_parameter_count() -> None:
    config = ModelConfig.from_yaml(CONFIG_PATH)

    assert config.num_parameters == 15_732_096


def test_hidden_size_must_be_divisible_by_num_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(
            name="invalid",
            vocab_size=128,
            hidden_size=10,
            num_layers=1,
            num_heads=3,
            intermediate_size=32,
            max_seq_len=16,
        )


def test_dropout_must_be_in_valid_range() -> None:
    with pytest.raises(ValueError, match="attention_dropout"):
        ModelConfig(
            name="invalid",
            vocab_size=128,
            hidden_size=12,
            num_layers=1,
            num_heads=3,
            intermediate_size=32,
            max_seq_len=16,
            attention_dropout=1.0,
        )
