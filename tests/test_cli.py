from __future__ import annotations

import pytest

from pug.cli import main


def test_cli_requires_a_command() -> None:
    with pytest.raises(SystemExit) as error:
        main([])
    assert error.value.code == 2


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "train" in output
    assert "generate" in output
    assert "info" in output
    assert "split" in output
    assert "evaluate" in output
    assert "collect" in output
    assert "tokenizer-train" in output
    assert "prepare" in output


@pytest.mark.parametrize("command", ["train", "generate", "split", "evaluate", "collect", "tokenizer-train", "prepare", "info"])
def test_cli_subcommand_help(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main([command, "--help"])
    assert error.value.code == 0
    assert capsys.readouterr().out
