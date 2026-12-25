from pathlib import Path

import pytest
import torch

from pug.data import (
    TokenBlockDataset,
    build_token_dataset,
    iter_code_files,
    iter_code_texts,
    iter_unique_code_files,
)

def test_iter_unique_code_files_deduplicates_by_content(tmp_path: Path) -> None:
    first = tmp_path / "first.cpp"
    duplicate = tmp_path / "copy.cpp"
    different = tmp_path / "different.rs"
    first.write_text("int main() {}", encoding="utf-8")
    duplicate.write_text("int main() {}", encoding="utf-8")
    different.write_text("fn main() {}", encoding="utf-8")

    unique = list(iter_unique_code_files([first, duplicate, different]))

    assert unique == [first, different]

from pug.tokenizer import PugTokenizer


@pytest.fixture()
def tokenizer() -> PugTokenizer:
    return PugTokenizer.train_from_iterator(
        [
            "int main() { return 0; }",
            "fn main() { println!(\"hello\"); }",
            "def main():\n    print(\"hello\")",
        ],
        vocab_size=300,
        min_frequency=1,
        show_progress=False,
    )


def test_iter_code_files_filters_extensions_and_directories(tmp_path: Path) -> None:
    (tmp_path / "main.cpp").write_text("int main() {}", encoding="utf-8")
    (tmp_path / "script.py").write_text("print('hi')", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not source", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "ignored.cpp").write_text("ignored", encoding="utf-8")
    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "ignored.rs").write_text("ignored", encoding="utf-8")

    paths = list(iter_code_files(tmp_path))

    assert [path.name for path in paths] == ["main.cpp", "script.py"]


def test_iter_code_texts_skips_binary_and_invalid_utf8(tmp_path: Path) -> None:
    valid = tmp_path / "valid.rs"
    binary = tmp_path / "binary.cpp"
    invalid = tmp_path / "invalid.py"
    valid.write_text("fn main() {}", encoding="utf-8")
    binary.write_bytes(b"abc\x00def")
    invalid.write_bytes(b"\xff\xfe")

    texts = list(iter_code_texts([valid, binary, invalid]))

    assert texts == ["fn main() {}"]


def test_build_dataset_produces_shifted_blocks(
    tokenizer: PugTokenizer,
    tmp_path: Path,
) -> None:
    source = tmp_path / "main.cpp"
    source.write_text("int main() { return 0; }", encoding="utf-8")
    output = tmp_path / "data" / "train.bin"

    dataset = build_token_dataset(
        [source],
        tokenizer,
        output,
        sequence_length=4,
    )

    assert output.is_file()
    assert isinstance(dataset, TokenBlockDataset)
    assert len(dataset) == (dataset.token_count - 1) // 4

    inputs, targets = dataset[0]
    assert inputs.shape == (4,)
    assert targets.shape == (4,)
    assert inputs.dtype == torch.long
    assert targets.dtype == torch.long
    assert torch.equal(inputs[1:], targets[:-1])


def test_dataset_indexing_and_bounds(
    tokenizer: PugTokenizer,
    tmp_path: Path,
) -> None:
    source = tmp_path / "main.rs"
    source.write_text("fn main() { println!(\"hello\"); }", encoding="utf-8")
    dataset = build_token_dataset(
        [source],
        tokenizer,
        tmp_path / "tokens.bin",
        sequence_length=3,
    )

    assert torch.equal(dataset[-1][0], dataset[len(dataset) - 1][0])
    with pytest.raises(IndexError):
        _ = dataset[len(dataset)]


def test_empty_dataset_is_valid(tmp_path: Path) -> None:
    token_file = tmp_path / "empty.bin"
    token_file.write_bytes(b"")
    dataset = TokenBlockDataset(token_file, sequence_length=8)

    assert len(dataset) == 0


def test_invalid_sequence_length(tmp_path: Path) -> None:
    token_file = tmp_path / "tokens.bin"
    token_file.write_bytes(b"")
    with pytest.raises(ValueError, match="sequence_length"):
        TokenBlockDataset(token_file, sequence_length=0)
