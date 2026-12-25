from pathlib import Path

import pytest

from pug.tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    FIM_MIDDLE_TOKEN,
    FIM_PREFIX_TOKEN,
    FIM_SUFFIX_TOKEN,
    PAD_TOKEN,
    PugTokenizer,
    SPECIAL_TOKENS,
    UNK_TOKEN,
)


SAMPLES = [
    "int main() { return 0; }",
    "fn main() { println!(\"hello\"); }",
    "def main():\n    print(\"hello\")",
    "template <typename T> class Vector { T value; };",
]


@pytest.fixture()
def tokenizer() -> PugTokenizer:
    return PugTokenizer.train_from_iterator(
        SAMPLES,
        vocab_size=300,
        min_frequency=1,
        show_progress=False,
    )


def test_encode_decode_round_trip(tokenizer: PugTokenizer) -> None:
    source = "fn main() {\n    println!(\"hello, мир\");\n}"
    assert tokenizer.decode(tokenizer.encode(source)) == source


def test_special_tokens_are_in_vocabulary(tokenizer: PugTokenizer) -> None:
    for token in SPECIAL_TOKENS:
        assert tokenizer.token_to_id(token) is not None

    assert tokenizer.pad_token_id == tokenizer.token_to_id(PAD_TOKEN)
    assert tokenizer.unk_token_id == tokenizer.token_to_id(UNK_TOKEN)
    assert tokenizer.bos_token_id == tokenizer.token_to_id(BOS_TOKEN)
    assert tokenizer.eos_token_id == tokenizer.token_to_id(EOS_TOKEN)


def test_fim_tokens_are_available(tokenizer: PugTokenizer) -> None:
    assert tokenizer.token_to_id(FIM_PREFIX_TOKEN) is not None
    assert tokenizer.token_to_id(FIM_MIDDLE_TOKEN) is not None
    assert tokenizer.token_to_id(FIM_SUFFIX_TOKEN) is not None


def test_save_and_load(tokenizer: PugTokenizer, tmp_path: Path) -> None:
    path = tmp_path / "nested" / "tokenizer.json"
    tokenizer.save(path)

    loaded = PugTokenizer.from_file(path)
    source = "struct Point { x: i32, y: i32 }"
    assert loaded.decode(loaded.encode(source)) == source
    assert loaded.vocab_size == tokenizer.vocab_size


def test_invalid_vocab_size() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        PugTokenizer.train_from_iterator(
            SAMPLES,
            vocab_size=len(SPECIAL_TOKENS),
            show_progress=False,
        )


def test_invalid_min_frequency() -> None:
    with pytest.raises(ValueError, match="min_frequency"):
        PugTokenizer.train_from_iterator(
            SAMPLES,
            min_frequency=0,
            show_progress=False,
        )


def test_training_requires_unknown_special_token() -> None:
    with pytest.raises(ValueError, match="unknown token"):
        PugTokenizer.train_from_iterator(
            SAMPLES, vocab_size=300, special_tokens=(PAD_TOKEN,),
            show_progress=False,
        )


def test_training_rejects_duplicate_special_tokens() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        PugTokenizer.train_from_iterator(
            SAMPLES, vocab_size=300, special_tokens=(UNK_TOKEN, UNK_TOKEN),
            show_progress=False,
        )
