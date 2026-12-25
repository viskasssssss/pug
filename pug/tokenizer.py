"""Byte-level BPE tokenizer used by Pug."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


PAD_TOKEN = "<|pad|>"
UNK_TOKEN = "<|unk|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
FIM_PREFIX_TOKEN = "<|fim_prefix|>"
FIM_MIDDLE_TOKEN = "<|fim_middle|>"
FIM_SUFFIX_TOKEN = "<|fim_suffix|>"

SPECIAL_TOKENS = (
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    FIM_PREFIX_TOKEN,
    FIM_MIDDLE_TOKEN,
    FIM_SUFFIX_TOKEN,
)


class PugTokenizer:
    """A small wrapper around Hugging Face Tokenizers' byte-level BPE.

    Training accepts an iterable of source strings, so callers can stream
    files or datasets without loading the entire corpus into memory.
    """

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def train_from_iterator(
        cls,
        iterator: Iterable[str],
        *,
        vocab_size: int = 16_384,
        min_frequency: int = 2,
        special_tokens: tuple[str, ...] = SPECIAL_TOKENS,
        show_progress: bool = True,
    ) -> PugTokenizer:
        """Train a byte-level BPE tokenizer from source-text samples."""
        if vocab_size <= len(special_tokens):
            raise ValueError("vocab_size must be greater than the number of special tokens")
        if UNK_TOKEN not in special_tokens:
            raise ValueError(f"special_tokens must include the unknown token {UNK_TOKEN!r}")
        if len(set(special_tokens)) != len(special_tokens):
            raise ValueError("special_tokens must not contain duplicates")
        if min_frequency <= 0:
            raise ValueError("min_frequency must be greater than zero")

        tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()

        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(special_tokens),
            initial_alphabet=ByteLevel.alphabet(),
            show_progress=show_progress,
        )
        tokenizer.train_from_iterator(iterator, trainer=trainer)
        return cls(tokenizer)

    @classmethod
    def from_file(cls, path: str | Path) -> PugTokenizer:
        """Load a tokenizer previously saved with save()."""
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        """Save tokenizer JSON, creating its parent directory if needed."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(destination))

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        """Encode source text into token IDs."""
        return self._tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
        ).ids

    def decode(
        self,
        token_ids: Iterable[int],
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        """Decode token IDs back into source text."""
        return self._tokenizer.decode(
            list(token_ids),
            skip_special_tokens=skip_special_tokens,
        )

    def token_to_id(self, token: str) -> int | None:
        """Return a token ID, or None when the token is not in the vocabulary."""
        return self._tokenizer.token_to_id(token)

    @property
    def vocab_size(self) -> int:
        """Return the number of vocabulary entries, including added tokens."""
        return self._tokenizer.get_vocab_size(with_added_tokens=True)

    @property
    def pad_token_id(self) -> int:
        return self._required_token_id(PAD_TOKEN)

    @property
    def unk_token_id(self) -> int:
        return self._required_token_id(UNK_TOKEN)

    @property
    def bos_token_id(self) -> int:
        return self._required_token_id(BOS_TOKEN)

    @property
    def eos_token_id(self) -> int:
        return self._required_token_id(EOS_TOKEN)

    def _required_token_id(self, token: str) -> int:
        token_id = self.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Tokenizer vocabulary is missing required token {token!r}")
        return token_id
