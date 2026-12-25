"""Code corpus loading and fixed-length token dataset preparation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
import hashlib
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from pug.tokenizer import PugTokenizer


DEFAULT_EXTENSIONS = frozenset({
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx",
    ".rs", ".py",
})
DEFAULT_EXCLUDED_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "__pycache__",
    "node_modules", "target", "build", "dist", "vendor",
})


def iter_code_files(
    roots: str | Path | Iterable[str | Path],
    *,
    extensions: Iterable[str] = DEFAULT_EXTENSIONS,
    excluded_dirs: Iterable[str] = DEFAULT_EXCLUDED_DIRS,
    max_file_size: int = 1_000_000,
) -> Iterator[Path]:
    """Yield supported source files in deterministic order.

    A root may be a file or a directory. Hidden/excluded directories,
    symlinks, unsupported extensions, and oversized files are skipped.
    """
    if max_file_size <= 0:
        raise ValueError("max_file_size must be greater than zero")

    if isinstance(roots, (str, Path)):
        roots = [roots]

    allowed_extensions = frozenset(
        extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        for extension in extensions
    )
    excluded = frozenset(excluded_dirs)
    candidates: set[Path] = set()

    for root_value in roots:
        root = Path(root_value)
        if root.is_symlink():
            continue
        if root.is_file():
            candidates.add(root)
            continue
        if not root.is_dir():
            continue

        for current, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(
                name for name in dirnames
                if name not in excluded and not name.startswith(".")
                and not (Path(current) / name).is_symlink()
            )
            for filename in filenames:
                candidates.add(Path(current) / filename)

    for path in sorted(candidates):
        if path.is_symlink() or path.suffix.lower() not in allowed_extensions:
            continue
        try:
            if path.stat().st_size > max_file_size:
                continue
        except OSError:
            continue
        yield path


def iter_unique_code_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """Yield the first occurrence of each distinct source file by SHA-256."""
    seen: set[bytes] = set()
    for path_value in paths:
        path = Path(path_value)
        try:
            if path.is_symlink():
                continue
            digest = hashlib.sha256(path.read_bytes()).digest()
        except OSError:
            continue
        if digest in seen:
            continue
        seen.add(digest)
        yield path


def iter_code_texts(
    paths: Iterable[str | Path],
    *,
    min_characters: int = 1,
    max_file_size: int = 1_000_000,
) -> Iterator[str]:
    """Read valid UTF-8 source files, skipping binary and unreadable files."""
    if min_characters < 0:
        raise ValueError("min_characters must not be negative")
    if max_file_size <= 0:
        raise ValueError("max_file_size must be greater than zero")

    for path_value in paths:
        path = Path(path_value)
        try:
            if path.is_symlink() or path.stat().st_size > max_file_size:
                continue
            raw = path.read_bytes()
        except OSError:
            continue

        if b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue

        if len(text.strip()) < min_characters:
            continue
        yield text


class TokenBlockDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-mapped next-token training blocks stored as uint16 token IDs."""

    def __init__(self, token_file: str | Path, sequence_length: int) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be greater than zero")

        self.token_file = Path(token_file)
        if not self.token_file.is_file():
            raise FileNotFoundError(self.token_file)
        if self.token_file.stat().st_size % np.dtype(np.uint16).itemsize:
            raise ValueError("Token file size is not aligned to uint16 values")

        self.sequence_length = sequence_length
        self.token_count = self.token_file.stat().st_size // 2
        self._tokens: np.memmap | None = None

    def __len__(self) -> int:
        return max(0, (self.token_count - 1) // self.sequence_length)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        tokens = self._open_tokens()
        start = index * self.sequence_length
        end = start + self.sequence_length + 1
        block = np.array(tokens[start:end], dtype=np.int64, copy=True)

        input_ids = torch.from_numpy(block[:-1])
        target_ids = torch.from_numpy(block[1:])
        return input_ids, target_ids

    def _open_tokens(self) -> np.memmap:
        if self._tokens is None:
            self._tokens = np.memmap(self.token_file, dtype=np.uint16, mode="r")
        return self._tokens

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_tokens"] = None
        return state


def build_token_dataset(
    paths: Sequence[str | Path],
    tokenizer: PugTokenizer,
    output_path: str | Path,
    *,
    sequence_length: int,
    min_characters: int = 1,
    max_file_size: int = 1_000_000,
) -> TokenBlockDataset:
    """Encode source files into a compact uint16 token stream.

    Each source file is terminated by EOS so the model can learn file
    boundaries. The returned dataset exposes non-overlapping next-token blocks.
    """
    if sequence_length <= 0:
        raise ValueError("sequence_length must be greater than zero")
    if tokenizer.vocab_size > 65_536:
        raise ValueError("uint16 storage supports vocabularies up to 65,536 tokens")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    eos_id = tokenizer.eos_token_id

    with destination.open("wb") as output:
        for text in iter_code_texts(
            paths,
            min_characters=min_characters,
            max_file_size=max_file_size,
        ):
            token_ids = tokenizer.encode(text)
            token_ids.append(eos_id)
            if token_ids:
                np.asarray(token_ids, dtype=np.uint16).tofile(output)

    return TokenBlockDataset(destination, sequence_length)
