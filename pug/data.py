"""Code corpus loading and fixed-length token dataset preparation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import hashlib
import json
import os
from pathlib import Path
import tempfile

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


def _iter_unique_code_files(
    paths: Iterable[str | Path],
    seen: set[bytes],
) -> Iterator[Path]:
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


def iter_unique_code_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """Yield the first occurrence of each distinct source file by SHA-256."""
    yield from _iter_unique_code_files(paths, set())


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
    paths: Iterable[str | Path],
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

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            for text in iter_code_texts(
                paths,
                min_characters=min_characters,
                max_file_size=max_file_size,
            ):
                token_ids = tokenizer.encode(text)
                token_ids.append(eos_id)
                if token_ids:
                    np.asarray(token_ids, dtype=np.uint16).tofile(output)
        os.replace(temporary_path, destination)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    return TokenBlockDataset(destination, sequence_length)


def prepare_token_datasets(
    split_manifest_path: str | Path,
    tokenizer: PugTokenizer,
    output_dir: str | Path,
    *,
    sequence_length: int,
    min_characters: int = 1,
    max_file_size: int = 1_000_000,
) -> dict[str, dict[str, int | str]]:
    """Build train/validation/test token files from a repository split manifest.

    Exact duplicate source files are assigned to the earliest partition in
    train -> validation -> test order, preventing cross-partition content
    leakage. Manifest paths are interpreted relative to the current working
    directory.
    """
    if sequence_length <= 0:
        raise ValueError("sequence_length must be greater than zero")
    if max_file_size <= 0:
        raise ValueError("max_file_size must be greater than zero")

    manifest_path = Path(split_manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read split manifest {manifest_path}: {error}") from error

    partitions = ("train", "validation", "test")
    if not isinstance(manifest, dict) or set(manifest) != set(partitions):
        raise ValueError("Split manifest must contain exactly train, validation, and test")
    roots_by_partition: dict[str, list[Path]] = {}
    assigned_roots: dict[Path, str] = {}
    for partition in partitions:
        roots = manifest[partition]
        if not isinstance(roots, list) or any(not isinstance(root, str) or not root for root in roots):
            raise ValueError(f"Split manifest partition {partition!r} must be a list of paths")
        normalized = [Path(root).resolve() for root in roots]
        for root in normalized:
            previous = assigned_roots.get(root)
            if previous is not None:
                raise ValueError(
                    f"Repository {root} appears more than once "
                    f"({previous!r} and {partition!r})"
                )
            if any(
                previous_partition != partition
                and (
                    root.is_relative_to(previous_root)
                    or previous_root.is_relative_to(root)
                )
                for previous_root, previous_partition in assigned_roots.items()
            ):
                raise ValueError(
                    f"Repository root {root} overlaps a root in another partition"
                )
            assigned_roots[root] = partition
        roots_by_partition[partition] = [Path(root) for root in roots]

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[bytes] = set()
    summary: dict[str, dict[str, int | str]] = {}
    for partition in partitions:
        candidates = iter_code_files(
            roots_by_partition[partition],
            max_file_size=max_file_size,
        )
        file_count = 0

        def unique_paths() -> Iterator[Path]:
            nonlocal file_count
            for path in _iter_unique_code_files(candidates, seen_hashes):
                file_count += 1
                yield path

        dataset = build_token_dataset(
            unique_paths(),
            tokenizer,
            destination / f"{partition}.bin",
            sequence_length=sequence_length,
            min_characters=min_characters,
            max_file_size=max_file_size,
        )
        summary[partition] = {
            "repositories": len(roots_by_partition[partition]),
            "files": file_count,
            "tokens": dataset.token_count,
            "blocks": len(dataset),
        }

    dataset_manifest = {
        "source_manifest": str(manifest_path),
        "sequence_length": sequence_length,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "partitions": summary,
    }
    manifest_output = destination / "dataset-manifest.json"
    temporary_manifest = manifest_output.with_suffix(".json.tmp")
    try:
        temporary_manifest.write_text(
            json.dumps(dataset_manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_manifest, manifest_output)
    except BaseException:
        temporary_manifest.unlink(missing_ok=True)
        raise

    return summary
