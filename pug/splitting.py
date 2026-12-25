"""Deterministic repository-level dataset splitting."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class RepositorySplit:
    """Repository roots assigned to independent dataset partitions."""

    train: tuple[Path, ...]
    validation: tuple[Path, ...]
    test: tuple[Path, ...]

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "train": [str(path) for path in self.train],
            "validation": [str(path) for path in self.validation],
            "test": [str(path) for path in self.test],
        }

    def save(self, path: str | Path) -> None:
        """Write the split manifest as JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def split_repositories(
    repositories: Iterable[str | Path],
    *,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 42,
) -> RepositorySplit:
    """Split unique repository roots, never individual files, into partitions."""
    if validation_fraction < 0 or test_fraction < 0:
        raise ValueError("split fractions must not be negative")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than 1")

    unique: dict[str, Path] = {}
    for value in repositories:
        path = Path(value)
        unique.setdefault(str(path.resolve()), path)
    items = [unique[key] for key in sorted(unique)]
    if not items:
        raise ValueError("at least one repository is required")

    random.Random(seed).shuffle(items)
    count = len(items)
    validation_count = int(count * validation_fraction)
    test_count = int(count * test_fraction)
    if count >= 3:
        if validation_fraction > 0:
            validation_count = max(1, validation_count)
        if test_fraction > 0:
            test_count = max(1, test_count)
    elif count == 2:
        if validation_fraction > 0:
            validation_count, test_count = 1, 0
        elif test_fraction > 0:
            test_count = 1

    while validation_count + test_count >= count:
        if test_count > 0 and (test_count >= validation_count or validation_count == 0):
            test_count -= 1
        elif validation_count > 0:
            validation_count -= 1
        else:
            break

    train_end = count - validation_count - test_count
    validation_end = train_end + validation_count
    return RepositorySplit(
        train=tuple(items[:train_end]),
        validation=tuple(items[train_end:validation_end]),
        test=tuple(items[validation_end:]),
    )
