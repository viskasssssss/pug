from pathlib import Path
import json

import pytest

from pug.splitting import split_repositories


def test_split_is_deterministic_and_disjoint(tmp_path: Path) -> None:
    repositories = [tmp_path / f"repo-{index}" for index in range(20)]
    first = split_repositories(repositories, seed=17)
    assert first == split_repositories(repositories, seed=17)
    assert len(first.train) + len(first.validation) + len(first.test) == 20
    assert set(first.train).isdisjoint(first.validation)
    assert set(first.train).isdisjoint(first.test)
    assert set(first.validation).isdisjoint(first.test)


def test_duplicate_roots_are_removed(tmp_path: Path) -> None:
    split = split_repositories([tmp_path / "repo", tmp_path / "repo"], validation_fraction=0, test_fraction=0)
    assert len(split.train) == 1


def test_small_corpus_keeps_training_nonempty(tmp_path: Path) -> None:
    split = split_repositories([tmp_path / "one", tmp_path / "two"], validation_fraction=0.1, test_fraction=0.1)
    assert len(split.train) == 1
    assert len(split.validation) == 1
    assert not split.test


def test_manifest_is_saved_as_json(tmp_path: Path) -> None:
    split = split_repositories([tmp_path / f"repo-{i}" for i in range(5)])
    path = tmp_path / "split.json"
    split.save(path)
    assert json.loads(path.read_text()) == split.to_dict()


@pytest.mark.parametrize("kwargs", [
    {"validation_fraction": -0.1},
    {"test_fraction": -0.1},
    {"validation_fraction": 0.7, "test_fraction": 0.3},
])
def test_invalid_fractions(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        split_repositories(["repo"], **kwargs)


def test_empty_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        split_repositories([])
