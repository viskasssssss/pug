from pathlib import Path
import subprocess

import pytest

from pug.corpus import collect_repositories, parse_repository_slug


def test_parse_repository_slug() -> None:
    assert parse_repository_slug("owner/project.git") == "owner/project"
    for value in ("https://github.com/owner/project", "../project", "owner/../repo", "owner"):
        with pytest.raises(ValueError):
            parse_repository_slug(value)


def test_rejects_unlicensed_repository_before_clone(tmp_path: Path, monkeypatch) -> None:
    import pug.corpus as corpus
    monkeypatch.setattr(corpus, "repository_metadata", lambda *args, **kwargs: {
        "license": None, "size": 10, "archived": False, "disabled": False,
    })
    def unexpected_clone(*args, **kwargs):
        raise AssertionError("unlicensed repositories must not be cloned")
    monkeypatch.setattr(corpus.subprocess, "run", unexpected_clone)
    results = collect_repositories(["owner/project"], tmp_path)
    assert results[0].status == "rejected"
    assert "license" in (results[0].message or "").lower()


def test_rejects_non_allowlisted_license(tmp_path: Path, monkeypatch) -> None:
    import pug.corpus as corpus
    monkeypatch.setattr(corpus, "repository_metadata", lambda *args, **kwargs: {
        "license": {"spdx_id": "GPL-3.0"}, "size": 10,
        "archived": False, "disabled": False,
    })
    results = collect_repositories(["owner/project"], tmp_path)
    assert results[0].status == "rejected"
    assert results[0].license == "GPL-3.0"


def test_clones_approved_repository_and_writes_manifest(tmp_path: Path, monkeypatch) -> None:
    import pug.corpus as corpus
    monkeypatch.setattr(corpus, "repository_metadata", lambda *args, **kwargs: {
        "license": {"spdx_id": "MIT"}, "size": 10,
        "archived": False, "disabled": False,
    })
    def fake_clone(command, **kwargs):
        destination = Path(command[-1])
        destination.mkdir()
        (destination / ".git").mkdir()
        return subprocess.CompletedProcess(command, 0, "", "")
    monkeypatch.setattr(corpus.subprocess, "run", fake_clone)
    results = collect_repositories(["owner/project"], tmp_path)
    assert results[0].status == "cloned"
    assert (tmp_path / "owner__project" / ".git").is_dir()
    assert (tmp_path / "collection-manifest.json").is_file()


def test_duplicate_repository_is_processed_once(tmp_path: Path, monkeypatch) -> None:
    import pug.corpus as corpus
    calls = 0
    def metadata(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {"license": {"spdx_id": "MIT"}, "size": 10}
    monkeypatch.setattr(corpus, "repository_metadata", metadata)
    def fake_clone(command, **kwargs):
        Path(command[-1]).mkdir()
        return subprocess.CompletedProcess(command, 0, "", "")
    monkeypatch.setattr(corpus.subprocess, "run", fake_clone)
    results = collect_repositories(["owner/project", "owner/project"], tmp_path)
    assert calls == 1
    assert [item.status for item in results] == ["cloned", "duplicate"]
