"""GitHub repository collection with a permissive-license allowlist."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_ALLOWED_LICENSES = frozenset({
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSL-1.0",
    "CC0-1.0", "ISC", "MIT", "Unlicense", "Zlib",
})
_REPOSITORY_SLUG = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


@dataclass(frozen=True, slots=True)
class RepositoryCollectionResult:
    repository: str
    status: str
    license: str | None = None
    message: str | None = None


def parse_repository_slug(value: str) -> str:
    """Validate and normalize an owner/repository identifier."""
    slug = value.strip().removesuffix(".git").strip("/")
    if not _REPOSITORY_SLUG.fullmatch(slug):
        raise ValueError(f"Invalid repository identifier {value!r}; expected owner/repository")
    owner, name = slug.split("/", maxsplit=1)
    if owner in {".", ".."} or name in {".", ".."}:
        raise ValueError(f"Invalid repository identifier {value!r}")
    return f"{owner}/{name}"


def repository_metadata(repository: str, *, token: str | None = None) -> dict:
    """Fetch public repository metadata from the GitHub REST API."""
    slug = parse_repository_slug(repository)
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "Pug-Code-Corpus/0.1",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(f"https://api.github.com/repos/{slug}", headers=headers)
    with urlopen(request, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"GitHub returned invalid metadata for {slug}")
    return payload


def collect_repositories(
    repositories: Iterable[str],
    output_dir: str | Path,
    *,
    allowed_licenses: Iterable[str] = DEFAULT_ALLOWED_LICENSES,
    max_repository_size_kb: int = 100_000,
    token: str | None = None,
    clone_timeout: int = 300,
) -> list[RepositoryCollectionResult]:
    """Check GitHub metadata and shallow-clone only allowlisted repositories."""
    if max_repository_size_kb <= 0:
        raise ValueError("max_repository_size_kb must be greater than zero")
    if clone_timeout <= 0:
        raise ValueError("clone_timeout must be greater than zero")

    allowed = frozenset(allowed_licenses)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results: list[RepositoryCollectionResult] = []
    seen: set[str] = set()

    for raw_slug in repositories:
        try:
            slug = parse_repository_slug(raw_slug)
        except ValueError as error:
            results.append(RepositoryCollectionResult(str(raw_slug), "rejected", message=str(error)))
            continue
        if slug.casefold() in seen:
            results.append(RepositoryCollectionResult(slug, "duplicate", message="Repository was already listed"))
            continue
        seen.add(slug.casefold())

        try:
            metadata = repository_metadata(slug, token=token)
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
            results.append(RepositoryCollectionResult(slug, "error", message=str(error)))
            continue

        license_data = metadata.get("license")
        license_id = license_data.get("spdx_id") if isinstance(license_data, dict) else None
        if not license_id or license_id not in allowed:
            results.append(RepositoryCollectionResult(
                slug, "rejected", license=license_id,
                message="Missing or non-allowlisted SPDX license",
            ))
            continue
        if metadata.get("archived") or metadata.get("disabled"):
            results.append(RepositoryCollectionResult(
                slug, "rejected", license=license_id,
                message="Repository is archived or disabled",
            ))
            continue
        size_kb = metadata.get("size")
        if not isinstance(size_kb, int) or size_kb < 0 or size_kb > max_repository_size_kb:
            results.append(RepositoryCollectionResult(
                slug, "rejected", license=license_id,
                message=f"Repository size exceeds limit ({max_repository_size_kb} KB) or is invalid",
            ))
            continue

        owner, name = slug.split("/", maxsplit=1)
        target = root / f"{owner}__{name}"
        if (target / ".git").is_dir():
            results.append(RepositoryCollectionResult(
                slug, "existing", license=license_id, message=f"Already cloned at {target}",
            ))
            continue

        temporary = Path(tempfile.mkdtemp(prefix=f".{owner}__{name}.", dir=root))
        shutil.rmtree(temporary)
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "--single-branch",
                 f"https://github.com/{slug}.git", str(temporary)],
                check=True, capture_output=True, text=True, timeout=clone_timeout,
            )
            temporary.replace(target)
        except (OSError, subprocess.SubprocessError) as error:
            shutil.rmtree(temporary, ignore_errors=True)
            results.append(RepositoryCollectionResult(
                slug, "error", license=license_id, message=str(error),
            ))
            continue

        results.append(RepositoryCollectionResult(
            slug, "cloned", license=license_id, message=f"Saved to {target}",
        ))

    (root / "collection-manifest.json").write_text(
        json.dumps([asdict(result) for result in results], indent=2) + "\n",
        encoding="utf-8",
    )
    return results
