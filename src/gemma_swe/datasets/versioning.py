"""Dataset versioning: a manifest with content hashes for every file in a dataset version.

``verify_manifest`` recomputes the hashes; training refuses to start on a dataset whose files
do not match its manifest, so "dataset v0.1.0" always means the same bytes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

MANIFEST = "manifest.json"


class FileEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: str
    records: int
    bytes: int


class DatasetManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    name: str
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    git_commit: str
    sources: list[str]  # experiment dirs / trajectory files the data came from
    denylist_fingerprint: str
    filters: dict[str, str]
    counts: dict[str, int]  # e.g. {"train/E": 120, "dropped/leakage": 3}
    files: dict[str, FileEntry]


class ManifestError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_entry(path: Path) -> FileEntry:
    records = sum(1 for line in path.read_text().splitlines() if line.strip())
    return FileEntry(sha256=sha256_file(path), records=records, bytes=path.stat().st_size)


def write_manifest(root: Path, manifest: DatasetManifest) -> Path:
    path = root / MANIFEST
    path.write_text(manifest.model_dump_json(indent=2))
    return path


def verify_manifest(root: Path) -> DatasetManifest:
    path = root / MANIFEST
    if not path.exists():
        raise ManifestError(f"{root} has no {MANIFEST}; build it with `gemma-swe dataset build`")
    manifest = DatasetManifest.model_validate(json.loads(path.read_text()))
    problems = []
    for rel, entry in manifest.files.items():
        f = root / rel
        if not f.exists():
            problems.append(f"missing {rel}")
        elif sha256_file(f) != entry.sha256:
            problems.append(f"{rel} changed since the manifest was written")
    extra = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*.jsonl")
        if p.relative_to(root).as_posix() not in manifest.files
    )
    if extra:
        problems.append(f"files not in manifest: {extra}")
    if problems:
        raise ManifestError(f"dataset {root} failed verification: " + "; ".join(problems))
    return manifest
