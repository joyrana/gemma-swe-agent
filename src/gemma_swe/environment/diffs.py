"""Unified-diff parsing shared by the reviewer, reward integrity checks and patch metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_FILE_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+?)$")


@dataclass
class FileDiff:
    path: str
    old_path: str
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    is_new: bool = False
    is_deleted: bool = False
    is_binary: bool = False

    @property
    def changed_lines(self) -> int:
        return len(self.added) + len(self.removed)


def parse_diff(patch: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    current: FileDiff | None = None
    for line in patch.splitlines():
        m = _FILE_HEADER.match(line)
        if m:
            current = FileDiff(path=m.group(2), old_path=m.group(1))
            files.append(current)
            continue
        if current is None:
            continue
        if line.startswith("new file mode"):
            current.is_new = True
        elif line.startswith("deleted file mode"):
            current.is_deleted = True
        elif line.startswith("Binary files"):
            current.is_binary = True
        elif line.startswith("+++") or line.startswith("---"):
            continue
        elif line.startswith("+"):
            current.added.append(line[1:])
        elif line.startswith("-"):
            current.removed.append(line[1:])
    return files


@dataclass(frozen=True)
class PatchStats:
    files_changed: int
    lines_added: int
    lines_removed: int

    @property
    def patch_size(self) -> int:
        return self.lines_added + self.lines_removed


def patch_stats(patch: str) -> PatchStats:
    files = parse_diff(patch)
    return PatchStats(
        files_changed=len(files),
        lines_added=sum(len(f.added) for f in files),
        lines_removed=sum(len(f.removed) for f in files),
    )
