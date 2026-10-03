"""Deterministic repository-level train/validation/test splits.

Assignment depends only on the repository name and a salt, so adding new tasks never moves
an existing repository to a different split, and no repository can straddle two splits.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import TypeVar

from gemma_swe.datasets.schema import Split

T = TypeVar("T")


def repo_split(
    repository: str, *, validation: float = 0.1, test: float = 0.1, salt: str = "gemma-swe-v1"
) -> Split:
    if not 0 <= validation < 1 or not 0 <= test < 1 or validation + test >= 1:
        raise ValueError("invalid split fractions")
    h = int(hashlib.sha256(f"{salt}:{repository.lower()}".encode()).hexdigest()[:12], 16)
    u = h / float(16**12)
    if u < test:
        return Split.TEST
    if u < test + validation:
        return Split.VALIDATION
    return Split.TRAIN


def assert_disjoint(assignments: Iterable[tuple[str, Split]]) -> None:
    seen: dict[str, Split] = {}
    for repo, split in assignments:
        prev = seen.setdefault(repo.lower(), split)
        if prev is not split:
            raise ValueError(f"repository {repo} appears in both {prev.value} and {split.value}")
