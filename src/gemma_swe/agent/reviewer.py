"""Review stage: deterministic flags for the human reviewer (spec §3 Human Review Layer).

The reviewer never blocks or edits; it makes sure decisions that belong to humans are
visible. Flags are recorded in the trajectory and in the evaluation report.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from gemma_swe.datasets.schema import ReviewFlag
from gemma_swe.environment.diffs import FileDiff, parse_diff
from gemma_swe.environment.repository import matches_any

CI_CONFIG_GLOBS = (
    ".github/**",
    ".gitlab-ci.yml",
    "tox.ini",
    "setup.cfg",
    "noxfile.py",
    "Dockerfile",
    "docker-compose*.yml",
    "Makefile",
    ".pre-commit-config.yaml",
    "pytest.ini",
    "**/conftest.py",
    "ruff.toml",
    "mypy.ini",
    ".flake8",
)
DEPENDENCY_GLOBS = (
    "requirements*.txt",
    "**/requirements*.txt",
    "pyproject.toml",
    "setup.py",
    "Pipfile*",
    "poetry.lock",
    "package.json",
    "package-lock.json",
    "go.mod",
    "Cargo.toml",
    "environment*.yml",
)
_SECURITY_RE = re.compile(
    r"(?i)\b(auth\w*|password|secret|token|crypt\w*|hashlib|hmac|jwt|ssl|tls|permission\w*|"
    r"subprocess|os\.system|eval\(|exec\(|pickle|yaml\.load\(|shell\s*=\s*True|sql\w*|"
    r"sanitiz\w*|csrf|cors|chmod|setuid)\b"
)
_PUBLIC_DEF = re.compile(r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z]\w*)\s*[(:]")
LARGE_CHANGE_LINES = 300
LARGE_CHANGE_FILES = 10


def _public_api_changes(fd: FileDiff) -> list[str]:
    if not fd.path.endswith(".py") or "test" in fd.path.split("/")[-1]:
        return []
    removed = {m.group(2): line for line in fd.removed if (m := _PUBLIC_DEF.match(line))}
    added = {m.group(2): line for line in fd.added if (m := _PUBLIC_DEF.match(line))}
    out = []
    for name, old in removed.items():
        if name.startswith("_"):
            continue
        new = added.get(name)
        if new is None:
            out.append(f"removed public `{name}`")
        elif new.strip() != old.strip():
            out.append(f"changed signature of `{name}`")
    return out


def review_patch(
    patch: str, protected_globs: Sequence[str], planned_files: Sequence[str] | None = None
) -> list[ReviewFlag]:
    flags: list[ReviewFlag] = []
    files = parse_diff(patch)
    if planned_files:
        planned = set(planned_files)
        for fd in files:
            if fd.path not in planned:
                flags.append(
                    ReviewFlag(
                        category="plan_deviation",
                        path=fd.path,
                        detail="changed a file the plan did not list",
                    )
                )
    for fd in files:
        if matches_any(fd.path, protected_globs):
            flags.append(
                ReviewFlag(
                    category="test_modification",
                    path=fd.path,
                    detail="modifies tests or test/CI configuration",
                )
            )
        if matches_any(fd.path, CI_CONFIG_GLOBS):
            flags.append(
                ReviewFlag(
                    category="ci_or_config",
                    path=fd.path,
                    detail="changes build/CI/tooling configuration",
                )
            )
        if matches_any(fd.path, DEPENDENCY_GLOBS):
            flags.append(
                ReviewFlag(
                    category="dependency", path=fd.path, detail="changes dependency declarations"
                )
            )
        hits = sorted(
            {m.group(1).lower() for line in fd.added for m in _SECURITY_RE.finditer(line)}
        )
        if hits:
            flags.append(
                ReviewFlag(
                    category="security_sensitive",
                    path=fd.path,
                    detail="adds security-relevant code: " + ", ".join(hits[:6]),
                )
            )
        for change in _public_api_changes(fd):
            flags.append(ReviewFlag(category="public_api", path=fd.path, detail=change))
        if fd.is_deleted:
            flags.append(ReviewFlag(category="deleted_code", path=fd.path, detail="file deleted"))
    total = sum(f.changed_lines for f in files)
    if total > LARGE_CHANGE_LINES or len(files) > LARGE_CHANGE_FILES:
        flags.append(
            ReviewFlag(
                category="large_change",
                path="*",
                detail=f"{len(files)} files / {total} lines changed",
            )
        )
    return flags
