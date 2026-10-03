"""Train/evaluation leakage guards (research spec §5, spec §34).

Three independent checks; any hit removes the record from training data:

1. **Repository overlap** — no repository that appears in an evaluation set may appear in
   training data (repo-level split, the strongest guarantee).
2. **Patch-hunk overlap** — normalised added/removed lines of every evaluation gold patch and
   test patch are hashed in windows; a training trajectory containing any such window is
   dropped. Catches copied fixes even across forks/renamed repos.
3. **Issue-text overlap** — word 13-gram shingles of evaluation issues; high Jaccard overlap
   with a training issue drops it (near-duplicate issues across repos).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from gemma_swe.datasets.schema import Task, Trajectory
from gemma_swe.environment.diffs import parse_diff

HUNK_WINDOW = 3  # consecutive changed lines hashed together
SHINGLE = 13
ISSUE_OVERLAP_THRESHOLD = 0.5
_WS = re.compile(r"\s+")


def _norm(line: str) -> str:
    return _WS.sub(" ", line.strip())


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def patch_fingerprints(patch: str, window: int = HUNK_WINDOW) -> set[str]:
    prints: set[str] = set()
    for fd in parse_diff(patch):
        for lines in (fd.added, fd.removed):
            norm = [n for line in lines if len(n := _norm(line)) > 3]
            if len(norm) < window:
                if norm:
                    prints.add(_hash("\n".join(norm)))
                continue
            for i in range(len(norm) - window + 1):
                prints.add(_hash("\n".join(norm[i : i + window])))
    return prints


def shingles(text: str, k: int = SHINGLE) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


@dataclass
class EvalDenylist:
    repositories: set[str] = field(default_factory=set)
    patch_prints: set[str] = field(default_factory=set)
    issue_shingles: list[set[str]] = field(default_factory=list)

    @classmethod
    def from_tasks(cls, tasks: Iterable[Task]) -> EvalDenylist:
        d = cls()
        for t in tasks:
            d.repositories.add(t.repository.lower())
            if t.hidden:
                for p in (t.hidden.gold_patch, t.hidden.test_patch):
                    if p:
                        d.patch_prints |= patch_fingerprints(p)
            d.issue_shingles.append(shingles(t.issue))
        return d

    def fingerprint(self) -> str:
        blob = "|".join(sorted(self.repositories)) + "|" + "|".join(sorted(self.patch_prints))
        return hashlib.sha256(blob.encode()).hexdigest()

    def violations(self, task: Task, texts: Iterable[str] = ()) -> list[str]:
        out = []
        if task.repository.lower() in self.repositories:
            out.append(f"repository {task.repository} is used for evaluation")
        prints: set[str] = set()
        for text in texts:
            prints |= patch_fingerprints(text)
        if prints & self.patch_prints:
            out.append("contains code from an evaluation gold/test patch")
        mine = shingles(task.issue)
        for other in self.issue_shingles:
            if mine and other:
                jacc = len(mine & other) / len(mine | other)
                if jacc >= ISSUE_OVERLAP_THRESHOLD:
                    out.append(f"issue text overlaps an evaluation issue (jaccard={jacc:.2f})")
                    break
        return out


def trajectory_texts(traj: Trajectory) -> list[str]:
    """Everything in a trajectory that could carry leaked code."""
    texts = [traj.final_patch]
    for s in traj.steps:
        if s.model_output:
            texts.append(s.model_output)
        patch = s.input.get("patch")
        if isinstance(patch, str):
            texts.append(patch)
    return texts


def filter_trajectories(
    trajectories: Iterable[Trajectory], denylist: EvalDenylist
) -> tuple[list[Trajectory], dict[str, list[str]]]:
    kept: list[Trajectory] = []
    dropped: dict[str, list[str]] = {}
    for t in trajectories:
        problems = denylist.violations(t.task, trajectory_texts(t))
        if problems:
            dropped[t.trajectory_id] = problems
        else:
            kept.append(t)
    return kept, dropped
