"""Build benchmarks/unit/tasks.jsonl deterministically from the fixture repo.

    python benchmarks/unit/build_tasks.py           # regenerate
    python benchmarks/unit/build_tasks.py --check   # CI: fail if tasks.jsonl is stale

For each task, ``hidden/<task_id>/`` holds full replacement test files (the evaluator
applies them as ``test_patch`` after the agent finishes) and ``gold/<task_id>/`` holds the
reference fix (used only to validate the task and detect flaky tests — never shown to the
agent and never used for training).
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE / "repos" / "minicalc"

TASKS = [
    {
        "task_id": "minicalc-mean",
        "issue": "`minicalc.stats.mean` returns wrong results. For example `mean([2, 4])` "
        "returns 6.0 but the mean of 2 and 4 is 3.0.",
        "difficulty": "easy",
        "fail_to_pass": ["tests.test_stats.StatsTest.test_mean"],
    },
    {
        "task_id": "minicalc-slugify",
        "issue": "`slugify('Hello, World!')` returns 'Hello-World'. Slugs are used in URLs "
        "and must be lowercase: the expected result is 'hello-world'.",
        "difficulty": "easy",
        "fail_to_pass": ["tests.test_text.TextTest.test_slugify"],
    },
    {
        "task_id": "minicalc-clamp",
        "issue": "`clamp(5, 0, 10)` returns 0 instead of 5. clamp should limit x to the "
        "interval [lo, hi] and leave values inside the interval unchanged.",
        "difficulty": "easy",
        "fail_to_pass": ["tests.test_ranges.RangesTest.test_clamp"],
    },
]
PASS_TO_PASS = [
    "tests.test_ranges.RangesTest.test_invalid_bounds",
    "tests.test_stats.StatsTest.test_median_even",
    "tests.test_stats.StatsTest.test_median_odd",
    "tests.test_text.TextTest.test_word_count",
]


def git_style_diff(base: Path, overlay: Path) -> str:
    out = []
    for new in sorted(p for p in overlay.rglob("*") if p.is_file()):
        rel = new.relative_to(overlay).as_posix()
        old = base / rel
        a = old.read_text().splitlines(keepends=True) if old.exists() else []
        b = new.read_text().splitlines(keepends=True)
        body = list(difflib.unified_diff(a, b, f"a/{rel}" if a else "/dev/null", f"b/{rel}"))
        if not body:
            continue
        header = f"diff --git a/{rel} b/{rel}\n" + ("" if a else "new file mode 100644\n")
        out.append(header + "".join(body))
    return "".join(out)


def build() -> str:
    lines = []
    for spec in TASKS:
        tid = spec["task_id"]
        record = {
            "task_id": tid,
            "repository": "fixtures/minicalc",
            "repo_source": "repos/minicalc",
            "base_commit": "HEAD",
            "issue": spec["issue"],
            "language": "python",
            "difficulty": spec["difficulty"],
            "test_framework": "unittest",
            "test_command": ["python3", "-m", "unittest", "-v"],
            "fail_to_pass": spec["fail_to_pass"],
            "pass_to_pass": PASS_TO_PASS,
            "source": "fixture",
            "split": "validation",
            "hidden": {
                "test_patch": git_style_diff(REPO, HERE / "hidden" / tid),
                "gold_patch": git_style_diff(REPO, HERE / "gold" / tid),
            },
        }
        lines.append(json.dumps(record, sort_keys=True))
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    target = HERE / "tasks.jsonl"
    content = build()
    if args.check:
        if not target.exists() or target.read_text() != content:
            print(
                "tasks.jsonl is stale; run python benchmarks/unit/build_tasks.py", file=sys.stderr
            )
            return 1
        return 0
    target.write_text(content)
    print(f"wrote {len(TASKS)} tasks to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
