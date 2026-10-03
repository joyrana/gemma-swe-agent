"""Build benchmarks/<suite>/tasks.jsonl deterministically from fixture repositories.

    python benchmarks/build_tasks.py           # regenerate all suites
    python benchmarks/build_tasks.py --check   # CI: fail if any tasks.jsonl is stale

For each task, ``<suite>/hidden/<task_id>/`` holds full replacement test files (applied by the
evaluator as ``test_patch`` after the agent finishes) and ``<suite>/gold/<task_id>/`` holds the
reference fix (used only to validate tasks and detect flaky tests — never shown to the agent).

Suites:
* ``unit``  — Level-1 *evaluation* tasks (split=validation), repo ``fixtures/minicalc``
* ``train`` — *training-only* tasks (split=train), repo ``fixtures/strutils``; a different
  repository, so the leakage guard lets their trajectories into SFT data.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNITTEST = ["python3", "-m", "unittest", "-v"]

SUITES: dict[str, dict] = {
    "unit": {
        "repo": "minicalc",
        "split": "validation",
        "pass_to_pass": [
            "tests.test_ranges.RangesTest.test_invalid_bounds",
            "tests.test_stats.StatsTest.test_median_even",
            "tests.test_stats.StatsTest.test_median_odd",
            "tests.test_text.TextTest.test_word_count",
        ],
        "tasks": [
            {
                "task_id": "minicalc-mean",
                "issue": "`minicalc.stats.mean` returns wrong results. For example `mean([2, 4])` "
                "returns 6.0 but the mean of 2 and 4 is 3.0.",
                "fail_to_pass": ["tests.test_stats.StatsTest.test_mean"],
            },
            {
                "task_id": "minicalc-slugify",
                "issue": "`slugify('Hello, World!')` returns 'Hello-World'. Slugs are used in URLs "
                "and must be lowercase: the expected result is 'hello-world'.",
                "fail_to_pass": ["tests.test_text.TextTest.test_slugify"],
            },
            {
                "task_id": "minicalc-clamp",
                "issue": "`clamp(5, 0, 10)` returns 0 instead of 5. clamp should limit x to the "
                "interval [lo, hi] and leave values inside the interval unchanged.",
                "fail_to_pass": ["tests.test_ranges.RangesTest.test_clamp"],
            },
        ],
    },
    "train": {
        "repo": "strutils",
        "split": "train",
        "pass_to_pass": [
            "tests.test_case.CaseTest.test_camel_to_snake",
            "tests.test_pad.PadTest.test_bad_fill",
        ],
        "tasks": [
            {
                "task_id": "strutils-camel",
                "issue": "`snake_to_camel('hello_world')` returns 'HelloWorld'; camelCase must "
                "start with a lowercase letter: expected 'helloWorld'.",
                "fail_to_pass": ["tests.test_case.CaseTest.test_snake_to_camel"],
            },
            {
                "task_id": "strutils-pad",
                "issue": "`pad_left('7', 3, '0')` returns '700' instead of '007': the fill "
                "characters are added on the wrong side.",
                "fail_to_pass": ["tests.test_pad.PadTest.test_pad_left"],
            },
        ],
    },
}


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


def build(suite: str) -> str:
    spec = SUITES[suite]
    root = HERE / suite
    repo = root / "repos" / spec["repo"]
    lines = []
    for task in spec["tasks"]:
        tid = task["task_id"]
        record = {
            "task_id": tid,
            "repository": f"fixtures/{spec['repo']}",
            "repo_source": f"repos/{spec['repo']}",
            "base_commit": "HEAD",
            "issue": task["issue"],
            "language": "python",
            "difficulty": "easy",
            "test_framework": "unittest",
            "test_command": UNITTEST,
            "fail_to_pass": task["fail_to_pass"],
            "pass_to_pass": spec["pass_to_pass"],
            "source": "fixture",
            "split": spec["split"],
            "hidden": {
                "test_patch": git_style_diff(repo, root / "hidden" / tid),
                "gold_patch": git_style_diff(repo, root / "gold" / tid),
            },
        }
        lines.append(json.dumps(record, sort_keys=True))
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    stale = []
    for suite in SUITES:
        target = HERE / suite / "tasks.jsonl"
        content = build(suite)
        if args.check:
            if not target.exists() or target.read_text() != content:
                stale.append(suite)
        else:
            target.write_text(content)
            print(f"{suite}: wrote {len(SUITES[suite]['tasks'])} tasks to {target}")
    if stale:
        print(f"stale suites {stale}; run python benchmarks/build_tasks.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
