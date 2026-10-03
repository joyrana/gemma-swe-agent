"""Structured results of running commands and test suites.

These are plain data models with no side effects so that every layer (tools, agent state,
trajectories, evaluation, reward) can share them without import cycles.
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExecResult(_Model):
    command: tuple[str, ...]
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    duration_s: float = Field(ge=0)
    timed_out: bool = False
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class TestStatus(StrEnum):
    __test__ = False  # not a pytest test class

    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    SKIPPED = "skipped"


class TestRunResult(_Model):
    """Per-test outcomes parsed from a test runner's output."""

    __test__ = False  # not a pytest test class

    framework: str
    exec_result: ExecResult
    outcomes: dict[str, TestStatus] = Field(default_factory=dict)
    collection_error: bool = False

    @property
    def passed(self) -> list[str]:
        return sorted(k for k, v in self.outcomes.items() if v is TestStatus.PASSED)

    @property
    def failed(self) -> list[str]:
        return sorted(
            k for k, v in self.outcomes.items() if v in (TestStatus.FAILED, TestStatus.ERROR)
        )

    @property
    def all_passed(self) -> bool:
        return (
            self.exec_result.ok
            and not self.collection_error
            and not self.failed
            and bool(self.outcomes)
        )

    def summary(self) -> str:
        if self.exec_result.timed_out:
            return "TIMEOUT"
        counts = {s: 0 for s in TestStatus}
        for status in self.outcomes.values():
            counts[status] += 1
        parts = [f"{n} {s.value}" for s, n in counts.items() if n]
        if self.collection_error:
            parts.append("collection error")
        return ", ".join(parts) or f"no tests parsed (exit {self.exec_result.exit_code})"


# ----------------------------------------------------------------------------- parsers

# pytest -rA short summary lines: "PASSED tests/test_x.py::test_a" / "FAILED path::id - msg"
_PYTEST_LINE = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+)")
# pytest -v lines: "tests/test_x.py::test_a PASSED  [ 50%]"
_PYTEST_VERBOSE = re.compile(r"^(\S+::\S+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")
_PYTEST_STATUS = {
    "PASSED": TestStatus.PASSED,
    "XFAIL": TestStatus.PASSED,  # expected failure behaved as expected
    "XPASS": TestStatus.FAILED,  # strict-xfail semantics: unexpected pass is a failure
    "FAILED": TestStatus.FAILED,
    "ERROR": TestStatus.ERROR,
    "SKIPPED": TestStatus.SKIPPED,
}

# unittest -v: "test_mean (tests.test_stats.StatsTest.test_mean) ... ok"
# Python <3.11 omits the trailing ".test_mean" inside the parentheses.
_UNITTEST_LINE = re.compile(
    r"^([\w.]+) \(([\w.]+?)\)(?:\n[^\n]*?)?\s\.\.\.\s(ok|FAIL|ERROR|skipped.*|expected failure"
    r"|unexpected success)$",
    re.MULTILINE,
)
_UNITTEST_STATUS = {
    "ok": TestStatus.PASSED,
    "FAIL": TestStatus.FAILED,
    "ERROR": TestStatus.ERROR,
    "expected failure": TestStatus.PASSED,
    "unexpected success": TestStatus.FAILED,
}


def parse_pytest(output: str) -> tuple[dict[str, TestStatus], bool]:
    outcomes: dict[str, TestStatus] = {}
    for line in output.splitlines():
        line = line.strip()
        m = _PYTEST_LINE.match(line)
        if m:
            outcomes[m.group(2)] = _PYTEST_STATUS[m.group(1)]
            continue
        m = _PYTEST_VERBOSE.match(line)
        if m:
            outcomes[m.group(1)] = _PYTEST_STATUS[m.group(2)]
    collection_error = "error during collection" in output.lower() or (
        "errors during collection" in output.lower()
    )
    return outcomes, collection_error


def parse_unittest(output: str) -> tuple[dict[str, TestStatus], bool]:
    outcomes: dict[str, TestStatus] = {}
    for name, where, raw in _UNITTEST_LINE.findall(output):
        if where.startswith("unittest.loader._FailedTest"):
            test_id = name  # module failed to import (syntax/import error)
        elif where.endswith("." + name):
            test_id = where
        else:
            test_id = f"{where}.{name}"
        status = _UNITTEST_STATUS.get(raw)
        if status is None:  # "skipped 'reason'"
            status = TestStatus.SKIPPED
        outcomes[test_id] = status
    collection_error = "unittest.loader._FailedTest" in output or (
        "ImportError" in output and not outcomes
    )
    return outcomes, collection_error


# sympy's bin/test --verbose: a file header "path/test_x.py[N]" then "test_name ok|F|E|f|s|X".
_SYMPY_LINE = re.compile(r"^(test_\w+)\s+(ok|F|E|f|s|w|X|Skipped)\s*$")
_SYMPY_STATUS = {
    "ok": TestStatus.PASSED,
    "f": TestStatus.PASSED,  # expected failure
    "F": TestStatus.FAILED,
    "E": TestStatus.ERROR,
    "X": TestStatus.FAILED,  # unexpected pass
    "s": TestStatus.SKIPPED,
    "w": TestStatus.SKIPPED,
    "Skipped": TestStatus.SKIPPED,
}


def parse_sympy(output: str) -> tuple[dict[str, TestStatus], bool]:
    outcomes: dict[str, TestStatus] = {}
    for line in output.splitlines():
        m = _SYMPY_LINE.match(line.strip())
        if m:
            outcomes[m.group(1)] = _SYMPY_STATUS[m.group(2)]
    return outcomes, "ImportError" in output and not outcomes


PARSERS = {
    "pytest": parse_pytest,
    "unittest": parse_unittest,
    "django": parse_unittest,  # tests/runtests.py --verbosity 2 prints unittest-style lines
    "sympy": parse_sympy,
}


def parse_test_output(framework: str, result: ExecResult) -> TestRunResult:
    if framework not in PARSERS:
        raise ValueError(f"unsupported test framework {framework!r}; known: {sorted(PARSERS)}")
    outcomes, collection_error = PARSERS[framework](result.stdout + "\n" + result.stderr)
    return TestRunResult(
        framework=framework,
        exec_result=result,
        outcomes=outcomes,
        collection_error=collection_error,
    )
