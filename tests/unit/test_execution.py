from __future__ import annotations

import pytest

from gemma_swe.environment.execution import ExecResult, TestStatus, parse_test_output


def _res(out: str, code: int = 1) -> ExecResult:
    return ExecResult(command=("x",), exit_code=code, stdout=out, duration_s=0.1)


PYTEST_OUT = """\
tests/test_a.py::test_ok PASSED                                          [ 25%]
=========================== short test summary info ============================
PASSED tests/test_a.py::test_ok
FAILED tests/test_a.py::test_bad - AssertionError: 1 != 2
ERROR tests/test_b.py::test_setup
SKIPPED [1] tests/test_c.py:3: no db
XFAIL tests/test_a.py::test_known
XPASS tests/test_a.py::test_surprise
"""


def test_pytest_parser() -> None:
    r = parse_test_output("pytest", _res(PYTEST_OUT))
    assert r.outcomes["tests/test_a.py::test_ok"] is TestStatus.PASSED
    assert r.outcomes["tests/test_a.py::test_bad"] is TestStatus.FAILED
    assert r.outcomes["tests/test_b.py::test_setup"] is TestStatus.ERROR
    assert r.outcomes["tests/test_a.py::test_known"] is TestStatus.PASSED
    assert r.outcomes["tests/test_a.py::test_surprise"] is TestStatus.FAILED  # strict xpass
    assert "tests/test_a.py::test_bad" in r.failed
    assert not r.all_passed


def test_pytest_collection_error() -> None:
    r = parse_test_output("pytest", _res("ERROR collecting tests/x.py\n1 error during collection"))
    assert r.collection_error


UNITTEST_OUT = """\
test_mean (tests.test_stats.StatsTest.test_mean) ... FAIL
test_median_odd (tests.test_stats.StatsTest.test_median_odd) ... ok
test_skip (tests.test_stats.StatsTest.test_skip) ... skipped 'later'
test_old (tests.test_old.OldTest) ... ok
tests.test_ranges (unittest.loader._FailedTest.tests.test_ranges) ... ERROR
"""


def test_unittest_parser() -> None:
    r = parse_test_output("unittest", _res(UNITTEST_OUT))
    assert r.outcomes["tests.test_stats.StatsTest.test_mean"] is TestStatus.FAILED
    assert r.outcomes["tests.test_stats.StatsTest.test_median_odd"] is TestStatus.PASSED
    assert r.outcomes["tests.test_stats.StatsTest.test_skip"] is TestStatus.SKIPPED
    assert r.outcomes["tests.test_old.OldTest.test_old"] is TestStatus.PASSED  # py<3.11 form
    assert r.outcomes["tests.test_ranges"] is TestStatus.ERROR
    assert r.collection_error
    assert "1 passed" not in r.summary() and "2 passed" in r.summary()


def test_all_passed_requires_outcomes() -> None:
    assert not parse_test_output("unittest", _res("", code=0)).all_passed


def test_unknown_framework() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        parse_test_output("jest", _res(""))
