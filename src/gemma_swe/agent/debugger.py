"""Debug / repair stage: turn execution results into actionable feedback.

Feedback is *regression-aware*: tests that already failed before the agent touched the
repository are reported separately, so the agent is not sent chasing pre-existing failures.
"""

from __future__ import annotations

from gemma_swe.environment.execution import TestRunResult


def new_failures(current: TestRunResult, baseline: TestRunResult | None) -> list[str]:
    before = set(baseline.failed) if baseline else set()
    return [t for t in current.failed if t not in before]


def is_acceptable(current: TestRunResult, baseline: TestRunResult | None) -> bool:
    """No new failures, no timeout, no collection error introduced by the change."""
    if current.exec_result.timed_out:
        return False
    if current.collection_error and not (baseline and baseline.collection_error):
        return False
    baseline_ok = baseline is None or baseline.exec_result.exit_code == 0
    if current.exec_result.exit_code != 0 and baseline_ok and not current.failed:
        return False  # runner failed in a way the parser could not attribute to a test
    return not new_failures(current, baseline)


def failure_feedback(
    current: TestRunResult, baseline: TestRunResult | None, tail: int = 4000
) -> str:
    newly = new_failures(current, baseline)
    pre = sorted(set(current.failed) - set(newly))
    output = (current.exec_result.stdout + "\n" + current.exec_result.stderr).strip()
    if len(output) > tail:
        output = "...\n" + output[-tail:]
    lines = [f"Test run: {current.summary()}"]
    if current.exec_result.timed_out:
        lines.append("The test run TIMED OUT — check for infinite loops or very slow code.")
    if newly:
        lines.append(
            "Failing because of your change (or not yet fixed):\n"
            + "\n".join(f"  - {t}" for t in newly[:30])
        )
    if pre:
        lines.append(
            "Already failing before your change (ignore unless related):\n"
            + "\n".join(f"  - {t}" for t in pre[:15])
        )
    lines.append(f"Output (tail):\n{output}")
    return "\n".join(lines)


DEBUG_INSTRUCTIONS = """\
Stage: DEBUG. The tests above show problems. Diagnose the cause, fix the source code (not
the tests), optionally re-run tests, then:
<action>{"tool": "done_editing", "args": {"summary": "what you fixed"}}</action>"""
