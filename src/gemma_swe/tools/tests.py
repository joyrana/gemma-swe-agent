"""Execution tools: tests, build, lint, static analysis — all inside the sandbox."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import Field

from gemma_swe.environment.execution import ExecResult, parse_test_output
from gemma_swe.tools.base import Tool, ToolCategory, ToolContext, ToolError, ToolInput, ToolOutput

_TEST_ID = re.compile(r"^[A-Za-z0-9_./:\[\]\-]{1,300}$")


class TestRunOutput(ToolOutput):
    __test__ = False

    summary: str
    exit_code: int
    timed_out: bool
    passed: list[str]
    failed: list[str]
    output_tail: str


class ExecOutput(ToolOutput):
    command: list[str]
    exit_code: int
    timed_out: bool
    stdout: str
    stderr: str


def _tail(text: str, n: int = 6000) -> str:
    return text if len(text) <= n else "...\n" + text[-n:]


def run_test_command(ctx: ToolContext, command: Sequence[str]) -> TestRunOutput:
    sandbox = ctx.require_sandbox()
    result = sandbox.run(command)
    parsed = parse_test_output(ctx.task.test_framework, result)
    ctx.extra.setdefault("test_results", []).append(parsed)
    return TestRunOutput(
        summary=parsed.summary(),
        exit_code=result.exit_code,
        timed_out=result.timed_out,
        passed=parsed.passed,
        failed=parsed.failed,
        output_tail=_tail(result.stdout + ("\n" + result.stderr if result.stderr else "")),
    )


class RunTestsInput(ToolInput):
    pass


class RunTests(Tool[RunTestsInput, TestRunOutput]):
    name = "run_tests"
    description = "Run the repository's test suite in the sandbox and report per-test results."
    category = ToolCategory.EXECUTION
    input_model = RunTestsInput
    output_model = TestRunOutput
    deterministic = False

    def execute(self, args: RunTestsInput, ctx: ToolContext) -> TestRunOutput:
        return run_test_command(ctx, ctx.task.test_command)


class RunTestInput(ToolInput):
    test_id: str = Field(description="pytest node id (path::name) or unittest dotted id")


class RunTest(Tool[RunTestInput, TestRunOutput]):
    name = "run_test"
    description = "Run a single test (or test file/module) in the sandbox."
    category = ToolCategory.EXECUTION
    input_model = RunTestInput
    output_model = TestRunOutput
    deterministic = False

    def execute(self, args: RunTestInput, ctx: ToolContext) -> TestRunOutput:
        if args.test_id.startswith("-") or not _TEST_ID.match(args.test_id):
            raise ToolError(f"invalid test id {args.test_id!r}")
        # Every supported runner accepts a test id as a trailing positional argument.
        cmd = (*ctx.task.test_command, args.test_id)
        return run_test_command(ctx, cmd)


def _exec(ctx: ToolContext, command: Sequence[str] | None, what: str) -> ExecOutput:
    if not command:
        raise ToolError(f"no {what} command is configured for this task")
    result: ExecResult = ctx.require_sandbox().run(command)
    ctx.extra.setdefault(f"{what}_results", []).append(result)
    return ExecOutput(
        command=list(result.command),
        exit_code=result.exit_code,
        timed_out=result.timed_out,
        stdout=_tail(result.stdout),
        stderr=_tail(result.stderr, 3000),
    )


class NoInput(ToolInput):
    pass


class RunBuild(Tool[NoInput, ExecOutput]):
    name = "run_build"
    description = "Build / compile the project (if a build command is configured)."
    category = ToolCategory.EXECUTION
    input_model = NoInput
    output_model = ExecOutput
    deterministic = False

    def execute(self, args: NoInput, ctx: ToolContext) -> ExecOutput:
        return _exec(ctx, ctx.task.build_command, "build")


class RunLinter(Tool[NoInput, ExecOutput]):
    name = "run_linter"
    description = "Run the project's linter (if configured)."
    category = ToolCategory.EXECUTION
    input_model = NoInput
    output_model = ExecOutput
    deterministic = False

    def execute(self, args: NoInput, ctx: ToolContext) -> ExecOutput:
        return _exec(ctx, ctx.task.lint_command, "lint")


class RunStaticAnalysis(Tool[NoInput, ExecOutput]):
    name = "run_static_analysis"
    description = "Run static analysis / type checking (if configured)."
    category = ToolCategory.EXECUTION
    input_model = NoInput
    output_model = ExecOutput
    deterministic = False

    def execute(self, args: NoInput, ctx: ToolContext) -> ExecOutput:
        return _exec(ctx, ctx.task.static_analysis_command, "static_analysis")


class RunScriptInput(ToolInput):
    path: str = Field(description="a Python file inside the scratch directory")


class RunScript(Tool[RunScriptInput, ExecOutput]):
    name = "run_script"
    description = (
        "Run a Python script you wrote in the scratch directory (e.g. a reproduction of the "
        "issue). Scripts elsewhere are refused."
    )
    category = ToolCategory.EXECUTION
    input_model = RunScriptInput
    output_model = ExecOutput
    deterministic = False

    def execute(self, args: RunScriptInput, ctx: ToolContext) -> ExecOutput:
        scratch = ctx.workspace.scratch_dir.rstrip("/") + "/"
        path = ctx.workspace.resolve(args.path, must_exist=True)
        rel = ctx.workspace.relative(path)
        if not rel.startswith(scratch) or not rel.endswith(".py"):
            raise ToolError(f"run_script only runs .py files under {scratch}")
        return _exec(ctx, (*ctx.task.python_command, rel), "script")
