"""Sandbox lifecycle tools and the default tool registry."""

from __future__ import annotations

from typing import Any

from gemma_swe.config import AgentComponents
from gemma_swe.tools.base import (
    Tool,
    ToolCategory,
    ToolContext,
    ToolInput,
    ToolOutput,
    ToolRegistry,
)
from gemma_swe.tools.filesystem import (
    EditFile,
    GetRepositoryStructure,
    ListFiles,
    ReadFile,
    WriteFile,
)
from gemma_swe.tools.git import ApplyPatch, GitBlame, GitDiff, GitLog, GitShow, GitStatus
from gemma_swe.tools.search import SearchCode
from gemma_swe.tools.symbols import FindSymbol
from gemma_swe.tools.tests import RunBuild, RunLinter, RunStaticAnalysis, RunTest, RunTests


class NoInput(ToolInput):
    pass


class SandboxStatus(ToolOutput):
    active: bool
    detail: str


class CreateSandbox(Tool[NoInput, SandboxStatus]):
    name = "create_sandbox"
    description = "Start the isolated execution environment (done automatically on first use)."
    category = ToolCategory.ENVIRONMENT
    input_model = NoInput
    output_model = SandboxStatus
    deterministic = False

    def execute(self, args: NoInput, ctx: ToolContext) -> SandboxStatus:
        sb = ctx.require_sandbox()
        return SandboxStatus(active=True, detail=f"workdir={sb.workdir}")


class ResetSandbox(Tool[NoInput, SandboxStatus]):
    name = "reset_sandbox"
    description = "Discard ALL your changes and restore the repository to the base commit."
    category = ToolCategory.ENVIRONMENT
    input_model = NoInput
    output_model = SandboxStatus
    deterministic = False

    def execute(self, args: NoInput, ctx: ToolContext) -> SandboxStatus:
        ctx.workspace.reset()
        return SandboxStatus(active=ctx.sandbox is not None, detail="workspace reset to base")


class DestroySandbox(Tool[NoInput, SandboxStatus]):
    name = "destroy_sandbox"
    description = "Stop the execution environment (it restarts on the next execution tool)."
    category = ToolCategory.ENVIRONMENT
    input_model = NoInput
    output_model = SandboxStatus
    deterministic = False

    def execute(self, args: NoInput, ctx: ToolContext) -> SandboxStatus:
        if ctx.sandbox is not None:
            ctx.sandbox.close()
            ctx.sandbox = None
        return SandboxStatus(active=False, detail="sandbox destroyed")


ALL_TOOLS: tuple[type[Tool[Any, Any]], ...] = (
    ListFiles,
    ReadFile,
    SearchCode,
    FindSymbol,
    GetRepositoryStructure,
    GitStatus,
    GitDiff,
    GitLog,
    GitShow,
    GitBlame,
    ApplyPatch,
    WriteFile,
    EditFile,
    RunTests,
    RunTest,
    RunBuild,
    RunLinter,
    RunStaticAnalysis,
    CreateSandbox,
    ResetSandbox,
    DestroySandbox,
)


def default_registry() -> ToolRegistry:
    return ToolRegistry(cls() for cls in ALL_TOOLS)


def registry_for(components: AgentComponents, *, mode: str) -> ToolRegistry:
    """The tools an agent configuration may use. This is the H3 ablation switchboard."""
    if mode == "prompt_only":
        return ToolRegistry()
    cats = {ToolCategory.EDIT}
    if components.repository_search:
        cats |= {ToolCategory.REPOSITORY, ToolCategory.GIT}
    else:
        # Without search the agent can still open files it is told about and see its diff.
        cats |= set()
    if components.execution_feedback:
        cats |= {ToolCategory.EXECUTION, ToolCategory.ENVIRONMENT}
    reg = default_registry().subset(cats)
    if not components.repository_search:
        base = default_registry()
        reg.register(base.get("read_file"))
        reg.register(base.get("git_diff"))
    return reg
