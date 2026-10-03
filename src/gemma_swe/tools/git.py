"""Read-only git tools and patch application."""

from __future__ import annotations

import re

from pydantic import Field

from gemma_swe.environment.repository import WorkspaceError
from gemma_swe.tools.base import Tool, ToolCategory, ToolContext, ToolError, ToolInput, ToolOutput

_REV = re.compile(r"^[A-Za-z0-9_.^~/\-]{1,100}$")  # no option injection (leading '-' checked)


def _safe_rev(rev: str) -> str:
    if rev.startswith("-") or not _REV.match(rev):
        raise ToolError(f"invalid revision {rev!r}")
    return rev


class TextOutput(ToolOutput):
    output: str
    truncated: bool = False


def _clip(text: str, limit: int = 60_000) -> TextOutput:
    return TextOutput(output=text[:limit], truncated=len(text) > limit)


class EmptyInput(ToolInput):
    pass


class GitStatus(Tool[EmptyInput, TextOutput]):
    name = "git_status"
    description = "Show modified, added and untracked files relative to the base commit."
    category = ToolCategory.GIT
    input_model = EmptyInput
    output_model = TextOutput

    def execute(self, args: EmptyInput, ctx: ToolContext) -> TextOutput:
        return _clip(ctx.workspace.git("status", "--short", "--untracked-files=all"))


class GitDiffInput(ToolInput):
    path: str | None = None


class GitDiff(Tool[GitDiffInput, TextOutput]):
    name = "git_diff"
    description = "Show your current changes as a unified diff against the base commit."
    category = ToolCategory.GIT
    input_model = GitDiffInput
    output_model = TextOutput

    def execute(self, args: GitDiffInput, ctx: ToolContext) -> TextOutput:
        diff = ctx.workspace.diff(include_scratch=False)
        if args.path:
            ctx.workspace.resolve(args.path)
            chunks = re.split(r"(?=^diff --git )", diff, flags=re.MULTILINE)
            diff = "".join(c for c in chunks if f" b/{args.path}\n" in c.split("\n", 1)[0] + "\n")
        return _clip(diff or "(no changes)")


class GitLogInput(ToolInput):
    path: str | None = None
    max_count: int = Field(default=10, ge=1, le=100)


class GitLog(Tool[GitLogInput, TextOutput]):
    name = "git_log"
    description = "Show recent commit history, optionally for one path."
    category = ToolCategory.GIT
    input_model = GitLogInput
    output_model = TextOutput

    def execute(self, args: GitLogInput, ctx: ToolContext) -> TextOutput:
        cmd = [
            "log",
            f"--max-count={args.max_count}",
            "--format=%h %ad %s",
            "--date=short",
            ctx.workspace.base_commit,
        ]
        if args.path:
            ctx.workspace.resolve(args.path)
            cmd += ["--", args.path]
        return _clip(ctx.workspace.git(*cmd))


class GitShowInput(ToolInput):
    revision: str
    path: str | None = None


class GitShow(Tool[GitShowInput, TextOutput]):
    name = "git_show"
    description = "Show a commit (or a file at a commit) from the repository history."
    category = ToolCategory.GIT
    input_model = GitShowInput
    output_model = TextOutput

    def execute(self, args: GitShowInput, ctx: ToolContext) -> TextOutput:
        rev = _safe_rev(args.revision)
        if args.path:
            ctx.workspace.resolve(args.path)
            return _clip(ctx.workspace.git("show", f"{rev}:{args.path}"))
        return _clip(ctx.workspace.git("show", "--stat", "--patch", rev))


class GitBlameInput(ToolInput):
    path: str
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class GitBlame(Tool[GitBlameInput, TextOutput]):
    name = "git_blame"
    description = "Show which commit last changed each line of a file (at the base commit)."
    category = ToolCategory.GIT
    input_model = GitBlameInput
    output_model = TextOutput

    def execute(self, args: GitBlameInput, ctx: ToolContext) -> TextOutput:
        ctx.workspace.resolve(args.path, must_exist=True)
        rng = f"{args.start_line},{args.end_line}" if args.end_line else f"{args.start_line},"
        return _clip(
            ctx.workspace.git("blame", "-s", "-L", rng, ctx.workspace.base_commit, "--", args.path)
        )


# ----------------------------------------------------------------------------- patch


class ApplyPatchInput(ToolInput):
    patch: str = Field(min_length=10, description="unified diff with a/ and b/ prefixes")


class ApplyPatchOutput(ToolOutput):
    files_changed: list[str]


class ApplyPatch(Tool[ApplyPatchInput, ApplyPatchOutput]):
    name = "apply_patch"
    description = "Apply a unified diff to the working tree (validated, then git apply)."
    category = ToolCategory.EDIT
    input_model = ApplyPatchInput
    output_model = ApplyPatchOutput

    def execute(self, args: ApplyPatchInput, ctx: ToolContext) -> ApplyPatchOutput:
        try:
            files = ctx.workspace.apply_patch(args.patch)
        except WorkspaceError as e:
            raise ToolError(str(e)) from e
        return ApplyPatchOutput(files_changed=files)
