"""Repository inspection and file editing tools."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from pydantic import Field

from gemma_swe.environment.repository import PathViolation, Workspace, matches_any
from gemma_swe.tools.base import Tool, ToolCategory, ToolContext, ToolError, ToolInput, ToolOutput

MAX_READ_BYTES = 400_000
_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    ".tox",
    "build",
    "dist",
}


def iter_files(ws: Workspace, under: Path | None = None) -> Iterator[Path]:
    """All regular files (sorted, deterministic), skipping VCS/cache dirs and denied paths."""
    base = under or ws.root
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_symlink():
                continue
            rel = ws.relative(path)
            if matches_any(rel, ws.denied_globs):
                continue
            yield path


def read_text(path: Path) -> str:
    data = path.read_bytes()[:MAX_READ_BYTES]
    if b"\x00" in data[:8192]:
        raise ToolError(f"{path.name} looks like a binary file")
    return data.decode("utf-8", errors="replace")


# ----------------------------------------------------------------------------- list_files


class ListFilesInput(ToolInput):
    path: str = Field(default=".", description="directory relative to the repository root")
    pattern: str = Field(default="*", description="glob on the relative path, e.g. '*.py'")
    max_results: int = Field(default=200, ge=1, le=2000)


class ListFilesOutput(ToolOutput):
    files: list[str]
    truncated: bool


class ListFiles(Tool[ListFilesInput, ListFilesOutput]):
    name = "list_files"
    description = "List files under a directory, optionally filtered by a glob pattern."
    category = ToolCategory.REPOSITORY
    input_model = ListFilesInput
    output_model = ListFilesOutput

    def execute(self, args: ListFilesInput, ctx: ToolContext) -> ListFilesOutput:
        base = ctx.workspace.resolve(args.path, must_exist=True)
        if not base.is_dir():
            raise ToolError(f"{args.path} is not a directory")
        out: list[str] = []
        for p in iter_files(ctx.workspace, base):
            rel = ctx.workspace.relative(p)
            if matches_any(rel, [args.pattern, f"**/{args.pattern}"]):
                out.append(rel)
                if len(out) > args.max_results:
                    return ListFilesOutput(files=out[: args.max_results], truncated=True)
        return ListFilesOutput(files=out, truncated=False)


# ----------------------------------------------------------------------------- read_file


class ReadFileInput(ToolInput):
    path: str
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class ReadFileOutput(ToolOutput):
    path: str
    start_line: int
    end_line: int
    total_lines: int
    content: str  # lines prefixed with line numbers


class ReadFile(Tool[ReadFileInput, ReadFileOutput]):
    name = "read_file"
    description = "Read a text file (optionally a line range). Output lines are numbered."
    category = ToolCategory.REPOSITORY
    input_model = ReadFileInput
    output_model = ReadFileOutput

    def execute(self, args: ReadFileInput, ctx: ToolContext) -> ReadFileOutput:
        path = ctx.workspace.resolve(args.path, must_exist=True)
        if not path.is_file():
            raise ToolError(f"{args.path} is not a file")
        lines = read_text(path).splitlines()
        end = min(args.end_line or len(lines), len(lines))
        if args.start_line > max(end, 1):
            raise ToolError(f"start_line {args.start_line} is past end of file ({len(lines)})")
        width = len(str(end))
        body = "\n".join(f"{i:>{width}}| {lines[i - 1]}" for i in range(args.start_line, end + 1))
        return ReadFileOutput(
            path=args.path,
            start_line=args.start_line,
            end_line=end,
            total_lines=len(lines),
            content=body,
        )


# ----------------------------------------------------------------------------- structure


class StructureInput(ToolInput):
    max_depth: int = Field(default=3, ge=1, le=8)
    max_entries: int = Field(default=400, ge=10, le=5000)


class StructureOutput(ToolOutput):
    tree: str
    file_count: int
    truncated: bool


class GetRepositoryStructure(Tool[StructureInput, StructureOutput]):
    name = "get_repository_structure"
    description = "Show the repository directory tree up to a depth."
    category = ToolCategory.REPOSITORY
    input_model = StructureInput
    output_model = StructureOutput

    def execute(self, args: StructureInput, ctx: ToolContext) -> StructureOutput:
        files = [ctx.workspace.relative(p) for p in iter_files(ctx.workspace)]
        entries: list[str] = []
        seen: set[str] = set()
        for rel in files:
            parts = rel.split("/")
            for depth in range(1, min(len(parts), args.max_depth) + 1):
                key = "/".join(parts[:depth])
                if key in seen:
                    continue
                seen.add(key)
                is_dir = depth < len(parts)
                entries.append("  " * (depth - 1) + parts[depth - 1] + ("/" if is_dir else ""))
        truncated = len(entries) > args.max_entries
        return StructureOutput(
            tree="\n".join(entries[: args.max_entries]), file_count=len(files), truncated=truncated
        )


# ----------------------------------------------------------------------------- write / edit


class WriteFileInput(ToolInput):
    path: str
    content: str


class WriteFileOutput(ToolOutput):
    path: str
    bytes_written: int
    created: bool


class WriteFile(Tool[WriteFileInput, WriteFileOutput]):
    name = "write_file"
    description = "Create or overwrite a file with the given content."
    category = ToolCategory.EDIT
    input_model = WriteFileInput
    output_model = WriteFileOutput
    deterministic = True

    def execute(self, args: WriteFileInput, ctx: ToolContext) -> WriteFileOutput:
        path = ctx.workspace.resolve(args.path)
        if path.is_dir():
            raise ToolError(f"{args.path} is a directory")
        created = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content)
        return WriteFileOutput(
            path=args.path, bytes_written=len(args.content.encode()), created=created
        )


class EditFileInput(ToolInput):
    path: str
    old_str: str = Field(min_length=1, description="exact text to replace; must be unique")
    new_str: str


class EditFileOutput(ToolOutput):
    path: str
    replaced_at_line: int
    snippet: str


class EditFile(Tool[EditFileInput, EditFileOutput]):
    name = "edit_file"
    description = (
        "Replace one exact, unique occurrence of old_str with new_str in a file. "
        "Include enough surrounding lines in old_str to make it unique."
    )
    category = ToolCategory.EDIT
    input_model = EditFileInput
    output_model = EditFileOutput

    def execute(self, args: EditFileInput, ctx: ToolContext) -> EditFileOutput:
        path = ctx.workspace.resolve(args.path, must_exist=True)
        text = read_text(path)
        count = text.count(args.old_str)
        if count == 0:
            raise ToolError("old_str not found; re-read the file and copy the text exactly")
        if count > 1:
            raise ToolError(f"old_str occurs {count} times; add context to make it unique")
        idx = text.index(args.old_str)
        new_text = text.replace(args.old_str, args.new_str, 1)
        path.write_text(new_text)
        line = text[:idx].count("\n") + 1
        lines = new_text.splitlines()
        lo, hi = max(0, line - 3), min(len(lines), line + args.new_str.count("\n") + 3)
        snippet = "\n".join(f"{i + 1}| {lines[i]}" for i in range(lo, hi))
        return EditFileOutput(path=args.path, replaced_at_line=line, snippet=snippet)


__all__ = [
    "EditFile",
    "GetRepositoryStructure",
    "ListFiles",
    "PathViolation",
    "ReadFile",
    "WriteFile",
    "iter_files",
    "read_text",
]
