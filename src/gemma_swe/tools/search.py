"""Code search and symbol lookup."""

from __future__ import annotations

import re

from pydantic import Field

from gemma_swe.environment.repository import matches_any
from gemma_swe.tools.base import Tool, ToolCategory, ToolContext, ToolError, ToolInput, ToolOutput
from gemma_swe.tools.filesystem import iter_files, read_text


class SearchCodeInput(ToolInput):
    query: str = Field(min_length=1)
    regex: bool = False
    case_sensitive: bool = True
    file_pattern: str = Field(default="*", description="glob, e.g. '*.py'")
    max_results: int = Field(default=50, ge=1, le=500)


class SearchMatch(ToolOutput):
    path: str
    line: int
    text: str


class SearchCodeOutput(ToolOutput):
    matches: list[SearchMatch]
    files_searched: int
    truncated: bool


class SearchCode(Tool[SearchCodeInput, SearchCodeOutput]):
    name = "search_code"
    description = "Search file contents for a string or regex. Returns path, line and text."
    category = ToolCategory.REPOSITORY
    input_model = SearchCodeInput
    output_model = SearchCodeOutput

    def execute(self, args: SearchCodeInput, ctx: ToolContext) -> SearchCodeOutput:
        flags = 0 if args.case_sensitive else re.IGNORECASE
        try:
            pattern = re.compile(args.query if args.regex else re.escape(args.query), flags)
        except re.error as e:
            raise ToolError(f"invalid regex: {e}") from e
        matches: list[SearchMatch] = []
        searched = 0
        for path in iter_files(ctx.workspace):
            rel = ctx.workspace.relative(path)
            if not matches_any(rel, [args.file_pattern, f"**/{args.file_pattern}"]):
                continue
            try:
                text = read_text(path)
            except ToolError:
                continue
            searched += 1
            for i, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    matches.append(SearchMatch(path=rel, line=i, text=line.strip()[:300]))
                    if len(matches) > args.max_results:
                        return SearchCodeOutput(
                            matches=matches[: args.max_results],
                            files_searched=searched,
                            truncated=True,
                        )
        return SearchCodeOutput(matches=matches, files_searched=searched, truncated=False)
