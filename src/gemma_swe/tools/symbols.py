"""Symbol lookup: AST-based for Python, regex fallback for other languages."""

from __future__ import annotations

import ast
import re

from pydantic import Field

from gemma_swe.tools.base import Tool, ToolCategory, ToolContext, ToolError, ToolInput, ToolOutput
from gemma_swe.tools.filesystem import iter_files, read_text


class FindSymbolInput(ToolInput):
    name: str = Field(
        min_length=1, description="function/class/method name, e.g. 'mean' or 'Cls.method'"
    )
    max_results: int = Field(default=20, ge=1, le=200)


class SymbolLocation(ToolOutput):
    path: str
    line: int
    end_line: int
    kind: str
    qualified_name: str
    signature: str


class FindSymbolOutput(ToolOutput):
    definitions: list[SymbolLocation]


def _python_definitions(source: str) -> list[tuple[str, str, int, int, str]]:
    """(qualified_name, kind, line, end_line, signature) for every def/class."""
    tree = ast.parse(source)
    out: list[tuple[str, str, int, int, str]] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                qual = f"{prefix}{child.name}"
                if isinstance(child, ast.ClassDef):
                    kind, sig = "class", f"class {child.name}"
                else:
                    kind = "method" if prefix else "function"
                    sig = f"def {child.name}({ast.unparse(child.args)})"
                out.append((qual, kind, child.lineno, child.end_lineno or child.lineno, sig))
                visit(child, qual + ".")

    visit(tree, "")
    return out


_GENERIC_DEF = (
    r"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|func|fn|interface|type)\s+{name}\b"
)


class FindSymbol(Tool[FindSymbolInput, FindSymbolOutput]):
    name = "find_symbol"
    description = "Find where a function, class or method is defined (AST-based for Python)."
    category = ToolCategory.REPOSITORY
    input_model = FindSymbolInput
    output_model = FindSymbolOutput

    def execute(self, args: FindSymbolInput, ctx: ToolContext) -> FindSymbolOutput:
        found: list[SymbolLocation] = []
        generic = re.compile(_GENERIC_DEF.format(name=re.escape(args.name.split(".")[-1])))
        for path in iter_files(ctx.workspace):
            rel = ctx.workspace.relative(path)
            try:
                text = read_text(path)
            except ToolError:
                continue
            if rel.endswith(".py"):
                try:
                    defs = _python_definitions(text)
                except SyntaxError:
                    defs = []
                for qual, kind, line, end, sig in defs:
                    if (
                        qual == args.name
                        or qual.endswith("." + args.name)
                        or (qual.split(".")[-1] == args.name)
                    ):
                        found.append(
                            SymbolLocation(
                                path=rel,
                                line=line,
                                end_line=end,
                                kind=kind,
                                qualified_name=qual,
                                signature=sig,
                            )
                        )
            else:
                for i, line_text in enumerate(text.splitlines(), 1):
                    if generic.match(line_text):
                        found.append(
                            SymbolLocation(
                                path=rel,
                                line=i,
                                end_line=i,
                                kind="unknown",
                                qualified_name=args.name,
                                signature=line_text.strip()[:200],
                            )
                        )
            if len(found) >= args.max_results:
                break
        return FindSymbolOutput(definitions=found[: args.max_results])
