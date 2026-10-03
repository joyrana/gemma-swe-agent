"""Exploration stage: seed context from retrieval, then let the model navigate."""

from __future__ import annotations

from gemma_swe.agent.retrieval import RetrievedFile, retrieve_files
from gemma_swe.datasets.schema import Task
from gemma_swe.environment.repository import Workspace
from gemma_swe.tools.base import ToolError
from gemma_swe.tools.filesystem import read_text
from gemma_swe.tools.symbols import _python_definitions

MAX_OUTLINE_DEFS = 20


def repo_map(ws: Workspace, paths: list[str]) -> str:
    """Compact outline (signatures + line numbers) of the given Python files."""
    blocks = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        try:
            defs = _python_definitions(read_text(ws.resolve(path)))
        except (ToolError, SyntaxError, OSError):
            continue
        if defs:
            lines = [f"  L{line}: {sig}" for _, _, line, _, sig in defs[:MAX_OUTLINE_DEFS]]
            blocks.append(f"{path}\n" + "\n".join(lines))
    return "Repository map:\n" + "\n".join(blocks) if blocks else ""


def seed_context(ws: Workspace, task: Task, top_k: int) -> tuple[str, list[RetrievedFile]]:
    hits = retrieve_files(ws, task.issue, top_k=top_k)
    if not hits:
        return "", []
    lines = "\n".join(f"- {h.path}" for h in hits)
    outline = repo_map(ws, [h.path for h in hits])
    text = f"Files that look relevant (lexical search; verify yourself):\n{lines}"
    return f"{text}\n\n{outline}" if outline else text, hits


EXPLORE_INSTRUCTIONS = """\
Stage: EXPLORE. Locate the code responsible for the issue. Use search_code, find_symbol and
read_file. Read the relevant functions fully before deciding. Do not edit source files yet.
If the behaviour is unclear, you may confirm it later with a reproduction script in the
scratch directory (run_script) during CODE or DEBUG."""

EXPLORE_NO_PLAN_EXIT = """\
When you know what to change, end exploration:
<action>{"tool": "start_coding", "args": {"notes": "root cause and intended fix"}}</action>"""
