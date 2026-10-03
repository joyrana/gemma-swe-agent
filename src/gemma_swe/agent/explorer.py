"""Exploration stage: seed context from retrieval, then let the model navigate."""

from __future__ import annotations

from gemma_swe.agent.retrieval import RetrievedFile, retrieve_files
from gemma_swe.datasets.schema import Task
from gemma_swe.environment.repository import Workspace


def seed_context(ws: Workspace, task: Task, top_k: int) -> tuple[str, list[RetrievedFile]]:
    hits = retrieve_files(ws, task.issue, top_k=top_k)
    if not hits:
        return "", []
    lines = "\n".join(f"- {h.path}" for h in hits)
    return f"Files that look relevant (lexical search; verify yourself):\n{lines}", hits


EXPLORE_INSTRUCTIONS = """\
Stage: EXPLORE. Locate the code responsible for the issue. Use search_code, find_symbol and
read_file. Read the relevant functions fully before deciding. Do not edit files yet."""

EXPLORE_NO_PLAN_EXIT = """\
When you know what to change, end exploration:
<action>{"tool": "start_coding", "args": {"notes": "root cause and intended fix"}}</action>"""
