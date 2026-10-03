"""The single-shot (prompt-only) prompt, shared by the E0/E2 agent and single-step RL so that
training and evaluation see byte-identical prompts."""

from __future__ import annotations

from gemma_swe.agent import prompts
from gemma_swe.agent.retrieval import retrieve_files
from gemma_swe.config import Config
from gemma_swe.datasets.schema import Task
from gemma_swe.environment.repository import Workspace
from gemma_swe.models.interface import Message
from gemma_swe.tools.filesystem import read_text

SINGLE_SHOT_SYSTEM = "You are a careful software engineer."


def single_shot_messages(
    ws: Workspace, task: Task, config: Config
) -> tuple[list[Message], list[str], list[str]]:
    """Returns (messages, retrieved file paths, non-fatal errors)."""
    hits = retrieve_files(ws, task.issue, top_k=config.agent.retrieval_top_k, exclude_tests=True)
    files, errors = [], []
    for h in hits:
        try:
            files.append((h.path, read_text(ws.resolve(h.path))))
        except Exception as e:  # unreadable file: skip, but record why
            errors.append(f"retrieval skipped {h.path}: {e}")
    m = config.model
    budget_chars = max(2000, (m.max_context_tokens - m.max_new_tokens) * 3)
    context = prompts.file_context(files, budget_chars)
    messages = [
        Message(role="system", content=SINGLE_SHOT_SYSTEM),
        Message(
            role="user",
            content=prompts.task_prompt(task, context) + "\n\n" + prompts.SINGLE_SHOT_INSTRUCTIONS,
        ),
    ]
    return messages, [h.path for h in hits], errors
