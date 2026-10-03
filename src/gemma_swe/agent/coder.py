"""Implementation stage instructions."""

from __future__ import annotations

from gemma_swe.agent.planner import Plan

CODE_INSTRUCTIONS = """\
Stage: CODE. Implement the fix with edit_file (preferred), apply_patch or write_file.
Make the smallest change that fixes the root cause. Re-read code after editing if unsure.
When your edits are complete:
<action>{"tool": "done_editing", "args": {"summary": "..."}}</action>"""


def code_prompt(plan: Plan | None, notes: str = "") -> str:
    if plan is None:
        return CODE_INSTRUCTIONS + (f"\n\nYour exploration notes:\n{notes}" if notes else "")
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(plan.steps, 1))
    return (
        f"{CODE_INSTRUCTIONS}\n\nYour plan:\nSummary: {plan.summary}\n"
        f"Root cause: {plan.root_cause}\nFiles: {', '.join(plan.files_to_change)}\nSteps:\n{steps}"
    )
