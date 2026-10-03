"""Efficiency views beyond per-metric medians: cost-normalised outcomes."""

from __future__ import annotations

from collections.abc import Sequence

from gemma_swe.evaluation.metrics import TaskResult, first_samples
from gemma_swe.evaluation.stats import iqr


def efficiency_summary(results: Sequence[TaskResult]) -> dict[str, float | None]:
    """Resolution per unit of compute. ``None`` where undefined (no scored tasks / no tokens)."""
    per_task = first_samples(results)
    if not per_task:
        return {}
    scored = [r for r in per_task if r.status == "evaluated"]
    resolved = sum(1 for r in scored if r.resolved)
    tokens = sum(r.tokens for r in per_task)
    seconds = sum(r.wall_clock_s for r in per_task)
    calls = sum(r.tool_calls for r in per_task)
    tok = [float(r.tokens) for r in per_task]
    q1, q3 = iqr(tok)
    return {
        "resolved_per_million_tokens": (resolved / tokens * 1e6) if tokens and scored else None,
        "resolved_per_hour": (resolved / seconds * 3600) if seconds and scored else None,
        "tool_calls_per_resolved": (calls / resolved) if resolved else None,
        "tokens_p25": q1,
        "tokens_p75": q3,
        "tokens_p90": sorted(tok)[min(len(tok) - 1, int(0.9 * len(tok)))],
    }
