"""Run one task attempt end-to-end: workspace → sandbox → agent → trajectory → cleanup."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gemma_swe.agent.events import EventLogger
from gemma_swe.agent.orchestrator import AgentResult, Orchestrator, new_run_id
from gemma_swe.config import Config
from gemma_swe.datasets.schema import Task
from gemma_swe.environment.repository import Workspace
from gemma_swe.environment.sandbox import Sandbox, create_sandbox
from gemma_swe.models.interface import ModelProvider
from gemma_swe.tools.base import ToolContext


@dataclass
class TaskRun:
    result: AgentResult
    workspace: Workspace
    run_id: str


def run_task(
    task: Task,
    config: Config,
    provider: ModelProvider,
    *,
    log_dir: Path | None = None,
    sample_index: int = 0,
    source_base: Path | None = None,
    keep_workspace: bool | None = None,
) -> TaskRun:
    """The agent only ever receives ``task.public()``; hidden evaluation data stays here."""
    sb_cfg = config.sandbox
    ws = Workspace.prepare(
        task,
        Path(sb_cfg.workspace_root),
        denied_globs=sb_cfg.denied_paths,
        scratch_dir=config.agent.scratch_dir,
        source_base=source_base,
    )
    sandbox_holder: list[Sandbox] = []

    def factory() -> Sandbox:
        sb = create_sandbox(ws.root, sb_cfg, instance_id=task.task_id, diff_provider=ws.diff)
        sandbox_holder.append(sb)
        for cmd in task.setup_commands:
            sb.run(cmd)
        return sb

    run_id = new_run_id()
    logger = EventLogger(
        log_dir,
        run_id=run_id,
        jsonl=config.tracking.log_jsonl,
        human=config.tracking.log_human_readable,
    )
    ctx = ToolContext(workspace=ws, task=task.public(), config=config, sandbox_factory=factory)
    try:
        result = Orchestrator(config, provider, ctx, logger, sample_index=sample_index).run()
    finally:
        for sb in sandbox_holder:
            sb.close()
        logger.close()
        keep = sb_cfg.keep_workspaces if keep_workspace is None else keep_workspace
        if not keep:
            ws.destroy()
    return TaskRun(result=result, workspace=ws, run_id=run_id)
