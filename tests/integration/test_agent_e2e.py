"""End-to-end agent runs on the Level-1 benchmark with the scripted mock provider.

These test the *pipeline* (termination, repair, logging, trajectories, replay, leakage
guards) — not model quality.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gemma_swe.agent.events import EventLogger
from gemma_swe.agent.orchestrator import Orchestrator
from gemma_swe.agent.replay import replay
from gemma_swe.agent.runner import run_task
from gemma_swe.datasets.schema import TerminationReason, Trajectory
from gemma_swe.datasets.trajectories import CorruptTrajectoryError, TrajectoryStore
from gemma_swe.environment.repository import Workspace
from gemma_swe.environment.sandbox import LocalSandbox
from gemma_swe.models.inference import build_provider
from gemma_swe.models.mock import MockProvider
from gemma_swe.tools.base import ToolContext
from gemma_swe.tools.sandbox import default_registry

pytestmark = pytest.mark.integration


def _run(smoke_config, unit_tasks, unit_bench, task_id, *overrides, provider=None, log_dir=None):  # type: ignore[no-untyped-def]
    cfg = smoke_config(*overrides)
    prov = provider or build_provider(cfg.model)
    return run_task(
        unit_tasks[task_id], cfg, prov, source_base=unit_bench, log_dir=log_dir, keep_workspace=True
    ), prov


@pytest.mark.parametrize("mode", ["structured", "unconstrained", "prompt_only"])
def test_mean_fixed_in_every_mode(smoke_config, unit_tasks, unit_bench, mode) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(smoke_config, unit_tasks, unit_bench, "minicalc-mean", f"agent.mode={mode}")
    traj = run.result.trajectory
    assert traj.termination_reason is TerminationReason.SUCCESS
    assert "+    return sum(xs) / len(xs)" in traj.final_patch
    assert traj.resolved is None  # resolution is the evaluator's job


def test_repair_loop(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(smoke_config, unit_tasks, unit_bench, "minicalc-clamp")
    traj = run.result.trajectory
    assert traj.usage.repair_iterations == 1
    summaries = [t.summary() for t in traj.execution.tests]
    assert summaries[0] == "4 passed"  # baseline
    assert "collection error" in summaries[1]  # broken first attempt
    assert summaries[-1] == "4 passed"  # repaired
    assert "max(lo, min(hi, x))" in traj.final_patch


def test_max_repairs_terminates(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(smoke_config, unit_tasks, unit_bench, "minicalc-clamp", "agent.max_repairs=0")
    assert run.result.trajectory.termination_reason is TerminationReason.MAX_REPAIRS


def test_no_repair_loop_ablation(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(
        smoke_config, unit_tasks, unit_bench, "minicalc-clamp", "agent.components.repair_loop=false"
    )
    traj = run.result.trajectory
    assert traj.usage.repair_iterations == 0
    assert "collection error" in traj.execution.tests[-1].summary()


def test_invalid_action_recovered(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(smoke_config, unit_tasks, unit_bench, "minicalc-slugify")
    traj = run.result.trajectory
    assert traj.usage.invalid_actions == 1
    assert traj.steps[1].action == "invalid" and not traj.steps[1].ok
    assert traj.termination_reason is TerminationReason.SUCCESS


def test_unscripted_task_gives_up(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(smoke_config, unit_tasks, unit_bench, "minicalc-clamp", "agent.mode=prompt_only")
    assert run.result.trajectory.termination_reason is TerminationReason.GAVE_UP
    assert run.result.trajectory.final_patch == ""


def _looping_provider() -> MockProvider:
    step = '<action>{"tool": "read_file", "args": {"path": "README.md"}}</action>'
    return MockProvider(default=[step] * 1000)


def test_infinite_loop_hits_max_steps(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(
        smoke_config,
        unit_tasks,
        unit_bench,
        "minicalc-mean",
        "agent.mode=unconstrained",
        "agent.max_steps=12",
        provider=_looping_provider(),
    )
    assert run.result.trajectory.termination_reason is TerminationReason.MAX_STEPS


def test_tool_call_budget(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(
        smoke_config,
        unit_tasks,
        unit_bench,
        "minicalc-mean",
        "agent.mode=unconstrained",
        "agent.max_tool_calls=3",
        provider=_looping_provider(),
    )
    traj = run.result.trajectory
    assert traj.termination_reason is TerminationReason.BUDGET_EXCEEDED
    assert traj.usage.tool_calls == 3


def test_wall_clock_timeout(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(
        smoke_config,
        unit_tasks,
        unit_bench,
        "minicalc-mean",
        "agent.wall_clock_timeout_s=0.0001",
        provider=_looping_provider(),
    )
    assert run.result.trajectory.termination_reason is TerminationReason.TIMEOUT


def test_garbage_model_is_unrecoverable(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(
        smoke_config,
        unit_tasks,
        unit_bench,
        "minicalc-mean",
        "agent.max_invalid_actions=3",
        provider=MockProvider(default=["I refuse to use the format"] * 50),
    )
    traj = run.result.trajectory
    assert traj.termination_reason is TerminationReason.UNRECOVERABLE_ERROR
    assert traj.usage.invalid_actions == 3


def test_hidden_eval_data_never_reaches_the_model(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    task = unit_tasks["minicalc-mean"]
    for mode in ("structured", "prompt_only"):
        run, prov = _run(
            smoke_config, unit_tasks, unit_bench, "minicalc-mean", f"agent.mode={mode}"
        )
        prompts = "\n".join(m.content for call in prov.calls for m in call)
        assert "test_mean" not in prompts
        assert task.hidden.test_patch not in prompts
        assert "fail_to_pass" not in prompts
        assert run.result.trajectory.task.hidden is None


def test_trajectory_roundtrip_and_store(smoke_config, unit_tasks, unit_bench, tmp_path) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(smoke_config, unit_tasks, unit_bench, "minicalc-mean")
    traj = run.result.trajectory
    assert Trajectory.model_validate_json(traj.model_dump_json()) == traj
    store = TrajectoryStore(tmp_path / "t.jsonl")
    store.append(traj)
    store.append(traj)
    assert len(store.load()) == 2 and list(store.by_task()) == ["minicalc-mean"]
    with (tmp_path / "t.jsonl").open("a") as f:
        f.write('{"truncated": \n')
    with pytest.raises(CorruptTrajectoryError, match=":3"):
        store.load()


def test_trajectory_rejects_leaked_hidden_task(smoke_config, unit_tasks, unit_bench) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run(smoke_config, unit_tasks, unit_bench, "minicalc-mean")
    data = json.loads(run.result.trajectory.model_dump_json())
    data["task"] = json.loads(unit_tasks["minicalc-mean"].model_dump_json())
    with pytest.raises(ValueError, match="hidden"):
        Trajectory.model_validate(data)


def test_replay_reproduces_final_patch(smoke_config, unit_tasks, unit_bench, tmp_path) -> None:  # type: ignore[no-untyped-def]
    for task_id in ("minicalc-mean", "minicalc-clamp"):
        run, _ = _run(smoke_config, unit_tasks, unit_bench, task_id)
        traj = run.result.trajectory
        task = unit_tasks[task_id]
        cfg = smoke_config()
        ws = Workspace.prepare(task, tmp_path / f"replay-{task_id}", source_base=unit_bench)
        ctx = ToolContext(
            workspace=ws,
            task=task.public(),
            config=cfg,
            sandbox_factory=lambda ws=ws, cfg=cfg: LocalSandbox(ws.root, cfg.sandbox),
        )
        report = replay(traj, ctx, default_registry())
        assert report.ok, report.mismatches
        assert report.steps_replayed > 0
        if ctx.sandbox:
            ctx.sandbox.close()


def test_structured_logs_cover_lifecycle(smoke_config, unit_tasks, unit_bench, tmp_path) -> None:  # type: ignore[no-untyped-def]
    _run(smoke_config, unit_tasks, unit_bench, "minicalc-clamp", log_dir=tmp_path / "logs")
    events = [
        json.loads(line)["event"]
        for line in (tmp_path / "logs" / "events.jsonl").read_text().splitlines()
    ]
    for required in (
        "TASK_STARTED",
        "REPOSITORY_ANALYSIS",
        "TOOL_CALL",
        "TOOL_RESULT",
        "PLAN_CREATED",
        "PATCH_GENERATED",
        "TEST_STARTED",
        "TEST_RESULT",
        "REPAIR_STARTED",
        "FINAL_PATCH",
        "TASK_COMPLETED",
    ):
        assert required in events, required
    assert events[0] == "TASK_STARTED" and events[-1] == "TASK_COMPLETED"


def test_stage_tool_restrictions(smoke_config, unit_tasks, unit_bench, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Editing during EXPLORE is refused (structured mode enforces stage tool sets)."""
    edit = '<action>{"tool": "write_file", "args": {"path": "x.py", "content": "1"}}</action>'
    prov = MockProvider(default=[edit, '<action>{"tool": "give_up", "args": {}}</action>'])
    cfg = smoke_config()
    ws = Workspace.prepare(unit_tasks["minicalc-mean"], tmp_path / "w", source_base=unit_bench)
    ctx = ToolContext(
        workspace=ws,
        task=unit_tasks["minicalc-mean"].public(),
        config=cfg,
        sandbox_factory=lambda: LocalSandbox(ws.root, cfg.sandbox),
    )
    result = Orchestrator(cfg, prov, ctx, EventLogger(None, run_id="t")).run()
    write_steps = [s for s in result.trajectory.steps if s.action == "write_file"]
    assert write_steps and write_steps[0].observation["error_type"] == "not_permitted"
    assert not (Path(ws.root) / "x.py").exists()
    if ctx.sandbox:
        ctx.sandbox.close()
