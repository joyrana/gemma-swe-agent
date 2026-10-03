"""Agent orchestrator: runs one task attempt in one of three modes (research spec §4).

* ``prompt_only``   — BM25 context → one generation → unified diff (E0/E2 baseline)
* ``unconstrained`` — one ReAct loop over the enabled tools (E1/E3–E7)
* ``structured``    — explore → plan → code → execute ⇄ debug → review (E8)

Every model call, tool call, stage transition, test run and repair is (a) a trajectory
``Step`` and (b) an event. All modes share one tool loop, one budget check, and one
finalization path so that ablations differ only in structure, not in plumbing.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from gemma_swe.agent import debugger, explorer, prompts
from gemma_swe.agent.actions import ActionParseError, extract_patch, parse_action
from gemma_swe.agent.coder import code_prompt
from gemma_swe.agent.events import EventLogger, EventType
from gemma_swe.agent.planner import PLAN_INSTRUCTIONS, parse_plan
from gemma_swe.agent.retrieval import retrieve_files
from gemma_swe.agent.reviewer import review_patch
from gemma_swe.agent.state import AgentState, check_budget
from gemma_swe.config import Config
from gemma_swe.datasets.schema import (
    ExecutionSummary,
    Stage,
    Step,
    TerminationReason,
    Trajectory,
)
from gemma_swe.environment.execution import TestRunResult
from gemma_swe.environment.repository import WorkspaceError
from gemma_swe.models.interface import Generation, Message, ModelError, ModelProvider
from gemma_swe.tools.base import ErrorType, ToolCategory, ToolContext, ToolInvocation, ToolRegistry
from gemma_swe.tools.filesystem import read_text
from gemma_swe.tools.sandbox import default_registry, registry_for

STAGE_LIMIT = "__stage_limit__"
EDIT_TOOLS = frozenset({"edit_file", "write_file", "apply_patch", "reset_sandbox"})


class StopAgent(Exception):
    def __init__(self, reason: TerminationReason) -> None:
        super().__init__(reason.value)
        self.reason = reason


@dataclass
class AgentResult:
    state: AgentState
    trajectory: Trajectory


class Orchestrator:
    def __init__(
        self,
        config: Config,
        provider: ModelProvider,
        ctx: ToolContext,
        logger: EventLogger,
        *,
        sample_index: int = 0,
        registry: ToolRegistry | None = None,
    ) -> None:
        self.config = config
        self.cfg = config.agent
        self.provider = provider
        self.ctx = ctx
        self.log = logger
        self.sample_index = sample_index
        self.registry = registry or registry_for(self.cfg.components, mode=self.cfg.mode)
        self._system_tools = default_registry()

    # ================================================================== public

    def run(self) -> AgentResult:
        task = self.ctx.task
        state = AgentState(task=task, mode=self.cfg.mode, issue=task.issue)
        self.provider.begin_task(task.task_id, mode=self.cfg.mode, sample=self.sample_index)
        self.log.emit(
            EventType.TASK_STARTED,
            task_id=task.task_id,
            mode=self.cfg.mode,
            model=self.provider.info.name,
            tools=self.registry.names(),
        )
        try:
            if self.cfg.mode == "prompt_only":
                self._single_shot(state)
            elif self.cfg.mode == "unconstrained":
                self._unconstrained(state)
            else:
                self._structured(state)
        except StopAgent as stop:
            state.termination_reason = stop.reason
        except ModelError as e:
            state.errors.append(f"model error: {e}")
            state.termination_reason = TerminationReason.UNRECOVERABLE_ERROR
            self.log.emit(EventType.ERROR, kind="model", error=str(e))
        return self._finalize(state)

    # ================================================================== modes

    def _single_shot(self, state: AgentState) -> None:
        state.stage = Stage.SINGLE_SHOT
        ws = self.ctx.workspace
        hits = retrieve_files(ws, state.issue, top_k=self.cfg.retrieval_top_k, exclude_tests=True)
        files = []
        for h in hits:
            try:
                files.append((h.path, read_text(ws.resolve(h.path))))
            except Exception as e:  # unreadable file: skip, but record why
                state.errors.append(f"retrieval skipped {h.path}: {e}")
        state.selected_files = [h.path for h in hits]
        budget_chars = max(
            2000, (self.config.model.max_context_tokens - self.config.model.max_new_tokens) * 3
        )
        context = prompts.file_context(files, budget_chars)
        self.log.emit(EventType.REPOSITORY_ANALYSIS, retrieved=state.selected_files)
        state.messages = [
            Message(role="system", content="You are a careful software engineer."),
            Message(
                role="user",
                content=prompts.task_prompt(state.task, context)
                + "\n\n"
                + prompts.SINGLE_SHOT_INSTRUCTIONS,
            ),
        ]
        started = datetime.now(UTC)
        gen = self._generate(state)
        patch = extract_patch(gen.text)
        if patch is None:
            state.invalid_actions += 1
            self._record(
                state,
                "submit_patch",
                {},
                {"error": "no patch found"},
                gen,
                started,
                ok=False,
                error="no <patch> block in output",
            )
            state.termination_reason = TerminationReason.GAVE_UP
            return
        try:
            changed = ws.apply_patch(patch)
            self._record(
                state, "submit_patch", {"patch": patch}, {"files_changed": changed}, gen, started
            )
            state.patches.append(ws.diff())
        except WorkspaceError as e:
            state.failed_commands += 1
            self._record(
                state,
                "submit_patch",
                {"patch": patch},
                {"error": str(e)},
                gen,
                started,
                ok=False,
                error=str(e),
            )
            state.termination_reason = TerminationReason.GAVE_UP

    def _unconstrained(self, state: AgentState) -> None:
        state.stage = Stage.LOOP
        comps = self.cfg.components
        self._start_conversation(
            state, self.registry, ["finish", "give_up"], extra=self._baseline(state)
        )
        while True:
            action, _ = self._tool_loop(
                state, Stage.LOOP, self.registry, {"finish", "give_up"}, self.cfg.max_steps
            )
            if action == "give_up":
                state.termination_reason = TerminationReason.GAVE_UP
                return
            if action == STAGE_LIMIT:
                raise StopAgent(TerminationReason.MAX_STEPS)
            if not comps.execution_feedback:
                return
            result = self._system_run_tests(state, Stage.EXECUTE)
            if not comps.repair_loop or debugger.is_acceptable(result, state.baseline_tests):
                return
            if state.repair_iterations >= self.cfg.max_repairs:
                state.termination_reason = TerminationReason.MAX_REPAIRS
                return
            state.repair_iterations += 1
            self.log.emit(EventType.REPAIR_STARTED, iteration=state.repair_iterations)
            self._say(
                state,
                debugger.failure_feedback(result, state.baseline_tests)
                + "\n\nKeep working on the fix, then call finish.",
            )

    def _structured(self, state: AgentState) -> None:
        comps = self.cfg.components
        read_reg = self.registry.subset({ToolCategory.REPOSITORY, ToolCategory.GIT})
        if not len(read_reg):  # repository search ablated: read_file/git_diff only
            read_reg = self.registry.only({"read_file", "git_diff"})
        edit_reg = self.registry.subset(
            {ToolCategory.REPOSITORY, ToolCategory.GIT, ToolCategory.EDIT}
        )
        debug_reg = self.registry  # everything enabled
        controls = ["give_up", "done_editing"] + (
            ["submit_plan"] if comps.planning else ["start_coding"]
        )

        # UNDERSTAND
        state.stage = Stage.UNDERSTAND
        baseline_note = self._baseline(state)
        seed = ""
        if comps.repository_search:
            seed, hits = explorer.seed_context(
                self.ctx.workspace, state.task, self.cfg.retrieval_top_k
            )
            state.selected_files = [h.path for h in hits]
            self.log.emit(EventType.REPOSITORY_ANALYSIS, retrieved=state.selected_files)
        state.repository_context = seed
        self._start_conversation(
            state, debug_reg, controls, extra="\n\n".join(x for x in (seed, baseline_note) if x)
        )

        # EXPLORE (+ PLAN)
        state.stage = Stage.EXPLORE
        notes = ""
        if comps.planning:
            self._say(state, explorer.EXPLORE_INSTRUCTIONS + "\n\n" + PLAN_INSTRUCTIONS)
            action, args = self._tool_loop(
                state,
                Stage.EXPLORE,
                read_reg,
                {"submit_plan", "give_up"},
                self.cfg.stage_max_steps,
                validate_exit=self._validate_plan,
            )
            if action == "submit_plan":
                state.current_plan = parse_plan(args)
                self.log.emit(EventType.PLAN_CREATED, plan=state.current_plan.model_dump())
        else:
            self._say(state, explorer.EXPLORE_INSTRUCTIONS + "\n\n" + explorer.EXPLORE_NO_PLAN_EXIT)
            action, args = self._tool_loop(
                state,
                Stage.EXPLORE,
                read_reg,
                {"start_coding", "give_up"},
                self.cfg.stage_max_steps,
            )
            notes = str(args.get("notes", ""))
        if action == "give_up":
            state.termination_reason = TerminationReason.GAVE_UP
            return

        # CODE
        state.stage = Stage.CODE
        self._say(state, code_prompt(state.current_plan, notes))
        action, _ = self._tool_loop(
            state, Stage.CODE, edit_reg, {"done_editing", "give_up"}, self.cfg.stage_max_steps
        )
        if action == "give_up":
            state.termination_reason = TerminationReason.GAVE_UP
            return

        # EXECUTE ⇄ DEBUG
        while comps.execution_feedback:
            result = self._system_run_tests(state, Stage.EXECUTE)
            if debugger.is_acceptable(result, state.baseline_tests) or not comps.repair_loop:
                break
            if state.repair_iterations >= self.cfg.max_repairs:
                state.termination_reason = TerminationReason.MAX_REPAIRS
                break
            state.repair_iterations += 1
            state.stage = Stage.DEBUG
            self.log.emit(EventType.REPAIR_STARTED, iteration=state.repair_iterations)
            self._say(
                state,
                debugger.failure_feedback(result, state.baseline_tests)
                + "\n\n"
                + debugger.DEBUG_INSTRUCTIONS,
            )
            action, _ = self._tool_loop(
                state, Stage.DEBUG, debug_reg, {"done_editing", "give_up"}, self.cfg.stage_max_steps
            )
            if action == "give_up":
                state.termination_reason = TerminationReason.GAVE_UP
                return

    # ================================================================== shared machinery

    def _start_conversation(
        self, state: AgentState, registry: ToolRegistry, controls: list[str], extra: str = ""
    ) -> None:
        state.messages = [
            Message(
                role="system",
                content=prompts.system_prompt(registry.specs(), controls, self.cfg.scratch_dir),
            ),
            Message(role="user", content=prompts.task_prompt(state.task, extra)),
        ]

    def _say(self, state: AgentState, text: str) -> None:
        state.messages = [*state.messages, Message(role="user", content=text)]

    def _prompt_messages(self, state: AgentState) -> list[Message]:
        """Context management: elide old observations, keeping the most recent ones."""
        msgs = list(state.messages)
        obs_idx = [
            i
            for i, m in enumerate(msgs)
            if m.role == "user" and m.content.startswith("Observation from ")
        ]
        for i in obs_idx[: -self.cfg.keep_recent_observations]:
            first = msgs[i].content.split("\n", 1)[0]
            msgs[i] = Message(role="user", content=f"{first} [older observation elided]")
        budget = (self.config.model.max_context_tokens - self.config.model.max_new_tokens) * 4
        while sum(len(m.content) for m in msgs) > budget and len(msgs) > 4:
            # Drop the oldest assistant/observation pair after the task statement.
            del msgs[2:4]
        return msgs

    def _generate(self, state: AgentState) -> Generation:
        reason = check_budget(state, self.cfg)
        if reason is not None:
            raise StopAgent(reason)
        m = self.config.model
        gen = self.provider.generate(
            self._prompt_messages(state),
            max_new_tokens=m.max_new_tokens,
            temperature=m.temperature,
            top_p=m.top_p,
            seed=self.config.experiment.seed * 1000 + self.sample_index * 100 + len(state.steps),
        )
        state.tokens_in += gen.tokens_in
        state.tokens_out += gen.tokens_out
        state.messages = [*state.messages, Message(role="assistant", content=gen.text)]
        self.log.emit(
            EventType.MODEL_CALL,
            stage=state.stage.value,
            tokens_in=gen.tokens_in,
            tokens_out=gen.tokens_out,
            latency_s=gen.latency_s,
            finish=gen.finish_reason,
        )
        return gen

    def _record(
        self,
        state: AgentState,
        action: str,
        inp: dict[str, Any],
        obs: dict[str, Any],
        gen: Generation | None,
        started: datetime,
        *,
        ok: bool = True,
        error: str | None = None,
    ) -> None:
        step = Step(
            index=len(state.steps),
            stage=state.stage,
            action=action,
            input=inp,
            observation=obs,
            ok=ok,
            error=error,
            model_output=gen.text if gen else None,
            tokens_in=gen.tokens_in if gen else 0,
            tokens_out=gen.tokens_out if gen else 0,
            started_at=started,
            duration_s=round((datetime.now(UTC) - started).total_seconds(), 4),
        )
        state.steps = [*state.steps, step]

    def _tool_loop(
        self,
        state: AgentState,
        stage: Stage,
        registry: ToolRegistry,
        exits: set[str],
        max_steps: int,
        *,
        validate_exit: Callable[[str, dict[str, Any]], str | None] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        state.stage = stage
        self.log.emit(EventType.STAGE_STARTED, stage=stage.value, tools=registry.names())
        for _ in range(max_steps):
            gen = self._generate(state)
            started = datetime.now(UTC)
            try:
                act = parse_action(gen.text)
            except ActionParseError as e:
                self._invalid(state, gen, started, str(e))
                continue
            if act.tool in exits:
                problem = validate_exit(act.tool, act.args) if validate_exit else None
                if problem:
                    self._invalid(state, gen, started, problem, action=act.tool, args=act.args)
                    continue
                self._record(state, act.tool, act.args, {}, gen, started)
                return act.tool, act.args
            if act.tool in prompts.CONTROL_DOCS:
                self._invalid(
                    state,
                    gen,
                    started,
                    f"{act.tool} is not available now; use one of {sorted(exits)}",
                    action=act.tool,
                    args=act.args,
                )
                continue
            if act.tool not in registry and act.tool in self.registry:
                inv = ToolInvocation(
                    name=act.tool,
                    args=act.args,
                    ok=False,
                    error=f"{act.tool} is not available in the {stage.value} stage",
                    error_type=ErrorType.NOT_PERMITTED,
                )
            else:
                self.log.emit(EventType.TOOL_CALL, tool=act.tool, args=act.args)
                inv = registry.invoke(act.tool, act.args, self.ctx)
            self._after_tool(state, inv, gen, started)
        return STAGE_LIMIT, {}

    def _invalid(
        self,
        state: AgentState,
        gen: Generation,
        started: datetime,
        msg: str,
        action: str = "invalid",
        args: dict[str, Any] | None = None,
    ) -> None:
        state.invalid_actions += 1
        self.log.emit(EventType.INVALID_ACTION, error=msg)
        self._record(
            state,
            "invalid" if action == "invalid" else action,
            args or {},
            {"error": msg},
            gen,
            started,
            ok=False,
            error=msg,
        )
        self._say(state, f'Observation from system:\n{{"error": {prompts.compact_json(msg)}}}')

    def _after_tool(
        self, state: AgentState, inv: ToolInvocation, gen: Generation | None, started: datetime
    ) -> None:
        state.tool_calls += 1
        state.tool_history = [*state.tool_history, inv]
        if not inv.ok:
            if inv.error_type in (
                ErrorType.UNKNOWN_TOOL,
                ErrorType.INVALID_INPUT,
                ErrorType.NOT_PERMITTED,
            ):
                state.invalid_actions += 1
            else:
                state.failed_commands += 1
        self._drain_execution_results(state)
        obs = inv.observation()
        state.observations = [*state.observations, {"tool": inv.name, **obs}]
        self.log.emit(EventType.TOOL_RESULT, tool=inv.name, ok=inv.ok, error=inv.error)
        if inv.ok and inv.name in EDIT_TOOLS:
            diff = self.ctx.workspace.diff()
            state.patches = [*state.patches, diff]
            self.log.emit(EventType.PATCH_GENERATED, size=len(diff))
        self._record(state, inv.name, inv.args, obs, gen, started, ok=inv.ok, error=inv.error)
        self._say(
            state, prompts.observation_message(inv.name, inv.render(self.cfg.max_observation_chars))
        )

    def _drain_execution_results(self, state: AgentState) -> None:
        extra = self.ctx.extra
        if extra.get("test_results"):
            results: list[TestRunResult] = extra.pop("test_results")
            state.test_results = [*state.test_results, *results]
            for r in results:
                self.log.emit(EventType.TEST_RESULT, summary=r.summary())
        if extra.get("build_results"):
            state.build_results = [*state.build_results, *extra.pop("build_results")]
        if extra.get("lint_results"):
            state.lint_results = [*state.lint_results, *extra.pop("lint_results")]

    def _system_run_tests(self, state: AgentState, stage: Stage) -> TestRunResult:
        state.stage = stage
        started = datetime.now(UTC)
        self.log.emit(EventType.TEST_STARTED, stage=stage.value)
        inv = self._system_tools.invoke("run_tests", {}, self.ctx)
        self._drain_execution_results(state)
        self._record(
            state,
            "run_tests",
            {"initiated_by": "system"},
            inv.observation(),
            None,
            started,
            ok=inv.ok,
            error=inv.error,
        )
        if not inv.ok or not state.test_results:
            state.errors.append(f"system test run failed: {inv.error}")
            raise StopAgent(TerminationReason.UNRECOVERABLE_ERROR)
        return state.test_results[-1]

    def _baseline(self, state: AgentState) -> str:
        if not self.cfg.components.execution_feedback:
            return ""
        result = self._system_run_tests(state, Stage.UNDERSTAND)
        state.baseline_tests = result
        return f"Baseline test run before any change: {result.summary()}."

    @staticmethod
    def _validate_plan(action: str, args: dict[str, Any]) -> str | None:
        if action != "submit_plan":
            return None
        try:
            parse_plan(args)
        except ValueError as e:
            return str(e)
        return None

    # ================================================================== finalize

    def _finalize(self, state: AgentState) -> AgentResult:
        ws = self.ctx.workspace
        try:
            state.final_patch = ws.diff()
        except WorkspaceError as e:
            state.errors.append(f"diff failed: {e}")
            state.final_patch = ""
        if self.cfg.components.review and self.cfg.mode == "structured" and state.final_patch:
            state.stage = Stage.REVIEW
            flags = review_patch(
                state.final_patch, self.config.reward.reward_hacking.protected_path_globs
            )
            state.review_flags = flags
            self.log.emit(EventType.REVIEW_FLAGS, flags=[f.model_dump() for f in flags])
        if state.termination_reason is None:
            state.termination_reason = (
                TerminationReason.SUCCESS
                if state.final_patch.strip()
                else TerminationReason.GAVE_UP
            )
        self.log.emit(
            EventType.FINAL_PATCH,
            size=len(state.final_patch),
            files=len(
                [1 for line in state.final_patch.splitlines() if line.startswith("diff --git")]
            ),
        )
        traj = self._trajectory(state)
        self.log.emit(
            EventType.TASK_COMPLETED,
            termination=state.termination_reason.value,
            **state.usage().model_dump(),
        )
        return AgentResult(state=state, trajectory=traj)

    def _trajectory(self, state: AgentState) -> Trajectory:
        cfg_fp = self.config.fingerprint()
        assert state.termination_reason is not None
        return Trajectory(
            trajectory_id=trajectory_id(
                state.task.task_id, cfg_fp, self.config.experiment.seed, self.sample_index
            ),
            task=state.task,
            resolved_base_commit=self.ctx.workspace.base_commit,
            config_fingerprint=cfg_fp,
            model_name=self.provider.info.name,
            agent_mode=self.cfg.mode,
            seed=self.config.experiment.seed,
            steps=tuple(state.steps),
            final_patch=state.final_patch,
            execution=ExecutionSummary(
                tests=tuple(state.test_results),
                build=state.build_results[-1] if state.build_results else None,
                lint=state.lint_results[-1] if state.lint_results else None,
            ),
            review_flags=tuple(state.review_flags),
            termination_reason=state.termination_reason,
            usage=state.usage(),
            created_at=datetime.now(UTC),
        )


def trajectory_id(task_id: str, config_fingerprint: str, seed: int, sample: int) -> str:
    return f"{task_id}__{config_fingerprint[:10]}__s{seed}__k{sample}"


def new_run_id() -> str:
    return f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
