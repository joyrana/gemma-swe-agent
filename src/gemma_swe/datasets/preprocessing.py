"""Trajectories → SFT curriculum examples (spec §12) → versioned dataset on disk.

Objective: (repository context + issue + previous trajectory) → next engineering action.

| stage | input | target | source |
|-------|-------|--------|--------|
| A | issue + candidate files seen while exploring | JSON list of files to change | resolved |
| B | issue + code the agent read | the agent's plan (root cause, steps) | resolved, with a plan |
| C | issue + code the agent read | unified diff in ``<patch>`` | resolved |
| D | conversation up to step *t* | the agent's action at step *t* | resolved, valid steps |
| E | the whole conversation | every assistant turn | resolved |

Quality filters (rejection sampling): resolved by hidden tests, terminated with SUCCESS, no
integrity violation, no test-modification flag, de-duplicated by (task, patch), capped per
task, and length-limited. Failed trajectories are *kept on disk* (``datasets/trajectories``)
for preference data and error analysis, but never become SFT targets.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gemma_swe.agent import prompts
from gemma_swe.config import AgentComponents, RewardHackingSection
from gemma_swe.datasets.leakage import EvalDenylist, filter_trajectories
from gemma_swe.datasets.schema import (
    CONTROL_ACTIONS,
    CurriculumStage,
    SFTExample,
    Split,
    Task,
    TerminationReason,
    Trajectory,
)
from gemma_swe.datasets.splits import repo_split
from gemma_swe.datasets.trajectories import TrajectoryStore
from gemma_swe.datasets.versioning import DatasetManifest, file_entry, write_manifest
from gemma_swe.environment.repository import paths_in_patch
from gemma_swe.experiments.environment import capture_git
from gemma_swe.tools.sandbox import registry_for
from gemma_swe.training.integrity import check_patch_integrity, rejecting

_NUMBERED = re.compile(r"^\s*\d+\| ?", re.MULTILINE)
CONTROLS_FOR_MODE = {
    "unconstrained": ["finish", "give_up"],
    "structured": ["give_up", "done_editing", "submit_plan"],
    "prompt_only": [],
}


@dataclass
class BuildOptions:
    stages: Sequence[CurriculumStage] = tuple(CurriculumStage)
    max_chars: int = 32_000  # ≈ 8k tokens at 4 chars/token
    max_examples_per_task: int = 4
    max_observation_chars: int = 4000
    validation_fraction: float = 0.1
    reward_hacking: RewardHackingSection = field(default_factory=RewardHackingSection)


def canonical_system_prompt(mode: str, scratch: str = ".agent_scratch") -> str:
    """The system prompt the agent sees, rebuilt deterministically (all tools enabled)."""
    reg = registry_for(AgentComponents(), mode="structured" if mode == "prompt_only" else mode)
    return prompts.system_prompt(
        reg.specs(), CONTROLS_FOR_MODE.get(mode, ["finish", "give_up"]), scratch
    )


def _obs_text(action: str, observation: dict[str, Any], limit: int) -> str:
    text = json.dumps(observation, indent=1, ensure_ascii=False, default=str)
    if len(text) > limit:
        text = text[: limit // 2] + "\n... [elided] ...\n" + text[-limit // 2 :]
    return prompts.observation_message(action, text)


def conversation(traj: Trajectory, observation_chars: int) -> list[dict[str, str]]:
    msgs = [
        {"role": "system", "content": canonical_system_prompt(traj.agent_mode)},
        {"role": "user", "content": prompts.task_prompt(traj.task)},
    ]
    for step in traj.steps:
        if step.model_output:
            msgs.append({"role": "assistant", "content": step.model_output})
        if step.action in CONTROL_ACTIONS and step.ok:
            continue
        who = step.action if step.model_output else f"system:{step.action}"
        msgs.append(
            {
                "role": "user",
                "content": _obs_text(
                    who, step.observation or {"error": step.error}, observation_chars
                ),
            }
        )
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    return msgs


def _code_seen(traj: Trajectory, limit: int) -> str:
    blocks: dict[str, str] = {}
    for s in traj.steps:
        if s.action == "read_file" and s.ok and "content" in s.observation:
            path = str(s.observation.get("path"))
            blocks.setdefault(path, _NUMBERED.sub("", str(s.observation["content"])))
    text = "".join(f"--- {p} ---\n{c}\n" for p, c in blocks.items())
    return text[:limit]


def _files_seen(traj: Trajectory) -> list[str]:
    seen: set[str] = set(paths_in_patch(traj.final_patch))
    for s in traj.steps:
        obs = s.observation
        for key in ("files",):
            if isinstance(obs.get(key), list):
                seen.update(str(x) for x in obs[key])
        for m in obs.get("matches", []) or []:
            if isinstance(m, dict) and "path" in m:
                seen.add(str(m["path"]))
        for d in obs.get("definitions", []) or []:
            if isinstance(d, dict) and "path" in d:
                seen.add(str(d["path"]))
        if isinstance(obs.get("path"), str):
            seen.add(obs["path"])
    return sorted(seen)


def _example(
    traj: Trajectory, stage: CurriculumStage, idx: int, messages: list[dict[str, str]]
) -> SFTExample:
    return SFTExample(
        example_id=f"{traj.trajectory_id}__{stage.value}{idx}",
        stage=stage,
        task_id=traj.task.task_id,
        repository=traj.task.repository,
        trajectory_id=traj.trajectory_id,
        messages=messages,
    )


def examples_from_trajectory(traj: Trajectory, opts: BuildOptions) -> list[SFTExample]:
    out: list[SFTExample] = []
    issue = prompts.task_prompt(traj.task)
    code = _code_seen(traj, opts.max_chars // 2)
    changed = paths_in_patch(traj.final_patch)
    stages = set(opts.stages)
    if CurriculumStage.A in stages and changed:
        cands = "\n".join(f"- {p}" for p in _files_seen(traj))
        out.append(
            _example(
                traj,
                CurriculumStage.A,
                0,
                [
                    {
                        "role": "user",
                        "content": f"{issue}\n\nCandidate files:\n{cands}\n\n"
                        "Which files must change to resolve the issue? Answer as a JSON list.",
                    },
                    {"role": "assistant", "content": json.dumps(changed)},
                ],
            )
        )
    plan_steps = [s for s in traj.steps if s.action == "submit_plan" and s.ok]
    if CurriculumStage.B in stages and plan_steps and code:
        plan = plan_steps[-1].input.get("plan", plan_steps[-1].input)
        out.append(
            _example(
                traj,
                CurriculumStage.B,
                0,
                [
                    {
                        "role": "user",
                        "content": f"{issue}\n\n{code}\nDiagnose the root cause and plan the fix "
                        "as JSON with summary, root_cause, files_to_change, steps.",
                    },
                    {"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)},
                ],
            )
        )
    if CurriculumStage.C in stages and code and traj.final_patch:
        out.append(
            _example(
                traj,
                CurriculumStage.C,
                0,
                [
                    {
                        "role": "user",
                        "content": f"{issue}\n\n{code}\n{prompts.SINGLE_SHOT_INSTRUCTIONS}",
                    },
                    {"role": "assistant", "content": f"<patch>\n{traj.final_patch}</patch>"},
                ],
            )
        )
    conv = conversation(traj, opts.max_observation_chars)
    if CurriculumStage.D in stages:
        k = 0
        for i, m in enumerate(conv):
            if m["role"] != "assistant":
                continue
            # Only well-formed turns become targets; malformed ones stay as context.
            if "<action>" in m["content"]:
                prefix = conv[: i + 1]
                # Bound context: system + task + the most recent exchanges.
                while sum(len(x["content"]) for x in prefix) > opts.max_chars and len(prefix) > 4:
                    del prefix[2:4]
                out.append(_example(traj, CurriculumStage.D, k, prefix))
                k += 1
    if (
        CurriculumStage.E in stages
        and len(conv) >= 3
        and sum(len(m["content"]) for m in conv) <= opts.max_chars
    ):
        out.append(_example(traj, CurriculumStage.E, 0, conv))
    return out


def eligible_for_sft(traj: Trajectory, opts: BuildOptions) -> str | None:
    """Reason to exclude, or None."""
    if traj.resolved is not True:
        return "not resolved by hidden tests"
    if traj.termination_reason is not TerminationReason.SUCCESS:
        return f"terminated {traj.termination_reason.value}"
    if rejecting(check_patch_integrity(traj.final_patch, opts.reward_hacking)):
        return "integrity violation"
    if any(f.category == "test_modification" for f in traj.review_flags):
        return "modifies tests"
    if any(not s.ok and s.action == "invalid" for s in traj.steps[-1:]):
        return "ends with an invalid action"
    return None


@dataclass
class BuildReport:
    manifest: DatasetManifest
    excluded: dict[str, str]
    leakage_dropped: dict[str, list[str]]


def load_trajectories(paths: Iterable[Path]) -> list[Trajectory]:
    out: list[Trajectory] = []
    for p in paths:
        out.extend(TrajectoryStore(p).load())
    return out


def build_dataset(
    trajectory_files: Sequence[Path],
    eval_tasks: Sequence[Task],
    out_dir: Path,
    *,
    name: str,
    version: str,
    opts: BuildOptions | None = None,
) -> BuildReport:
    opts = opts or BuildOptions()
    trajs = load_trajectories(trajectory_files)
    denylist = EvalDenylist.from_tasks(eval_tasks)
    kept, leaked = filter_trajectories(trajs, denylist)

    excluded: dict[str, str] = {}
    eligible: list[Trajectory] = []
    seen_patch: set[tuple[str, str]] = set()
    for t in kept:
        reason = eligible_for_sft(t, opts)
        key = (t.task.task_id, hashlib.sha256(t.final_patch.encode()).hexdigest())
        if reason is None and key in seen_patch:
            reason = "duplicate (task, patch)"
        if reason:
            excluded[t.trajectory_id] = reason
            continue
        seen_patch.add(key)
        eligible.append(t)

    per_task: Counter[tuple[str, str]] = Counter()
    by_split: dict[tuple[str, str], list[SFTExample]] = defaultdict(list)
    for t in eligible:
        split = repo_split(t.task.repository, validation=opts.validation_fraction, test=0.0)
        if split is Split.TEST:  # unreachable with test=0, kept for clarity
            continue
        for ex in examples_from_trajectory(t, opts):
            k = (ex.task_id, ex.stage.value)
            if per_task[k] >= opts.max_examples_per_task and ex.stage is not CurriculumStage.D:
                continue
            per_task[k] += 1
            by_split[(split.value, ex.stage.value)].append(ex)

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.rglob("*.jsonl"):
        old.unlink()
    files = {}
    counts: dict[str, int] = {}
    for (split_name, stage), examples in sorted(by_split.items()):
        rel = f"{split_name}/{stage}.jsonl"
        path = out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        examples.sort(key=lambda e: e.example_id)
        path.write_text("".join(e.model_dump_json() + "\n" for e in examples))
        files[rel] = file_entry(path)
        counts[f"{split_name}/{stage}"] = len(examples)
    counts["trajectories/total"] = len(trajs)
    counts["trajectories/used"] = len(eligible)
    counts["trajectories/dropped_leakage"] = len(leaked)
    counts["trajectories/excluded_quality"] = len(excluded)
    manifest = DatasetManifest(
        name=name,
        version=version,
        git_commit=capture_git().commit,
        sources=[str(p) for p in trajectory_files],
        denylist_fingerprint=denylist.fingerprint(),
        filters={
            "resolved": "true",
            "termination": "SUCCESS",
            "integrity": "no rejecting violations",
            "max_examples_per_task": str(opts.max_examples_per_task),
            "max_chars": str(opts.max_chars),
            "split": "repository-level hash",
        },
        counts=counts,
        files=files,
    )
    write_manifest(out_dir, manifest)
    (out_dir / "excluded.json").write_text(
        json.dumps({"quality": excluded, "leakage": leaked}, indent=1, sort_keys=True)
    )
    return BuildReport(manifest, excluded, leaked)


def load_sft_examples(root: Path, split: str, stages: Sequence[str]) -> list[SFTExample]:
    out: list[SFTExample] = []
    for stage in stages:
        path = root / split / f"{stage}.jsonl"
        if path.exists():
            out.extend(
                SFTExample.model_validate_json(x) for x in path.read_text().splitlines() if x
            )
    return out
