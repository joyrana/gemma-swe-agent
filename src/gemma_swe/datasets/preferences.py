"""Preference pairs from execution-ranked rollouts of the same task (spec §13).

Example: same task — A: correct, 3 tool calls, no regression; B: larger patch, wasted
exploration, still correct. The execution reward ranks A above B; the pair (A ≻ B) teaches
efficiency and minimality *among correct solutions*, and (correct ≻ incorrect) pairs teach
correctness. Integrity-violating rollouts are only ever used as *rejected*.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from gemma_swe.agent import prompts
from gemma_swe.config import Config
from gemma_swe.datasets.leakage import EvalDenylist, filter_trajectories
from gemma_swe.datasets.preprocessing import _code_seen, conversation
from gemma_swe.datasets.schema import PreferencePair, RewardRecord, Task, Trajectory
from gemma_swe.datasets.trajectories import TrajectoryStore
from gemma_swe.datasets.versioning import DatasetManifest, file_entry, write_manifest
from gemma_swe.environment.diffs import patch_stats
from gemma_swe.evaluation.metrics import TaskResult
from gemma_swe.experiments.environment import capture_git
from gemma_swe.training.reward import Outcome, RewardInputs, compute_reward

Scored = tuple[Trajectory, RewardRecord]


def score_rollouts(
    trajectories: Sequence[Trajectory],
    results: Sequence[TaskResult],
    tasks: dict[str, Task],
    config: Config,
) -> list[Scored]:
    by_traj = {r.trajectory_id: r for r in results}
    out: list[Scored] = []
    for t in trajectories:
        r = by_traj.get(t.trajectory_id)
        task = tasks.get(t.task.task_id)
        if r is None or task is None:
            continue
        outcome = Outcome.from_result(r)
        if outcome is None:
            continue  # scoring pending: never guess
        rec = compute_reward(
            RewardInputs(task, t, outcome, config.agent.max_tool_calls), config.reward
        )
        out.append((t, rec))
    return out


def explain(chosen: Scored, rejected: Scored) -> str:
    (a, ra), (b, rb) = chosen, rejected
    why = []
    if ra.correctness_reward > rb.correctness_reward:
        why.append("chosen resolves the issue; rejected does not")
    if rb.rejected:
        why.append(f"rejected violates integrity ({', '.join(rb.integrity_violations[:3])})")
    if ra.regression_reward > rb.regression_reward:
        why.append("rejected breaks previously passing tests or does not apply")
    if a.usage.tool_calls < b.usage.tool_calls:
        why.append(f"chosen uses fewer tool calls ({a.usage.tool_calls} vs {b.usage.tool_calls})")
    sa, sb = patch_stats(a.final_patch).patch_size, patch_stats(b.final_patch).patch_size
    if 0 < sa < sb:
        why.append(f"chosen patch is smaller ({sa} vs {sb} changed lines)")
    why.append(f"reward {ra.total_reward:.3f} vs {rb.total_reward:.3f}")
    return "; ".join(why)


def _patch_text(t: Trajectory) -> str:
    return (
        f"<patch>\n{t.final_patch}</patch>"
        if t.final_patch.strip()
        else "I could not produce a fix."
    )


def make_pair(chosen: Scored, rejected: Scored, mode: str) -> PreferencePair:
    a, b = chosen[0], rejected[0]
    if mode == "patch":
        code = _code_seen(a, 12_000) + _code_seen(b, 12_000)
        prompt = [
            {
                "role": "user",
                "content": f"{prompts.task_prompt(a.task)}\n\n{code}\n"
                f"{prompts.SINGLE_SHOT_INSTRUCTIONS}",
            }
        ]
        c = [{"role": "assistant", "content": _patch_text(a)}]
        r = [{"role": "assistant", "content": _patch_text(b)}]
    else:
        ca, cb = conversation(a, 4000), conversation(b, 4000)
        prompt, c, r = ca[:2], ca[2:], cb[2:]
    return PreferencePair(
        task_id=a.task.task_id,
        prompt=prompt,
        chosen=c,
        rejected=r,
        reason=explain(chosen, rejected),
        chosen_trajectory_id=a.trajectory_id,
        rejected_trajectory_id=b.trajectory_id,
        reward_margin=round(chosen[1].total_reward - rejected[1].total_reward, 6),
    )


def build_pairs(
    scored: Sequence[Scored],
    *,
    mode: str = "patch",
    min_margin: float = 0.25,
    max_pairs_per_task: int = 4,
) -> list[PreferencePair]:
    groups: dict[str, list[Scored]] = defaultdict(list)
    for item in scored:
        groups[item[0].task.task_id].append(item)
    pairs: list[PreferencePair] = []
    for task_id in sorted(groups):
        ranked = sorted(groups[task_id], key=lambda s: (-s[1].total_reward, s[0].trajectory_id))
        winners = [s for s in ranked if s[1].correctness_reward == 1.0 and not s[1].rejected]
        made = 0
        seen: set[tuple[str, str]] = set()
        for w in winners:
            for loser in ranked:
                if made >= max_pairs_per_task:
                    break
                if loser is w or w[1].total_reward - loser[1].total_reward < min_margin:
                    continue
                if w[0].final_patch == loser[0].final_patch and mode == "patch":
                    continue  # identical completions carry no preference signal
                key = (w[0].trajectory_id, loser[0].trajectory_id)
                if key in seen:
                    continue
                seen.add(key)
                pairs.append(make_pair(w, loser, mode))
                made += 1
    return pairs


def build_preference_dataset(
    experiment_dirs: Sequence[Path],
    tasks: dict[str, Task],
    eval_tasks: Sequence[Task],
    config: Config,
    out_dir: Path,
    *,
    name: str,
    version: str,
) -> DatasetManifest:
    from gemma_swe.experiments.artifacts import ExperimentLayout
    from gemma_swe.experiments.runner import load_results

    trajs: list[Trajectory] = []
    results: list[TaskResult] = []
    for d in experiment_dirs:
        layout = ExperimentLayout(d)
        trajs.extend(TrajectoryStore(layout.trajectories).load())
        results.extend(load_results(layout))
    kept, leaked = filter_trajectories(trajs, EvalDenylist.from_tasks(eval_tasks))
    pc = config.training.preference
    scored = score_rollouts(kept, results, tasks, config)
    pairs = build_pairs(
        scored,
        mode=pc.pair_mode,
        min_margin=pc.min_reward_margin,
        max_pairs_per_task=pc.max_pairs_per_task,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "train" / "pairs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(p.model_dump_json() + "\n" for p in pairs))
    rewards = out_dir / "rewards.json"
    rewards.write_text(json.dumps([r.model_dump() for _, r in scored], indent=1))
    manifest = DatasetManifest(
        name=name,
        version=version,
        git_commit=capture_git().commit,
        sources=[str(d) for d in experiment_dirs],
        denylist_fingerprint=EvalDenylist.from_tasks(eval_tasks).fingerprint(),
        filters={
            "pair_mode": pc.pair_mode,
            "min_reward_margin": str(pc.min_reward_margin),
            "chosen": "resolved and integrity-clean",
        },
        counts={
            "pairs": len(pairs),
            "trajectories/scored": len(scored),
            "trajectories/dropped_leakage": len(leaked),
        },
        files={"train/pairs.jsonl": file_entry(path)},
    )
    write_manifest(out_dir, manifest)
    return manifest


def load_pairs(root: Path, split: str = "train") -> list[PreferencePair]:
    path = root / split / "pairs.jsonl"
    return [PreferencePair.model_validate_json(x) for x in path.read_text().splitlines() if x]
