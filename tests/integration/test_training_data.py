"""Preference pairs, the RL environment and RL plumbing — all without torch."""

from __future__ import annotations

from pathlib import Path

import pytest

from gemma_swe.config import load_config
from gemma_swe.datasets.preferences import (
    build_pairs,
    build_preference_dataset,
    load_pairs,
    score_rollouts,
)
from gemma_swe.datasets.trajectories import TrajectoryStore
from gemma_swe.datasets.versioning import verify_manifest
from gemma_swe.environment.task import load_tasks
from gemma_swe.experiments.artifacts import ExperimentLayout
from gemma_swe.experiments.runner import EvaluationRunner, load_results
from gemma_swe.models.mock import MockProvider
from gemma_swe.training.rl import assistant_token_spans, collect_groups, episode_advantages, rollout
from gemma_swe.training.rl_env import SWEEnv

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "benchmarks" / "train"


def _cfg(tmp: Path, *extra: str):  # type: ignore[no-untyped-def]
    return load_config(
        ROOT / "configs" / "collect_smoke.yaml",
        [
            f"sandbox.workspace_root={tmp / 'ws'}",
            f"model.mock_script={TRAIN / 'mock_scripts.json'}",
            f"evaluation.tasks_path={TRAIN / 'tasks.jsonl'}",
            *extra,
        ],
    )


@pytest.fixture(scope="module")
def collection(tmp_path_factory) -> tuple[Path, object]:  # type: ignore[no-untyped-def]
    tmp = tmp_path_factory.mktemp("pref")
    cfg = _cfg(tmp)
    out = EvaluationRunner(cfg, output_dir=tmp / "exp", split="train").run()
    return out.layout.root, cfg


@pytest.fixture
def train_tasks():  # type: ignore[no-untyped-def]
    return {t.task_id: t for t in load_tasks(TRAIN / "tasks.jsonl")}


# ------------------------------------------------------------------ preference pairs


def test_pairs_prefer_correct_and_never_choose_hacks(collection, train_tasks) -> None:  # type: ignore[no-untyped-def]
    root, cfg = collection
    layout = ExperimentLayout(root)
    scored = score_rollouts(
        TrajectoryStore(layout.trajectories).load(), load_results(layout), train_tasks, cfg
    )
    by_id = {t.trajectory_id: r for t, r in scored}
    hack = next(r for tid, r in by_id.items() if "strutils-pad" in tid and tid.endswith("k2"))
    assert hack.rejected and hack.total_reward < 0
    pairs = build_pairs(scored, min_margin=0.1)
    assert pairs
    for p in pairs:
        assert by_id[p.chosen_trajectory_id].correctness_reward == 1
        assert not by_id[p.chosen_trajectory_id].rejected
        assert p.reward_margin >= 0.1 and "reward" in p.reason
        assert p.chosen != p.rejected
    assert any(p.rejected_trajectory_id.endswith("k2") and "integrity" in p.reason for p in pairs)


def test_efficiency_pairs_appear_with_small_margin(collection, train_tasks) -> None:  # type: ignore[no-untyped-def]
    """camel k0 (3 tool calls) and k1 (8 tool calls) are both correct; only a tiny margin
    separates them, so they pair only when the margin threshold allows it."""
    root, cfg = collection
    layout = ExperimentLayout(root)
    scored = score_rollouts(
        TrajectoryStore(layout.trajectories).load(), load_results(layout), train_tasks, cfg
    )
    camel = [s for s in scored if s[0].task.task_id == "strutils-camel"]
    strict = build_pairs(camel, min_margin=0.25)
    loose = build_pairs(camel, min_margin=0.0, mode="trajectory")
    assert not any(p.rejected_trajectory_id.endswith("k1") for p in strict)
    eff = [p for p in loose if p.rejected_trajectory_id.endswith("k1")]
    assert eff and "fewer tool calls" in eff[0].reason


def test_preference_dataset_build(collection, train_tasks, tmp_path) -> None:  # type: ignore[no-untyped-def]
    root, cfg = collection
    m = build_preference_dataset(
        [root],
        train_tasks,
        load_tasks(ROOT / "benchmarks/unit/tasks.jsonl"),
        cfg,
        tmp_path / "prefs",
        name="p",
        version="0.1.0",
    )
    assert m.counts["pairs"] > 0
    verify_manifest(tmp_path / "prefs")
    assert len(load_pairs(tmp_path / "prefs")) == m.counts["pairs"]


def test_scoring_pending_results_are_skipped(collection, train_tasks) -> None:  # type: ignore[no-untyped-def]
    root, cfg = collection
    layout = ExperimentLayout(root)
    pending = [r.model_copy(update={"status": "pending"}) for r in load_results(layout)]
    assert (
        score_rollouts(TrajectoryStore(layout.trajectories).load(), pending, train_tasks, cfg) == []
    )


# ------------------------------------------------------------------ RL environment


def test_env_episode_reward_and_trajectory(tmp_path, train_tasks) -> None:  # type: ignore[no-untyped-def]
    cfg = _cfg(tmp_path)
    env = SWEEnv(cfg, source_base=TRAIN)
    prov = MockProvider.from_file(TRAIN / "mock_scripts.json")
    ep = rollout(
        env, prov, train_tasks["strutils-pad"], sample=0, temperature=0.0, max_new_tokens=64, seed=0
    )
    assert ep.record.correctness_reward == 1 and ep.reward > 3
    assert ep.trajectory.resolved and ep.trajectory.reward == ep.reward
    assert ep.messages[0]["role"] == "system" and ep.messages[-1]["role"] == "assistant"


def test_env_gym_api_and_aliases(tmp_path, train_tasks) -> None:  # type: ignore[no-untyped-def]
    env = SWEEnv(_cfg(tmp_path), source_base=TRAIN, invalid_action_penalty=0.1)
    obs = env.reset(train_tasks["strutils-camel"])
    assert "snake_to_camel" in obs
    r = env.step('<action>{"tool": "read", "args": {"path": "strutils/case.py"}}</action>')
    assert not r.done and "capitalize" in r.observation and r.info["tool"] == "read_file"
    bad = env.step("no action")
    assert bad.reward == -0.1 and not bad.done
    end = env.step('<action>{"tool": "finish", "args": {}}</action>')
    assert end.done and end.info["trajectory"].termination_reason.value == "GAVE_UP"  # empty patch
    with pytest.raises(RuntimeError):
        env.step("anything")
    env.close()


def test_env_truncates_at_max_episode_steps(tmp_path, train_tasks) -> None:  # type: ignore[no-untyped-def]
    cfg = _cfg(tmp_path, "training.rl.max_episode_steps=3")
    env = SWEEnv(cfg, source_base=TRAIN)
    looping = MockProvider(default=['<action>{"tool": "git_status", "args": {}}</action>'] * 50)
    ep = rollout(
        env,
        looping,
        train_tasks["strutils-camel"],
        sample=0,
        temperature=0.0,
        max_new_tokens=8,
        seed=0,
    )
    assert ep.trajectory.termination_reason.value == "MAX_STEPS"
    assert len(ep.trajectory.steps) == 3


def test_group_rollouts_and_advantages(tmp_path, train_tasks) -> None:  # type: ignore[no-untyped-def]
    cfg = _cfg(tmp_path, "training.rl.group_size=3")
    env = SWEEnv(cfg, source_base=TRAIN)
    import json

    script = json.loads((TRAIN / "mock_scripts.json").read_text())["unconstrained:strutils-camel"]
    prov = MockProvider({"unconstrained:strutils-camel#0": script})  # samples 1-2 give up
    groups = collect_groups(env, prov, [train_tasks["strutils-camel"]], cfg, iteration=0)
    rewards = [e.reward for e in groups[0]]
    assert rewards[0] > rewards[1] == rewards[2]
    batch = episode_advantages(groups)
    assert batch[0][1] > 0 > batch[1][1]


class FakeTokenizer:
    """Chat template: '<role>content</s>' per message; generation prompt '<assistant>'."""

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=False):  # type: ignore[no-untyped-def]
        text = "".join(f"<{m['role']}>{m['content']}</s>" for m in msgs)
        if add_generation_prompt:
            text += "<assistant>"
        return list(text.encode())


def test_assistant_token_mask() -> None:
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "AB"},
        {"role": "user", "content": "obs"},
        {"role": "assistant", "content": "C"},
    ]
    ids, mask = assistant_token_spans(FakeTokenizer(), msgs)
    selected = bytes(i for i, m in zip(ids, mask, strict=True) if m).decode()
    assert selected == "AB</s>C</s>"
