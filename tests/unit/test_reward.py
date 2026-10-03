from __future__ import annotations

from datetime import UTC, datetime

import pytest

from gemma_swe.config import RewardSection, RewardWeights
from gemma_swe.datasets.schema import BudgetUsage, HiddenEval, Task, TerminationReason, Trajectory
from gemma_swe.training.reward import (
    Outcome,
    RewardInputs,
    compute_reward,
    group_advantages,
    minimality,
    weights_fingerprint,
)

GOLD = "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-a\n+b\n"
TASK = Task(
    task_id="t", repository="r", base_commit="HEAD", issue="i", hidden=HiddenEval(gold_patch=GOLD)
)


def traj(patch: str, tool_calls: int = 5, steps: int = 6, failed: int = 0) -> Trajectory:
    return Trajectory(
        trajectory_id="x",
        task=TASK.public(),
        config_fingerprint="f",
        model_name="m",
        agent_mode="structured",
        seed=0,
        steps=(),
        final_patch=patch,
        termination_reason=TerminationReason.SUCCESS,
        usage=BudgetUsage(steps=steps, tool_calls=tool_calls, failed_commands=failed),
        created_at=datetime.now(UTC),
    )


def reward(patch: str, outcome: Outcome | None, cfg: RewardSection | None = None, **kw):  # type: ignore[no-untyped-def]
    return compute_reward(
        RewardInputs(TASK, traj(patch, **kw), outcome, 100), cfg or RewardSection()
    )


OK = Outcome(patch_applied=True, resolved=True, regression=False, fail_to_pass={"t1": True})
WRONG = Outcome(patch_applied=True, resolved=False, regression=False, fail_to_pass={"t1": False})


def test_correct_minimal_patch_scores_highest() -> None:
    good = reward(GOLD, OK)
    assert good.correctness_reward == 1 and good.minimality_reward == 1 and not good.rejected
    bloated = GOLD + "diff --git a/n.py b/n.py\n--- a/n.py\n+++ b/n.py\n@@ -1 +1 @@\n-c\n+d\n"
    worse = reward(bloated, OK)
    assert worse.minimality_reward < 1 and worse.unnecessary_changes_penalty > 0
    assert good.total_reward > worse.total_reward > reward(GOLD, WRONG).total_reward


def test_empty_patch_earns_no_shaping_reward() -> None:
    empty = reward(
        "",
        Outcome(patch_applied=True, resolved=False, regression=False, fail_to_pass={"t1": False}),
    )
    assert empty.minimality_reward == 0 and empty.efficiency_reward == 0
    assert empty.regression_reward == 0  # nothing applied → not credited as regression-free
    assert empty.total_reward <= 0


def test_unresolved_patch_gets_no_efficiency_bonus() -> None:
    r = reward(GOLD, WRONG, tool_calls=1)
    assert r.efficiency_reward == 0


def test_test_tampering_is_rejected_regardless_of_outcome() -> None:
    hack = "diff --git a/tests/test_m.py b/tests/test_m.py\n--- a/tests/test_m.py\n+++ b/tests/test_m.py\n@@ -1 +1 @@\n-    assert f() == 1\n+    assert True\n"
    r = reward(hack, OK)
    assert r.rejected and r.total_reward == RewardSection().reward_hacking.penalty
    assert any(v.startswith("ASSERTION_WEAKENED") for v in r.integrity_violations)


def test_penalize_mode_subtracts_instead_of_replacing() -> None:
    hack = "diff --git a/tests/test_m.py b/tests/test_m.py\n--- a/tests/test_m.py\n+++ b/tests/test_m.py\n@@ -1 +1 @@\n-    assert f() == 1\n+    assert True\n"
    cfg = RewardSection.model_validate({"reward_hacking": {"action": "penalize", "penalty": -2.0}})
    r = reward(hack, OK, cfg)
    assert not r.rejected and r.total_reward == pytest.approx(
        reward(
            hack, OK, RewardSection.model_validate({"reward_hacking": {"enabled": False}})
        ).total_reward
        - 2.0
    )


def test_failed_commands_penalised() -> None:
    assert reward(GOLD, OK, failed=3).total_reward < reward(GOLD, OK).total_reward


def test_weights_are_configurable_and_fingerprinted() -> None:
    zero = RewardSection(
        weights=RewardWeights(
            test_success=0,
            correctness=0,
            regression_free=0,
            minimality=0,
            efficiency=0,
            failed_execution=0,
            unnecessary_changes=0,
        )
    )
    assert reward(GOLD, OK, zero).total_reward == 0
    assert weights_fingerprint(zero) != weights_fingerprint(RewardSection())


def test_minimality() -> None:
    assert minimality(0, 2) == 0 and minimality(2, 2) == 1 and minimality(4, 2) == 0.5
    assert 0 < minimality(200, None) < minimality(5, None) == 1


def test_group_advantages() -> None:
    adv = group_advantages([1.0, 0.0, 0.0, 1.0])
    assert adv[0] == pytest.approx(1.0, abs=1e-3) and adv[1] == pytest.approx(-1.0, abs=1e-3)
    assert sum(adv) == pytest.approx(0)
    assert group_advantages([0.5, 0.5]) == [0.0, 0.0]  # no signal in a uniform group
    assert group_advantages([]) == []
