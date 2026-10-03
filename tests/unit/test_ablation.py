from __future__ import annotations

from pathlib import Path

import pytest

from gemma_swe.config import ConfigError
from gemma_swe.evaluation.ablation import load_ablations, resolve_ablation
from gemma_swe.experiments.schema import experiment_id_for

MAIN = [f"E{i}" for i in range(9)]


@pytest.fixture
def matrix_path(config_dir: Path) -> Path:
    return config_dir / "ablations.yaml"


def test_matrix_contains_full_spec(matrix_path: Path) -> None:
    ids = {s.id for s in load_ablations(matrix_path).experiments}
    assert set(MAIN) <= ids
    for component in ("planning", "repository_search", "execution_feedback", "repair_loop"):
        assert f"E8_no_{component}" in ids
    assert {"E6_no_reward_efficiency", "E6_no_patch_minimality"} <= ids


def test_every_ablation_resolves_to_unique_valid_config(
    matrix_path: Path, config_dir: Path
) -> None:
    m = load_ablations(matrix_path)
    ids = [
        experiment_id_for(resolve_ablation(config_dir / "evaluation.yaml", s))
        for s in m.experiments
    ]
    assert len(ids) == len(set(ids)), "two ablations resolved to the same config"


def test_component_ablations_differ_only_in_their_component(
    matrix_path: Path, config_dir: Path
) -> None:
    m = load_ablations(matrix_path)
    base = config_dir / "evaluation.yaml"
    full = resolve_ablation(base, m.get("E8"))
    no_plan = resolve_ablation(base, m.get("E8_no_planning"))
    assert full.agent.components.planning and not no_plan.agent.components.planning
    assert full.model == no_plan.model
    assert full.agent.components.model_copy(update={"planning": False}) == (
        no_plan.agent.components
    )


def test_ablation_bookkeeping_recorded(matrix_path: Path, config_dir: Path) -> None:
    spec = load_ablations(matrix_path).get("E4")
    cfg = resolve_ablation(config_dir / "evaluation.yaml", spec)
    assert cfg.experiment.ablation_id == "E4"
    assert cfg.experiment.compare_against == "E3"
    assert [h.value for h in cfg.experiment.hypotheses] == ["H2"]


def test_unknown_comparison_target_rejected(tmp_path: Path) -> None:
    p = tmp_path / "m.yaml"
    p.write_text(
        "experiments:\n"
        "  - {id: A, description: a}\n"
        "  - {id: B, description: b, hypotheses: [H1], compare_against: Z}\n"
    )
    with pytest.raises(ConfigError, match="unknown"):
        load_ablations(p)


def test_comparison_without_hypothesis_rejected(tmp_path: Path) -> None:
    p = tmp_path / "m.yaml"
    p.write_text(
        "experiments:\n"
        "  - {id: A, description: a}\n"
        "  - {id: B, description: b, compare_against: A}\n"
    )
    with pytest.raises(ConfigError, match="hypothesis"):
        load_ablations(p)


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    p = tmp_path / "m.yaml"
    p.write_text("experiments:\n  - {id: A, description: a}\n  - {id: A, description: b}\n")
    with pytest.raises(ConfigError, match="duplicate"):
        load_ablations(p)
