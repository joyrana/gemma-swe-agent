from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from gemma_swe.config import (
    Config,
    ConfigError,
    ExperimentTier,
    build_config,
    deep_merge,
    dump_config,
    load_config,
    load_raw,
    parse_override,
)

SHIPPED = ["base", "development", "sft", "preference", "rl", "evaluation"]


def _minimal(**sections: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {"experiment": {"name": "t"}}
    return deep_merge(raw, sections)


# --------------------------------------------------------------------- shipped configs


@pytest.mark.parametrize("name", SHIPPED)
def test_shipped_configs_validate(config_dir: Path, name: str) -> None:
    cfg = load_config(config_dir / f"{name}.yaml")
    assert isinstance(cfg, Config)


def test_base_defaults_are_safe(config_dir: Path) -> None:
    cfg = load_config(config_dir / "base.yaml")
    assert cfg.model.provider == "mock"
    assert cfg.experiment.tier is ExperimentTier.SMOKE
    assert cfg.sandbox.backend == "docker"
    assert cfg.sandbox.network == "none"
    assert cfg.sandbox.allow_secrets is False
    assert ".env" in cfg.sandbox.denied_paths


def test_extends_chain_merges_deeply(config_dir: Path) -> None:
    cfg = load_config(config_dir / "preference.yaml")
    # from preference.yaml
    assert cfg.training.stage == "preference"
    assert cfg.training.optim.learning_rate == pytest.approx(5e-6)
    # inherited from sft.yaml (sibling keys of the overridden one survive)
    assert cfg.training.optim.gradient_accumulation_steps == 16
    # inherited from development.yaml
    assert cfg.model.name == "google/gemma-4-E4B-it"
    # inherited from base.yaml
    assert cfg.reward.weights.test_success == 1.0


def test_reward_defaults_match_spec(config_dir: Path) -> None:
    w = load_config(config_dir / "base.yaml").reward.weights
    assert (w.test_success, w.correctness, w.regression_free) == (1.0, 1.0, 1.0)
    assert (w.minimality, w.efficiency, w.failed_execution, w.unnecessary_changes) == (
        0.25,
        0.25,
        0.25,
        0.25,
    )


# --------------------------------------------------------------------- loader behaviour


def test_circular_extends_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ConfigError, match="circular"):
        load_raw(tmp_path / "a.yaml")


def test_missing_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_invalid_yaml_is_a_config_error(tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("experiment: [unclosed\n")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(p)


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match=r"agent\.max_stepz"):
        build_config(_minimal(agent={"max_stepz": 3}))


def test_error_messages_name_the_field() -> None:
    with pytest.raises(ConfigError) as exc:
        build_config(_minimal(agent={"max_steps": 0}))
    assert "agent.max_steps" in str(exc.value)


def test_cli_override_applies(config_dir: Path) -> None:
    cfg = load_config(config_dir / "base.yaml", ["agent.max_steps=7", "experiment.seed=3"])
    assert cfg.agent.max_steps == 7
    assert cfg.experiment.seed == 3


@pytest.mark.parametrize("expr", ["no-equals-sign", "=5"])
def test_malformed_override_rejected(expr: str) -> None:
    with pytest.raises(ConfigError):
        parse_override(expr)


def test_config_is_immutable(config_dir: Path) -> None:
    cfg = load_config(config_dir / "base.yaml")
    with pytest.raises(Exception, match="frozen"):
        cfg.agent.max_steps = 1  # type: ignore[misc]


def test_dump_roundtrip_preserves_fingerprint(config_dir: Path, tmp_path: Path) -> None:
    cfg = load_config(config_dir / "rl.yaml")
    out = tmp_path / "resolved.yaml"
    dump_config(cfg, out)
    again = load_config(out)
    assert again == cfg
    assert again.fingerprint() == cfg.fingerprint()


def test_fingerprint_sensitive_to_any_change(config_dir: Path) -> None:
    a = load_config(config_dir / "base.yaml")
    b = load_config(config_dir / "base.yaml", ["reward.weights.minimality=0.3"])
    assert a.fingerprint() != b.fingerprint()


# --------------------------------------------------------------------- research invariants


def test_research_tier_rejects_mock_model() -> None:
    raw = _minimal(experiment={"tier": "research", "hypotheses": ["H1"]})
    with pytest.raises(ConfigError, match="mock"):
        build_config(raw)


def test_research_tier_requires_pinned_revision() -> None:
    raw = _minimal(
        experiment={"tier": "research", "hypotheses": ["H1"]},
        model={"provider": "gemma", "name": "google/gemma-4-E4B-it"},
    )
    with pytest.raises(ConfigError, match="revision"):
        build_config(raw)


def test_research_tier_requires_hypotheses() -> None:
    raw = _minimal(
        experiment={"tier": "research"},
        model={"provider": "gemma", "name": "g", "revision": "abc"},
    )
    with pytest.raises(ConfigError, match="hypotheses"):
        build_config(raw)


def test_research_tier_test_split_forbids_subsets() -> None:
    raw = _minimal(
        experiment={"tier": "research", "hypotheses": ["H1"]},
        model={"provider": "gemma", "name": "g", "revision": "abc"},
        evaluation={"split": "test"},
        dataset={"subset_size": 10},
    )
    with pytest.raises(ConfigError, match="subset"):
        build_config(raw)


def test_valid_research_config_accepted() -> None:
    raw = _minimal(
        experiment={"tier": "research", "hypotheses": ["H1"]},
        model={"provider": "gemma", "name": "g", "revision": "abc"},
    )
    assert build_config(raw).experiment.tier is ExperimentTier.RESEARCH


def test_overlapping_dataset_splits_rejected() -> None:
    raw = _minimal(dataset={"splits": {"train": "x.jsonl", "test": "x.jsonl"}})
    with pytest.raises(ConfigError, match="distinct"):
        build_config(raw)


def test_training_requires_train_split() -> None:
    with pytest.raises(ConfigError, match=r"splits\.train"):
        build_config(_minimal(training={"stage": "sft"}))


def test_rl_requires_execution_feedback() -> None:
    raw = _minimal(
        training={"stage": "rl"},
        dataset={"splits": {"train": "t.jsonl"}},
        agent={"components": {"execution_feedback": False}},
    )
    with pytest.raises(ConfigError, match="execution feedback"):
        build_config(raw)


@pytest.mark.parametrize("weight", ["test_success", "minimality", "failed_execution"])
def test_negative_reward_weights_rejected(weight: str) -> None:
    with pytest.raises(ConfigError):
        build_config(_minimal(reward={"weights": {weight: -0.1}}))


def test_reward_hacking_penalty_must_be_non_positive() -> None:
    with pytest.raises(ConfigError):
        build_config(_minimal(reward={"reward_hacking": {"penalty": 0.5}}))


def test_protected_paths_cover_tests_and_ci() -> None:
    globs = build_config(_minimal()).reward.reward_hacking.protected_path_globs
    for required in ("tests/**", "**/conftest.py", ".github/**", "pyproject.toml"):
        assert required in globs
