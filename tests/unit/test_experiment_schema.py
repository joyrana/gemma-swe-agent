from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from gemma_swe.config import build_config, load_config
from gemma_swe.experiments.artifacts import (
    REQUIRED_DIRS,
    IncompleteExperimentError,
    build_metadata,
    initialize_experiment,
    validate_experiment_dir,
)
from gemma_swe.experiments.environment import capture_git, capture_software
from gemma_swe.experiments.schema import (
    RESULT_PENDING,
    ExperimentMetadata,
    MetricStatus,
    MetricValue,
    experiment_id_for,
)

FIXED_NOW = datetime(2026, 10, 3, tzinfo=UTC)


# --------------------------------------------------------------------- experiment ids


def test_experiment_id_is_deterministic(config_dir: Path) -> None:
    a = load_config(config_dir / "sft.yaml")
    b = load_config(config_dir / "sft.yaml")
    assert experiment_id_for(a) == experiment_id_for(b)


def test_experiment_id_changes_with_seed(config_dir: Path) -> None:
    a = load_config(config_dir / "base.yaml")
    b = load_config(config_dir / "base.yaml", ["experiment.seed=1"])
    assert experiment_id_for(a) != experiment_id_for(b)
    assert experiment_id_for(b).endswith("-s1")


# --------------------------------------------------------------------- metrics


def test_pending_metric_renders_placeholder() -> None:
    assert MetricValue.pending().render() == RESULT_PENDING


def test_pending_metric_cannot_carry_value() -> None:
    with pytest.raises(ValidationError):
        MetricValue(status=MetricStatus.PENDING, value=0.42)


@pytest.mark.parametrize(
    "kwargs",
    [{"value": 0.5, "n": 10}, {"value": 0.5, "source": "x"}, {"n": 10, "source": "x"}],
)
def test_observed_metric_requires_value_n_and_source(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MetricValue(status=MetricStatus.OBSERVED, **kwargs)  # type: ignore[arg-type]


def test_observed_metric_renders_value() -> None:
    m = MetricValue(status=MetricStatus.OBSERVED, value=0.25, n=20, source="results.jsonl")
    assert m.render() == "0.250"


# --------------------------------------------------------------------- provenance


def test_capture_git_reads_real_commit(git_repo: Path) -> None:
    info = capture_git(git_repo)
    assert len(info.commit) == 40
    assert info.dirty is False
    (git_repo / "new.txt").write_text("change")
    assert capture_git(git_repo).dirty is True


def test_capture_git_outside_repo(tmp_path: Path) -> None:
    info = capture_git(tmp_path)
    assert info.commit == "unknown"
    assert info.dirty is True


def test_capture_software_records_missing_libraries() -> None:
    sw = capture_software(("pydantic", "definitely-not-a-real-package-xyz"))
    assert sw.libraries["definitely-not-a-real-package-xyz"] == "not-installed"
    assert sw.libraries["pydantic"] != "not-installed"


def test_research_metadata_rejects_dirty_tree(git_repo: Path) -> None:
    raw = {
        "experiment": {"name": "r", "tier": "research", "hypotheses": ["H1"]},
        "model": {"provider": "gemma", "name": "g", "revision": "abc"},
    }
    cfg = build_config(raw)
    (git_repo / "dirty.txt").write_text("x")
    with pytest.raises(ValidationError, match="clean"):
        build_metadata(cfg, command=["test"], repo_root=git_repo, now=FIXED_NOW)


# --------------------------------------------------------------------- experiment directory


def test_initialize_creates_complete_layout(config_dir: Path, tmp_path: Path) -> None:
    cfg = load_config(config_dir / "base.yaml")
    layout = initialize_experiment(cfg, tmp_path)
    assert layout.root.name == experiment_id_for(cfg)
    for d in REQUIRED_DIRS:
        assert (layout.root / d).is_dir()
    meta = validate_experiment_dir(layout.root)
    assert meta.config_fingerprint == cfg.fingerprint()
    # Written config is the resolved one and reloads to the identical config.
    assert load_config(layout.config) == cfg


def test_metadata_json_roundtrip(config_dir: Path) -> None:
    cfg = load_config(config_dir / "development.yaml")
    meta = build_metadata(cfg, command=["gemma-swe", "x"], now=FIXED_NOW)
    again = ExperimentMetadata.model_validate_json(meta.model_dump_json())
    assert again == meta


def _make_valid(config_dir: Path, tmp_path: Path) -> Path:
    return initialize_experiment(load_config(config_dir / "base.yaml"), tmp_path).root


@pytest.mark.parametrize("missing", ["metadata.json", "metrics.json", "config.yaml"])
def test_missing_artifact_detected(config_dir: Path, tmp_path: Path, missing: str) -> None:
    root = _make_valid(config_dir, tmp_path)
    (root / missing).unlink()
    with pytest.raises(IncompleteExperimentError, match=missing):
        validate_experiment_dir(root)


def test_incomplete_metadata_detected(config_dir: Path, tmp_path: Path) -> None:
    root = _make_valid(config_dir, tmp_path)
    data = json.loads((root / "metadata.json").read_text())
    del data["git"]
    del data["seed"]
    (root / "metadata.json").write_text(json.dumps(data))
    with pytest.raises(IncompleteExperimentError) as exc:
        validate_experiment_dir(root)
    assert "git" in str(exc.value) and "seed" in str(exc.value)


def test_corrupted_trajectory_line_detected(config_dir: Path, tmp_path: Path) -> None:
    root = _make_valid(config_dir, tmp_path)
    (root / "trajectory.jsonl").write_text('{"ok": 1}\n{not json\n')
    with pytest.raises(IncompleteExperimentError, match="line 2"):
        validate_experiment_dir(root)


def test_metrics_id_mismatch_detected(config_dir: Path, tmp_path: Path) -> None:
    root = _make_valid(config_dir, tmp_path)
    (root / "metrics.json").write_text(json.dumps({"experiment_id": "other", "metrics": {}}))
    with pytest.raises(IncompleteExperimentError, match="does not match"):
        validate_experiment_dir(root)


def test_fabricated_metric_in_file_detected(config_dir: Path, tmp_path: Path) -> None:
    root = _make_valid(config_dir, tmp_path)
    exp_id = root.name
    bogus = {
        "experiment_id": exp_id,
        "metrics": {"resolve_rate": {"status": "observed", "value": 0.9}},
    }
    (root / "metrics.json").write_text(json.dumps(bogus))
    with pytest.raises(IncompleteExperimentError, match="resolve_rate"):
        validate_experiment_dir(root)
