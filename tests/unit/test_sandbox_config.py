"""Security-relevant configuration guards (spec §8). Runtime sandbox tests arrive in Phase 1."""

from __future__ import annotations

import pytest

from gemma_swe.config import ConfigError, build_config


def _cfg(**sandbox: object) -> dict[str, object]:
    return {"experiment": {"name": "t"}, "sandbox": sandbox}


def test_secrets_require_isolated_environment() -> None:
    with pytest.raises(ConfigError, match="isolated_research_environment"):
        build_config(_cfg(allow_secrets=True))


def test_local_unsafe_backend_requires_isolated_environment() -> None:
    with pytest.raises(ConfigError, match="local_unsafe"):
        build_config(_cfg(backend="local_unsafe"))


def test_explicit_isolation_unlocks_options() -> None:
    cfg = build_config(
        _cfg(backend="local_unsafe", allow_secrets=True, isolated_research_environment=True)
    )
    assert cfg.sandbox.allow_secrets


def test_unknown_network_mode_rejected() -> None:
    with pytest.raises(ConfigError):
        build_config(_cfg(network="host"))


@pytest.mark.parametrize(
    "field,value", [("memory_mb", 64), ("cpus", 0), ("command_timeout_s", 0), ("pids_limit", 0)]
)
def test_resource_limits_must_be_positive(field: str, value: float) -> None:
    with pytest.raises(ConfigError):
        build_config(_cfg(**{field: value}))


def test_default_denylist_covers_credentials() -> None:
    denied = build_config(_cfg()).sandbox.denied_paths
    for pattern in (".env", "**/.ssh/**", "**/.aws/**", "**/.git-credentials"):
        assert pattern in denied
