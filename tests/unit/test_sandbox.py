"""Sandbox tests. Docker-backed tests run only where a Docker daemon is available (CI)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from gemma_swe.config import SandboxSection
from gemma_swe.environment.sandbox import (
    DockerSandbox,
    LocalSandbox,
    SandboxError,
    docker_create_args,
    docker_exec_args,
)

ISOLATED = SandboxSection(
    backend="local_unsafe",
    isolated_research_environment=True,
    command_timeout_s=10,
    max_output_bytes=2000,
)


def _docker_ok() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True, check=False).returncode == 0


docker = pytest.mark.skipif(not _docker_ok(), reason="no Docker daemon")


@pytest.fixture
def local(tmp_path: Path) -> LocalSandbox:
    ws = tmp_path / "ws"
    ws.mkdir()
    sb = LocalSandbox(ws, ISOLATED)
    yield sb
    sb.close()


def test_local_requires_explicit_isolation(tmp_path: Path) -> None:
    with pytest.raises(SandboxError, match="isolated"):
        LocalSandbox(tmp_path, SandboxSection(backend="docker"))


def test_captures_exit_code_and_streams(local: LocalSandbox) -> None:
    r = local.run(
        [
            sys.executable,
            "-c",
            "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)",
        ]
    )
    assert r.exit_code == 3 and "out" in r.stdout and "err" in r.stderr and not r.ok


def test_failed_command_not_found(local: LocalSandbox) -> None:
    r = local.run(["definitely-not-a-command-xyz"])
    assert r.exit_code == 127


def test_timeout_kills_process_group(local: LocalSandbox, tmp_path: Path) -> None:
    marker = tmp_path / "survived"
    script = local.workspace / "spawn.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "child = 'import time; time.sleep(4); open(sys.argv[1], \"w\").close()'\n"
        "subprocess.Popen([sys.executable, '-c', 'import sys; ' + child, sys.argv[1]])\n"
        "time.sleep(60)\n"
    )
    r = local.run([sys.executable, "spawn.py", str(marker)], timeout_s=1)
    assert r.timed_out
    import time

    time.sleep(5)
    assert not marker.exists(), "grandchild process survived the timeout"


def test_infinite_loop_terminates(local: LocalSandbox) -> None:
    r = local.run([sys.executable, "-c", "while True: pass"], timeout_s=1)
    assert r.timed_out and not r.ok


def test_environment_is_scrubbed(local: LocalSandbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_supersecretvalue1234567890")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "abc")
    r = local.run([sys.executable, "-c", "import os; print(sorted(os.environ))"])
    assert "HF_TOKEN" not in r.stdout and "AWS_SECRET_ACCESS_KEY" not in r.stdout


def test_home_is_not_the_users_home(local: LocalSandbox) -> None:
    r = local.run([sys.executable, "-c", "import os; print(os.environ['HOME'])"])
    assert r.stdout.strip() != str(Path.home())


def test_cwd_escape_rejected(local: LocalSandbox) -> None:
    with pytest.raises(SandboxError, match="escapes"):
        local.run(["true"], cwd="../..")


def test_output_truncated(local: LocalSandbox) -> None:
    r = local.run([sys.executable, "-c", "print('x' * 10000)"])
    assert r.truncated and len(r.stdout) < 3000 and "truncated" in r.stdout


def test_closed_sandbox_refuses(local: LocalSandbox) -> None:
    local.close()
    with pytest.raises(SandboxError):
        local.run(["true"])


def test_docker_args_enforce_isolation(tmp_path: Path) -> None:
    args = docker_create_args(SandboxSection(), tmp_path, "c1", "python:3.11-slim", "1000:1000")
    joined = " ".join(args)
    for flag in (
        "--network none",
        "--cap-drop ALL",
        "--read-only",
        "--security-opt no-new-privileges",
        "--pids-limit 512",
        "--memory 4096m",
        "--memory-swap 4096m",
        "--user 1000:1000",
    ):
        assert flag in joined, flag
    assert f"source={tmp_path}" in joined
    assert not any("HF_TOKEN" in a or "AWS" in a for a in args)


def test_docker_exec_wraps_timeout() -> None:
    args = docker_exec_args("c1", ["pytest"], 30)
    assert args[:4] == ["exec", "--workdir", "/workspace", "c1"]
    assert args[4:7] == ["timeout", "--signal=KILL", "30s"]


@pytest.mark.docker
@docker
def test_docker_sandbox_has_no_network_and_readonly_root(tmp_path: Path) -> None:
    sb = DockerSandbox(tmp_path, SandboxSection(command_timeout_s=60))
    try:
        r = sb.run(["python3", "-c", "import socket; socket.create_connection(('1.1.1.1', 53), 3)"])
        assert r.exit_code != 0
        r = sb.run(["sh", "-c", "touch /etc/pwned"])
        assert r.exit_code != 0
        r = sb.run(["sh", "-c", "echo hi > /workspace/ok.txt && cat /workspace/ok.txt"])
        assert r.ok and "hi" in r.stdout
        r = sb.run(["sh", "-c", "sleep 30"], timeout_s=2)
        assert r.timed_out
    finally:
        sb.close()
