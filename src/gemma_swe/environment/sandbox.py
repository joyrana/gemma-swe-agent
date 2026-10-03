"""Execution sandboxes for untrusted repository code (spec §8).

``DockerSandbox`` is the default and the only backend allowed outside an explicitly isolated
research environment. It runs one long-lived container per task with:

* ``--network none``                   no network
* ``--cpus / --memory / --pids-limit`` resource limits (memory-swap pinned = no swap)
* ``--read-only`` + tmpfs ``/tmp``      immutable root filesystem
* ``--cap-drop ALL``, ``no-new-privileges``, non-root ``--user``
* only the task workspace bind-mounted; no host env vars, no secrets
* every command wrapped in ``timeout -s KILL`` inside the container *and* a host-side
  timeout that kills the ``docker exec`` client

``LocalSandbox`` runs commands directly on the host with a scrubbed environment, a new
process group (killed on timeout), and rlimits. It is for CI and disposable VMs only and is
refused by config validation unless ``isolated_research_environment: true``.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path

from gemma_swe.config import SandboxSection
from gemma_swe.environment.execution import ExecResult

CONTAINER_WORKDIR = "/workspace"

# Only these variables reach sandboxed processes. Everything else (tokens, cloud creds,
# proxies, SSH agents) is dropped.
_SAFE_ENV = {
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONUNBUFFERED": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "NO_COLOR": "1",
}


class SandboxError(Exception):
    """The sandbox itself failed (not the command running inside it)."""


def _truncate(data: bytes, limit: int) -> tuple[str, bool]:
    if len(data) <= limit:
        return data.decode("utf-8", errors="replace"), False
    head = data[: limit // 2].decode("utf-8", errors="replace")
    tail = data[-limit // 2 :].decode("utf-8", errors="replace")
    omitted = len(data) - limit
    return f"{head}\n... [{omitted} bytes truncated] ...\n{tail}", True


class Sandbox(ABC):
    """Runs commands against one task workspace."""

    def __init__(self, workspace: Path, config: SandboxSection) -> None:
        self.workspace = workspace.resolve()
        self.config = config
        self._closed = False

    @property
    @abstractmethod
    def workdir(self) -> str:
        """Path of the workspace as seen by sandboxed processes."""

    @abstractmethod
    def _spawn(
        self, command: Sequence[str], timeout_s: float, cwd: str | None
    ) -> tuple[int, bytes, bytes, bool]:
        """Return (exit_code, stdout, stderr, timed_out)."""

    def run(
        self, command: Sequence[str], *, timeout_s: float | None = None, cwd: str | None = None
    ) -> ExecResult:
        if self._closed:
            raise SandboxError("sandbox already destroyed")
        if not command:
            raise ValueError("empty command")
        timeout = min(timeout_s or self.config.command_timeout_s, self.config.command_timeout_s)
        started = time.monotonic()
        code, out, err, timed_out = self._spawn(list(command), timeout, cwd)
        limit = self.config.max_output_bytes
        stdout, t1 = _truncate(out, limit)
        stderr, t2 = _truncate(err, limit)
        return ExecResult(
            command=tuple(command),
            exit_code=code,
            stdout=stdout,
            stderr=stderr,
            duration_s=round(time.monotonic() - started, 4),
            timed_out=timed_out,
            truncated=t1 or t2,
        )

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ----------------------------------------------------------------------------- local


def _rlimit_preexec(config: SandboxSection) -> Callable[[], None]:
    def apply() -> None:
        import resource

        mem = config.memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        cpu = int(config.command_timeout_s) + 5
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


class LocalSandbox(Sandbox):
    """Host execution with a scrubbed env. ONLY for isolated research environments / CI."""

    def __init__(self, workspace: Path, config: SandboxSection) -> None:
        if not config.isolated_research_environment:
            raise SandboxError(
                "LocalSandbox runs untrusted code on the host and requires "
                "sandbox.isolated_research_environment=true"
            )
        super().__init__(workspace, config)
        self._home = self.workspace.parent / f".home-{self.workspace.name}"
        self._home.mkdir(exist_ok=True)

    @property
    def workdir(self) -> str:
        return str(self.workspace)

    def _env(self) -> dict[str, str]:
        env = dict(_SAFE_ENV)
        env["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
        env["HOME"] = str(self._home)
        env["TMPDIR"] = str(self._home)
        return env

    def _spawn(
        self, command: Sequence[str], timeout_s: float, cwd: str | None
    ) -> tuple[int, bytes, bytes, bool]:
        run_dir = self.workspace if cwd is None else (self.workspace / cwd).resolve()
        if not run_dir.is_relative_to(self.workspace):
            raise SandboxError(f"cwd escapes workspace: {cwd}")
        try:
            proc = subprocess.Popen(
                list(command),
                cwd=run_dir,
                env=self._env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,  # own process group → we can kill all descendants
                preexec_fn=_rlimit_preexec(self.config),
            )
        except FileNotFoundError as e:
            return 127, b"", str(e).encode(), False
        try:
            out, err = proc.communicate(timeout=timeout_s)
            return proc.returncode, out, err, False
        except subprocess.TimeoutExpired:
            with _suppress_process_errors():
                os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            return -9, out, err + b"\n[killed: timeout]", True

    def close(self) -> None:
        shutil.rmtree(self._home, ignore_errors=True)
        super().close()


class _suppress_process_errors:  # noqa: N801 - used as a context manager
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> bool:
        return exc_type is not None and issubclass(exc_type, ProcessLookupError | PermissionError)


# ----------------------------------------------------------------------------- docker


def docker_create_args(
    config: SandboxSection,
    workspace: Path,
    name: str,
    image: str,
    uid_gid: str | None = None,
) -> list[str]:
    """Pure function so the isolation flags can be unit-tested without a Docker daemon."""
    args = [
        "run",
        "--detach",
        "--rm",
        "--name",
        name,
        "--network",
        config.network,
        "--cpus",
        str(config.cpus),
        "--memory",
        f"{config.memory_mb}m",
        "--memory-swap",
        f"{config.memory_mb}m",
        "--pids-limit",
        str(config.pids_limit),
        "--security-opt",
        "no-new-privileges",
        "--mount",
        f"type=bind,source={workspace},target={CONTAINER_WORKDIR}",
        "--workdir",
        CONTAINER_WORKDIR,
        "--tmpfs",
        "/tmp:rw,exec,size=512m",
        "--label",
        "gemma-swe=sandbox",
    ]
    if config.drop_capabilities:
        args += ["--cap-drop", "ALL"]
    if config.read_only_rootfs:
        args += ["--read-only", "--tmpfs", "/root:rw,size=256m"]
    if uid_gid:
        args += ["--user", uid_gid]
    for key, value in _SAFE_ENV.items():
        args += ["--env", f"{key}={value}"]
    args += ["--env", "HOME=/tmp", "--entrypoint", "sleep", image, "infinity"]
    return args


def docker_exec_args(
    name: str, command: Sequence[str], timeout_s: float, cwd: str | None = None
) -> list[str]:
    workdir = CONTAINER_WORKDIR if cwd is None else f"{CONTAINER_WORKDIR}/{cwd.lstrip('/')}"
    inner = ["timeout", "--signal=KILL", f"{max(1, int(timeout_s))}s", *command]
    return ["exec", "--workdir", workdir, name, *inner]


class DockerSandbox(Sandbox):
    def __init__(
        self,
        workspace: Path,
        config: SandboxSection,
        *,
        instance_id: str = "",
        docker_bin: str = "docker",
        run_as_host_user: bool = True,
    ) -> None:
        super().__init__(workspace, config)
        self.docker_bin = docker_bin
        self.image = config.image.format(instance_id=instance_id)
        self.name = f"gswe-{uuid.uuid4().hex[:12]}"
        uid_gid = f"{os.getuid()}:{os.getgid()}" if run_as_host_user else None
        create = docker_create_args(config, self.workspace, self.name, self.image, uid_gid)
        result = subprocess.run(
            [docker_bin, *create], capture_output=True, text=True, timeout=300, check=False
        )
        if result.returncode != 0:
            raise SandboxError(f"failed to start container from {self.image}: {result.stderr}")

    @property
    def workdir(self) -> str:
        return CONTAINER_WORKDIR

    def _spawn(
        self, command: Sequence[str], timeout_s: float, cwd: str | None
    ) -> tuple[int, bytes, bytes, bool]:
        argv = [self.docker_bin, *docker_exec_args(self.name, command, timeout_s, cwd)]
        try:
            proc = subprocess.run(argv, capture_output=True, timeout=timeout_s + 15, check=False)
        except subprocess.TimeoutExpired as e:
            return -9, e.stdout or b"", (e.stderr or b"") + b"\n[killed: timeout]", True
        # `timeout --signal=KILL` makes the command exit 137; an OOM kill also yields 137,
        # which we conservatively count as a timeout-class failure.
        timed_out = proc.returncode == 137
        return proc.returncode, proc.stdout, proc.stderr, timed_out

    def close(self) -> None:
        if not self._closed:
            subprocess.run(
                [self.docker_bin, "rm", "--force", self.name],
                capture_output=True,
                timeout=60,
                check=False,
            )
        super().close()


def create_sandbox(workspace: Path, config: SandboxSection, *, instance_id: str = "") -> Sandbox:
    if config.backend == "docker":
        return DockerSandbox(workspace, config, instance_id=instance_id)
    return LocalSandbox(workspace, config)
