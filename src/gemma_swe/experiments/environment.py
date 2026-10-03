"""Capture the provenance of a run: git state, hardware, and software versions.

Nothing here imports torch at module load; GPU/CUDA info is probed lazily so CPU-only CI
can still produce complete metadata (with ``gpus=()`` and ``cuda_version=None``).
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path

from gemma_swe import __version__
from gemma_swe.experiments.schema import GitInfo, HardwareInfo, SoftwareInfo

TRACKED_LIBRARIES: tuple[str, ...] = (
    "pydantic",
    "pyyaml",
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "datasets",
    "bitsandbytes",
    "mlflow",
    "docker",
)


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def capture_git(repo_root: Path | None = None) -> GitInfo:
    root = repo_root or Path.cwd()
    commit = _git(["rev-parse", "HEAD"], root)
    if not commit:
        return GitInfo(commit="unknown", dirty=True)
    status = _git(["status", "--porcelain"], root)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    return GitInfo(commit=commit, dirty=bool(status), branch=branch)


def _probe_cuda() -> tuple[tuple[str, ...], str | None]:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return (), None
    if not torch.cuda.is_available():
        return (), None
    gpus = tuple(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    return gpus, torch.version.cuda


def capture_hardware() -> HardwareInfo:
    gpus, cuda = _probe_cuda()
    return HardwareInfo(
        platform=platform.platform(),
        machine=platform.machine(),
        cpu_count=os.cpu_count() or 1,
        gpus=gpus,
        cuda_version=cuda,
    )


def capture_software(libraries: tuple[str, ...] = TRACKED_LIBRARIES) -> SoftwareInfo:
    versions: dict[str, str] = {}
    for lib in libraries:
        try:
            versions[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            versions[lib] = "not-installed"
    return SoftwareInfo(
        python_version=sys.version.split()[0],
        package_version=__version__,
        libraries=versions,
    )
