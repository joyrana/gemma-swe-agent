"""CPU-side pipeline steps shared by the Kaggle notebooks (no torch, fully unit-tested).

* :func:`build_sft_records` — synthetic tool-calling conversations from reference patches;
* :func:`load_external_rows` — curated third-party trajectories converted to the harness format;
* :func:`find_lora_zips` / :func:`extract_adapter` — reuse an adapter from an earlier run;
* :func:`package_profiles` — one validated ``submission_<name>.zip`` per model profile, plus a
  ``submission.zip`` copy of the chosen entry (Kaggle's notebook submit form only offers that
  file name).
"""

from __future__ import annotations

import glob
import hashlib
import logging
import shutil
import tempfile
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gemma_swe.kaggle.external import select, to_conversation
from gemma_swe.kaggle.notebook import read_jsonl
from gemma_swe.kaggle.submission import (
    SubmissionError,
    build_submission,
    load_profile,
    package_submission,
)
from gemma_swe.kaggle.synth import synthesize_all
from gemma_swe.kaggle.tasks import KaggleTask, Snapshot

log = logging.getLogger("gemma_swe.pipeline")

PROFILE_PREFIX = "gemma-"


@dataclass
class SftData:
    """Synthetic conversations per split and the reasons tasks were skipped."""

    train: list[dict[str, Any]] = field(default_factory=list)
    validation: list[dict[str, Any]] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)

    def summary(self, n_train: int, n_val: int) -> str:
        return (
            f"SFT conversations: train {len(self.train)}/{n_train}, "
            f"validation {len(self.validation)}/{n_val}; skipped {dict(self.skipped)}"
        )


def snapshot_loader(snapshots_dir: Path) -> Callable[[KaggleTask], Snapshot]:
    """``task -> Snapshot`` reading ``<snapshots_dir>/<instance_id>.tgz``."""

    def load(task: KaggleTask) -> Snapshot:
        return Snapshot.from_tgz(snapshots_dir / f"{task.instance_id}.tgz")

    return load


def _skip_reason(why: str | None) -> str:
    return str(why).split(":")[-1].strip()[:60] or "unknown"


def build_sft_records(
    train_tasks: Sequence[KaggleTask],
    val_tasks: Sequence[KaggleTask],
    snapshot_for: Callable[[KaggleTask], Snapshot],
    system_prompt: str,
    *,
    budget: dict[str, Any] | None = None,
) -> SftData:
    """Replay every task's reference patch as an ideal trajectory with the harness's tools."""
    data = SftData()
    for split, tasks in (("train", train_tasks), ("validation", val_tasks)):
        rows: list[dict[str, Any]] = getattr(data, split)
        for _task, conv, why in synthesize_all(
            list(tasks), snapshot_for, system_prompt, budget=budget
        ):
            if conv is None:
                data.skipped[_skip_reason(why)] += 1
            else:
                rows.append(conv.to_record())
    return data


def load_external_rows(
    pattern: str,
    limit: int,
    system_prompt: str,
    *,
    reasoning_key: str | None,
    budget: dict[str, Any] | None = None,
    max_tool_chars: int = 0,
    exclude_repos: Iterable[str] = (),
    seed: int = 17,
) -> list[dict[str, Any]]:
    """Up to ``limit`` external trajectories from the first file matching ``pattern``.

    Repositories in ``exclude_repos`` (the competition's own task repositories) are never used,
    so the public leaderboard tasks cannot leak into training.
    """
    if limit <= 0:
        return []
    matches = sorted(glob.glob(pattern, recursive=True))
    if not matches:
        log.warning("no external trajectories match %s", pattern)
        return []
    source = Path(matches[0])
    records = select(read_jsonl(source), limit, exclude_repos=exclude_repos, seed=seed)
    rows: list[dict[str, Any]] = []
    for rec in records:
        msgs = to_conversation(
            rec,
            system_prompt,
            reasoning_key=reasoning_key,
            budget=budget,
            max_tool_chars=max_tool_chars,
        )
        if msgs is not None:
            rows.append({"messages": msgs, "source": source.name})
    log.info("external trajectories: %d/%d usable from %s", len(rows), len(records), source)
    return rows


def find_lora_zips(input_root: Path) -> list[Path]:
    """Submission zips under ``input_root`` that carry a LoRA adapter (``adapters/*``)."""
    found: list[Path] = []
    for path in sorted(input_root.glob("**/submission*.zip")):
        try:
            with zipfile.ZipFile(path) as zf:
                if any(n.startswith("adapters/") for n in zf.namelist()):
                    found.append(path)
        except zipfile.BadZipFile:
            log.warning("skipping unreadable zip %s", path)
    return found


def extract_adapter(zip_path: Path, dest: Path) -> Path:
    """Unpack the single adapter in ``zip_path`` into ``dest`` and return its directory."""
    if dest.exists():
        shutil.rmtree(dest)
    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if n.startswith("adapters/")]
        zf.extractall(dest, members=members)
    configs = sorted(dest.glob("adapters/*/adapter_config.json"))
    if len(configs) != 1:
        raise SubmissionError(f"{zip_path}: expected exactly one adapter, found {len(configs)}")
    return configs[0].parent


def _sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@dataclass(frozen=True)
class PackagedEntry:
    name: str
    path: Path
    model: str
    eval_config: dict[str, Any]
    adapter: str | None

    def summary(self) -> str:
        size = self.path.stat().st_size
        return (
            f"{self.path.name}: {self.model}, adapter={self.adapter}, "
            f"budget={self.eval_config}, {size} bytes, sha256 {_sha12(self.path)}"
        )


def _package_one(
    source: Path,
    profile_path: Path,
    out_dir: Path,
    name: str,
    *,
    adapter_dir: Path | None = None,
) -> PackagedEntry:
    with tempfile.TemporaryDirectory(prefix=f"agent_{name}_") as tmp:
        staged = Path(tmp) / "agent"
        report = build_submission(
            source,
            staged,
            profile=load_profile(profile_path),
            adapter_dir=adapter_dir,
            adapter_name=adapter_dir.name if adapter_dir else "main_lora",
        )
        zip_path = package_submission(staged, out_dir / f"submission_{name}.zip")
    adapters = sorted(report.adapters)
    return PackagedEntry(
        name, zip_path, report.model, dict(report.eval_config), adapters[0] if adapters else None
    )


def package_profiles(
    source: Path,
    profiles_dir: Path,
    out_dir: Path,
    *,
    profiles: Sequence[str],
    submit: str,
    lora_zip: Path | None = None,
    lora_profile: str = "gemma-e4b",
) -> dict[str, PackagedEntry]:
    """Validate and zip ``source`` once per profile; copy ``submission_<submit>.zip`` to
    ``submission.zip``.

    Entries are named after the profile without the ``gemma-`` prefix (``gemma-e4b0`` →
    ``e4b0``). With ``lora_zip`` the adapter inside it is repacked with the current prompt and
    ``lora_profile`` as entry ``<lora_profile name>_lora``, so no retraining is needed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: dict[str, PackagedEntry] = {}
    for profile in profiles:
        name = profile.removeprefix(PROFILE_PREFIX)
        entries[name] = _package_one(source, profiles_dir / f"{profile}.yaml", out_dir, name)
    if lora_zip is not None:
        name = lora_profile.removeprefix(PROFILE_PREFIX) + "_lora"
        with tempfile.TemporaryDirectory(prefix="lora_src_") as tmp:
            adapter_dir = extract_adapter(lora_zip, Path(tmp))
            entries[name] = _package_one(
                source,
                profiles_dir / f"{lora_profile}.yaml",
                out_dir,
                name,
                adapter_dir=adapter_dir,
            )
    if submit not in entries:
        raise SubmissionError(f"submit={submit!r} is not one of {sorted(entries)}")
    shutil.copyfile(entries[submit].path, out_dir / "submission.zip")
    return entries
