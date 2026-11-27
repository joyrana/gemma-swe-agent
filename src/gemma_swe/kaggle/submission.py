"""Offline validation and packaging of a Kaggle ``submission.zip`` agent config.

The scorer compiles the directory with ``adk-submission``; that library only exists inside
Kaggle notebooks. This module re-implements the *documented* rules (HARNESS_README §2-3) so a
bad submission fails here, in CI, instead of burning one of the competition's daily submissions.
It is deliberately stricter than the scorer where the docs are ambiguous.
"""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gemma_swe.kaggle import harness

_ADAPTER_RE = re.compile(harness.ADAPTER_NAME_PATTERN)

# Worst case (every task runs to its time cap) must fit well inside Kaggle's 12 h run.
WORST_CASE_HOURS = 10.0


class SubmissionError(ValueError):
    """The submission directory violates a competition rule."""


@dataclass(frozen=True)
class Include:
    """Placeholder produced by the ``!include`` tag while parsing."""

    path: str


class _Loader(yaml.SafeLoader):
    pass


def _include(loader: yaml.SafeLoader, node: yaml.Node) -> Include:
    value = loader.construct_scalar(node)  # type: ignore[arg-type]
    return Include(str(value))


_Loader.add_constructor("!include", _include)


def _resolve_inside(root: Path, base_dir: Path, rel: str) -> Path:
    if "\x00" in rel or Path(rel).is_absolute():
        raise SubmissionError(f"!include path must be relative: {rel!r}")
    target = (base_dir / rel).resolve()
    if not target.is_relative_to(root.resolve()):
        raise SubmissionError(f"!include escapes the submission root: {rel!r}")
    if not target.is_file():
        raise SubmissionError(f"!include target does not exist: {rel!r}")
    return target


def load_yaml(path: Path, root: Path, _depth: int = 0, _stack: tuple[Path, ...] = ()) -> Any:
    """Parse ``path`` and expand ``!include`` (``.md``/``.txt`` → text, YAML → recursive)."""
    if _depth > 10:
        raise SubmissionError("!include nesting deeper than 10")
    rp = path.resolve()
    if rp in _stack:
        raise SubmissionError(f"!include cycle at {path}")
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    except yaml.YAMLError as exc:
        raise SubmissionError(f"{path.name}: invalid YAML: {exc}") from exc

    def expand(obj: Any) -> Any:
        if isinstance(obj, Include):
            target = _resolve_inside(root, path.parent, obj.path)
            if target.suffix in (".md", ".txt"):
                return target.read_text(encoding="utf-8")
            if target.suffix in (".yaml", ".yml"):
                return load_yaml(target, root, _depth + 1, (*_stack, rp))
            raise SubmissionError(f"!include of unsupported file type: {obj.path}")
        if isinstance(obj, dict):
            return {k: expand(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [expand(v) for v in obj]
        return obj

    return expand(data)


@dataclass
class AgentInfo:
    name: str
    config_path: Path
    agent_class: str
    model: str | None
    adapter: str | None
    tools: list[str] = field(default_factory=list)
    agent_tools: list[Path] = field(default_factory=list)
    sub_agents: list[Path] = field(default_factory=list)
    instruction_chars: int = 0


@dataclass
class SubmissionReport:
    root: Path
    agents: list[AgentInfo]
    models: set[str]
    adapters: dict[str, Path]
    total_bytes: int
    file_count: int
    eval_config: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    @property
    def model(self) -> str:
        return next(iter(self.models))

    @property
    def small_model_prize_eligible(self) -> bool:
        return self.model in harness.SMALL_MODEL_PRIZE_MODELS

    def summary(self) -> str:
        lines = [
            f"submission: {self.root}",
            f"model: {self.model} (small-model prize eligible: {self.small_model_prize_eligible})",
            f"agents: {', '.join(a.name for a in self.agents)}",
            f"adapters: {', '.join(sorted(self.adapters)) or 'none'}",
            f"files: {self.file_count}, size: {self.total_bytes / 1024**2:.2f} MiB",
            f"eval_config: {self.eval_config or 'harness defaults'}",
        ]
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def find_root_config(root: Path) -> Path:
    found = [root / n for n in harness.ROOT_CONFIG_NAMES if (root / n).is_file()]
    if len(found) != 1:
        raise SubmissionError(
            f"expected exactly one root config ({', '.join(harness.ROOT_CONFIG_NAMES)}), "
            f"found {len(found)}"
        )
    return found[0]


def _check_files(root: Path) -> tuple[int, int]:
    total = count = 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_symlink():
            raise SubmissionError(f"symlinks are not permitted: {rel}")
        if p.is_dir():
            continue
        count += 1
        total += p.stat().st_size
        if p.suffix.lower() not in harness.ALLOWED_EXTENSIONS:
            raise SubmissionError(f"disallowed file extension: {rel}")
    if count > harness.MAX_FILE_COUNT:
        raise SubmissionError(f"too many files: {count}")
    if total >= harness.MAX_TOTAL_BYTES:
        raise SubmissionError(f"submission is {total} bytes; limit is < 3 GiB")
    return total, count


def _check_generation(cfg: Any, where: str) -> None:
    if cfg is None:
        return
    if not isinstance(cfg, dict):
        raise SubmissionError(f"{where}: generate_content_config must be a mapping")
    unknown = set(cfg) - harness.GENERATION_FIELDS
    if unknown:
        raise SubmissionError(f"{where}: unsupported generation fields {sorted(unknown)}")
    mot = cfg.get("max_output_tokens")
    if mot is not None and not (1 <= int(mot) <= harness.MAX_CONTEXT_TOKENS):
        raise SubmissionError(f"{where}: max_output_tokens out of range: {mot}")
    if "temperature" in cfg and float(cfg["temperature"]) < 0:
        raise SubmissionError(f"{where}: temperature must be >= 0")
    if "top_p" in cfg and not (0.0 <= float(cfg["top_p"]) <= 1.0):
        raise SubmissionError(f"{where}: top_p must be in [0, 1]")
    if "top_k" in cfg and int(cfg["top_k"]) < 1:
        raise SubmissionError(f"{where}: top_k must be >= 1")
    tc = cfg.get("thinking_config")
    if tc is not None:
        if not isinstance(tc, dict):
            raise SubmissionError(f"{where}: thinking_config must be a mapping")
        budget = tc.get("thinking_budget")
        if budget is not None and not (0 <= int(budget) <= harness.MAX_CONTEXT_TOKENS):
            raise SubmissionError(f"{where}: thinking_budget out of range: {budget}")
        level = tc.get("thinking_level")
        if level is not None and str(level).upper() not in harness.THINKING_LEVELS:
            raise SubmissionError(f"{where}: invalid thinking_level {level!r}")
        if budget is not None and mot is not None and int(budget) >= int(mot):
            raise SubmissionError(
                f"{where}: thinking_budget ({budget}) must leave room in max_output_tokens ({mot})"
            )


def _walk_agents(root: Path, cfg_path: Path, seen: dict[Path, AgentInfo], depth: int) -> None:
    rp = cfg_path.resolve()
    if rp in seen:
        return
    if depth > 50:
        raise SubmissionError("agent nesting deeper than 50")
    data = load_yaml(cfg_path, root)
    rel = cfg_path.relative_to(root) if cfg_path.is_relative_to(root) else cfg_path
    if not isinstance(data, dict) or not data.get("name"):
        raise SubmissionError(f"{rel}: an agent config needs a 'name'")
    agent_class = str(data.get("agent_class", "LlmAgent"))
    if agent_class not in harness.AGENT_CLASSES:
        raise SubmissionError(f"{rel}: unsupported agent_class {agent_class!r}")
    instruction = data.get("instruction") or ""
    if not isinstance(instruction, str):
        raise SubmissionError(f"{rel}: instruction must be text")
    if len(instruction) > harness.MAX_INSTRUCTION_CHARS:
        raise SubmissionError(f"{rel}: instruction longer than 1,000,000 chars")
    model = data.get("model")
    info = AgentInfo(
        name=str(data["name"]),
        config_path=cfg_path,
        agent_class=agent_class,
        model=harness.normalize_model_name(str(model)) if model else None,
        adapter=str(data["adapter"]) if data.get("adapter") else None,
        instruction_chars=len(instruction),
    )
    if agent_class == "LlmAgent" and info.model is None:
        raise SubmissionError(f"{rel}: LlmAgent requires a model")
    _check_generation(data.get("generate_content_config"), str(rel))
    for tool in data.get("tools") or []:
        if isinstance(tool, str):
            if tool not in harness.BUILTIN_TOOLS:
                raise SubmissionError(f"{rel}: unknown tool {tool!r}")
            info.tools.append(tool)
        elif isinstance(tool, dict) and "agent_tool" in tool:
            sub = _resolve_inside(root, cfg_path.parent, str(tool["agent_tool"]["config_path"]))
            info.agent_tools.append(sub)
        else:
            raise SubmissionError(f"{rel}: unsupported tool entry {tool!r}")
    for sub_ref in data.get("sub_agents") or []:
        if not isinstance(sub_ref, dict) or "config_path" not in sub_ref:
            raise SubmissionError(f"{rel}: sub_agents entries must be {{config_path: ...}}")
        info.sub_agents.append(_resolve_inside(root, cfg_path.parent, str(sub_ref["config_path"])))
    for skill in data.get("skills") or []:
        skill_dir = (cfg_path.parent / str(skill)).resolve()
        if not skill_dir.is_relative_to(root.resolve()) or not (skill_dir / "SKILL.md").is_file():
            raise SubmissionError(f"{rel}: skill {skill!r} needs a SKILL.md inside the submission")
    seen[rp] = info
    for child in [*info.agent_tools, *info.sub_agents]:
        _walk_agents(root, child, seen, depth + 1)


def _discover_adapters(root: Path) -> dict[str, Path]:
    adir = root / "adapters"
    found: dict[str, Path] = {}
    if not adir.is_dir():
        return found
    for d in sorted(p for p in adir.iterdir() if p.is_dir()):
        if not _ADAPTER_RE.fullmatch(d.name):
            raise SubmissionError(f"unsafe adapter name {d.name!r}")
        cfg, weights = d / "adapter_config.json", d / "adapter_model.safetensors"
        if not cfg.is_file() or not weights.is_file():
            raise SubmissionError(
                f"adapters/{d.name} needs adapter_config.json and adapter_model.safetensors"
            )
        meta = json.loads(cfg.read_text(encoding="utf-8"))
        if meta.get("peft_type", "LORA") != "LORA":
            raise SubmissionError(f"adapters/{d.name}: only LoRA adapters are supported")
        if int(meta.get("r", 0)) > harness.MAX_LORA_RANK:
            raise SubmissionError(f"adapters/{d.name}: rank {meta.get('r')} exceeds 128")
        found[d.name] = d
    return found


def load_eval_config(root: Path) -> dict[str, Any]:
    for name in ("eval_config.yaml", "eval_config.yml"):
        p = root / name
        if p.is_file():
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            sec = raw.get("evaluation", raw) if isinstance(raw, dict) else {}
            if not isinstance(sec, dict):
                raise SubmissionError(f"{name}: 'evaluation' must be a mapping")
            unknown = set(sec) - harness.EVAL_CONFIG_KEYS - {"verification_timeout_seconds"}
            if unknown:
                raise SubmissionError(f"{name}: unknown keys {sorted(unknown)}")
            return dict(sec)
    return {}


def validate_submission(root: Path, *, expected_tasks: int = 130) -> SubmissionReport:
    """Validate ``root`` against the documented competition rules; raise on violations."""
    root = Path(root)
    if not root.is_dir():
        raise SubmissionError(f"not a directory: {root}")
    total, count = _check_files(root)
    seen: dict[Path, AgentInfo] = {}
    _walk_agents(root, find_root_config(root), seen, 0)
    agents = list(seen.values())
    models = {a.model for a in agents if a.model}
    if len(models) != 1:
        raise SubmissionError(f"exactly one base model is allowed, found {sorted(models)}")
    model = next(iter(models))
    if model not in harness.ALLOWED_MODELS:
        raise SubmissionError(f"model {model!r} is not an official competition model")
    adapters = _discover_adapters(root)
    for a in agents:
        if a.adapter and a.adapter not in adapters:
            raise SubmissionError(f"agent {a.name!r} references missing adapter {a.adapter!r}")
    eval_cfg = load_eval_config(root)
    report = SubmissionReport(root, agents, models, adapters, total, count, eval_cfg)
    names = [a.name for a in agents]
    if len(set(names)) != len(names):
        raise SubmissionError(f"agent names must be unique: {names}")
    root_agent = agents[0]
    if root_agent.agent_class == "LlmAgent" and "submit_patch" not in root_agent.tools:
        report.warnings.append(
            "root agent cannot call submit_patch (harness falls back to git diff)"
        )
    unused = set(adapters) - {a.adapter for a in agents if a.adapter}
    if unused:
        report.warnings.append(f"adapters never referenced by an agent: {sorted(unused)}")
    # Budget for the worst case: every task may run to its cap (a 31B run at 8 min/task hit
    # "Notebook Timeout"). Keep tasks x cap within ~10 h, leaving time for model load and setup.
    minutes = float(eval_cfg.get("max_time_minutes", 60.0))
    worst_hours = expected_tasks * minutes / 60.0
    if worst_hours > WORST_CASE_HOURS:
        raise SubmissionError(
            f"max_time_minutes={minutes}: worst case {expected_tasks} tasks x {minutes} min"
            f" = {worst_hours:.1f} h > {WORST_CASE_HOURS} h (Kaggle stops the run at 12 h)"
        )
    return report


def set_model(root: Path, model: str) -> None:
    """Rewrite every ``model:`` line in the submission's agent YAMLs to ``model``."""
    if model not in harness.ALLOWED_MODELS:
        raise SubmissionError(f"model {model!r} is not an official competition model")
    for p in sorted(root.rglob("*.y*ml")):
        text = p.read_text(encoding="utf-8")
        new = re.sub(r"^(\s*model:\s*).*$", rf"\g<1>{model}", text, flags=re.MULTILINE)
        if new != text:
            p.write_text(new, encoding="utf-8")


def set_adapter(cfg_path: Path, adapter: str | None) -> None:
    """Add, replace or (``None``) remove the top-level ``adapter:`` line of one agent YAML."""
    text = cfg_path.read_text(encoding="utf-8")
    text = re.sub(r"^adapter:.*\n?", "", text, flags=re.MULTILINE)
    if adapter is not None:
        if not _ADAPTER_RE.fullmatch(adapter):
            raise SubmissionError(f"unsafe adapter name {adapter!r}")
        text = re.sub(r"^(model:.*\n)", rf"\g<1>adapter: {adapter}\n", text, count=1, flags=re.M)
    cfg_path.write_text(text, encoding="utf-8")


def load_profile(path: Path) -> dict[str, Any]:
    """A model profile: ``model``, ``sampling`` (generation config) and ``evaluation`` budgets."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or "model" not in data:
        raise SubmissionError(f"{path}: a profile needs at least a 'model'")
    unknown = set(data) - {"model", "sampling", "evaluation"}
    if unknown:
        raise SubmissionError(f"{path}: unknown profile keys {sorted(unknown)}")
    return data


def apply_profile(root: Path, profile: dict[str, Any]) -> None:
    """Write a profile's model, ``configs/sampling.yaml`` and ``eval_config.yaml`` into ``root``."""
    set_model(root, str(profile["model"]))
    if profile.get("sampling") is not None:
        _check_generation(profile["sampling"], "profile.sampling")
        (root / "configs").mkdir(exist_ok=True)
        (root / "configs" / "sampling.yaml").write_text(
            yaml.safe_dump(profile["sampling"], sort_keys=False), encoding="utf-8"
        )
    if profile.get("evaluation") is not None:
        (root / "eval_config.yaml").write_text(
            yaml.safe_dump({"evaluation": profile["evaluation"]}, sort_keys=False), encoding="utf-8"
        )


def build_submission(
    source: Path,
    dest: Path,
    *,
    profile: dict[str, Any] | None = None,
    model: str | None = None,
    adapter_dir: Path | None = None,
    adapter_name: str = "main_lora",
    adapter_agents: tuple[str, ...] = ("agent.yaml",),
) -> SubmissionReport:
    """Copy ``source`` to ``dest`` and optionally swap the model and attach a LoRA adapter."""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if profile is not None:
        apply_profile(dest, profile)
    if model:
        set_model(dest, model)
    if adapter_dir is not None:
        target = dest / "adapters" / adapter_name
        target.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(adapter_dir / name, target / name)
        for rel in adapter_agents:
            if (dest / rel).is_file():
                set_adapter(dest / rel, adapter_name)
    return validate_submission(dest)


def package_submission(root: Path, zip_path: Path) -> Path:
    """Validate ``root`` and write ``zip_path`` with ``agent.yaml`` at the archive root."""
    validate_submission(root)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    # strict_timestamps=False clamps pre-1980 mtimes (e.g. files unpacked from a tarball with
    # zeroed timestamps) instead of raising "ZIP does not support timestamps before 1980".
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False
    ) as zf:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(root).as_posix())
    return zip_path
