"""Shared notebook plumbing, CPU pipeline steps and the pure parts of LoRA training."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from gemma_swe.kaggle.external import REASONING_KEYS
from gemma_swe.kaggle.lora import language_model_target_regex
from gemma_swe.kaggle.notebook import (
    ConfigError,
    config_from_env,
    describe,
    read_jsonl,
    setup_logging,
    write_jsonl,
)
from gemma_swe.kaggle.pipeline import (
    extract_adapter,
    find_lora_zips,
    load_external_rows,
    package_profiles,
)
from gemma_swe.kaggle.render import IGNORE_INDEX
from gemma_swe.kaggle.submission import SubmissionError, build_submission, package_submission
from gemma_swe.kaggle.training import (
    EncodeStats,
    LoraHyperparameters,
    encode_conversations,
    mix_datasets,
    pad_batch,
    token_summary,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = REPO_ROOT / "competition" / "notebooks"
SUBMISSION = REPO_ROOT / "competition" / "submission"
PROFILES = REPO_ROOT / "competition" / "profiles"


# --------------------------------------------------------------------------- config_from_env


@dataclass(frozen=True)
class _Cfg:
    flag: bool = False
    count: int = 1
    rate: float = 0.5
    name: str = "x"
    path: Path = Path("/a")
    maybe: str | None = "y"
    items: tuple[str, ...] = ("a",)
    sizes: tuple[int, ...] = (1,)


def test_config_defaults_without_environment() -> None:
    assert config_from_env(_Cfg, environ={}) == _Cfg()


def test_config_parses_every_supported_type() -> None:
    env = {
        "GEMMA_SWE_FLAG": "yes",
        "GEMMA_SWE_COUNT": "16_384",
        "GEMMA_SWE_RATE": "1e-4",
        "GEMMA_SWE_NAME": "e4b0",
        "GEMMA_SWE_PATH": "/tmp/out",
        "GEMMA_SWE_MAYBE": "none",
        "GEMMA_SWE_ITEMS": "gemma-31b, gemma-e4b,",
        "GEMMA_SWE_SIZES": "1,2,3",
        "GEMMA_SWE_UNRELATED": "ignored",
    }
    cfg = config_from_env(_Cfg, environ=env)
    assert cfg == _Cfg(
        flag=True,
        count=16384,
        rate=1e-4,
        name="e4b0",
        path=Path("/tmp/out"),
        maybe=None,
        items=("gemma-31b", "gemma-e4b"),
        sizes=(1, 2, 3),
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [("GEMMA_SWE_FLAG", "maybe"), ("GEMMA_SWE_COUNT", "1.5"), ("GEMMA_SWE_RATE", "fast")],
)
def test_config_rejects_unparseable_values(key: str, value: str) -> None:
    with pytest.raises(ConfigError, match=key):
        config_from_env(_Cfg, environ={key: value})


def test_config_runs_validate() -> None:
    @dataclass(frozen=True)
    class Checked:
        n: int = 1

        def validate(self) -> None:
            if self.n < 1:
                raise ValueError("n must be >= 1")

    with pytest.raises(ValueError, match="n must be"):
        config_from_env(Checked, environ={"GEMMA_SWE_N": "0"})


def test_config_requires_a_dataclass() -> None:
    with pytest.raises(TypeError):
        config_from_env(dict, environ={})


def test_describe_lists_fields() -> None:
    text = describe(_Cfg())
    assert "flag = False" in text and "items = ('a',)" in text


# --------------------------------------------------------------------------- logging, jsonl


def test_setup_logging_is_idempotent(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging()
    logger = setup_logging()
    assert len(logger.handlers) == 1
    logging.getLogger("gemma_swe.test").info("hello")
    out = capsys.readouterr().out
    assert out.count("hello") == 1 and "min]" in out


def test_jsonl_round_trip_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "a" / "rows.jsonl"
    assert write_jsonl(path, [{"x": 1}, {"y": "ü"}]) == 2
    assert list(read_jsonl(path)) == [{"x": 1}, {"y": "ü"}]
    path.write_text('{"x": 1}\n\nnot json\n')
    with pytest.raises(ValueError, match=r"rows\.jsonl:3"):
        list(read_jsonl(path))


# --------------------------------------------------------------------------- pipeline


def _fake_adapter(path: Path) -> Path:
    path.mkdir(parents=True)
    cfg = {"peft_type": "LORA", "r": 16, "target_modules": language_model_target_regex()}
    (path / "adapter_config.json").write_text(json.dumps(cfg))
    (path / "adapter_model.safetensors").write_bytes(b"\0" * 16)
    return path


def _lora_zip(tmp_path: Path) -> Path:
    staged = tmp_path / "staged"
    build_submission(SUBMISSION, staged, adapter_dir=_fake_adapter(tmp_path / "ad" / "main_lora"))
    out = tmp_path / "input" / "train-notebook"
    out.mkdir(parents=True)
    return package_submission(staged, out / "submission.zip")


def test_find_lora_zips_skips_plain_and_broken_zips(tmp_path: Path) -> None:
    lora = _lora_zip(tmp_path)
    package_submission(SUBMISSION, lora.parent / "submission_baseline.zip")
    (lora.parent / "submission_broken.zip").write_bytes(b"not a zip")
    assert find_lora_zips(tmp_path / "input") == [lora]


def test_extract_adapter(tmp_path: Path) -> None:
    adapter = extract_adapter(_lora_zip(tmp_path), tmp_path / "out")
    assert adapter.name == "main_lora"
    assert (adapter / "adapter_model.safetensors").is_file()
    plain = package_submission(SUBMISSION, tmp_path / "plain.zip")
    with pytest.raises(SubmissionError, match="exactly one adapter"):
        extract_adapter(plain, tmp_path / "out2")


def test_package_profiles_names_entries_and_copies_submit(tmp_path: Path) -> None:
    out = tmp_path / "working"
    entries = package_profiles(
        SUBMISSION,
        PROFILES,
        out,
        profiles=("gemma-31b", "gemma-e4b0"),
        submit="e4b_lora",
        lora_zip=_lora_zip(tmp_path),
    )
    assert sorted(entries) == ["31b", "e4b0", "e4b_lora"]
    assert entries["31b"].model == "gemma-4-31b-it-qat-w4a16-ct"
    assert entries["e4b_lora"].adapter == "main_lora" and entries["e4b0"].adapter is None
    assert (out / "submission.zip").read_bytes() == entries["e4b_lora"].path.read_bytes()
    with zipfile.ZipFile(entries["e4b0"].path) as zf:
        assert "thinking_budget: 0" in zf.read("configs/sampling.yaml").decode()
    assert "sha256" in entries["31b"].summary()
    with pytest.raises(SubmissionError, match="submit="):
        package_profiles(SUBMISSION, PROFILES, out, profiles=("gemma-31b",), submit="e4b")


def test_load_external_rows_excludes_task_repos(tmp_path: Path) -> None:
    def record(repo: str) -> dict[str, Any]:
        return {
            "repo": repo,
            "issue": "fix it",
            "n_turns": 2,
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "fix it"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "submit_patch", "arguments": {}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": '{"status": "ok"}'},
                {"role": "assistant", "content": "Done"},
            ],
        }

    src = tmp_path / "ext" / "conv_curated_v2.jsonl"
    write_jsonl(src, [record("acme/keep"), record("acme/banned")])
    pattern = str(tmp_path / "**" / "conv_curated_v2.jsonl")
    tpl = (SUBMISSION / "prompts" / "system.md").read_text()
    rows = load_external_rows(pattern, 10, tpl, reasoning_key=None, exclude_repos={"ACME/banned"})
    assert len(rows) == 1 and rows[0]["source"] == "conv_curated_v2.jsonl"
    assert load_external_rows(pattern, 0, tpl, reasoning_key=None) == []
    assert load_external_rows(str(tmp_path / "none*.jsonl"), 5, tpl, reasoning_key=None) == []


# --------------------------------------------------------------------------- training (pure)


class _Tok:
    """Prefix-stable toy chat template; one token per character."""

    def apply_chat_template(self, conversation: Any, **kw: Any) -> str:
        out = "".join(f"<{m['role']}>{m.get('content') or ''}</>" for m in conversation)
        return out + ("<assistant>" if kw.get("add_generation_prompt") else "")

    def __call__(self, text: str, **kw: Any) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}


class _ReasoningBreaksTok(_Tok):
    """Renders reasoning only on the final turn (earlier turns' thoughts are dropped, as real
    templates do), so a conversation with reasoning before its last turn is not prefix-stable."""

    def apply_chat_template(self, conversation: Any, **kw: Any) -> str:
        last = conversation[-1]
        tail = "".join(str(last.get(k, "")) for k in REASONING_KEYS)
        return super().apply_chat_template(conversation, **kw) + tail


def _conv(answer: str, **extra: Any) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": answer, **extra},
            {"role": "user", "content": "more"},
            {"role": "assistant", "content": "done"},
        ]
    }


def test_encode_conversations_counts_and_falls_back() -> None:
    key = next(iter(REASONING_KEYS))
    rows = [_conv("ok"), _conv("ok", **{key: "think"}), _conv("x" * 500)]
    examples, stats = encode_conversations(_ReasoningBreaksTok(), rows, 200, tools=[])
    assert len(examples) == 2 and stats.kept == 2 and stats.total == 3
    assert stats.without_reasoning == 1
    assert stats.skipped == {"too long": 1} and stats.too_long and stats.too_long[0] > 200
    assert "too-long lengths" in stats.summary()
    trained = [
        t
        for t, lab in zip(examples[0]["input_ids"], examples[0]["labels"], strict=True)
        if lab != IGNORE_INDEX
    ]
    assert "ok" in "".join(map(chr, trained)) and "q" not in "".join(map(chr, trained))


def test_encode_stats_summary_without_long_rows() -> None:
    assert EncodeStats(total=1, kept=1).summary().startswith("encoded 1/1")


def test_mix_datasets_repeats_and_is_reproducible() -> None:
    syn = [{"input_ids": [i], "attention_mask": [1], "labels": [i]} for i in range(3)]
    ext = [{"input_ids": [9], "attention_mask": [1], "labels": [9]}]
    a = mix_datasets(syn, ext, synthetic_repeat=2, seed=1)
    assert len(a) == 7 and a == mix_datasets(syn, ext, synthetic_repeat=2, seed=1)
    with pytest.raises(ValueError):
        mix_datasets(syn, ext, synthetic_repeat=0)


def test_pad_batch_and_token_summary() -> None:
    batch = [
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [IGNORE_INDEX, 2, 3]},
        {"input_ids": [4], "attention_mask": [1], "labels": [4]},
    ]
    padded = pad_batch(batch, pad_token_id=0)
    assert padded["input_ids"][1] == [4, 0, 0]
    assert padded["attention_mask"][1] == [1, 0, 0]
    assert padded["labels"][1] == [4, IGNORE_INDEX, IGNORE_INDEX]
    assert "trainable 3 (75.0%)" in token_summary(batch)
    assert token_summary([]) == "empty dataset"


@pytest.mark.parametrize(
    "bad",
    [{"rank": 0}, {"rank": 256}, {"learning_rate": 0.0}, {"grad_accum": 0}, {"dropout": 1.0}],
)
def test_lora_hyperparameters_validate(bad: dict[str, Any]) -> None:
    LoraHyperparameters().validate()
    with pytest.raises(ValueError):
        LoraHyperparameters(**bad).validate()


def test_collator_and_loss_with_torch() -> None:
    torch = pytest.importorskip("torch")
    from gemma_swe.kaggle.training import assistant_only_loss, make_collator

    batch = make_collator(0)(
        [{"input_ids": [5, 6, 7, 8], "attention_mask": [1, 1, 1, 1], "labels": [-100, -100, 7, 8]}]
    )
    assert batch["input_ids"].dtype == torch.long

    class Tiny(torch.nn.Module):
        """Logits = one-hot of the next token, so the loss is low only if indices align."""

        vocab = 10

        def forward(
            self, input_ids: Any, attention_mask: Any, logits_to_keep: Any = 0, **_: Any
        ) -> Any:
            nxt = torch.roll(input_ids[0], -1)
            logits = torch.nn.functional.one_hot(nxt, self.vocab).float()[None] * 20
            return type("Out", (), {"logits": logits[:, logits_to_keep]})()

    loss, _ = assistant_only_loss(Tiny(), batch)
    assert float(loss) < 1e-3  # position j predicts token j+1 for exactly the trained labels


# --------------------------------------------------------------------------- notebooks


def _load_notebook(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"notebook_{path.stem}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)  # __name__ != "__main__": main() does not run
    return module


@pytest.mark.parametrize("path", sorted(NOTEBOOKS.glob("*.py")), ids=lambda p: p.stem)
def test_notebooks_are_thin_typed_entry_points(path: Path) -> None:
    source = path.read_text()
    assert source.startswith("# %% [markdown]\n# # Gemma SWE Agent"), "markdown header first"
    assert 'if __name__ == "__main__":' in source and "config_from_env(Config)" in source
    assert "print(" not in source, "notebooks log through gemma_swe.notebook.setup_logging"
    module = _load_notebook(path)
    assert callable(module.main)
    config = module.Config()  # defaults are valid on a developer machine too
    config.validate()
    assert describe(config)


def test_no_generated_ipynb_files() -> None:
    assert not list(NOTEBOOKS.glob("*.ipynb")), ".py notebooks are the only source of truth"


@pytest.mark.parametrize(("has_ratio", "key"), [(True, "warmup_ratio"), (False, "warmup_steps")])
def test_warmup_kwargs_matches_installed_transformers(
    monkeypatch: pytest.MonkeyPatch, has_ratio: bool, key: str
) -> None:
    """transformers 5 dropped ``warmup_ratio``; ``warmup_steps`` takes the fraction instead."""
    import dataclasses
    import types

    from gemma_swe.kaggle.training import warmup_kwargs

    fields = [("warmup_steps", float, 0.0)] + ([("warmup_ratio", float, 0.0)] if has_ratio else [])
    args_cls = dataclasses.make_dataclass("TrainingArguments", fields)
    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(TrainingArguments=args_cls)
    )
    assert warmup_kwargs(0.05) == {key: 0.05}
