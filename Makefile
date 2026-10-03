.PHONY: help install install-train lint format typecheck test test-unit test-integration validate-configs smoke check clean

PY ?= python
CLI ?= gemma-swe
CONFIGS := configs/smoke.yaml configs/collect_smoke.yaml configs/collect.yaml configs/sft_smoke.yaml configs/preference_smoke.yaml configs/rl_smoke.yaml configs/base.yaml configs/development.yaml configs/sft.yaml configs/preference.yaml configs/rl.yaml configs/evaluation.yaml

help:
	@echo "install            Install package with dev extras (CPU only)"
	@echo "install-train      Install heavy ML stack (torch/transformers/peft/trl)"
	@echo "lint / format      Ruff lint / autoformat"
	@echo "typecheck          mypy --strict on src/"
	@echo "test               All tests that do not need Docker or GPU"
	@echo "validate-configs   Resolve and validate every config + ablation"
	@echo "check              lint + typecheck + test + validate-configs (run before every commit)"

install:
	$(PY) -m pip install -e ".[dev]"

install-train:
	$(PY) -m pip install -e ".[dev,train,tracking,sandbox]"

lint:
	ruff check src tests benchmarks
	ruff format --check src tests benchmarks

format:
	ruff format src tests benchmarks
	ruff check --fix src tests benchmarks

typecheck:
	mypy

test:
	pytest -m "not docker and not gpu"

test-unit:
	pytest tests/unit

test-integration:
	pytest tests/integration -m "not gpu"

validate-configs:
	@for c in $(CONFIGS); do $(CLI) config validate $$c || exit 1; done
	$(CLI) config ablations --base configs/evaluation.yaml

smoke: validate-configs
	$(CLI) --version

check: lint typecheck test validate-configs

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
