.PHONY: help install install-train lint format typecheck test test-unit test-integration \
	test-train validate-configs benchmarks smoke smoke-pipeline check clean \
	kaggle-validate kaggle-package kaggle-bootstrap

PY ?= python
CLI ?= gemma-swe
OUT ?= experiments/smoke
CONFIGS := configs/smoke.yaml configs/collect_smoke.yaml configs/collect.yaml \
	configs/sft_smoke.yaml configs/preference_smoke.yaml configs/rl_smoke.yaml configs/base.yaml \
	configs/development.yaml configs/sft.yaml configs/preference.yaml configs/rl.yaml \
	configs/evaluation.yaml

help:
	@echo "install            Install package with dev extras (CPU only, no torch)"
	@echo "install-train      Install the ML stack (torch/transformers/peft/trl/datasets)"
	@echo "lint / format      Ruff lint / autoformat"
	@echo "typecheck          mypy --strict on src/ and the Kaggle notebooks"
	@echo "test               All tests that need neither a GPU nor the ML stack"
	@echo "test-train         Tiny-model SFT -> DPO -> GRPO smoke training (needs install-train)"
	@echo "validate-configs   Resolve and validate every config + the ablation matrix"
	@echo "smoke-pipeline     collect -> dataset -> evaluate -> ablate -> analyze (mock model)"
	@echo "kaggle-validate    Check competition/submission against the Kaggle competition rules"
	@echo "kaggle-package     Build build/submission.zip (MODEL=..., ADAPTER=path/to/lora)"
	@echo "kaggle-bootstrap   Regenerate the pasteable Kaggle cells (competition/bootstrap_cell*.txt)"
	@echo "check              lint + typecheck + test + validate-configs (run before every commit)"

install:
	$(PY) -m pip install -e ".[dev]"

install-train:
	$(PY) -m pip install -e ".[dev,train,tracking,sandbox]"

lint:
	ruff check src tests benchmarks scripts competition/notebooks
	ruff format --check src tests benchmarks scripts competition/notebooks

format:
	ruff format src tests benchmarks scripts competition/notebooks
	ruff check --fix src tests benchmarks scripts competition/notebooks

typecheck:
	mypy

test:
	pytest -m "not gpu and not train"

test-unit:
	pytest tests/unit

test-integration:
	pytest tests/integration -m "not gpu and not train"

test-train:
	pytest tests/integration/test_training_smoke.py -m train -v

validate-configs:
	@for c in $(CONFIGS); do $(CLI) config validate $$c || exit 1; done
	$(CLI) config ablations --base configs/evaluation.yaml

benchmarks:
	$(PY) benchmarks/build_tasks.py --check

smoke: validate-configs benchmarks
	$(CLI) --version

# End-to-end pipeline with the scripted mock model. Validates plumbing only — the numbers
# are not model results and the paper refuses to include them.
smoke-pipeline:
	$(CLI) collect --config configs/collect_smoke.yaml --output-dir $(OUT)
	$(CLI) dataset build --trajectories $(OUT)/collect-smoke-*/trajectory.jsonl \
		--eval-tasks benchmarks/unit/tasks.jsonl --output $(OUT)/datasets/sft
	$(CLI) dataset preferences --experiment $(OUT)/collect-smoke-* \
		--tasks benchmarks/train/tasks.jsonl --eval-tasks benchmarks/unit/tasks.jsonl \
		--config configs/preference_smoke.yaml --output $(OUT)/datasets/preferences
	$(CLI) evaluate --config configs/smoke.yaml --output-dir $(OUT) --quiet
	$(CLI) ablate --base configs/smoke.yaml --only E0,E1,E3,E4,E8,E8_no_planning,E8_no_repair_loop \
		--output-dir $(OUT)/ablations
	$(CLI) report paper --ablations $(OUT)/ablations/reports --preview \
		--figures $(OUT)/figures --tasks benchmarks/unit/tasks.jsonl

kaggle-validate:
	$(CLI) kaggle validate competition/submission

kaggle-package:
	$(CLI) kaggle package competition/submission --output build/submission.zip \
		$(if $(MODEL),--model $(MODEL)) $(if $(ADAPTER),--adapter $(ADAPTER))

kaggle-bootstrap:
	$(PY) scripts/build_kaggle_bootstrap.py --notebook 05_train_and_package.py \
		--output competition/bootstrap_cell.txt
	$(PY) scripts/build_kaggle_bootstrap.py --notebook 06_package.py \
		--output competition/bootstrap_cell_package.txt

check: lint typecheck test validate-configs benchmarks kaggle-validate

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info .workspaces
	rm -f paper/paper.preview.md
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
