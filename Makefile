SEMGREP = semgrep@1.188.0

.PHONY: setup check fast format test build doctor data smoke experiments results

setup:
	uv sync --locked
	uv run --locked pre-commit install

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked basedpyright
	uvx $(SEMGREP) --config tests/architecture/semgrep.yml --error --no-git-ignore src
	uv run --locked lint-imports --cache-dir .cache/import-linter
	uv run --locked vulture src --min-confidence 80
	uv run --locked deptry src
	uv run --locked complexipy
	uv run --locked pip-audit --skip-editable --ignore-vuln CVE-2026-137940 --timeout 60
	uv run --locked pytest

fast:
	uv run --locked ruff check .
	uv run --locked basedpyright
	uv run --locked pytest -x -q --no-cov

format:
	uv run --locked ruff format .

test:
	uv run --locked pytest

build:
	uv build

RUN = uv run --locked fedpatrol

doctor:
	$(RUN) doctor

data:
	$(RUN) prepare $(if $(DATASET),--dataset $(DATASET))

smoke:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 uv run --locked pytest -n0 --no-cov --timeout=180 -q tests/test_cli.py::test_prepare_stores_the_chosen_dataset_and_checks_it tests/test_cli.py::test_experiment_writes_outputs_and_results_publishes_results_folder

experiments: export FEDPATROL_SEED := $(SEED)
experiments:
	$(if $(STUDY),$(error Use EXP to select the study))
	$(RUN) experiment $(if $(EXP),--study $(EXP)) $(if $(DATASET),--dataset $(DATASET)) $(if $(ATTACK),--attack $(ATTACK)) $(if $(FAMILIES),--families $(FAMILIES))

results:
	$(RUN) results $(if $(FAMILIES),--families $(FAMILIES))
