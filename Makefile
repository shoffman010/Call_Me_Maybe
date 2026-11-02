# Call Me Maybe — mandatory subject targets and local developer commands.
.DEFAULT_GOAL := help

UV ?= uv
PYTHON ?= python
FUNCTIONS ?= data/input/functions_definition.json
INPUT ?= data/input/function_calling_tests.json
OUTPUT ?= data/output/function_calls.json

.PHONY: help install run debug clean lint lint-strict test check \
        ruff ruff-fix format format-check quality

help:
	@echo 'Call Me Maybe commands:'
	@echo '  make install        Sync dependencies with uv'
	@echo '  make run            Execute the application'
	@echo '  make debug          Start the application with pdb'
	@echo '  make clean          Remove project-generated caches'
	@echo '  make lint           Subject-required Flake8 and mypy checks'
	@echo '  make lint-strict    Flake8 and strict mypy (optional subject target)'
	@echo '  make test           Run every pytest test with -v'
	@echo '  make check          Run mandatory lint and all tests'
	@echo '  make ruff           Extra Ruff lint checks (optional dependency)'
	@echo '  make ruff-fix       Apply safe Ruff lint fixes'
	@echo '  make format         Apply Ruff formatting'
	@echo '  make format-check   Verify Ruff formatting without edits'
	@echo '  make quality        Run Ruff, formatting, lint, and tests'

# Targets required by Chapter IV.2.
install:
	$(UV) sync --locked --dev

run:
	@mkdir -p "$(dir $(OUTPUT))"
	$(UV) run --locked $(PYTHON) -m src \
		-functions_definition "$(FUNCTIONS)" \
		-input "$(INPUT)" \
		-output "$(OUTPUT)"

debug:
	@mkdir -p "$(dir $(OUTPUT))"
	$(UV) run --locked $(PYTHON) -m pdb -m src \
		-functions_definition "$(FUNCTIONS)" \
		-input "$(INPUT)" \
		-output "$(OUTPUT)"

clean:
	find . \( -name .git -o -name .venv -o -name llm_sdk \) -prune -o \
		-type d \( -name __pycache__ -o -name .pytest_cache \
		-o -name .mypy_cache -o -name .ruff_cache \) \
		-prune -exec rm -rf '{}' +

lint:
	$(UV) run --locked flake8 .
	$(UV) run --locked mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	$(UV) run --locked flake8 .
	$(UV) run --locked mypy . --strict

# Additional development targets.
test:
	$(UV) run --locked $(PYTHON) -m pytest tests/ -v

check: lint test

# Ruff is optional until added to the dev dependencies (uv add --dev ruff).
ruff:
	$(UV) run --locked ruff check src tests

ruff-fix:
	$(UV) run --locked ruff check --fix src tests

format:
	$(UV) run --locked ruff format src tests

format-check:
	$(UV) run --locked ruff format --check src tests

quality: ruff format-check lint test
