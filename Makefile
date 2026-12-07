# Call Me Maybe — mandatory subject targets and local developer commands.
.DEFAULT_GOAL := help

UV ?= uv
PYTHON ?= python
FUNCTIONS ?= data/input/functions_definition.json
INPUT ?= data/input/function_calling_tests.json
OUTPUT ?= data/output/function_calls.json
SHOWCASE_HTML ?= data/output/showcase.html
SHOWCASE_OPEN ?= 1
THINKING_PROMPT ?= all
THINKING_REPEATS ?= 1
THINKING_DEVICE ?= cpu
THINKING_WARMUP ?= 0
THINKING_MODE ?= constrained
THINKING_MAX_TOKENS ?= 192

.PHONY: help install run debug token-trace showcase benchmark-thinking clean \
        lint lint-strict test check quality

help:
	@echo 'Call Me Maybe commands:'
	@echo '  make install        Sync dependencies with uv'
	@echo '  make run            Execute the application'
	@echo '  make debug          Start the application with pdb'
	@echo '  make token-trace    Show ranked candidates and pause on acceptance'
	@echo '  make showcase       Open live inference and save a replay and log'
	@echo '  make benchmark-thinking  Compare empty thinking prefill on Qwen'
	@echo '  make clean          Remove project-generated caches'
	@echo '  make lint           Subject-required Flake8 and mypy checks'
	@echo '  make lint-strict    Flake8 and strict mypy (optional subject target)'
	@echo '  make test           Run every pytest test with -v'
	@echo '  make check          Run mandatory lint and all tests'
	@echo '  make quality        Run strict lint and all tests'

# Targets required by Chapter IV.2.
install:
	$(UV) sync --locked --dev

run:
	@mkdir -p "$(dir $(OUTPUT))"
	@$(UV) run --locked $(PYTHON) -m src \
		--functions_definition "$(FUNCTIONS)" \
		--input "$(INPUT)" \
		--output "$(OUTPUT)"

debug:
	@mkdir -p "$(dir $(OUTPUT))"
	$(UV) run --locked $(PYTHON) -m pdb -m src \
		--functions_definition "$(FUNCTIONS)" \
		--input "$(INPUT)" \
		--output "$(OUTPUT)"

token-trace:
	@mkdir -p "$(dir $(OUTPUT))"
	$(UV) run --locked $(PYTHON) -m scripts.debug_token_trace \
		--functions_definition "$(FUNCTIONS)" \
		--input "$(INPUT)" \
		--output "$(OUTPUT)"

showcase:
	@$(UV) run --locked $(PYTHON) -m scripts.showcase \
		--input "$(INPUT)" --functions "$(FUNCTIONS)" \
		--html "$(SHOWCASE_HTML)" $(if $(filter 0,$(SHOWCASE_OPEN)),--no-open)

benchmark-thinking:
	$(UV) run --locked $(PYTHON) -m scripts.benchmark_thinking_prefill \
		--prompt "$(THINKING_PROMPT)" --repeats "$(THINKING_REPEATS)" \
		--device "$(THINKING_DEVICE)" --mode "$(THINKING_MODE)" \
		--max-tokens "$(THINKING_MAX_TOKENS)" $(if $(filter 1,$(THINKING_WARMUP)),--warmup)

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

quality: lint-strict test
