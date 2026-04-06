.PHONY: help setup test style quality clean

PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUFF := $(if $(shell command -v uvx 2>/dev/null),uvx ruff,ruff)
export PYTHONPATH := src

help:
	@echo "Assistant-Turn-Inference"
	@echo ""
	@echo "  make setup     Create the venv and install dependencies"
	@echo "  make test      Run the CPU-only test suite"
	@echo "  make style     Auto-format and fix lint"
	@echo "  make quality   Check formatting and lint without modifying"

setup:
	bash scripts/00_setup_env.sh

test:
	WANDB_DISABLED=true $(PYTHON) -m pytest tests/ -q

style:
	$(RUFF) check --fix src tests scripts
	$(RUFF) format src tests scripts

quality:
	$(RUFF) check src tests scripts
	$(RUFF) format --check src tests scripts

clean:
	rm -rf .pytest_cache **/__pycache__ .ruff_cache
