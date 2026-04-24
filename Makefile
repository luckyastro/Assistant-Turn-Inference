.PHONY: help setup test style quality prompt chat chat-lora chat-full ask clean

PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
RUFF := $(if $(shell command -v uvx 2>/dev/null),uvx ruff,ruff)
export PYTHONPATH := src

QUESTION ?= Who are you?

help:
	@echo "Assistant-Turn-Inference — chat with a Qwen3 model"
	@echo ""
	@echo "  make setup       Create the venv and install dependencies"
	@echo ""
	@echo "  make prompt      Show the rendered prompt   (no weights, no GPU)"
	@echo "  make ask         One question, one answer   (needs a GPU)"
	@echo "  make chat        Interactive, base weights  (needs a GPU)"
	@echo "  make chat-lora   Interactive, base + a trained LoRA adapter"
	@echo "  make chat-full   Interactive, a fully fine-tuned checkpoint"
	@echo ""
	@echo "  make test        Run the CPU-only test suite"
	@echo "  make style       Auto-format and fix lint"
	@echo "  make quality     Check formatting and lint without modifying"
	@echo ""
	@echo "  QUESTION=$(QUESTION)"

setup:
	bash scripts/00_setup_env.sh

prompt:
	$(PYTHON) -m assistant_turn.cli prompt configs/infer_qwen3.yaml "$(QUESTION)"

ask:
	$(PYTHON) -m assistant_turn.cli ask configs/infer_qwen3.yaml "$(QUESTION)"

chat:
	$(PYTHON) -m assistant_turn.cli chat configs/infer_qwen3.yaml

chat-lora:
	$(PYTHON) -m assistant_turn.cli chat configs/infer_qwen3_lora_sft.yaml

chat-full:
	$(PYTHON) -m assistant_turn.cli chat configs/infer_qwen3_full_sft.yaml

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
