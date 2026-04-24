#!/usr/bin/env bash
# Create a virtualenv and install the project.
#
#   bash scripts/00_setup_env.sh                  # CUDA torch from PyPI
#   TORCH_INDEX=cpu bash scripts/00_setup_env.sh  # CPU-only (tests and `prompt` work)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

VENV="${VENV:-.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_INDEX="${TORCH_INDEX:-cuda}"

if command -v uv >/dev/null 2>&1; then
  RUNNER=(uv pip install --python "${VENV}/bin/python")
  [ -d "${VENV}" ] || uv venv --python "${PYTHON_VERSION}" "${VENV}"
else
  echo "uv not found, falling back to python -m venv + pip."
  RUNNER=("${VENV}/bin/python" -m pip install)
  [ -d "${VENV}" ] || python3 -m venv "${VENV}"
  "${VENV}/bin/python" -m pip install --upgrade pip
fi

if [ "${TORCH_INDEX}" = "cpu" ]; then
  echo "Installing CPU-only torch. The tests and `assistant-turn prompt` run on it;"
  echo "generating text does not."
  "${RUNNER[@]}" --index-url https://download.pytorch.org/whl/cpu torch
fi

echo "Installing assistant-turn and its dependencies..."
"${RUNNER[@]}" -e ".[dev]"

echo
echo "Next: make prompt   (see the rendered prompt — no weights, no GPU)"
echo "      make chat     (talk to the base model, needs a GPU)"
