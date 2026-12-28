#!/usr/bin/env bash
set -euo pipefail

UNSLOTH=0
for arg in "$@"; do
  case "$arg" in
    --unsloth) UNSLOTH=1 ;;
    *) echo "Unknown option: $arg (supported: --unsloth)"; exit 1 ;;
  esac
done

echo "=== Marceline Installer ==="

if [ ! -d ".venv" ]; then
  echo "Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
fi

PY="./.venv/bin/python"
PIP="./.venv/bin/pip"

echo "Upgrading pip..."
"$PY" -m pip install --upgrade pip

if [ "$UNSLOTH" -eq 1 ]; then
  echo "Installing NVIDIA Unsloth + QLoRA stack (requirements-unsloth.txt)..."
  "$PIP" install -r requirements-unsloth.txt
else
  echo "Installing lightweight core stack (requirements.txt, zero PyTorch required)..."
  "$PIP" install -r requirements.txt
fi

echo "Running Marceline hardware check and RAG bootstrap..."
"$PY" bootstrap.py

echo ""
echo "Done! Activate with: source .venv/bin/activate && python server.py"
