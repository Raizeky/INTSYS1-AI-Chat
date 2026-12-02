#!/usr/bin/env bash
# ==========================================================
#  Barangay Assistant - one-command launcher (Arch Linux / any Linux)
#  First run: creates .venv and installs the packages.
#  Every run: starts the web server (and opens the browser if it can).
#
#  Use a different Python:   PYTHON_BIN=python3.12 ./run.sh
#  Allow phones/other PCs:   BARANGAY_HOST=0.0.0.0 ./run.sh
# ==========================================================
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python}"

if [ ! -x ".venv/bin/python" ]; then
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "[error] '$PYTHON_BIN' not found. Install it with:  sudo pacman -S python python-pip" >&2
    exit 1
  fi
  echo "[setup] Creating virtual environment in .venv ..."
  "$PYTHON_BIN" -m venv .venv
  echo "[setup] Installing packages (this takes a few minutes the first time) ..."
  .venv/bin/python -m pip install --upgrade pip
  if ! .venv/bin/python -m pip install -r requirements.txt; then
    echo "[error] Package installation failed. Read the message above." >&2
    echo "        If it mentions torch/Python version, see 'Troubleshooting' in SETUP.md (use uv + Python 3.12)." >&2
    rm -rf .venv
    exit 1
  fi
fi

export BARANGAY_OPEN_BROWSER=1
exec .venv/bin/python server.py
