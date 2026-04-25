#!/usr/bin/env bash
set -euo pipefail

# Bootstrap a typical Ubuntu-based RunPod GPU box for TRIBE v2 inference.
# Usage:
#   bash scripts/runpod_bootstrap.sh

if [[ "${BASH_VERSINFO:-0}" -lt 4 ]]; then
  echo "This script requires bash >= 4." >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

echo "[runpod_bootstrap] repo_root=${REPO_ROOT}"

if command -v apt-get >/dev/null 2>&1; then
  echo "[runpod_bootstrap] installing system packages (ffmpeg, git, python3-venv)"
  sudo apt-get update -y
  sudo apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    python3-venv \
    ca-certificates
else
  echo "[runpod_bootstrap] apt-get not found; skipping system package install" >&2
fi

if [[ ! -d ".venv" ]]; then
  echo "[runpod_bootstrap] creating venv at .venv/"
  python3 -m venv .venv
fi

echo "[runpod_bootstrap] activating venv"
# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip wheel setuptools

echo "[runpod_bootstrap] installing package (editable)"
pip install -e .

echo "[runpod_bootstrap] installing uv (for uvx whisperx transcription)"
pip install -U uv

echo "[runpod_bootstrap] done"

