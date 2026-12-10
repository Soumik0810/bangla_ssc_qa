#!/usr/bin/env bash
# Start the web app inside the conda environment (default name: bnqa; override with BNQA_CONDA_ENV).
set -euo pipefail
cd "$(dirname "$0")/.."
exec conda run -n "${BNQA_CONDA_ENV:-bnqa}" --no-capture-output python -m bnqa.cli serve "$@"
