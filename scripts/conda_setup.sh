#!/usr/bin/env bash
# Create or update the conda environment for Bangla-English QA Lab.
# Usage: bash scripts/conda_setup.sh [cpu|cuda|macos|demo] [environment-name]
set -euo pipefail
cd "$(dirname "$0")/.."
default_profile=cpu; [[ "$(uname -s)" == "Darwin" ]] && default_profile=macos
profile="${1:-$default_profile}"
case "$profile" in cpu|cuda|macos|demo) ;; *) echo "Usage: bash scripts/conda_setup.sh [cpu|cuda|macos|demo] [name]"; exit 1;; esac
default_name=bnqa; [[ "$profile" == demo ]] && default_name=bnqa-demo
name="${2:-$default_name}"
file="conda/environment-${profile}.yml"
if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Install Miniforge (https://conda-forge.org/download/) and open a new terminal."; exit 1
fi
if conda env list | awk '{print $1}' | grep -qx "$name"; then
  echo "Updating existing environment '$name' from $file"
  conda env update -n "$name" -f "$file" --prune
else
  echo "Creating environment '$name' from $file"
  conda env create -n "$name" -f "$file"
fi
run() { conda run -n "$name" --no-capture-output "$@"; }
[[ "$profile" != demo ]] && run python -m pip check
run python -m bnqa.cli doctor
# Record exactly what was installed, for reproducibility.
run python -m pip freeze > "installed-environment-${name}.txt"
conda env export -n "$name" --no-builds > "conda/environment-${name}.lock.yml"
echo
echo "Setup complete. Next:"
echo "  conda activate $name"
echo "  python -m bnqa.cli serve$([[ "$profile" == demo ]] && echo ' --demo')"
