#!/usr/bin/env bash
# Start the desktop app with the conda environment's Python and Node.js.
set -euo pipefail
cd "$(dirname "$0")/../desktop"
env_name="${BNQA_CONDA_ENV:-bnqa}"
prefix="$(conda run -n "$env_name" python -c 'import sys; print(sys.prefix)')"
export BNQA_PYTHON="$prefix/bin/python"
[[ -d node_modules ]] || conda run -n "$env_name" --no-capture-output npm install
exec conda run -n "$env_name" --no-capture-output npm start -- "$@"
