#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:-amazon-batch-search}
if conda run -n "$name" python -V > /dev/null 2>&1; then
    echo "Conda environment '$name' already exists. Activate it or choose a new name." >&2
    exit 1
fi
conda create -y -n "$name" --file environment/conda-linux-64.lock
conda run -n "$name" python -m pip install --no-deps --require-hashes -r environment/pip-linux-64.lock
conda run -n "$name" python -m pip check
