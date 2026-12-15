#!/usr/bin/env bash
# Search and evaluate one configuration with the cached data and BPR model.
#
#   scripts/run_config.sh configs/cpu-ivf.json [--plan]
#
# Run scripts/run_cpu.sh once first: it downloads the data and trains the model that every
# configuration shares. Results go to results/<config name>-<UTC time>/ and the log to
# logs/ under the same name.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 || $# -gt 2 || ( $# == 2 && $2 != --plan ) ]]; then
    echo "Usage: scripts/run_config.sh CONFIG [--plan]" >&2
    exit 2
fi
config=$1
if [[ $# == 2 ]]; then
    exec python src/search.py "$config" --plan
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
mkdir -p logs results
tag="$(basename "$config" .json)-$(date -u +%Y%m%dT%H%M%SZ)"
run="results/$tag"
exec > >(tee "logs/$tag.log") 2>&1

python src/search.py "$config" --out "$run"
# Item popularity for the exposure metrics, as scripts/run_cpu.sh ships it.
mkdir -p "$run/mappings"
cp "$(PYTHONPATH=src python -c 'from prepare import dataset_path; print(dataset_path())')/items.parquet" "$run/mappings/"
python -B src/evaluate.py "$run"
python -B src/eval_metrics "$run" --k 1 10 100 --per-query
echo "Results $run"
