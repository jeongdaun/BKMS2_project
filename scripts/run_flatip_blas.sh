#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python_bin=${FAISS_PYTHON:-python}
config=configs/cpu-flatip.json
thresholds=(20 33 1)

if [[ ${1:-} == --help && $# == 1 ]]; then
    echo "Usage: scripts/run_flatip_blas.sh [--plan]"
    echo "Activate the amazon-batch-search conda environment or set FAISS_PYTHON."
    exit 0
fi
if [[ ${1:-} == --plan && $# == 1 ]]; then
    for threshold in "${thresholds[@]}"; do
        "$python_bin" src/search.py "$config" --blas-threshold "$threshold" --plan
    done
    exit 0
fi
if (( $# != 0 )); then
    echo "Usage: scripts/run_flatip_blas.sh [--plan]" >&2
    exit 2
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE

# Use the cached BPR model from the report and verify that this FAISS uses the same cutoff rule.
PYTHONPATH=src "$python_bin" - <<'PY'
import faiss
from common import ROOT, read
from train import model_path

if faiss.__version__ != "1.9.0" or faiss.cvar.distance_compute_blas_threshold != 20:
    raise SystemExit("Use the report's FAISS 1.9.0 environment with default BLAS threshold 20.")
model = model_path(read(ROOT / "configs/train-full.json"))
if not all((model / name).is_file() for name in (
    "manifest.json", "items.npy", "queries.npy", "query_ids.npy",
)):
    raise SystemExit(f"The report's cached BPR model is required at {model}.")
PY

mkdir -p results
run=$(mktemp -d "results/flatip-blas-$(hostname -s)-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Results directory: $run"
for threshold in "${thresholds[@]}"; do
    "$python_bin" src/search.py "$config" --blas-threshold "$threshold" \
        --out "$run/threshold-$threshold"
done
"$python_bin" src/summarize_flatip_blas.py "$run"
