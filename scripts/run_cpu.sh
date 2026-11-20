#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

config=configs/cpu.json
if [[ $# == 1 && $1 == --plan ]]; then
    exec python src/search.py "$config" --plan
fi
if (( $# != 0 )); then
    echo "Usage: scripts/run_cpu.sh [--plan]" >&2
    exit 2
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
mkdir -p logs results
tag="cpu-$(date -u +%Y%m%dT%H%M%SZ)-$(python -c 'import uuid; print(uuid.uuid4().hex[:8])')"
run="results/$tag"
exec > >(tee "logs/$tag.log") 2>&1

scripts/download.sh
dataset_dir=$(python src/prepare.py)
echo "$dataset_dir"
train_config=$(PYTHONPATH=src python -c 'from plan import config; import sys; print(config(sys.argv[1])["train_config"])' "$config")
python src/train.py "$train_config"
python src/search.py "$config" --out "$run"

mkdir -p "$run/evaluation" "$run/mappings"
cp src/{evaluate,records,common}.py "$run/evaluation/"
mkdir "$run/evaluation/eval_metrics"
cp src/eval_metrics/*.py src/eval_metrics/README.md "$run/evaluation/eval_metrics/"
cp "$dataset_dir/items.parquet" "$run/mappings/"
python - <<'PY' > "$run/evaluation/requirements.txt"
from importlib.metadata import version

for package in ("numpy", "pandas", "pyarrow"):
    print(f"{package}=={version(package)}")
PY
cat > "$run/evaluation/README.md" <<'EOF'
# Offline evaluation

From the extracted run directory, use Python 3.11.

```bash
python -m pip install -r evaluation/requirements.txt
python evaluation/evaluate.py . --k 5 10 20 50 100
python evaluation/eval_metrics . --k 1 10 100
```

The second command writes the extended tables described in `evaluation/eval_metrics/README.md`.

Trials are organized as `items-N/METHOD/batch-BBBB/repeat-RR/`. For a parameter
sweep, directories such as `threads-8` or `ef-search-200` sit between batch and
repeat. Use `trial_path` in `by_repeat.csv` to open the raw files and
`trial_order` to recover execution order within the group.

Join trial hits and exact top-k by `query_id`. Join hits and latencies within
each trial by `batch_no`. Each rank vector contains up to 100 items in returned
order, with `-1` marking an unfilled slot. Use `mappings/items.parquet` to look
up the ASIN for each numeric item ID. File paths in the run metadata describe
the original machine. The evaluator reads datasets inside this run directory.

Recall uses the exact top-k of the same depth as the reference set. Summary
scores average over queries and the three repeats.
The saved latency and QPS measurements are for top-100 search calls.
EOF

python -B "$run/evaluation/evaluate.py" "$run"
python -B "$run/evaluation/eval_metrics" "$run"
python -m zipfile -c "$run.zip.partial" "$run"
mv "$run.zip.partial" "$run.zip"
echo "Shareable results $run.zip"
