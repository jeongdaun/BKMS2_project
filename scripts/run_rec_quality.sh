#!/usr/bin/env bash
# Held-out recommendation quality (HR@10, NDCG@10) of exact search and every index.
#
#   JOBS=8 scripts/run_rec_quality.sh [OUT]
#
# Trains a new BPR model on a leave-one-out split of 20,000 users, computes their exact top-100
# at every candidate size and scores each (size, method) job. Timing is not measured, so JOBS
# jobs run side by side (default 4). The table is OUT/quality.csv (default:
# results/rec-quality).
set -euo pipefail
cd "$(dirname "$0")/.."

out=${1:-results/rec-quality}
mkdir -p "$out/logs"
python -B analysis/rec_quality/heldout.py train "$out"
python -B analysis/rec_quality/heldout.py truth "$out"
for size in 1000000 500000 100000 50000 10000; do
    for method in FlatIP HNSW HNSW-L2 IVF-Flat IVF-Flat-L2 IVF-PQ; do
        echo "$size $method"
    done
done | xargs -P "${JOBS:-4}" -L 1 bash -c \
    'python -B analysis/rec_quality/heldout.py eval "$0" --size "$1" --method "$2" > "$0/logs/$1-$2.log" 2>&1' "$out"
python -B analysis/rec_quality/heldout.py merge "$out"
