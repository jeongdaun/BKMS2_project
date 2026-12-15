#!/usr/bin/env bash
# Miss analysis of a finished run of configs/cpu-l2.json: which items HNSW and IVF-Flat miss,
# with and without the MIPS-to-L2 reduction.
#
#   scripts/run_miss_analysis.sh results/cpu-l2-<time> [OUT]
#
# Tables go to OUT/tables (default: results/miss-cause-<run name>/tables). The search that
# visits every reachable item runs one query at a time, so 500K and 1M items use 64 queries
# (16 after the reduction) instead of 256, as in the report.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: scripts/run_miss_analysis.sh RUN [OUT]" >&2
    exit 2
fi
run=$1
out=${2:-results/miss-cause-$(basename "$run")}
parts="$out/parts"
mkdir -p "$parts"

python -B analysis/miss_cause/analyze.py "$run" --out "$parts/small" --sizes 10000 50000 100000
python -B analysis/miss_cause/analyze.py "$run" --out "$parts/500k" --sizes 500000 --probe 64 --probe-l2 16
python -B analysis/miss_cause/analyze.py "$run" --out "$parts/1m" --sizes 1000000 --probe 64 --probe-l2 16

python - "$parts" "$out/tables" <<'PY'
import sys
from pathlib import Path

import pandas as pd

parts, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in sorted({f.name for f in parts.glob("*/*.csv")}):
    tables = [pd.read_csv(d / name) for d in (parts / "small", parts / "500k", parts / "1m")]
    pd.concat(tables, ignore_index=True).to_csv(out / name, index=False)
print(out)
PY
