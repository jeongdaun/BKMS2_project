"""Extended offline metrics for a completed search run.

    python src/eval_metrics RUN --k 1 10 100
"""

import sys
from pathlib import Path

# The package sits beside common.py and records.py, in the repository and in a result ZIP.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_metrics.report import main  # noqa: E402

main()
