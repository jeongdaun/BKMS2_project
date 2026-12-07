"""Report median QPS across repeats of the FlatIP threshold experiment."""

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from common import read
from evaluate import performance, recorded_trials


def summarize(root):
    rows = []
    for threshold in (1, 20, 33):
        run = root / f"threshold-{threshold}"
        if not (run / "complete.json").is_file():
            raise ValueError(f"Incomplete search run: {run}")
        meta = read(run / "run.json")
        cfg = meta["config"]
        host = read(run / "hardware.json")["host"]
        for group in meta["groups"]:
            trials = recorded_trials(run / group["path"])
            for order, trial, spec in trials:
                batch = spec["batch_size"]
                latencies = pq.read_table(trial / "latencies.parquet").to_pandas()
                if (
                    spec["blas_threshold"] != threshold
                    or not latencies.actual_size.eq(batch).all()
                    or latencies.actual_size.sum() != cfg["query_count"]
                    or not latencies.latency_ns.gt(0).all()
                ):
                    raise ValueError(f"Unexpected threshold or batch timings: {trial}")
                rows.append(dict(
                    host=host,
                    catalog_size=group["dataset_size"],
                    batch_size=batch,
                    blas_threshold=threshold,
                    search_path="BLAS" if batch >= threshold else "SIMD",
                    threads=spec["faiss_threads"],
                    repeat=spec["repeat"],
                    trial_order=order,
                    trial_path=trial.relative_to(root).as_posix(),
                    **performance(latencies),
                ))
    by_repeat = pd.DataFrame(rows)
    keys = ["host", "catalog_size", "batch_size", "blas_threshold", "search_path", "threads"]
    summary = by_repeat.groupby(keys, as_index=False).agg(
        repeats=("repeat", "size"),
        qps_median=("qps", "median"),
        qps_min=("qps", "min"),
        qps_max=("qps", "max"),
        batch_ms_p95_repeat_median=("batch_ms_p95", "median"),
    )
    by_repeat.to_csv(root / "by_repeat.csv", index=False)
    summary.to_csv(root / "summary.csv", index=False)
    pivot = summary.pivot(index=["catalog_size", "batch_size"], columns="blas_threshold", values="qps_median")
    print("Median QPS by BLAS threshold")
    print(pivot.round(1).to_string())
    print("\nBatch 32 / Batch 8 QPS")
    print((pivot.xs(32, level="batch_size") / pivot.xs(8, level="batch_size")).round(3).to_string())
    print(f"\nSaved {root / 'summary.csv'} and {root / 'by_repeat.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
