"""Offline evaluation. All inputs come from the completed search run."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import read
from records import hits


def performance(latencies):
    counts = latencies.actual_size.to_numpy()
    ms = latencies.latency_ns.to_numpy() / 1e6
    amortized = ms / counts
    return dict(
        queries=int(counts.sum()),
        batches=len(ms),
        timed_seconds=ms.sum() / 1000,
        qps=counts.sum() * 1000 / ms.sum(),
        batch_ms_mean=ms.mean(),
        batch_ms_p50=np.quantile(ms, 0.5),
        batch_ms_p95=np.quantile(ms, 0.95),
        batch_ms_p99=np.quantile(ms, 0.99),
        per_query_ms=ms.sum() / counts.sum(),
        batch_amortized_ms_p95=np.quantile(amortized, 0.95),
    )


def recorded_trials(group):
    entries = []
    for metadata in group.rglob("trial.json"):
        spec = read(metadata)
        trial = metadata.parent
        order = spec.get("trial_order")
        if order is None:
            order = int(trial.name.removeprefix("trial-"))
        entries.append((order, trial, spec))
    return sorted(entries, key=lambda entry: entry[0])


def evaluate(run, ks):
    if not (run / "complete.json").is_file():
        raise ValueError("Incomplete search run")
    meta = read(run / "run.json")
    cfg = meta["config"]
    ks = sorted(set(ks or cfg["eval_k"]))
    if not ks or min(ks) < 1 or max(ks) > cfg["save_k"]:
        raise ValueError(f"Saved depth is {cfg['save_k']}; k must be within 1..{cfg['save_k']}")
    summary, by_repeat = [], []
    for pos, g in enumerate(meta["groups"]):
        parent = run / g["path"]
        size = g["dataset_size"]
        labels, gt, _ = hits(parent.parent / "truth/topk.parquet")
        if len(np.unique(labels)) != cfg["query_count"] or gt.shape != (len(labels), cfg["save_k"]):
            raise ValueError("Invalid reference query set or depth")
        lookup = {int(uid): i for i, uid in enumerate(labels)}
        timings, quality = defaultdict(list), defaultdict(list)
        build = read(parent / "build.json")
        base = dict(
            device=cfg["device"],
            dataset_size=size,
            method=g["method"],
            build_order=pos,
            build_s=build["build_s"],
            build_threads=cfg["build_threads"],
            rss_after_build_bytes=build["after"]["rss_bytes"],
            rss_build_delta_bytes=build["after"]["rss_bytes"] - build["before"]["rss_bytes"],
            process_peak_through_build_bytes=build["after"]["process_peak_rss_bytes"],
            gpu_after_build_bytes=build["after"]["gpu_process_bytes"],
            nlist=build.get("nlist"),
            hnsw_m=build.get("M"),
            ef_construction=build.get("efConstruction"),
            search_k=cfg["save_k"],
        )
        for trial_order, trial, spec in recorded_trials(parent):
            param = tuple(spec[key] for key in ("batch_size", "threads", "ef_search", "nprobe"))
            qids, ids, _ = hits(trial / "hits.parquet")
            if ids.shape != gt.shape or not np.array_equal(np.sort(qids), np.sort(labels)):
                raise ValueError(f"Query set or search depth mismatch in {trial}")
            gt_order = gt[[lookup[int(q)] for q in qids]]
            recall = {
                f"recall_at_{k}": sum(
                    len(set(a).intersection(b)) for a, b in zip(ids[:, :k], gt_order[:, :k])
                )
                / (k * len(qids))
                for k in ks
            }
            latency = pq.read_table(trial / "latencies.parquet").to_pandas()
            if latency.actual_size.sum() != len(qids) or (latency.latency_ns <= 0).any():
                raise ValueError(f"Invalid timing rows in {trial}")
            timings[param].append(latency)
            quality[param].append(recall)
            by_repeat.append(
                dict(
                    **base,
                    **dict(zip(("batch_size", "threads", "ef_search", "nprobe"), param)),
                    repeat=spec["repeat"],
                    trial_order=trial_order,
                    trial_path=trial.relative_to(run).as_posix(),
                    **performance(latency),
                    **recall,
                )
            )
        for param, lst in timings.items():
            if len(lst) != cfg["repeats"]:
                raise ValueError("Missing measured repeat")
            summary.append(
                dict(
                    **base,
                    **dict(zip(("batch_size", "threads", "ef_search", "nprobe"), param)),
                    repeats=len(lst),
                    **performance(pd.concat(lst, ignore_index=True)),
                    **pd.DataFrame(quality[param]).mean().to_dict(),
                )
            )
    table = pd.DataFrame(summary)
    for k in ks:
        field = f"pareto_at_{k}"
        table[field] = False
        for _, chunk in table.groupby(["device", "dataset_size", "batch_size", "threads"]):
            qps, rec = chunk.qps.to_numpy(), chunk[f"recall_at_{k}"].to_numpy()
            frontier = [
                not np.any((qps >= q) & (rec >= r) & ((qps > q) | (rec > r)))
                for q, r in zip(qps, rec)
            ]
            table.loc[chunk.index, field] = frontier
    dest = run / "metrics" / ("k-" + "-".join(map(str, ks)))
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / "summary.csv", index=False)
    pd.DataFrame(by_repeat).to_csv(dest / "by_repeat.csv", index=False)
    print(
        table[
            [
                "dataset_size",
                "method",
                "batch_size",
                "threads",
                "qps",
                *[f"recall_at_{k}" for k in ks],
            ]
        ].to_string(index=False)
    )
    print(dest)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--k", type=int, nargs="+")
    args = p.parse_args()
    evaluate(args.run, args.k)
