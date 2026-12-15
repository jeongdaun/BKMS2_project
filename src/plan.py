import itertools
import math
from pathlib import Path

from common import read

IVF = ("IVF-Flat", "IVF-PQ")


def config(path):
    path = Path(path)
    cfg = read(path)
    base = cfg.pop("extends", None)
    return {**(config(path.parent / base) if base else {}), **cfg}


def nlist(cfg, size):
    return round(math.sqrt(size)) if cfg["nlist"] == "sqrt" else cfg["nlist"]


def validate(cfg):
    device = cfg["device"]
    supported = {"cpu": {"FlatIP", "HNSW", *IVF}, "gpu": {"FlatIP", "IVF-Flat"}}
    if device not in supported or not cfg["methods"] or set(cfg["methods"]) - supported[device]:
        raise ValueError("Unsupported method/device combination")
    threshold = cfg.get("blas_threshold")
    if threshold is not None and (
        device != "cpu"
        or set(cfg["methods"]) != {"FlatIP"}
        or type(threshold) is not int
        or not 1 <= threshold <= 2**31 - 1
    ):
        raise ValueError("BLAS threshold must be a positive int32 for CPU FlatIP")
    fields = ["threads", "dataset_sizes", "batch_sizes", "eval_k"]
    if "HNSW" in cfg["methods"]:
        fields.append("ef_search")
    if set(IVF) & set(cfg["methods"]):
        fields.append("nprobe")
    for field in fields:
        values = cfg[field]
        if not values or len(values) != len(set(values)) or min(values) < 1:
            raise ValueError(f"{field} needs distinct positive integers")
    if not (max(cfg["eval_k"]) <= cfg["save_k"] <= min(cfg["dataset_sizes"])):
        raise ValueError("Require eval_k <= save_k <= size")
    if (
        min(cfg["build_threads"], cfg["repeats"], cfg["query_count"]) < 1
        or cfg["warmup_batches"] < 0
    ):
        raise ValueError("Invalid build threads, repetitions, warmup or query count")
    if max(cfg["batch_sizes"]) > cfg["query_count"]:
        raise ValueError("Need at least one full batch at each size")
    if set(IVF) & set(cfg["methods"]):
        for size in cfg["dataset_sizes"]:
            if not min(cfg["nprobe"]) <= nlist(cfg, size) <= size:
                raise ValueError("Require an nprobe <= nlist <= dataset size")
    if device == "gpu" and cfg["save_k"] > 2048:
        raise ValueError("GPU k must be <=2048 for this FAISS build")


def trials(cfg, method, size):
    """Timed trials of one index. nprobe values above the nlist of this size are left out."""
    probes = [p for p in cfg.get("nprobe", []) if method in IVF and p <= nlist(cfg, size)]
    knobs = {"HNSW": cfg.get("ef_search", []), **dict.fromkeys(IVF, probes)}
    return [
        dict(
            batch_size=b,
            threads=t,
            ef_search=v if method == "HNSW" else None,
            nprobe=v if method in IVF else None,
            repeat=r,
        )
        for b, t, v, r in itertools.product(
            cfg["batch_sizes"], cfg["threads"], knobs.get(method, [None]), range(cfg["repeats"])
        )
    ]


def trial_path(group, cfg, trial):
    path = group / f"batch-{trial['batch_size']:04d}"
    for field in ("threads", "ef_search", "nprobe"):
        value = trial[field]
        if value is not None and len(cfg[field]) > 1:
            path /= f"{field.replace('_', '-')}-{value}"
    return path / f"repeat-{trial['repeat']:02d}"
