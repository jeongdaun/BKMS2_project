import argparse
from datetime import datetime, timezone
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

from common import RESULTS, ROOT, digest, read, write
from plan import config, trials, validate


def copy_artifact(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def search(cfg, name, run=None):
    import faiss
    from inventory import hardware
    from prepare import dataset_path
    from train import model_path

    model = model_path(read(ROOT / cfg["train_config"]))
    mm = read(model / "manifest.json")
    if (
        max(cfg["dataset_sizes"]) > mm["n_items"]
        or cfg["query_count"] > mm["recipe"]["training"]["query_pool"]
    ):
        raise ValueError("Size or query count exceeds model artifact")
    if cfg["device"] == "gpu" and not 0 <= cfg["gpu_id"] < faiss.get_num_gpus():
        raise ValueError("Requested GPU is unavailable")
    now = datetime.now(timezone.utc)
    run = run or RESULTS / f"{name}-{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=False)
    inv = hardware()
    inv.update(
        faiss=faiss.__version__,
        faiss_build=faiss.get_compile_options(),
        blas_threshold=faiss.cvar.distance_compute_blas_threshold,
    )
    groups = [
        dict(dataset_size=n, method=m, path=f"items-{n}/{m}")
        for n, m in itertools.product(cfg["dataset_sizes"], cfg["methods"])
    ]
    meta = dict(
        schema_version=2,
        started_utc=now.isoformat(),
        config=cfg,
        groups=groups,
        dataset_dir=str(dataset_path()),
        model_dir=str(model),
        sources={p.name: digest(p) for p in sorted((ROOT / "src").glob("*.py"))},
    )
    write(run / "run.json", meta)
    write(run / "hardware.json", inv)
    for lock in sorted((ROOT / "environment").glob("*.lock")):
        shutil.copy2(lock, run / lock.name)
    shutil.copy2(dataset_path() / "manifest.json", run / "dataset.json")
    shutil.copy2(model / "manifest.json", run / "embedding.json")
    env = {**os.environ, "MKL_DYNAMIC": "FALSE", "OMP_DYNAMIC": "FALSE"}
    for n in cfg["dataset_sizes"]:
        # Separate process keeps reference-index memory out of measured workers.
        cmd = [
            sys.executable,
            str(ROOT / "src/truth.py"),
            str(model),
            str(n),
            str(cfg["query_count"]),
            str(cfg["save_k"]),
        ]
        gt = Path(subprocess.check_output(cmd, text=True, env=env).strip())
        dest = run / f"items-{n}" / "truth"
        dest.mkdir(parents=True)
        for filename in ("manifest.json", "topk.parquet"):
            copy_artifact(gt / filename, dest / filename)
    for pos in range(len(groups)):
        subprocess.run(
            [sys.executable, str(ROOT / "src/worker.py"), str(run), str(pos)], check=True, env=env
        )
    write(run / "complete.json", dict(finished_utc=datetime.now(timezone.utc).isoformat()))
    print(run, flush=True)
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--out", help="new directory for this run")
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    cfg = config(args.config)
    validate(cfg)
    if args.plan:
        print(
            f"{len(cfg['dataset_sizes']) * len(cfg['batch_sizes'])} size/batch pairs; "
            f"{sum(len(trials(cfg, m, n)) for m in cfg['methods'] for n in cfg['dataset_sizes'])}"
            " timed trials"
        )
        print(cfg)
    else:
        search(cfg, Path(args.config).stem, args.out)
