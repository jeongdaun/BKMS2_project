import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import psutil
from common import ROOT, write


def command(*args):
    if not shutil.which(args[0]):
        return None
    p = subprocess.run(args, text=True, capture_output=True)
    return (p.stdout if p.returncode == 0 else p.stderr).strip()


def hardware():
    pkgs = [
        "numpy",
        "scipy",
        "implicit",
        "duckdb",
        "pyarrow",
        "pandas",
        "psutil",
        "threadpoolctl",
        "torch",
        "nvidia-ml-py",
    ]
    return dict(
        host=platform.node(),
        os=platform.freedesktop_os_release()["PRETTY_NAME"],
        kernel=platform.release(),
        python=sys.version,
        python_executable=sys.executable,
        cpu=command("lscpu"),
        affinity=sorted(os.sched_getaffinity(0)),
        ram_bytes=psutil.virtual_memory().total,
        free_disk_bytes=shutil.disk_usage(ROOT).free,
        gpu=command(
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,driver_version,pci.bus_id",
            "--format=csv",
        ),
        nvidia_smi=command("nvidia-smi"),
        nvcc=command("nvcc", "--version"),
        environment={
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_DYNAMIC",
                "MKL_DYNAMIC",
                "CUDA_VISIBLE_DEVICES",
                "CONDA_PREFIX",
            )
        },
        packages={p: importlib.metadata.version(p) for p in pkgs},
    )


if __name__ == "__main__":
    import faiss
    import torch

    h = hardware()
    h.update(
        faiss=faiss.__version__,
        faiss_build=faiss.get_compile_options(),
        faiss_gpus=faiss.get_num_gpus(),
        torch_cuda=torch.version.cuda,
        torch_cuda_available=torch.cuda.is_available(),
        torch_gpus=torch.cuda.device_count(),
    )
    write(Path(sys.argv[1]), h)
