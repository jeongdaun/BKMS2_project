"""One fresh process per (candidate size, index type)."""

import ctypes
import os
import resource
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_info, threadpool_limits

from common import read, write
from plan import IVF, nlist, trial_path, trials
from records import save_hits


class GPU:
    def __init__(self, device):
        import pynvml

        self.nv = pynvml
        self.rt = ctypes.CDLL("libcudart.so.12")
        self.check(self.rt.cudaSetDevice(device))
        bus = ctypes.create_string_buffer(32)
        self.check(self.rt.cudaDeviceGetPCIBusId(bus, len(bus), device))
        self.nv.nvmlInit()
        self.handle = self.nv.nvmlDeviceGetHandleByPciBusId(bus.value.decode())
        self.uuid = self.nv.nvmlDeviceGetUUID(self.handle)

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"CUDA runtime error {status}")

    def sync(self):
        self.check(self.rt.cudaDeviceSynchronize())

    def memory(self):
        procs = self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
        return sum(p.usedGpuMemory for p in procs if p.pid == os.getpid())


def memory(gpu):
    return dict(
        rss_bytes=psutil.Process().memory_info().rss,
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        gpu_process_bytes=gpu.memory() if gpu else None,
    )


def build(cfg, method, items, gpu):
    dim = items.shape[1]
    detail = {}
    res = None
    if method == "HNSW":
        index = faiss.IndexHNSWFlat(dim, cfg["hnsw_m"], faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = cfg["ef_construction"]
        detail.update(M=cfg["hnsw_m"], efConstruction=cfg["ef_construction"], level_rng_seed=12345)
    elif method in IVF:
        lists = nlist(cfg, len(items))
        coarse, centroids = faiss.IndexFlatIP(dim), lists
        if method == "IVF-PQ":
            # Each vector is stored as pq_m codes of pq_bits bits, so scores become approximate.
            # index.train also fits the product quantizer and coarse_train_s covers both.
            m, bits = cfg["pq_m"], cfg["pq_bits"]
            index = faiss.IndexIVFPQ(coarse, dim, lists, m, bits, faiss.METRIC_INNER_PRODUCT)
            index.pq.cp.seed = cfg["seed"]
            centroids = max(lists, 1 << bits)
            detail.update(pq_m=m, pq_bits=bits)
        else:
            index = faiss.IndexIVFFlat(coarse, dim, lists, faiss.METRIC_INNER_PRODUCT)
        index.cp.seed = cfg["seed"]
        index.cp.niter = cfg["kmeans_iterations"]
        index.cp.max_points_per_centroid = cfg["train_per_list"]
        ntrain = min(len(items), centroids * cfg["train_per_list"])
        rng = np.random.default_rng(cfg["seed"])
        t = time.perf_counter()
        index.train(items[rng.choice(len(items), ntrain, replace=False)])
        detail.update(
            nlist=lists,
            ntrain=ntrain,
            coarse_train_device="cpu",
            coarse_train_s=time.perf_counter() - t,
        )
    else:
        index = faiss.IndexFlatIP(dim)
    if gpu:
        res = faiss.StandardGpuResources()
        res.setTempMemory(cfg["gpu_temp_mib"] << 20)
        index = faiss.index_cpu_to_gpu(res, cfg["gpu_id"], index)
    t = time.perf_counter()
    index.add(items)
    if gpu:
        gpu.sync()
    detail.update(add_s=time.perf_counter() - t, index_class=type(index).__name__)
    if index.ntotal != len(items) or index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise RuntimeError("Incorrect index size or metric")
    return index, res, detail


def run_trial(path, cfg, trial, q, labels, index, gpu):
    path.mkdir(parents=True)
    nq, k, batch = len(q), cfg["save_k"], trial["batch_size"]
    order = np.random.default_rng(
        np.random.SeedSequence([cfg["seed"], trial["repeat"]])
    ).permutation(nq)
    x = np.ascontiguousarray(q[order])
    scores = np.empty((nq, k), dtype=np.float32)
    ids = np.empty((nq, k), dtype=np.int32)
    with threadpool_limits(limits=trial["threads"]):
        faiss.omp_set_num_threads(trial["threads"])
        if trial["ef_search"] is not None:
            index.hnsw.efSearch = trial["ef_search"]
        if trial["nprobe"] is not None and gpu:
            faiss.GpuParameterSpace().set_index_parameter(index, "nprobe", trial["nprobe"])
        elif trial["nprobe"] is not None:
            index.nprobe = trial["nprobe"]
        pools = threadpool_info()
        for j in range(cfg["warmup_batches"]):
            begin = (j % max(1, nq // batch)) * batch
            index.search(x[begin : begin + batch], k)
        if gpu:
            gpu.sync()
        # FAISS counts search effort process-wide: HNSW distances and graph hops, and the
        # entries a CPU IVF index scans in its probed lists.
        effort = None
        if trial["ef_search"] is not None:
            effort = faiss.cvar.hnsw_stats
        elif trial["nprobe"] is not None and not gpu:
            effort = faiss.cvar.indexIVF_stats
        if effort:
            effort.reset()
        before = memory(gpu)
        rows = []
        for num, begin in enumerate(range(0, nq, batch)):
            block = x[begin : begin + batch]
            start = time.perf_counter_ns()
            d, i = index.search(block, k)
            if gpu:
                gpu.sync()
            end = time.perf_counter_ns()
            stop = begin + len(block)
            scores[begin:stop], ids[begin:stop] = d, i
            rows.append(
                dict(
                    batch_no=num,
                    query_offset=begin,
                    actual_size=len(block),
                    start_ns=start,
                    end_ns=end,
                    latency_ns=end - start,
                )
            )
        after = memory(gpu)
        omp = faiss.omp_get_max_threads()
        stats = None
        if trial["ef_search"] is not None:
            stats = dict(distance_computations=effort.ndis, hops=effort.nhops)
        elif effort:
            # Scanned entries plus the centroids every query is compared with.
            stats = dict(distance_computations=effort.ndis + nq * index.nlist, lists=effort.nlist)
    pq.write_table(pa.Table.from_pylist(rows), path / "latencies.parquet", compression="zstd")
    save_hits(path / "hits.parquet", labels[order], ids, scores, np.arange(nq) // batch)
    write(
        path / "trial.json",
        dict(
            **trial,
            memory_before=before,
            memory_after=after,
            threadpools=pools,
            faiss_threads=omp,
            blas_threshold=faiss.cvar.distance_compute_blas_threshold,
            search_stats=stats,
        ),
    )


def worker(run, group_order):
    meta = read(run / "run.json")
    cfg = meta["config"]
    if cfg.get("blas_threshold") is not None:
        faiss.cvar.distance_compute_blas_threshold = cfg["blas_threshold"]
    group = meta["groups"][group_order]
    size, method = group["dataset_size"], group["method"]
    path = run / group["path"]
    path.mkdir(parents=True)
    model = Path(meta["model_dir"])
    items = np.array(np.load(model / "items.npy", mmap_mode="r")[:size], order="C", copy=True)
    q = np.load(model / "queries.npy")[: cfg["query_count"]]
    labels = np.load(model / "query_ids.npy")[: len(q)]
    gpu = GPU(cfg["gpu_id"]) if cfg["device"] == "gpu" else None
    with threadpool_limits(limits=cfg["build_threads"]):
        faiss.omp_set_num_threads(cfg["build_threads"])
        before = memory(gpu)
        start = time.perf_counter()
        index, res, info = build(cfg, method, items, gpu)
        build_s = time.perf_counter() - start
        after = memory(gpu)
    write(
        path / "build.json",
        dict(
            **info,
            build_s=build_s,
            before=before,
            after=after,
            build_threads=cfg["build_threads"],
            gpu_uuid=gpu.uuid if gpu else None,
        ),
    )
    schedule = trials(cfg, method, size)
    np.random.default_rng(np.random.SeedSequence([cfg["seed"], size, group_order])).shuffle(
        schedule
    )
    for pos, trial in enumerate(schedule):
        target = trial_path(path, cfg, trial)
        run_trial(target, cfg, dict(trial, trial_order=pos), q, labels, index, gpu)
    print(f"{size} {method}: built in {build_s:.3f}s, saved {len(schedule)} trials", flush=True)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), int(sys.argv[2]))
