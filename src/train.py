import argparse
import time

import implicit
import numpy as np
import pyarrow.parquet as pq
import scipy
from implicit.cpu.bpr import BayesianPersonalizedRanking
from scipy.sparse import csr_matrix

from common import DATA, artifact, digest, key, manifest, read
from prepare import dataset_path


def model_recipe(cfg):
    data = dataset_path()
    return dict(
        training=cfg,
        dataset=data.name,
        dataset_files=read(data / "manifest.json")["sha256"],
        implicit=implicit.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        trainer=digest(__file__),
    )


def model_path(cfg):
    return DATA / "models" / key(model_recipe(cfg))


def train(cfg):
    recipe = model_recipe(cfg)
    dest = model_path(cfg)
    with artifact(dest, recipe) as out:
        if out is None:
            return dest
        t0 = time.perf_counter()
        data = dataset_path()
        n_items = cfg["items"]
        if not 0 < n_items <= read(data / "manifest.json")["n_items"]:
            raise ValueError("Requested item prefix exceeds the prepared dataset")
        pairs = pq.read_table(data / "positives.parquet", filters=[("item_id", "<", n_items)])
        item = pairs["item_id"].combine_chunks().to_numpy()
        user = pairs["query_id"].combine_chunks().to_numpy()
        global_ids, local = np.unique(user, return_inverse=True)
        ui = csr_matrix(
            (np.ones(len(item), dtype=np.float32), (local, item)), shape=(global_ids.size, n_items)
        )
        del pairs, local, item, user
        eligible = np.flatnonzero(np.diff(ui.indptr) >= cfg["min_query_positives"])
        rng = np.random.default_rng(cfg["seed"])
        query_rows = rng.choice(eligible, size=cfg["query_pool"], replace=False)
        model = BayesianPersonalizedRanking(
            factors=cfg["factors"],
            iterations=cfg["epochs"],
            learning_rate=cfg["learning_rate"],
            regularization=cfg["regularization"],
            verify_negative_samples=True,
            num_threads=cfg["threads"],
            random_state=cfg["seed"],
        )
        train_start = time.perf_counter()
        epochs = []

        def report(epoch, seconds, correct, skipped):
            epochs.append(dict(epoch=epoch + 1, seconds=seconds, correct=correct, skipped=skipped))
            print(f"epoch {epoch + 1}/{cfg['epochs']} {seconds:.3f}s", flush=True)

        model.fit(ui, show_progress=False, callback=report)
        fit_s = time.perf_counter() - train_start
        # implicit stores item bias as its final coordinate and 1 in the user vector.
        for name, arr in (
            ("items", model.item_factors),
            ("users", model.user_factors),
            ("user_global_ids", global_ids),
            ("queries", model.user_factors[query_rows]),
            ("query_ids", global_ids[query_rows]),
        ):
            np.save(out / f"{name}.npy", np.ascontiguousarray(arr), allow_pickle=False)
        manifest(
            out,
            recipe,
            n_items=n_items,
            n_users=ui.shape[0],
            n_pairs=ui.nnz,
            dimension=model.item_factors.shape[1],
            epochs=epochs,
            fit_s=fit_s,
            elapsed_s=time.perf_counter() - t0,
        )
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    print(train(read(p.parse_args().config)), flush=True)
