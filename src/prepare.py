import argparse
import time
from pathlib import Path

import duckdb

from common import DATA, ROOT, artifact, digest, key, manifest, read


def recipe():
    return dict(
        source=read(ROOT / "configs/dataset.json"),
        duckdb=duckdb.__version__,
        pipeline=digest(__file__),
    )


def dataset_path():
    return DATA / "processed" / key(recipe())


def prepare():
    inputs = recipe()
    cfg = inputs["source"]
    dest = dataset_path()
    with artifact(dest, inputs) as out:
        if out is None:
            return dest
        source = DATA / "raw" / Path(cfg["path"]).name
        if digest(source) != cfg["sha256"]:
            raise ValueError(f"Source digest mismatch: {source}")
        start = time.perf_counter()
        db = duckdb.connect(str(out.parent / "work.duckdb"))
        db.execute("SET threads=8")
        db.execute("SET memory_limit='10GiB'")
        db.execute("SET preserve_insertion_order=false")
        db.execute(
            """CREATE TABLE positive AS
            SELECT DISTINCT user_id, parent_asin
            FROM read_csv(?, header=true, columns={'user_id':'VARCHAR','parent_asin':'VARCHAR',
                          'rating':'FLOAT','timestamp':'BIGINT'})
            WHERE rating >= ? AND user_id IS NOT NULL AND parent_asin IS NOT NULL""",
            [str(source), cfg["min_rating"]],
        )
        n_positive, n_asin = db.execute(
            "SELECT count(*), count(DISTINCT parent_asin) FROM positive"
        ).fetchone()
        # Cap by number of distinct positive users, then mix item popularity across prefixes.
        db.execute(
            """CREATE TABLE items AS
            WITH chosen AS (
                SELECT parent_asin, count(*) AS positive_users FROM positive
                GROUP BY parent_asin ORDER BY positive_users DESC, parent_asin LIMIT ?)
            SELECT (row_number() OVER (ORDER BY md5(? || parent_asin), parent_asin)-1)::INTEGER
                   AS item_id, parent_asin, positive_users FROM chosen""",
            [cfg["max_items"], str(cfg["seed"]) + ":"],
        )
        db.execute("""CREATE TABLE selected AS SELECT user_id, item_id FROM positive
                      INNER JOIN items USING(parent_asin)""")
        db.execute("""CREATE TABLE users AS
            SELECT (row_number() OVER (ORDER BY user_id)-1)::INTEGER AS query_id, user_id
            FROM (SELECT DISTINCT user_id FROM selected)""")
        # A single ordered writer makes Parquet bytes stable across executions.
        db.execute("SET threads=1")
        db.execute("SET preserve_insertion_order=true")
        for name, sql in {
            "items": "SELECT * FROM items ORDER BY item_id",
            "users": "SELECT * FROM users ORDER BY query_id",
            "positives": """SELECT query_id, item_id FROM selected JOIN users USING(user_id)
                            ORDER BY query_id, item_id""",
        }.items():
            db.sql(sql).write_parquet(str(out / f"{name}.parquet"), compression="zstd")
        n_items, n_users, n_pairs = [
            db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            for name in ("items", "users", "selected")
        ]
        db.close()
        if n_items != cfg["max_items"]:
            raise ValueError(f"Only {n_items} eligible items")
        manifest(
            out,
            inputs,
            n_items=n_items,
            n_users=n_users,
            n_pairs=n_pairs,
            source_positive_pairs=n_positive,
            source_positive_items=n_asin,
            elapsed_s=time.perf_counter() - start,
        )
    return dest


if __name__ == "__main__":
    argparse.ArgumentParser(description="Prepare pinned Books interactions").parse_args()
    print(prepare(), flush=True)
