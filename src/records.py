import pyarrow as pa
import pyarrow.parquet as pq


def save_hits(path, query_ids, ids, scores, batches=None):
    k = ids.shape[1]
    table = {
        "query_id": pa.array(query_ids, type=pa.int32()),
        "item_ids": pa.FixedSizeListArray.from_arrays(pa.array(ids.ravel(), type=pa.int32()), k),
        "scores": pa.FixedSizeListArray.from_arrays(pa.array(scores.ravel(), type=pa.float32()), k),
    }
    if batches is not None:
        table["batch_no"] = pa.array(batches, type=pa.int32())
    pq.write_table(pa.table(table), path, compression="zstd")


def hits(path):
    table = pq.read_table(path)

    def lists(name):
        col = table[name].combine_chunks()
        return col.values.to_numpy().reshape(len(col), col.type.list_size)

    return table["query_id"].to_numpy(), lists("item_ids"), lists("scores")
