"""Compute offline Beauty item features from whole-user shards on one host."""
import hashlib
import json
import platform
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/features"


def training_rows(sequences, timestamps, cutoff):
    """Strip identities and post-cutoff data before any task is submitted."""
    rows = []
    for items, times in zip(sequences, timestamps, strict=True):
        rows.append([item for item, t in zip(items, times, strict=True) if t < cutoff])
    return rows


def map_features(rows, n_items):
    """Binary incidence for co-occurrence. Repeat events count toward popularity."""
    indptr = np.cumsum([0] + [len(row) for row in rows])
    indices = np.fromiter((i for row in rows for i in row), dtype=np.int32)
    if len(indices) and (indices.min() < 0 or indices.max() >= n_items):
        raise ValueError("Item outside the training catalog")
    popularity = np.bincount(indices, minlength=n_items)
    incidence = csr_matrix((np.ones(len(indices), dtype=np.int64), indices, indptr),
                           shape=(len(rows), n_items))
    incidence.sum_duplicates()
    incidence.data.fill(1)
    return popularity, (incidence.T @ incidence).tocsr()


def merge(left, right):
    return left[0] + right[0], left[1] + right[1]


def unpack(aggregate):
    popularity, gram = aggregate
    support = gram.diagonal().copy()
    pairs = gram.copy()
    pairs.setdiag(0)
    pairs.eliminate_zeros()
    pairs.sort_indices()
    return popularity, support, pairs


def reference(sequences, timestamps, cutoff, catalog):
    """Independent Python enumeration in original item space, one user at a time."""
    index = {item: i for i, item in enumerate(catalog)}
    size = len(index)
    popularity = np.zeros(size, dtype=np.int64)
    support = np.zeros(size, dtype=np.int64)
    pairs = {}
    for items, times in zip(sequences, timestamps, strict=True):
        seen = set()
        for item, stamp in zip(items, times, strict=True):
            if stamp >= cutoff:
                continue
            col = index[item]
            popularity[col] += 1
            seen.add(col)
        for col in seen:
            support[col] += 1
        for a, b in combinations(sorted(seen), 2):
            key = a * size + b
            pairs[key] = pairs.get(key, 0) + 1
    keys = np.fromiter(pairs.keys(), dtype=np.int64)
    counts = np.fromiter(pairs.values(), dtype=np.int64)
    upper = csr_matrix((counts, (keys // size, keys % size)), shape=(size, size))
    return popularity, support, upper + upper.T


def payload(features, cutoff, catalog_hash):
    popularity, support, pairs = features
    return dict(popularity=popularity, support=support, data=pairs.data, indices=pairs.indices,
                indptr=pairs.indptr, shape=np.asarray(pairs.shape), train_before=cutoff,
                catalog_sha256=catalog_hash)


def checksum(data):
    digest = hashlib.sha256()
    for key, value in sorted(data.items()):
        arr = np.asarray(value)
        digest.update(f"{key}/{arr.dtype}/{arr.shape}/".encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def worker_map(rows, size):
    import os
    return map_features(rows, size), os.getpid()


def distribute(rows, size, n_shards=16):
    """Each worker sees only pre-cutoff item lists. Reduce pairs on workers."""
    import operator
    from collections import Counter
    from distributed import Client, LocalCluster

    start = time.perf_counter()
    with LocalCluster(n_workers=2, processes=True, threads_per_worker=1,
                      host="127.0.0.1", dashboard_address="127.0.0.1:0",
                      worker_dashboard_address=None, memory_limit="1 GiB") as cluster:
        with Client(cluster) as client:
            client.wait_for_workers(2, timeout=45)
            addresses = sorted(client.scheduler_info()["workers"])
            if len(addresses) != 2 or not all(a.startswith("tcp://127.0.0.1:") for a in addresses):
                raise RuntimeError("Expected two local TCP workers")
            ready = time.perf_counter()
            jobs = [client.submit(worker_map, rows[i::n_shards], size, pure=False,
                                  workers=[addresses[i % 2]], allow_other_workers=False)
                    for i in range(n_shards)]
            nodes = [client.submit(operator.getitem, job, 0) for job in jobs]
            while len(nodes) > 1:
                nodes = [client.submit(merge, nodes[i], nodes[i + 1])
                         if i + 1 < len(nodes) else nodes[i] for i in range(0, len(nodes), 2)]
            aggregate = nodes[0].result(timeout=90)
            worker_pids = client.gather([client.submit(operator.getitem, j, 1) for j in jobs])
            # PID of the original map is carried in the result, not read by getitem.
            end = time.perf_counter()
            counts = sorted(Counter(worker_pids).values())
            if len(counts) != 2 or sum(counts) != n_shards:
                raise RuntimeError("Both workers must contribute without a process restart")
    return aggregate, {
        "worker_processes_observed": len(counts), "threads_per_worker": 1,
        "whole_user_shards": n_shards, "shards_per_process": counts,
        "worker_tcp_loopback_only": True, "startup_seconds": ready - start,
        "map_reduce_and_gather_seconds": end - ready,
        "teardown_seconds": time.perf_counter() - end,
    }


def main():
    import dask
    import distributed

    start = time.perf_counter()
    protocol = json.loads((ROOT / "results/beauty/global_data_protocol.json").read_text())
    cutoff = protocol["train_before"]
    source = json.loads((ROOT / "data/beauty/sequences.json").read_text(encoding="utf8"))
    expected = json.loads((ROOT / "data/beauty_global/sequences.json").read_text(encoding="utf8"))
    sequences, times = source["sequences"], source["timestamps"]
    selected = training_rows(sequences, times, cutoff)
    catalog = sorted({i for row in selected for i in row})
    asins = [source["asins"][i] for i in catalog]
    if asins != expected["asins"] or len(asins) != protocol["catalog_items"]:
        raise ValueError("Catalog order differs from strict Beauty model")
    catalog_hash = hashlib.sha256("\n".join(asins).encode()).hexdigest()
    col = {item: i for i, item in enumerate(catalog)}
    rows = [[col[i] for i in row] for row in selected]
    prepared = time.perf_counter()
    aggregate, stats = distribute(rows, len(col))
    features = unpack(aggregate)
    popularity, support, pairs = features
    distributed_end = time.perf_counter()
    ref = reference(sequences, times, cutoff, catalog)
    verified = time.perf_counter()
    np.testing.assert_array_equal(popularity, expected["popularity"])
    np.testing.assert_array_equal(popularity, ref[0])
    np.testing.assert_array_equal(support, ref[1])
    if (pairs != ref[2]).nnz or (pairs != pairs.T).nnz or pairs.diagonal().any():
        raise ValueError("Co-occurrence verification failed")
    event_times = np.fromiter((t for ts in times for t in ts), dtype=np.int64)
    if np.count_nonzero(event_times < cutoff) != popularity.sum():
        raise ValueError("Unexpected event count")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    data = payload(features, cutoff, catalog_hash)
    path = OUTPUT / "item_counts.npz"
    np.savez_compressed(path, **data)
    with np.load(path, allow_pickle=False) as stored:
        if set(stored.files) != set(data) or checksum(stored) != checksum(data):
            raise ValueError("On-disk feature checksum mismatch")
    result = {
        "scope": "Single-host Dask Distributed LocalCluster. CPU only. One run, no speedup claim.",
        "dataset": "Amazon Beauty 2014 5-core", "train_before": cutoff,
        "user_rows": len(rows), "users_with_training_events": sum(bool(row) for row in rows),
        "source_events": len(event_times), "included_events": int(popularity.sum()),
        "excluded_at_cutoff": int(np.count_nonzero(event_times == cutoff)),
        "excluded_after_cutoff": int(np.count_nonzero(event_times > cutoff)),
        "latest_included_timestamp": int(event_times[event_times < cutoff].max()),
        "catalog_size": len(col), "catalog_sha256": catalog_hash,
        "unique_user_item_pairs": int(support.sum()),
        "distinct_unordered_item_pairs": pairs.nnz // 2,
        "unordered_cooccurrence_count": int(pairs.sum() // 2),
        "cluster": stats, "driver_preparation_seconds": prepared - start,
        "input_to_aggregates_seconds": distributed_end - start,
        "independent_python_enumeration_seconds": verified - distributed_end,
        "verification": {"preexisting_global_popularity_matches": True,
                         "all_event_counts_and_user_support_match": True,
                         "cooccurrence_entries_different": 0, "csr_symmetric_zero_diagonal": True,
                         "npz_round_trip": True},
        "feature_keys": sorted(data), "feature_sha256": checksum(data),
        "feature_file_bytes": path.stat().st_size,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "dask": dask.__version__,
                     "distributed": distributed.__version__},
    }
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
