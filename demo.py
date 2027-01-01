"""Fit and exercise the study router on a synthetic catalog. No data downloads."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from src.evaluation.beauty_hybrid import fuse, rank
from src.transfer import graph, routing


@dataclass
class Batch:
    observed: dict
    graph_list: np.ndarray
    second_list: np.ndarray
    target: np.ndarray

    def ranks(self):
        mixed = fuse(self.second_list, self.graph_list, weight=.45, offset=10)
        return rank(self.graph_list, self.target), rank(mixed, self.target)


ITEMS = 96


def simulate(n, seed):
    """Make two neighborhoods on a ring. The two retrievers see different neighbors."""
    rng = np.random.default_rng(seed)
    # The graph tends to retrieve the adjacent items, with decreasing support by distance.
    shifts = (np.arange(ITEMS)[None, :] - np.arange(ITEMS)[:, None]) % ITEMS
    weights = np.where(shifts > 0, np.exp(-shifts / 6), 0.)
    catalog = (csr_matrix(weights), rng.integers(3, 300, ITEMS), None, .65)
    length = rng.integers(1, 6, n)
    last = rng.integers(0, ITEMS, n)
    index = np.arange(5)[None, :]
    active = index < length[:, None]
    # History tokens are one-based with padding zero. Ranked item positions are zero-based.
    history = np.where(active, (last[:, None] - length[:, None] + index + 1) % ITEMS + 1, 0)
    dates = np.where(active, 100 - length[:, None] + index, 0)
    request = dict(x=history, history_days=dates, days=np.full(n, 100), total=length)
    first = graph.graph_features(catalog, graph.plain_request(request))

    # A stand-in for the expensive model, independent of the held-out item.
    offsets = np.r_[33:43, 1:6, 43:48]
    second = (last[:, None] + offsets) % ITEMS
    # Short histories favor the distant neighborhood in this constructed example.
    distant = rng.random(n) < np.where(length <= 2, .80, .12)
    target = (last + np.where(distant, 33, 1) + rng.integers(0, 9, n)) % ITEMS
    return Batch(routing.features(first), first["pred"], second, target)


def route_batch(model, method, observed, quota):
    # The decision function receives no targets or second-stage candidates.
    priority = routing.score(model, observed, method)
    mask, _ = routing.at_budget(priority, routing.ties("future", len(priority)), quota)
    return priority, mask


def run():
    import sklearn.ensemble  # Load the OpenMP runtime before capping its thread count.

    with threadpool_limits(limits=1):
        train, calibration, held = (simulate(n, s) for n, s in ((3200, 11), (800, 12), (200, 13)))
        model = routing.fit(train.observed, *train.ranks(), ITEMS)
        selected = routing.tune_gate(model, calibration.observed, *calibration.ranks())
        method = selected["selected"]["method"]
        priorities, calls = route_batch(model, method, held.observed, .5)

    # Compute both outcomes only for offline evaluation, after routing.
    graph_rank, fusion_rank = held.ranks()
    summary = routing.summarize_policy(graph_rank, fusion_rank, calls)
    print("Synthetic example | simulated second-stage lists | no TIGER inference")
    print(f"Chosen on calibration data: {method}. Called on {calls.sum()}/{len(calls)} requests.")
    print("Ranks use 0 for a miss. The router only sees the first-stage features.")
    print("Example    Predicted gain    Call    Graph rank    Fused rank    Actual gain")
    delta = routing.DCG[fusion_rank] - routing.DCG[graph_rank]
    for label, condition in (("improves", delta > 0), ("hurts", delta < 0), ("same", delta == 0)):
        indices = np.flatnonzero(condition)
        if indices.size:
            i = indices[0]
            print(f"{label:10} {priorities[i]:+14.4f}    {str(bool(calls[i])):5} "
                  f"{graph_rank[i]:11} {fusion_rank[i]:13} {delta[i]:14.4f}")
    print(f"Synthetic NDCG@10: routed {summary['NDCG@10']:.4f}, "
          f"matched random {summary['random']['NDCG@10']:.4f}")


if __name__ == "__main__":
    run()
