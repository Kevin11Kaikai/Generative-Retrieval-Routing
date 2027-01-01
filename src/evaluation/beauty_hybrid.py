"""Validation-frozen hybrid retrieval on two Beauty protocols. No model fitting on test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/hybrid"
EVIDENCE = ROOT / "results/beauty"
CONFIG = ROOT / "configs/beauty/hybrid_protocol.json"
FEATURES = ROOT / "results/features/item_counts.npz"
RUNS = {"upstream": "reference", "global": "global_reference"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def valid(p, n):
    if (p.ndim != 2 or p.shape[1] < 10 or p.dtype.kind not in "iu" or
            p.min() < 0 or p.max() >= n or (np.diff(np.sort(p), axis=1) == 0).any()):
        raise ValueError("Invalid or duplicate candidate")


def observations(data, rows, strict):
    """Cut off at the first event of the target day for global queries."""
    histories, truth, earlier = [], [], []
    if len(np.unique(rows[:, 0])) != len(rows):
        raise ValueError("Evaluation requires one row per user")
    for row in rows:
        u, pos = row[:2]
        end = row[2] if strict else pos
        times = data["timestamps"][u]
        if not 0 < end <= pos or (strict and times[end - 1] >= times[pos]):
            raise ValueError("Noncausal prefix")
        histories.append(data["sequences"][u][:end])
        truth.append(data["sequences"][u][pos])
        earlier.append(times[end - 1] < times[pos])
    return histories, np.asarray(truth), np.asarray(earlier)


def interactions(data, cutoff):
    users, items = [], []
    for u, (seq, times) in enumerate(zip(data["sequences"], data["timestamps"], strict=True)):
        known = seq[:-2] if cutoff is None else [i for i, t in zip(seq, times) if t < cutoff]
        for item in set(known):
            users.append(u)
            items.append(item)
    return csr_matrix((np.ones(len(users), dtype=np.float32), (users, items)),
                      shape=(len(data["sequences"]), len(data["asins"])))


def graphs(data, strict):
    """Validate the distributed graph against independent local sparse multiplication."""
    cutoff = read(EVIDENCE / "global_data_protocol.json")["train_before"] if strict else None
    x = interactions(data, cutoff)
    count = np.asarray(x.sum(axis=0)).ravel()
    inv = 1 / np.maximum(np.sqrt(count), 1)
    # Preserve the reference implementation's sparse ordering and float32 tie behavior.
    baseline = (diags(inv) @ x.T @ x @ diags(inv)).tocsr()
    baseline.setdiag(0)
    baseline.eliminate_zeros()
    gram = (x.T @ x).tocsr()
    gram.setdiag(0)
    gram.eliminate_zeros()
    if strict:
        with np.load(FEATURES) as f:
            catalog = hashlib.sha256("\n".join(data["asins"]).encode()).hexdigest()
            other = csr_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"]))
            if (int(f["train_before"]) != cutoff or str(f["catalog_sha256"]) != catalog
                    or not np.array_equal(count, f["support"]) or (other != gram).nnz):
                raise ValueError("Distributed features do not match training snapshot")
            gram = other.astype(np.float32)
    return baseline, gram, count


def prune(matrix, k):
    matrix = matrix.tocsr(copy=True)
    for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        scores = matrix.data[start:end]
        if len(scores) > k:
            keep = np.argpartition(scores, -k)[-k:]
            drop = np.ones(len(scores), dtype=bool)
            drop[keep] = False
            scores[drop] = 0
    matrix.eliminate_zeros()
    return matrix


def retrieve(matrix, histories, decay, history):
    """Sum the most recent neighbors. Stable ordering breaks item score ties."""
    ids = np.empty((len(histories), 20), dtype=np.int32)
    top = np.empty((len(histories), 2), dtype=np.float32)
    for i, h in enumerate(histories):
        h = h[-history:]
        part = matrix[h]
        if decay != 1:
            part = part.multiply(np.power(decay, np.arange(len(h))[::-1])[:, None])
        scores = np.asarray(part.sum(axis=0)).ravel()
        ids[i] = np.argsort(-scores, kind="stable")[:20]
        top[i] = scores[ids[i, :2]]
    return ids, {"margin": top[:, 0] - top[:, 1], "top": top[:, 0]}


def fuse(tiger, graph, weight, offset):
    """Weighted reciprocal ranks. Missing items score zero, ties favor TIGER order."""
    if tiger.shape != graph.shape or not 0 < weight < 1 or offset < 0:
        raise ValueError("Invalid fusion input")
    eq = tiger[:, :, None] == graph[:, None, :]
    unit = 1.0 / (offset + np.arange(1, graph.shape[1] + 1))
    left = weight * unit + (1 - weight) * (eq @ unit)
    right = np.where(eq.any(axis=1), -np.inf, (1 - weight) * unit)
    order = np.argsort(-np.column_stack([left, right]), kind="stable")[:, :10]
    return np.take_along_axis(np.column_stack([tiger, graph]), order, axis=1)


def rank(pred, truth):
    match = pred[:, :10] == truth[:, None]
    return np.where(match.any(1), match.argmax(1) + 1, 0).astype(np.uint8)


def metrics(r):
    # NumPy promotes uint8 ranks to float16 for log2 unless cast explicitly.
    r = r.astype(np.float64)
    return {f"{m}@{k}": float(np.mean(((r > 0) & (r <= k)) *
            (1.0 if m == "Recall" else 1 / np.log2(1 + np.maximum(r, 1)))))
            for k in (5, 10) for m in ("Recall", "NDCG")}


def select(rows):
    return max(rows, key=lambda x: (x["NDCG@10"], x["Recall@10"]))


def arrays(protocol, split, recipe):
    strict = protocol == "global"
    base = ROOT / "data" / ("beauty_global" if strict else "beauty")
    data = read(base / "sequences.json")
    rows = np.load(base / "splits.npz")[split]
    histories, target, earlier = observations(data, rows, strict)
    run = RUNS[protocol]
    cache = EVIDENCE / f"{run}_{split}_predictions.npz"
    with np.load(cache) as f:
        if not np.array_equal(f["targets"], target):
            raise ValueError("TIGER target order mismatch")
        tiger = f["predictions"]
    n = len(data["asins"])
    valid(tiger, n)
    expected = read(EVIDENCE / f"{run}_{split}.json")
    if len(tiger) != len(rows) or tiger.shape[1] != 20:
        raise ValueError("Unexpected prediction shape")
    for key, value in metrics(rank(tiger, target)).items():
        if not np.isclose(value, expected[key], atol=1e-12, rtol=0):
            raise ValueError("TIGER evidence drift")
    baseline, gram, support = graphs(data, strict)
    control, _ = retrieve(prune(baseline, recipe["neighbors"]), histories, 1, recipe["history"])
    reference = read(EVIDENCE / f"{protocol}_itemknn_{split}.json")
    for key, value in metrics(rank(control, target)).items():
        if not np.isclose(value, reference[key], atol=1e-12, rtol=0):
            raise ValueError(f"ItemKNN mismatch {key} {value} vs {reference[key]}")
    inputs = {"catalog_size": n, "split_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
              "cache_sha256": sha(cache), "sequence_sha256": sha(base / "sequences.json"),
              "checkpoint_sha256": sha(ROOT / f"checkpoints/beauty/{run}/best.pt"),
              "features_sha256": sha(FEATURES) if strict else None}
    def query(option):
        factor = np.maximum(support, 1) ** -option["exponent"]
        adj = prune(diags(factor) @ gram @ diags(factor), recipe["neighbors"])
        return retrieve(adj, histories, option["decay"], recipe["history"])
    return query, target, earlier, tiger, control, inputs


def tune(protocol, recipe):
    query, y, _, t, c, info = arrays(protocol, "validation", recipe)
    scores, runs = [], []
    for i, option in enumerate(recipe["graph_candidates"]):
        g, signals = query(option)
        runs.append((g, signals))
        scores.append({"index": i, **option, **metrics(rank(g, y))})
    best_graph = select(scores)
    g, signals = runs[best_graph["index"]]
    fusion = []
    for offset in recipe["offsets"]:
        for w in recipe["weights"]:
            fusion.append({"weight": w, "offset": offset, **metrics(rank(fuse(t, g, w, offset), y))})
    best_fusion = select(fusion)
    mixed = fuse(t, g, best_fusion["weight"], best_fusion["offset"])
    gates = []
    for key, values in signals.items():
        for q in recipe["budget_quantiles"]:
            threshold = float(np.quantile(values, q))
            route = values < threshold
            if route.mean() <= .5:
                gates.append({"signal": key, "threshold": threshold, "q": q,
                              "invocation": float(route.mean()),
                              **metrics(rank(np.where(route[:, None], mixed, g[:, :10]), y))})
    best = {"graph": best_graph, "fusion": best_fusion, "gate": select(gates)}
    print(protocol, "VALIDATION ONLY", best, flush=True)
    return {"inputs": info, "n": len(y), "tiger": metrics(rank(t, y)), "itemknn": metrics(rank(c, y)),
            "selected": best, "graph_grid": scores, "fusion_grid": fusion, "gate_grid": gates}


def bootstrap(first, second, recipe):
    """Resample paired users via frequencies of the 11 x 11 possible rank pairs."""
    code = 11 * first.astype(int) + second
    hist = np.bincount(code, minlength=121)
    a, b = np.divmod(np.arange(121), 11)
    draws = np.random.default_rng(recipe["seed"]).multinomial(
        len(code), hist / len(code), size=recipe["bootstrap_draws"])
    out = {}
    for name, f in [("Recall@10", lambda x: (x > 0).astype(float)),
                    ("NDCG@10", lambda x: (x > 0) / np.log2(1 + np.maximum(x, 1)))]:
        change = f(a) - f(b)
        out[name] = {"delta": float(hist @ change / len(code)),
                     "ci95": np.quantile(draws @ change / len(code), [.025, .975]).tolist()}
    out["gained_hits"] = int(((first > 0) & (second == 0)).sum())
    out["lost_hits"] = int(((first == 0) & (second > 0)).sum())
    return out


def evaluate(protocol, recipe, lock):
    opt = lock["selected"]
    query, y, earlier, t, c, info = arrays(protocol, "test", recipe)
    for key in ("catalog_size", "sequence_sha256", "checkpoint_sha256", "features_sha256"):
        if lock["inputs"][key] != info[key]:
            raise ValueError(f"Input changed after policy freeze: {key}")
    if info["checkpoint_sha256"] != read(EVIDENCE / f"{RUNS[protocol]}_test.json")["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from frozen baseline")
    g, signals = query(opt["graph"])
    gate = opt["gate"]
    route = signals[gate["signal"]] < gate["threshold"]
    f = fuse(t, g, opt["fusion"]["weight"], opt["fusion"]["offset"])
    p = np.where(route[:, None], f, g[:, :10])
    preds = {"tiger": t, "itemknn": c, "graph": g, "fusion": f, "cascade": p}
    for pred in preds.values():
        valid(pred, info["catalog_size"])
    ranks = {k: rank(pred, y) for k, pred in preds.items()}
    summary = {"n": len(y), "inputs": info,
               "metrics": {k: metrics(r) for k, r in ranks.items()},
               "escalated": int(route.sum()), "invocation": float(route.mean()),
               "comparison": {a + "_vs_" + b: bootstrap(ranks[a], ranks[b], recipe)
                              for a in ("fusion", "cascade") for b in ("tiger", "itemknn", "graph")}}
    if protocol == "global":
        oov = read(EVIDENCE / "global_data_protocol.json")["excluded"]["test_oov"]
        summary["oov"] = oov
        summary["including_oov"] = {k: metrics(np.pad(r, (0, oov))) for k, r in ranks.items()}
    else:
        summary["boundary"] = {name: {"n": int(mask.sum()),
                               **{k: metrics(v[mask]) for k, v in ranks.items()}}
                               for name, mask in (("earlier", earlier), ("tied", ~earlier))}
    # Only anonymous rank positions leave the local analysis. No item/user keys or histories.
    order = np.random.default_rng(recipe["seed"]).permutation(len(y))
    np.savez_compressed(OUT / f"{protocol}_ranks.npz", **{k: v[order] for k, v in ranks.items()},
                        route=route[order], earlier=earlier[order])
    print(protocol, summary["metrics"], "call rate", summary["invocation"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "evaluate"])
    args = parser.parse_args()
    recipe = read(CONFIG)
    frozen = OUT / "validation_lock.json"
    identity = {"protocol_sha256": sha(CONFIG), "code_sha256": sha(Path(__file__))}
    if args.stage == "select":
        result = {p: tune(p, recipe) for p in RUNS}
        save(frozen, {**identity, **result})
    else:
        lock = read(frozen)
        if any(lock[key] != value for key, value in identity.items()):
            raise ValueError("Code or policy changed since selection")
        output = {p: evaluate(p, recipe, lock[p]) for p in RUNS}
        save(OUT / "test.json", {"validation_lock_sha256": sha(frozen), **output})


if __name__ == "__main__":
    main()
