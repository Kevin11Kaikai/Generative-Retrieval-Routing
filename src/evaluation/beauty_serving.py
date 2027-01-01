"""Benchmark static CUDA Graph replay and beam width on the frozen Beauty retriever.

Run from the project root with python -m src.evaluation.beauty_serving.
Use --verify for a CPU-only recomputation from the saved per-request evidence.
"""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/serving"
DATA = ROOT / "data/beauty"
CONFIG = ROOT / "configs/beauty"
WEIGHTS = ROOT / "checkpoints/beauty/reference/best.pt"
SEED = 8159
N = 8192
SINGLE = 128
WARMUP = 12
K = 10
# Each adjacent contrast changes one factor. The graph needs a fixed token width.
VARIANTS = [
    ("dynamic_fp32_b30", "dynamic", 30, "float32"),
    ("fixed_fp32_b30", "fixed", 30, "float32"),
    ("graph_fp32_b30", "graph", 30, "float32"),
    ("graph_fp32_b10", "graph", 10, "float32"),
    ("graph_bf16_b30", "graph", 30, "bfloat16"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_rows(n_rows, selected):
    """Use disjoint users from the same validation window for all configurations."""
    eligible = np.setdiff1d(np.arange(n_rows), selected)
    return np.random.default_rng(SEED).choice(eligible, size=N, replace=False)


def assess(predictions, targets, baseline, catalog_size):
    if predictions.shape != (len(targets), K) or baseline.shape != predictions.shape:
        raise ValueError("Mismatched requests or short top-K list")
    if predictions.min() < 0 or predictions.max() >= catalog_size:
        raise ValueError("Out-of-catalog recommendation")
    if (np.diff(np.sort(predictions, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate recommendation")
    match = predictions == targets[:, None]
    overlap = (predictions[:, :, None] == baseline[:, None, :]).any(axis=2)
    return {
        "Recall@10": float(match.any(axis=1).mean()),
        "NDCG@10": float((match / np.log2(np.arange(K) + 2)).sum(axis=1).mean()),
        "overlap_at10": float(overlap.mean()),
        "exact_ranked_lists": int((predictions == baseline).all(axis=1).sum()),
        "valid_unique_lists": int(len(targets)),
    }


def timing(ms, batch_size):
    if not (np.isfinite(ms).all() and np.min(ms) > 0):
        raise ValueError("Nonpositive or nonfinite duration")
    return {
        "batch_size": batch_size, "batches": len(ms),
        "p50_batch_ms": float(np.median(ms)),
        "p95_batch_ms": float(np.percentile(ms, 95)),
        "mean_batch_ms": float(np.mean(ms)),
        "requests_per_second": float(batch_size * 1000 / np.mean(ms)),
    }


def graph_contrasts(arrays):
    """Isolate graph replay from the separate effect of fixed-width padding."""
    result = {}
    for size in (1, 64):
        key = f"bs{size}"
        eager = f"fixed_fp32_b30_{key}"
        graph = f"graph_fp32_b30_{key}"
        same = (arrays[eager + "_pred"] == arrays[graph + "_pred"]).all(axis=1)
        before, after = arrays[eager + "_ms"], arrays[graph + "_ms"]
        result[key] = {
            "requests": len(same),
            "identical_ordered_top10": int(same.sum()),
            "median_latency_speedup": float(np.median(before) / np.median(after)),
            "throughput_ratio": float(np.mean(before) / np.mean(after)),
        }
    return result


class Runner:
    """One fixed batch shape per graph. Static buffers are owned by this runner."""

    def __init__(self, model, processor, lookup, mode, beams, sample):
        import torch
        from src.models.vector_beam import beam_generate

        self.lookup = lookup
        self.mode = mode
        self.x = torch.as_tensor(sample, device="cuda")
        self.graph = None

        def forward(tokens):
            return beam_generate(model, tokens, tokens.ne(0).long(), processor,
                                 beams=beams, returns=K)

        self.forward = forward
        if mode == "graph":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward(self.x)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = forward(self.x)

    def predict(self, items):
        import torch

        if self.graph is not None:
            self.x.copy_(torch.from_numpy(items))
            self.graph.replay()
            output, scores = self.outputs
        else:
            if self.mode == "dynamic":
                width = int((items != 0).sum(axis=1).max())
                items = np.ascontiguousarray(items[:, :width])
            output, scores = self.forward(torch.as_tensor(items, device="cuda"))
        rows = output.cpu().numpy()
        if not (np.isfinite(scores.cpu().numpy()).all()
                and (rows[:, 0] == 0).all() and (rows[:, -1] == 1).all()):
            raise ValueError("Invalid scores or sequence boundaries")
        # Fail immediately if any generated path has no catalog item.
        ids = [self.lookup[tuple(row)] for row in rows[:, 1:5]]
        return np.asarray(ids, dtype=np.int32).reshape(len(items), K)


def benchmark(model, processor, lookup, mode, beams, inputs, batch_size):
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    start = time.perf_counter()
    runner = Runner(model, processor, lookup, mode, beams, inputs[:batch_size])
    torch.cuda.synchronize()
    setup = time.perf_counter() - start
    blocks = inputs.reshape(-1, batch_size, 80)
    for block in blocks[:WARMUP]:
        runner.predict(block)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, predictions = [], []
    for block in blocks:
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        ids = runner.predict(block)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
        predictions.append(ids)
    stats = {
        **timing(times, batch_size),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "runner_setup_seconds": setup,
    }
    return np.concatenate(predictions), np.asarray(times), stats


def run():
    import torch
    import transformers
    from src.common import seed_all, upstream_models
    from src.models.beauty_train import Examples
    from src.models.catalog_mask import CatalogMask

    seed_all(SEED)
    torch.set_float32_matmul_precision("high")
    codes = np.load(DATA / "semantic_ids.npy")
    lookup = {tuple(code): i for i, code in enumerate(codes)}
    if len(lookup) != len(codes):
        raise ValueError("Ambiguous catalog")
    selected = np.load(CONFIG / "upstream_validation_subset.npy")
    rows = np.load(DATA / "splits.npz")["validation"]
    indices = select_rows(len(rows), selected)
    data = json.loads((DATA / "sequences.json").read_text(encoding="utf-8"))
    example = Examples(data, rows[indices], codes, device="cpu")
    inputs = example.x.numpy()
    config = json.loads((CONFIG / "reference.json").read_text())
    model = upstream_models()[1](config).model
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
    model.cuda().eval()
    processor = CatalogMask(codes, model.config.vocab_size, "cuda")
    report = {
        "split": "Beauty per-user leave-last-two validation, excluding all 4096 checkpoint-selection users",
        "seed": SEED, "quality_requests": N, "single_requests": SINGLE,
        "catalog_size": len(codes), "warmup_batches_per_shape": WARMUP,
        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": sha(WEIGHTS), "semantic_ids_sha256": sha(DATA / "semantic_ids.npy"),
        "validation_selection_sha256": sha(CONFIG / "upstream_validation_subset.npy"),
        "protocol": [
            "Fixed order, one local run. B1 uses first 128 of 8192 random validation requests. B64 uses all 8192.",
            "All paths use the same ordered queries, trained weights, full-catalog constraints, four SID tokens and EOS.",
            "B30 and B10 denote beam width. Every variant returns top 10. No sampled negatives or seen-item filtering.",
            "Dynamic eager trims padding to the longest history per batch. Fixed eager and graph pad to 80 tokens.",
            "FP32 weights allow TF32. BF16 casts weights and computes final log probabilities in FP32.",
            "Synchronized wall time includes host token input, H2D copy, model, constrained search, D2H, score checks and CPU ID lookup.",
            "Excludes offline tokenization, history preparation, runner setup, warmup, networking, queueing, auction, ranking and logging.",
            "Throughput is serial synchronized batches per second times batch size. Percentiles describe whole batches.",
            "Memory is process-local PyTorch CUDA allocator high water after warmup, including resident model, mask and graph buffers.",
            "Graph-internal scratch allocations occur at capture. Use peak_reserved_mib for pool footprint. Do not infer graph memory savings from peak_allocated_mib.",
            "Variant overlap and exact list counts use dynamic eager as reference. fixed_vs_graph isolates graph replay at identical padded shape.",
            "Single graph per batch size, no concurrent serving. Each replay overwrites its output. Absolute timings vary by host load.",
            "Validation-only engineering comparison on a single checkpoint. No independent test or production performance claim.",
        ],
        "variants": {},
    }
    arrays = {"validation_rows": indices, "targets": example.targets,
              "checkpoint_selection_rows": selected, "input_lengths": example.lengths}
    OUT.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for name, mode, beams, precision in VARIANTS:
            model.to(dtype=getattr(torch, precision))
            entry = {"precision": precision, "beam": beams, "mode": mode}
            for size, queries in [(1, inputs[:SINGLE]), (64, inputs)]:
                pred, ms, stats = benchmark(model, processor, lookup, mode, beams, queries, size)
                stem = f"{name}_bs{size}"
                arrays[stem + "_pred"] = pred
                arrays[stem + "_ms"] = ms
                reference = arrays[f"dynamic_fp32_b30_bs{size}_pred"]
                entry[f"bs{size}"] = {
                    **stats, **assess(pred, example.targets[:len(pred)], reference, len(codes)),
                }
                print(name, size, entry[f"bs{size}"], flush=True)
            report["variants"][name] = entry
    path = OUT / "validation_replay.npz"
    np.savez_compressed(path, **arrays)
    report["evidence_sha256"] = sha(path)
    report["fixed_vs_graph"] = graph_contrasts(arrays)
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    verify()


def verify():
    """Verify timing and quality evidence without loading a model, CUDA or the raw data."""
    metrics = json.loads((OUT / "benchmark.json").read_text())
    path = OUT / "validation_replay.npz"
    if sha(path) != metrics["evidence_sha256"]:
        raise ValueError("Evidence hash mismatch")
    arrays = np.load(path)
    selected = arrays["checkpoint_selection_rows"]
    indices = arrays["validation_rows"]
    if len(np.unique(indices)) != N or np.intersect1d(indices, selected).size:
        raise ValueError("Repeated or checkpoint-selection requests in replay")
    for name, _, _, _ in VARIANTS:
        for size, count in [(1, SINGLE), (64, N)]:
            stem = f"{name}_bs{size}"
            pred = arrays[stem + "_pred"]
            ms = arrays[stem + "_ms"]
            if len(ms) * size != count:
                raise ValueError("Incomplete batch timing trace")
            verified = {
                **timing(ms, size),
                **assess(pred, arrays["targets"][:count],
                         arrays[f"dynamic_fp32_b30_bs{size}_pred"], metrics["catalog_size"]),
            }
            for field, value in verified.items():
                if not np.isclose(metrics["variants"][name][f"bs{size}"][field], value, rtol=1e-10):
                    raise ValueError(f"Mismatch for {stem}: {field}")
    for shape, contrast in graph_contrasts(arrays).items():
        if contrast["identical_ordered_top10"] != contrast["requests"]:
            raise ValueError("FP32 graph replay changed the fixed-shape ranking")
        if any(not np.isclose(metrics["fixed_vs_graph"][shape][k], v, rtol=1e-10)
               for k, v in contrast.items()):
            raise ValueError("Reported graph contrast differs from raw traces")
    print("Checked replay IDs, metrics, latency traces and exact fixed-shape FP32 ranking parity.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check saved results with NumPy only.")
    verify() if parser.parse_args().verify else run()
