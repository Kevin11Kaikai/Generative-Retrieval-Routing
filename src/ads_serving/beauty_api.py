"""Loopback-only, single-GPU retrieval demo. No ad ranking or real user logging."""
import argparse
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import numpy as np

from src.evaluation.beauty_serving import (
    CONFIG, DATA, K, ROOT, SEED, SINGLE, WARMUP, WEIGHTS, Runner,
    select_rows, sha, timing,
)

HOST = "127.0.0.1"
OUT = ROOT / "results/api"
MAX_BODY = 1024
MAX_HISTORY = 20


def parse_history(payload, catalog_size):
    if type(payload) is not dict or set(payload) != {"history"}:
        raise ValueError("Send only the history field.")
    history = payload["history"]
    if type(history) is not list or len(history) > MAX_HISTORY:
        raise ValueError("Expected an array with at most 20 items, oldest first.")
    if any(type(item) is not int or not 0 <= item < catalog_size for item in history):
        raise ValueError("Each item must be a valid integer catalog index.")
    return history


def pack(codes, history):
    tokens = np.zeros((1, MAX_HISTORY * 4), dtype=np.int64)
    tokens[0, :4 * len(history)] = codes[history].reshape(-1)
    return tokens


class Retriever:
    """Serial access protects the mutable graph input and output, including D2H."""

    def __init__(self, codes, popularity, mode, predict=None):
        self.codes = codes
        self.popular = np.argsort(-np.asarray(popularity), kind="stable")[:K].tolist()
        self.mode = mode
        self.predict = predict
        self.lock = threading.Lock()

    def health(self):
        return {"status": "ok" if self.predict else "degraded",
                "mode": self.mode, "catalog_size": len(self.codes)}

    def recommend(self, payload):
        history = parse_history(payload, len(self.codes))
        if not history:
            return {"items": self.popular, "source": "popularity", "reason": "cold_start"}
        with self.lock:
            if self.predict:
                try:
                    items = self.predict(pack(self.codes, history))
                    if (len(items) != K or len(set(items)) != K
                            or any(type(i) is not int or not 0 <= i < len(self.codes) for i in items)):
                        raise ValueError("Invalid decoded list")
                    return {"items": items, "source": "tiger"}
                except (RuntimeError, ValueError, KeyError, IndexError, MemoryError):
                    # Fail closed for the rest of this process. Recovery is explicit.
                    self.predict = None
        return {"items": self.popular, "source": "popularity", "reason": "model_unavailable"}


def load_retriever(data, codes, mode, allow_fallback=True):
    service = Retriever(codes, data["popularity"], mode)
    try:
        import torch
        from src.common import seed_all, upstream_models
        from src.models.catalog_mask import CatalogMask

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        seed_all(SEED)
        torch.set_float32_matmul_precision("high")
        config = json.loads((CONFIG / "reference.json").read_text())
        model = upstream_models()[1](config).model
        model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        model.cuda().eval()
        processor = CatalogMask(codes, model.config.vocab_size, "cuda")
        lookup = {tuple(code): i for i, code in enumerate(codes)}
        if len(lookup) != len(codes):
            raise ValueError("Ambiguous catalog")
        sample = pack(codes, service.popular[:1])
        with torch.inference_mode():
            runner = Runner(model, processor, lookup, mode, 30, sample)
            runner.predict(sample)

        @torch.inference_mode()
        def predict(tokens):
            return runner.predict(tokens)[0].tolist()

        service.predict = predict
    except (RuntimeError, OSError, ImportError, ValueError, KeyError, IndexError, MemoryError):
        if not allow_fallback:
            raise
    return service


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 10

    def log_message(self, *args):
        pass  # Do not store paths, payloads, item histories or client addresses.

    def send_json(self, code, payload):
        data = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if code >= 400:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/health":
            return self.send_json(404, {"error": "unknown_endpoint"})
        self.send_json(200, self.server.retriever.health())

    def do_POST(self):
        if self.path != "/recommend":
            return self.send_json(404, {"error": "unknown_endpoint"})
        if self.headers.get_content_type() != "application/json":
            return self.send_json(415, {"error": "expected_json"})
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 5):
            return self.send_json(400, {"error": "invalid_length"})
        length = int(lengths[0])
        if length > MAX_BODY:
            return self.send_json(413, {"error": "body_too_large"})
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            response = self.server.retriever.recommend(payload)
        except (ValueError, RecursionError):
            return self.send_json(400, {"error": "invalid_request"})
        self.send_json(200, response)


def server_for(service, port):
    server = ThreadingHTTPServer((HOST, port), Handler)
    server.retriever = service
    return server


@contextmanager
def loopback(service):
    with server_for(service, 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(connection, history):
    start = time.perf_counter_ns()
    connection.request("POST", "/recommend", json.dumps({"history": history}),
                       {"Content-Type": "application/json"})
    response = connection.getresponse()
    result = json.loads(response.read())
    elapsed = (time.perf_counter_ns() - start) / 1e6
    if response.status != 200 or result.get("source") != "tiger":
        raise RuntimeError("Unexpected error or fallback in benchmark")
    return result["items"], elapsed


def measure(service, histories):
    with loopback(service) as port:
        connection = HTTPConnection(HOST, port, timeout=20)
        try:
            for history in histories[:WARMUP]:
                request(connection, history)
            started = time.perf_counter()
            pairs = [request(connection, history) for history in histories]
            duration = time.perf_counter() - started
        finally:
            connection.close()
    pred, durations = map(np.asarray, zip(*pairs))
    summary = timing(durations, 1)
    summary["requests_per_second"] = len(histories) / duration
    summary["trace_wall_seconds"] = duration
    return summary, pred, durations


def benchmark(data, codes):
    import torch

    selected = np.load(CONFIG / "upstream_validation_subset.npy")
    rows = np.load(DATA / "splits.npz")["validation"]
    indices = select_rows(len(rows), selected)[:SINGLE]
    histories = [data["sequences"][u][max(0, pos - MAX_HISTORY):pos] for u, pos in rows[indices]]
    report = {
        "scope": "Loopback HTTP/1.1 standalone TIGER retrieval, no reranking, hybrid, auction or live traffic.",
        "requests": SINGLE, "warmup": WARMUP, "concurrency": 1, "keep_alive": True,
        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "checkpoint_sha256": sha(WEIGHTS),
        "catalog_sha256": sha(DATA / "semantic_ids.npy"),
        "protocol": [
            "First 128 of the same seeded Beauty validation replay, excluding checkpoint-selection users.",
            "Client wall time includes JSON encode/decode, loopback HTTP, catalog encoding, inference, validation, and response.",
            "Sequential warmed persistent connection. Excludes model load, graph capture, first connection setup and warmup.",
            "One local run per mode, fixed order. Equal fixed input width 80, FP32 with TF32 allowed, beam30, top 10.",
            "Each mode receives the identical histories. No fallbacks permitted. All benchmark servers close on exit.",
        ],
    }
    traces = {"validation_rows": indices}
    for mode in ("fixed", "graph"):
        service = load_retriever(data, codes, mode, allow_fallback=False)
        result, pred, durations = measure(service, histories)
        report[mode] = result
        traces[mode + "_ms"] = durations
        traces[mode + "_pred"] = pred
        del service
    if not np.array_equal(traces["fixed_pred"], traces["graph_pred"]):
        raise RuntimeError("HTTP replay changed an ordered top-10 list")
    report["identical_ordered_top10"] = len(indices)
    report["p50_speedup"] = report["fixed"]["p50_batch_ms"] / report["graph"]["p50_batch_ms"]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "loopback_replay.npz"
    np.savez_compressed(path, **traces)
    report["evidence_sha256"] = sha(path)
    (OUT / "loopback.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


def verify():
    """Check client percentiles, throughput and both direct-retrieval traces offline."""
    report = json.loads((OUT / "loopback.json").read_text())
    path = OUT / "loopback_replay.npz"
    if sha(path) != report["evidence_sha256"]:
        raise ValueError("Unexpected HTTP evidence hash")
    traces = np.load(path)
    direct = np.load(ROOT / "results/serving/validation_replay.npz")
    if not np.array_equal(traces["validation_rows"], direct["validation_rows"][:SINGLE]):
        raise ValueError("Different HTTP and direct validation requests")
    for mode in ("fixed", "graph"):
        pred = traces[mode + "_pred"]
        if (not np.array_equal(pred, direct[f"{mode}_fp32_b30_bs1_pred"])
                or not np.array_equal(pred, traces["fixed_pred"])):
            raise ValueError("HTTP ranked lists do not match the direct FP32 replay")
        durations = traces[mode + "_ms"]
        measured = timing(durations, 1)
        wall = report[mode]["trace_wall_seconds"]
        if len(durations) != SINGLE or wall < durations.sum() / 1000:
            raise ValueError("Invalid HTTP timing trace")
        measured["requests_per_second"] = len(durations) / wall
        if any(not np.isclose(report[mode][key], value, rtol=1e-10)
               for key, value in measured.items()):
            raise ValueError("Unexpected HTTP timing summary")
    ratio = np.median(traces["fixed_ms"]) / np.median(traces["graph_ms"])
    if report["identical_ordered_top10"] != SINGLE or not np.isclose(report["p50_speedup"], ratio):
        raise ValueError("Unexpected HTTP comparison")
    print("HTTP metrics and ordered candidates match the saved evidence and direct replay.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fixed", "graph"], default="graph")
    parser.add_argument("--port", type=int, default=8091)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--benchmark", action="store_true")
    task.add_argument("--verify", action="store_true", help="Recompute saved evidence offline.")
    args = parser.parse_args()
    if args.verify:
        return verify()
    data = json.loads((DATA / "sequences.json").read_text(encoding="utf-8"))
    codes = np.load(DATA / "semantic_ids.npy")
    if args.benchmark:
        return benchmark(data, codes)
    service = load_retriever(data, codes, args.mode)
    del data
    with server_for(service, args.port) as server:
        print(f"Loopback only: http://{HOST}:{server.server_port} {service.health()}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
