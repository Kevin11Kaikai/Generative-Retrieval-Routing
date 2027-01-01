"""Recompute the reported contrasts from aggregate scores using the standard library."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

EVIDENCE = Path(__file__).resolve().parent / "evidence"
DOMAINS = ("toys", "sports")
WINDOWS = {"future": "2017", "late": "2018 Jan–Sep"}


def rows(name):
    with (EVIDENCE / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def one(table, **keys):
    matches = [row for row in table if all(row[k] == v for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {keys}, found {len(matches)}")
    return matches[0]


def check(actual, expected):
    if not math.isclose(float(actual), float(expected), abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError(f"Inconsistent summaries: {actual} vs {expected}")


@dataclass(frozen=True)
class Comparison:
    window: str
    snapshot: str
    graph: float
    full: float
    routed: float
    interval_random: tuple[float, float]
    interval_graph: tuple[float, float]

    @property
    def random(self):
        # Uniformly choosing exactly half the rows gives each a 1/2 inclusion probability.
        return (self.graph + self.full) / 2

    @property
    def relative_gain(self):
        return self.routed / self.random - 1

    @property
    def retained_gain(self):
        # Retention only has the intended meaning if all-call fusion improves the graph.
        if self.full <= self.graph:
            return None
        return (self.routed - self.graph) / (self.full - self.graph)


def comparisons():
    scores, pairs, updates = rows("ranking"), rows("paired"), rows("graph_updates")
    counts, sweep = rows("cohorts"), rows("budgets")
    for cohort in counts:
        check(int(cohort["mapped"]) + int(cohort["oov"]), cohort["n"])
    for part in WINDOWS:
        original = {}
        for method in ("graph", "fusion", "learned_50"):
            values = []
            for domain in DOMAINS:
                r = one(scores, part=part, domain=domain, method=method)
                check(r["n"], one(counts, part=part, domain=domain)["n"])
                if int(r["n"]) % 2:
                    raise ValueError("Exact half-budget analysis requires even cohort sizes")
                if method != "graph":
                    check(fmean(float(r[f"seed_{s}"]) for s in (2025, 2026, 2027)), r["mean"])
                if method == "learned_50":
                    ref = one(sweep, part=part, domain=domain, method="learned", quota="0.5")
                    check(ref["score"], r["mean"])
                    check(ref["invocation"], .5)
                values.append(float(r["mean"]))
            original[method] = fmean(values)

        graph, full, routed = (original[m] for m in ("graph", "fusion", "learned_50"))
        intervals = []
        for label, value in (("random", (graph + full) / 2), ("graph", graph)):
            pair = one(pairs, part=part, domain="macro", contrast="learned_50_vs_" + label)
            check(routed - value, pair["delta"])
            intervals.append((float(pair["low"]), float(pair["high"])))
        yield Comparison(part, "original", graph, full, routed, *intervals)

        for version in ("fixed", "expanded"):
            macro = one(updates, domain="macro", part=part, version=version)
            held = [one(updates, domain=d, part=part, version=version) for d in DOMAINS]
            for col in ("graph", "full", "gated", "rate"):
                check(fmean(float(r[col]) for r in held), macro[col])
            for r in held + [macro]:
                check(r["rate"], .5)
                check((float(r["graph"]) + float(r["full"])) / 2, r["expected"])
                check(float(r["gated"]) - float(r["expected"]), r["vs_random"])
                check(float(r["gated"]) - float(r["graph"]), r["vs_graph"])
            bounds = [(float(macro[k + "_lo"]), float(macro[k + "_hi"]))
                      for k in ("vs_random", "vs_graph")]
            yield Comparison(part, version, float(macro["graph"]), float(macro["full"]),
                             float(macro["gated"]), *bounds)


def main():
    all_rows = list(comparisons())
    print("Offline NDCG@10, equal weight per category")
    print("Window         Snapshot       Graph     Random     Routed        All")
    for c in all_rows:
        print(f"{WINDOWS[c.window]:14} {c.snapshot:9} {c.graph:10.7f} {c.random:10.7f} "
              f"{c.routed:10.7f} {c.full:10.7f}")
    base = all_rows[0]
    current = [r for r in rows("cohorts") if r["part"] == base.window]
    n = sum(int(r["n"]) for r in current)
    outside = sum(int(r["oov"]) for r in current)
    print(f"\n2017 original graph | {n:,} requests | {outside/n:.2%} of targets outside the catalog")
    print(f"Routed vs random: {base.routed - base.random:+.8f} ({base.relative_gain:+.2%})")
    print(f"Fraction of all-call gain retained: {base.retained_gain:.1%}")
    print("Reported 95% paired interval vs random: [{:.8f}, {:.8f}]".format(*base.interval_random))
    print("\nChecks on the separate representation and serving studies")
    for row in rows("tokenization"):
        check(1 - int(row["unique_triplets"]) / int(row["catalog_size"]), row["collision_rate"])
        print(f"{row['category']:7} {row['setting']:21} collisions {float(row['collision_rate']):.2%}")
    details = json.loads((EVIDENCE / "diagnostics.json").read_text())
    replay = details["loopback"]
    check(replay["requests"], replay["identical_ordered_top10"])
    print("Beauty HTTP p95: {:.2f} -> {:.2f} ms".format(
        replay["fixed"]["p95_batch_ms"], replay["graph"]["p95_batch_ms"]))
    print("Aggregate checks passed. Intervals and GPU measurements are read from saved summaries.")


if __name__ == "__main__":
    main()
