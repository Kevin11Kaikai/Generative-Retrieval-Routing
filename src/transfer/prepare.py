"""Rebuild Amazon-2014 sequences and catalog-only text, without exporting user keys."""
import argparse
import ast
import gzip
import json
from collections import defaultdict
from datetime import datetime, timezone
import re
import numpy as np
from .io import SOURCES, DATA, OUT, ROOT, NAMES, load, raw, require, write, store, sha


def day(t):
    return datetime.fromtimestamp(t, timezone.utc).date().isoformat()


def initial(name):
    spec = SOURCES["sources"][name]
    source = raw(f'reviews_{spec["name"]}_5.json.gz')
    meta = raw(f'meta_{spec["name"]}.json.gz')
    folder = DATA/name
    items, grouped = {}, defaultdict(list)
    with gzip.open(source, "rt", encoding="utf8") as stream:
        for idx, line in enumerate(stream):
            event = json.loads(line)
            key = event["asin"]
            item = items.setdefault(key, len(items))
            grouped[event["reviewerID"]].append((int(event["unixReviewTime"]), idx, item))
    require(idx + 1 == spec["n"], "Review count")
    train, validation, test = [], [], []
    seq, times, ties = [], [], []
    for u, records in enumerate(grouped.values()):
        records.sort()
        ts = [r[0] for r in records]
        seq.append([r[2] for r in records])
        times.append(ts)
        require(len(records) >= 5, "5-core history")
        train.extend((u, j) for j in range(1, len(records)-2))
        validation.append((u, len(records)-2))
        test.append((u, len(records)-1))
        ties.append(ts[-1] == ts[-2])
    lo = min(x[0] for x in times)
    hi = max(x[-1] for x in times)
    require(hi < 1406851200, "2014 archive extends beyond July")
    texts = [None] * len(items)
    pattern = re.compile(r"'asin'\s*:\s*'([^']+)'")
    with gzip.open(meta, "rt", encoding="utf8") as stream:
        for line in stream:
            m = pattern.search(line[:200])
            if m and m[1] not in items:
                continue
            r = ast.literal_eval(line)
            if r.get("asin") not in items:
                continue
            title = str(r.get("title") or "Unknown product")
            texts[items[r["asin"]]] = f"title: {title}\nbrand: {r.get('brand','')}\ncategories: {r.get('categories',[])}"
    missing = texts.count(None)
    texts = [x or "Unknown product" for x in texts]
    data = dict(asins=list(items), sequences=seq, timestamps=times, texts=texts)
    splits = dict(train=np.asarray(train), validation=np.asarray(validation), test=np.asarray(test))
    if name == "beauty" and (ROOT/"data/beauty/sequences.json").exists():
        existing = load(ROOT/"data/beauty/sequences.json")
        require(all(existing[k] == data[k] for k in data), "Beauty catalog drift")
        with np.load(ROOT/"data/beauty/splits.npz") as ref:
            for k in splits:
                np.testing.assert_array_equal(ref[k], splits[k])
    write(folder/"catalog.json", data)
    store(folder/"splits.npz", **splits)
    summary = dict(category=spec["name"], start=day(lo), end=day(hi), users=len(seq), items=len(items),
                   interactions=idx+1, train=len(train), validation=len(validation), test=len(test),
                   same_day_test=int(sum(ties)), metadata_missing=missing, unique_texts=len(set(texts)),
                   catalog_sha256=sha(folder/"catalog.json"), splits_sha256=sha(folder/"splits.npz"))
    print(name, summary, flush=True)
    write(OUT/name/"catalog.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domains", nargs="+", choices=NAMES)
    for name in parser.parse_args().domains:
        initial(name)
