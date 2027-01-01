"""Construct strictly forward 2018-release requests. No fitting, inference or metric selection."""
import csv
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import argparse
import numpy as np
from .io import NAMES, CONFIG, SOURCES, DATA, OUT, raw, sha, load, write, store, require

P = load(CONFIG/"study.json")
DAY = 24*3600


def utc(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


WINDOWS = {k: (utc(lo),utc(hi)) for k,(lo,hi) in P["windows"].items()}


def events(paths):
    for path in paths:
        with path.open(encoding="utf8",newline="") as stream:
            for item,user,rating,stamp in csv.reader(stream):
                yield item,user,int(stamp)//DAY*DAY


def choose(records, windows=WINDOWS):
    """Assume stable timestamp order and deduplicated (ASIN, day) pairs for one user."""
    history, times, chosen = [], [], {}
    for when, item in records:
        if history:
            for label, (lo,hi) in windows.items():
                if lo<=when<hi and label not in chosen and times[0]<when:
                    end = len(history)
                    while times[end-1]>=when:
                        end -= 1
                    start = max(0,end-P["history"])
                    chosen[label] = (history[start:end], item, when, times[start:end], end)
        if item >= 0:
            history.append(item)
            times.append(when)
    return chosen


def build(domain):
    folder = DATA/domain
    catalog = load(folder/"catalog.json")["asins"]
    mapping = {key:i for i,key in enumerate(catalog)}
    files = [raw(n) for n in SOURCES["sources"][domain]["rating_files"]]
    end = max(t[1] for t in WINDOWS.values())
    # Only users with a prior mapped event can become eligible. Include their unknown targets.
    known_users = set()
    mapped = set()
    total = 0
    for asin,user,t in events(files):
        total += 1
        if asin in mapping and t<end:
            known_users.add(user)
            mapped.add(asin)
    print(domain, "Eligible user pool",len(known_users),"catalog intersection",len(mapped),flush=True)
    logs = defaultdict(list)
    items = dict(mapping)
    for asin,user,t in events(files):
        if user in known_users and t<end:
            pos = items.setdefault(asin,len(items))
            logs[user].append((t,pos))
    pool_size = len(known_users)
    del known_users,items
    grouped = {key: [] for key in WINDOWS}
    duplicate_count = 0
    for user, original in logs.items():
        unique = dict.fromkeys(original)
        duplicate_count += len(original)-len(unique)
        clean = [(t, i if i<len(catalog) else -1) for t,i in sorted(unique,key=lambda v:v[0])]
        selected = choose(clean)
        if selected:
            key = int.from_bytes(sha256(("temporal-pair/"+user).encode()).digest()[:8],"little")
            for label, row in selected.items():
                grouped[label].append((*row,key))
    del logs
    summary = dict(domain=domain,raw_rows=total,files=[p.name for p in files],
                   in_catalog_users_before_end=pool_size,
                   catalog_intersection=len(mapped),frozen_items=len(mapping),
                   removed_eligible_user_day_item_duplicates=duplicate_count,
                   cohort_sha256=sha(CONFIG/"cohort.json"),study_sha256=sha(CONFIG/"study.json"),windows={})
    for label,rows in grouped.items():
        n = len(rows)
        require(n>0, "No eligible users")
        x = np.zeros((n,P["history"]),dtype=np.int32)
        ts = np.zeros_like(x)
        for j,(hist, item, t, times, length, key) in enumerate(rows):
            x[j,:len(hist)] = np.asarray(hist)+1
            ts[j,:len(hist)] = times
        user_keys = np.asarray([r[5] for r in rows],dtype=np.uint64)
        y = np.asarray([r[1] for r in rows],dtype=np.int32)
        stamps = np.asarray([r[2] for r in rows],dtype=np.int32)
        count = np.asarray([r[4] for r in rows],dtype=np.int32)
        require(np.all(ts.max(axis=1)<stamps), "Noncausal history")
        require(np.all((stamps>=WINDOWS[label][0]) & (stamps<WINDOWS[label][1])), "Temporal boundary")
        require(np.all((x>0).sum(axis=1)==np.minimum(count,P["history"])), "Length mismatch")
        require(len(np.unique(user_keys))==n, "Duplicate requests")
        path = folder/f"{label}.npz"
        store(path,x=x,y=y,history_days=ts//DAY,days=stamps//DAY,total=count,user=user_keys)
        row = dict(start=P["windows"][label][0],end_exclusive=P["windows"][label][1],n=n,
                   mapped=int((y>=0).sum()),oov=int((y<0).sum()),
                   repeated_last20=int(((x==y[:,None]+1).any(axis=1)&(y>=0)).sum()),
                   one_prior=int((count==1).sum()),sha256=sha(path))
        summary["windows"][label]=row
        print(domain,label,row,flush=True)
    write(OUT/domain/"windows.json",summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domains",nargs="+",choices=NAMES)
    for name in parser.parse_args().domains:
        build(name)
