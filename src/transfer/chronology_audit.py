"""Independent date-sorted CSV replay on a deterministic subset of temporal requests.

This program verifies event construction only. No prediction, recommendation outcomes, or
learned parameters enter the audit. It is safe to run before selection is sealed.
"""
from collections import defaultdict
import csv
from hashlib import sha256
import numpy as np
from .io import CONFIG, OUT, DATA, NAMES, SOURCES, raw, read, load, require, write, sha

P=load(CONFIG/"study.json")
SAMPLE=512


def check(domain):
    catalog=load(DATA/domain/"catalog.json")["asins"]
    lookup=dict(zip(catalog,range(len(catalog))))
    keys=set()
    samples={}
    for part in P["windows"]:
        req=read(DATA/domain/f"{part}.npz")
        rng=np.random.default_rng(981+list(P["windows"]).index(part))
        ix=rng.choice(len(req["y"]),SAMPLE,replace=False)
        samples[part]={k:v[ix] for k,v in req.items()}
        keys.update(map(int,req["user"][ix]))
    events=defaultdict(list)
    # Compute user keys independently of choose() and rebuild time as integer UTC days.
    for file in SOURCES["sources"][domain]["rating_files"]:
        with raw(file).open(encoding="utf-8",newline="") as stream:
            for asin,user,_,t in csv.reader(stream):
                uid=int.from_bytes(sha256(("temporal-pair/"+user).encode()).digest()[:8],"little")
                if uid in keys:
                    events[uid].append((int(t)//86400,asin))
    require(len(events)==len(keys),"Sampled users not recovered")
    for user in events:
        events[user]=sorted(dict.fromkeys(events[user]),key=lambda x:x[0])
    for part,group in samples.items():
        lo,hi=[int(np.datetime64(x,"D").astype(np.int64)) for x in P["windows"][part]]
        for i,uid in enumerate(group["user"]):
            records=events[int(uid)]
            known=[(day,lookup[x]) for day,x in records if x in lookup]
            earliest=min(day for day,x in known)
            today,target=next((day,x) for day,x in records if lo<=day<hi and day>earliest)
            earlier=[(day,item) for day,item in known if day<today]
            prefix=earlier[-P["history"]:]
            require(today==group["days"][i] and len(earlier)==group["total"][i],"Wrong date or prior count")
            require(lookup.get(target,-1)==group["y"][i],"Wrong target")
            size=len(prefix)
            np.testing.assert_array_equal([item+1 for day,item in prefix],group["x"][i,:size])
            np.testing.assert_array_equal([day for day,item in prefix],group["history_days"][i,:size])
            require(not group["x"][i,size:].any() and not group["history_days"][i,size:].any(),"Bad padding")
    result=dict(domain=domain,windows=list(samples),rows_per_window=SAMPLE,
                checked=SAMPLE*len(samples),unique_reviewers=len(keys),source=sha(CONFIG/"sources.json"),
                passed=True)
    write(OUT/domain/"chronology_audit.json",result)
    print("Rebuilt temporal rows",result,flush=True)


if __name__=="__main__":
    for domain in NAMES:
        check(domain)
