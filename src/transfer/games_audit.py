"""NumPy-only evidence and paired estimates for the separate Video Games follow-up."""
from datetime import datetime
import argparse
import numpy as np
from .games_fit import D, DEST, F, SEALED
from .io import OUT, CONFIG, ROOT, load, read, sha, require, digest
from .freeze import verify_lock, LOCK
from .statistics import METRICS, SEEDS, paired
from .verify import utility, same, epoch_key, score_key, compare

FAMILIES=("tiger","sasrec")
U,R=METRICS.keys()


def tracked():
    files=[ROOT/"src/transfer"/(name+".py") for name in ("games","games_fit","games_windows","games_audit","verify")]
    files.extend([LOCK,CONFIG/"games.json",ROOT/"src/transfer/protection.py",CONFIG/"protected.json"])
    files+=[DEST/(k+".json") for k in ("catalog","graph","windows","refresh_fit")]
    for d in (DEST,DEST/"plain"):
        files.extend(d/(k+".json") for k in ("rq_history","rq_selected","rqvae","tokenizer"))
    for seed in SEEDS:
        files.extend(DEST/"fits"/f"{n}_{seed}.json" for n in ("tiger","tiger_plain","gru20","gru50","sas20","sas50"))
        for f in FAMILIES:
            pre="" if f=="tiger" else "sas_"
            files.extend([DEST/"settings"/f"{pre}rrf_{seed}.json",DEST/"settings"/f"policy_{f}_{seed}.json",
                          DEST/"inference"/f"{f}_{seed}_best_tune.json"])
    return {f.relative_to(ROOT).as_posix():sha(f) for f in files}


def verify_seal():
    main=verify_lock()
    info=load(SEALED)
    require(datetime.fromisoformat(main["utc"])<datetime.fromisoformat(info["utc"]),"Separate chronology")
    require(info["files"]==tracked(),"Video Games artifacts changed")
    return info


def record(data):
    x=np.atleast_2d(data)
    by={f"{metric}@{k}":utility(x,k,metric=="NDCG").mean(axis=1)
        for metric in ("Recall","NDCG") for k in (5,10)}
    return {k:dict(score=float(v.mean()),seed_sd=float(v.std(ddof=1)) if len(v)>1 else None,
                   per_seed=v.tolist()) for k,v in by.items()}


def summary(arrays,mask):
    return {k:record(v[...,mask]) for k,v in arrays.items() if v.dtype==np.uint8 and k!="quarter"}


def estimate(a,metric,rng,draws):
    table=METRICS[metric]
    g=table[a["graph"]]
    old=table[a["old_graph"]]
    contrasts={}
    for name in ("refit","transferred","full","difficulty","screened","old","old_full",
                 "refit_stream","transferred_stream","old_stream","standalone"):
        ranks=a[name]
        base=old if name.startswith("old") else g
        contrasts[name+"_vs_base"]=paired(table[ranks]-base,rng,draws)
    for x,y in (("refit","transferred"),("refit","difficulty"),("refit","full"),
                ("refit_stream","transferred_stream"),("transferred","difficulty")):
        contrasts[x+"_vs_"+y]=paired(table[a[x]]-table[a[y]],rng,draws)
    for name in ("refit","transferred","old","difficulty","refit_stream","transferred_stream","screened"):
        calls=a["call_"+name]
        delta=table[a["old_full" if name=="old" else "full"]]-(old if name=="old" else g)
        q=calls.mean(axis=1,keepdims=True)
        value=paired((calls-q)*delta,rng,draws)
        value["rate"]=float(q.mean())
        value["expected"]=float(table[a[name]].mean()-value["delta"])
        contrasts[name+"_vs_random"]=value
    return contrasts


def by_day(a,diff,rng,draws):
    buckets=np.column_stack([np.bincount(a["day_group"],weights=diff.mean(axis=0)),np.bincount(a["day_group"])])
    n=len(buckets)
    samples=rng.multinomial(n,np.ones(n)/n,size=draws)@buckets
    return dict(n=n,delta=float(diff.mean()),ci95=np.percentile(samples[:,0]/samples[:,1],[2.5,97.5]).tolist())


def report(key,a,draws=5000):
    rng=np.random.default_rng(F["bootstrap_seed"]+int(key=="final"))
    n=len(a["graph"])
    output={"n":n,"all":summary(a,np.ones(n,bool)),"draws":draws,"pairs":{}}
    if key=="test":
        output.update(strict=summary(a,a["strict"]),n_strict=int(a["strict"].sum()))
        for m,t in METRICS.items():
            output["pairs"][m]={x+"_vs_"+y:paired(t[a[x]]-t[a[y]],rng,draws)
                                  for x,y in (("tiger","plain"),("tiger","sasrec"),("tiger","gru"),
                                              ("fusion","graph"),("fusion","sas_fusion"),("ep75","ep25"),("ep150","ep75"))}
        return output
    groups={"unseen":a["unseen"],"mapped":a["mapped"],"new_item":a["known"]&~a["mapped"]}
    groups.update({f"Q{i}":a["quarter"]==i for i in (1,2,3)})
    output["subsets"]={s:dict(n=int(x.sum())) for s,x in groups.items()}
    for family in FAMILIES:
        b={k.removeprefix(family+"_"):v for k,v in a.items() if k.startswith(family+"_")}
        b.update(graph=a["graph"],old_graph=a["old_graph"])
        output["pairs"][family]={}
        for m,t in METRICS.items():
            e=estimate(b,m,rng,draws)
            diff=t[b["refit"]]-t[b["transferred"]]
            e["day"]=by_day(a,diff,rng,draws)
            output["pairs"][family][m]=e
            for s,mask in groups.items():
                if mask.any():
                    output["subsets"][s][family+"_"+m]=paired(diff[:,mask],rng,draws)
        output[family+"_rates"]={k:float(v.mean()) for k,v in b.items() if k.startswith("call_")}
        output[family+"_flips"]=float((b["call_transferred"]!=b["call_refit"]).mean())
        from .protection import estimate as protected_report, stratified
        inputs={"expanded_fusion":b["full"],"expanded_half":b["call_refit"]}
        output[family+"_protected"]=protected_report({"games":stratified(a,inputs,b["protected"])},"games",draws)
    return output


def validate_policy(a,doc,family):
    b={k.removeprefix(family+"_"):v for k,v in a.items() if k.startswith(family+"_")}
    n=len(a["graph"])
    # Independently reconstruct the pre-shuffle tie variate, including mass points.
    order=np.random.default_rng(F["audit_seed"]+1).permutation(n)
    tie=np.random.default_rng(F["tie_seed"]+list(F["windows"]).index("final")).random(n)[order]
    for key in ("refit","transferred","old","difficulty","refit_stream","transferred_stream","old_stream","screened"):
        mask=b["call_"+key]
        old=key.startswith("old")
        require(mask.shape==(len(SEEDS),n) and mask.dtype==bool,"Bad allocation")
        np.testing.assert_array_equal(b[key],np.where(mask,b["old_full" if old else "full"],
                                                      a["old_graph" if old else "graph"]))
        if key=="screened":
            continue
        scores=b["priority_"+key.removesuffix("_stream")]
        require(np.isfinite(scores).all(),"Invalid priorities")
        for j,seed in enumerate(SEEDS):
            yes=mask[j]
            if key.endswith("_stream"):
                version="expanded" if key.startswith("refit") else "old"
                choice=load(DEST/"settings"/f"policy_{family}_{seed}.json")["snapshots"][version]
                rule=choice["threshold"]
                cut=rule["threshold"]
                np.testing.assert_array_equal(yes,(scores[j]>cut)|((scores[j]==cut)&(tie<rule["probability"])))
                if version=="expanded":
                    np.testing.assert_array_equal(b["call_screened"][j],yes&choice["enable"])
            else:
                require(yes.sum()==n//2 and scores[j,yes].min()>=scores[j,~yes].max(),"Half-budget violation")
                expected=np.zeros(n,bool)
                expected[np.lexsort((tie,-scores[j]))[:n//2]]=True
                np.testing.assert_array_equal(yes,expected)
    for name in ("standalone","old","old_full"):
        require(not b[name][:,~a["mapped"]].any(),"Old out-of-catalog hit")
    require(not b["full"][:,~a["known"]].any(),"Expanded out-of-catalog hit")
    for m,t in METRICS.items():
        pairs=doc["pairs"][family][m]
        delta=t[b["full"]]-t[a["graph"]]
        diff=(b["call_refit"].astype(float)-b["call_transferred"])*delta
        same(diff.mean(axis=1),pairs["refit_vs_transferred"]["seeds"])
        same(diff.mean(),pairs["refit_vs_transferred"]["delta"])
        same(diff.mean(),pairs["day"]["delta"])


def verify_preparation():
    """Check non-outcome evidence both before sealing and in an unpacked artifact."""
    p=load(CONFIG/"study.json")
    meta=load(DEST/"catalog.json")
    n=meta["users"]
    require(meta["category"]==F["source"]["name"] and meta["interactions"]==F["source"]["n"]==
            meta["train"]+3*n and meta["end"]<"2014-08-01","Unexpected training population")
    valid=np.sort(np.random.default_rng(p["checkpoint_users_seed"]).choice(n,p["checkpoint_users"],replace=False))
    tune=np.setdiff1d(np.arange(n),valid)
    graph=load(DEST/"graph.json")
    require(graph["selected"]==max(graph["candidates"],key=score_key) and graph["users"]==len(tune)
            and graph["indices"]==digest(tune) and graph["split"]==meta["splits_sha256"],"Graph validation")
    graph2=load(DEST/"refresh_fit.json")
    require(graph2["graph"]==graph["selected"] and graph2["cutoff_exclusive"]==F["windows"]["fit"][0] and
            graph2["max_train_timestamp"]<1483228800,"Refreshed snapshot mismatch")
    w=load(DEST/"windows.json")
    require(w["expanded_size"]==graph2["union_size"] and w["n_items"]==meta["items"]==graph2["old_size"],
            "Catalog size mismatch")
    previous=graph2["cutoff_exclusive"]
    for name in ("fit","cal","final"):
        start,end=w["windows"][name]["dates"]
        require(previous==start<end and F["windows"][name]==[start,end],"Chronology")
        previous=end
    for seed in SEEDS:
        for prefix,family in (("tiger","tiger"),("tiger_plain","tiger"),("sas20","sasrec"),
                              ("sas50","sasrec"),("gru20","gru"),("gru50","gru")):
            trial=load(DEST/"fits"/f"{prefix}_{seed}.json")
            c=trial["config"]
            src="gru.py" if family=="gru" else "training.py"
            require(c["domain"]==D and c["seed"]==seed and c["family"]==family and
                    c["training_sha256"]==sha(ROOT/"src/transfer"/src),"Fit provenance")
            require(c["validation_index_sha256"]==digest(valid) and c["validation"]==len(valid) and
                    c["split_sha256"]==meta["splits_sha256"] and c["train"]==meta["train"],"Holdout mismatch")
            h=trial["history"]
            require(trial["done"] and [x["epoch"] for x in h]==list(range(1,len(h)+1)) and
                    np.isfinite([x["loss"] for x in h]).all(),"Training trajectory")
            if family=="tiger":
                require(len(h)==p["epochs"] and all(f"e{k}" in trial["weights"] for k in p["save_epochs"]),
                        "Missing fixed checkpoints")
            if family!="gru":
                require(c["protocol"]==sha(CONFIG/"study.json"),"Training protocol")
    return len(tune)


def verify(full=True):
    selected=verify_seal()["selected"]
    tuning_size=verify_preparation()
    meta=load(DEST/"catalog.json")
    w=load(DEST/"windows.json")
    require(w["config"]==sha(CONFIG/"games.json") and w["n_raw"]==F["rating_rows"],"Settings changed")
    require(all(row["dates"]==F["windows"][key] and row["audited"]==512 for key,row in w["windows"].items()),
            "Chronological boundary")
    require(load(DEST/"refresh_fit.json")["max_train_timestamp"]<1483228800,"Graph leakage")
    tokens={}
    for kind,folder in (("plain",DEST/"plain"),("tiger",DEST)):
        t=load(folder/"tokenizer.json")
        require(t["items"]==meta["items"] and t["seed"]==2024,"Token settings")
        best=min((r for r in load(folder/"rq_history.json") if r["epoch"]>=100),
                 key=lambda r:(r["collision_rate"],r["eval_reconstruction"]))
        require(best==t["selection"]==load(folder/"rq_selected.json"),"RQ selection")
        same(best["collision_rate"],1-best["unique_ids"]/meta["items"])
        tokens[kind]=t
    for s in SEEDS:
        for family,trials in (("plain",["tiger_plain"]),("tiger",["tiger"]),("sasrec",["sas20","sas50"]),
                              ("gru",["gru20","gru50"])):
            runs={}
            for k in trials:
                name=f"{k}_{s}"
                obj=load(DEST/"fits"/(name+".json"))
                r=obj["config"]
                require(obj["done"] and r["seed"]==s and r["split_sha256"]==meta["splits_sha256"],"Fit mismatch")
                if family in tokens:
                    require(r["codes_sha256"]==tokens[family]["codes"] and len(obj["history"])==150,"Unpaired codes")
                require(obj["best"]==max((v for v in obj["history"] if "validation" in v),key=epoch_key),
                        "Epoch selection error")
                runs[name]=obj
            winner=max(runs,key=lambda k:epoch_key(runs[k]["best"]))
            row=selected[str(s)][family]
            require(winner==row["run"] and runs[winner]["weights"]["best"]==row["checkpoint"] and
                    runs[winner]["best"]["epoch"]==row["epoch"],"Checkpoint changed")
            file=f"tiger_plain_{s}_test.json" if family=="plain" else f"{family}_{s}_best_test.json"
            pred=load(DEST/"inference"/file)
            require(pred["checkpoint"]==row["checkpoint"],"Prediction mismatched")
            if family=="plain":
                require(pred["n"]==meta["users"] and pred["lock"]==sha(SEALED),"Plain evaluation lineage")
            else:
                parts=["test"] if family=="gru" else ["test","final"]
                require(pred["name"]==winner and pred["parts"]==parts and pred["which"]=="best" and
                        pred["n"]==meta["users"]+(w["windows"]["final"]["n"] if "final" in parts else 0),
                        "Test cohort mismatch")
            if family=="tiger":
                for epoch in load(CONFIG/"study.json")["save_epochs"]:
                    report_path=DEST/"inference"/f"tiger_{s}_e{epoch}_test.json"
                    pred=load(report_path)
                    require(pred["checkpoint"]==runs[winner]["weights"][f"e{epoch}"] and
                            pred["parts"]==["test"] and pred["n"]==meta["users"],"Ablation provenance")
        for f in FAMILIES:
            tag="" if f=="tiger" else "sas_"
            rr=load(DEST/"settings"/f"{tag}rrf_{s}.json")
            info=load(DEST/"settings"/f"policy_{f}_{s}.json")
            dev=load(DEST/"inference"/f"{f}_{s}_best_tune.json")
            require(rr["n"]==tuning_size and dev["parts"]==["tune","fit","cal"] and
                    dev["checkpoint"]==selected[str(s)][f]["checkpoint"] and
                    info["rrf_hash"]==sha(DEST/"settings"/f"{tag}rrf_{s}.json") and
                    set(info["snapshots"])=={"old","expanded"},"Gate lineage")
            require(info["weight"]==rr["selected"]==max(rr["candidates"],key=score_key),"Fusion mismatch")
            for v,p in info["snapshots"].items():
                tr=p["training"]
                require(tr["positive"]+tr["negative"]+tr["unchanged"]==tr["training_rows"],"Gain counts")
                require(p["learner"]==F["method"] and p["calibration"]==w["windows"]["cal"]["n"] and
                        p["calls"]==p["calibration"]//2 and tr["training_rows"]==w["windows"]["fit"]["n"] and
                        p["enable"]==(p["routed"][U]>p["graph"][U]),"Eligibility screen")
    for part in ("test","final"):
        p=DEST/"heldout"/(part+".npz")
        a=read(p)
        doc=load(p.with_suffix(".json"))
        require(sha(p)==doc["sha256"] and doc["lock"]==sha(SEALED),"Changed ranks")
        result=doc["metrics"]
        for k,v in a.items():
            require(v.shape[-1]==result["n"],"Array mismatch")
            if v.dtype==np.uint8 and k!="quarter":
                require(v.max()<=10,"Invalid rank")
        if part=="final":
            last=w["windows"]["final"]
            require(len(a["graph"])==last["n"] and a["mapped"].sum()==last["mapped"] and
                    a["known"].sum()==last["expanded"] and np.all(~a["mapped"]|a["known"]),"Invalid population")
            for f in FAMILIES:
                validate_policy(a,result,f)
        else:
            require(result["n"]==meta["users"] and a["strict"].sum()==meta["users"]-meta["same_day_test"],
                    "Wrong 2014 population")
        if full:
            compare(result,report(part,a))
        print("Games verified",part,result["n"],flush=True)
    print("Games manifest",sha(SEALED),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--quick",action="store_true")
    verify(not parser.parse_args().quick)
