"""Guard the expanded inventory when an expert cannot represent every product.

The list operation receives only candidate IDs, catalog size and prior fusion weights.
Post-outcome for the first three categories. Independent before Video Games inference.
"""
import numpy as np
from .io import OUT, CONFIG, ROOT, load, read, write, store, sha, require
from .statistics import MAIN, METRICS, SEEDS, paired, clustered_macro

POLICY=load(CONFIG/"protected.json")
FIRST=("future","late")


def keep_positions(t,g,limit,weight,offset):
    """Weighted RRF among representable candidates, with novel graph slots left intact."""
    require(t.shape==g.shape and t.shape[1]>=10 and (t<limit).all() and t.min()>=0,"Expert mapping")
    # Use the original graph ranks even when an unrepresented item occupies a slot.
    shared=t[:,:,None]==g[:,None,:]
    unit=1./(offset+np.arange(1,g.shape[1]+1))
    left=weight*unit+(1-weight)*(shared@unit)
    right=np.where((g>=limit)|shared.any(axis=1),-np.inf,(1-weight)*unit)
    ordered=np.argsort(-np.column_stack([left,right]),kind="stable")[:,:10]
    known=np.take_along_axis(np.column_stack([t,g]),ordered,axis=1)
    initial=g[:,:10]
    fill=initial<limit
    target_slot=fill.cumsum(axis=1)-1
    adjusted=np.where(fill,np.take_along_axis(known,np.maximum(0,target_slot),axis=1),initial)
    require((adjusted[fill]<limit).all() and np.all(adjusted[~fill]==initial[~fill]),"Changed protected positions")
    return adjusted


def stratified(a,b,proposed):
    """Decompose by the realized target only after candidates and calls have been produced."""
    graph=a["refresh_expanded"] if "refresh_expanded" in a else a["graph"]
    actual=b["expanded_fusion"]
    mask=b["expanded_half"]
    inside=a["mapped"]
    union=a["expanded_known"] if "expanded_known" in a else a["known"]
    require(not np.any(inside&~union),"Catalog order")
    require(np.array_equal(proposed[:,~inside],np.broadcast_to(graph[~inside],proposed[:,~inside].shape)),
            "Changed outcome outside expert catalog")
    require(not np.any((actual[:,~inside]>0)&((graph[~inside]==0)|(actual[:,~inside]<graph[~inside]))),
            "Impossible improvement without an expert ID")
    require(mask.dtype==bool and mask.shape==actual.shape==proposed.shape==(len(SEEDS),len(graph)),"Data alignment")
    require((mask.sum(axis=1)==len(graph)//2).all(),"Different budget")
    return dict(graph=graph,before=actual,after=proposed,active=mask,old=inside,added=union&~inside)


def contribution(o,lookup):
    g=lookup[o["graph"]]
    f=lookup[o["before"]]
    p=lookup[o["after"]]
    call=o["active"]
    x=call*(f-g)
    y=call*(p-g)
    out=dict(original_minus_graph=x,protected_minus_graph=y,protected_minus_original=y-x,
             old_component=x*o["old"],added_component=x*o["added"],
             protected_old=y*o["old"],protected_added=y*o["added"],
             all_protected_minus_graph=p-g)
    np.testing.assert_allclose(out["old_component"]+out["added_component"],x,atol=0)
    return out


def estimate(rows,part,draws=5000):
    outer=part in FIRST
    rng=np.random.default_rng(POLICY["seed"]+(*FIRST,"games").index(part))
    report=dict(draws=draws,part=part,domains={})
    keys=tuple(rows)
    for d in keys:
        rec=rows[d]
        report["domains"][d]={"n":len(rec["graph"]),"old_targets":int(rec["old"].sum()),
                               "added_targets":int(rec["added"].sum())}
    for metric,lookup in METRICS.items():
        effects={k:contribution(x,lookup) for k,x in rows.items()}
        for k,v in effects.items():
            report["domains"][k][metric]={name:paired(x,rng,draws) for name,x in v.items()}
        if outer:
            shared=[rows[d]["cluster"] for d in MAIN]
            report[metric]={name:clustered_macro([effects[d][name] for d in MAIN],shared,rng,draws)
                            for name in effects[MAIN[0]]}
        else:
            report[metric]=report["domains"]["games"][metric]
    return report


def analyze():
    from .io import DATA, NAMES
    from .freeze import verify_lock, LOCK
    from src.evaluation.beauty_hybrid import rank, fuse, valid
    from .graph import graph_features, requests, plain_request
    from .predict import prediction, TEST
    from .rollover import refreshed_graph, path
    from .statistics import load_arrays, P
    verify_lock()
    for part in FIRST:
        a=load_arrays(part)
        accum={}
        manifest={}
        for d in NAMES:
            base=a[d]
            b=read(path(d,part))
            origin=DATA/d
            r=requests(d,part)
            target=read(origin/f"rollover_{part}.npz")
            require(str(target["inputs"])==sha(origin/f"{part}.npz"),"Unpaired targets")
            snap=origin/"refresh.npz"
            require(sha(snap)==load(OUT/d/"refresh_fit.json")["sha256"],"Changed graph")
            g=refreshed_graph(read(snap),"expanded")
            c=graph_features(g,plain_request(r))
            y=target["target"]
            order=np.random.default_rng(P["bootstrap_seed"]+71*NAMES.index(d)+TEST.index(part)).permutation(len(y))
            ids=c["pred"]
            np.testing.assert_array_equal(rank(ids,y)[order],base["refresh_expanded"])
            size=load(OUT/d/"catalog.json")["items"]
            changed=[]
            for j,s in enumerate(SEEDS):
                t=prediction(d,s,"tiger",part,r["x"])
                opt=load(OUT/d/"settings"/f"rrf_{s}.json")["selected"]
                ref=fuse(t,ids,opt["weight"],opt["offset"])
                np.testing.assert_array_equal(rank(ref,y)[order],b["expanded_fusion"][j])
                p=keep_positions(t,ids,size,opt["weight"],opt["offset"])
                valid(p,g[0].shape[1])
                changed.append(rank(p,y)[order])
            pred=np.stack(changed)
            dest=OUT/d/"heldout"/f"protected_{part}.npz"
            store(dest,protected=pred)
            manifest[d]=sha(dest)
            obj=stratified(base,b,pred)
            obj["cluster"]=base["cluster"]
            accum[d]=obj
            print("Guarded",part,d,len(y),flush=True)
        doc=dict(lock=sha(LOCK),protocol=sha(CONFIG/"protected.json"),implementation=sha(ROOT/"src/transfer/protection.py"),
                 files=manifest,estimates=estimate(accum,part))
        write(OUT/f"protected_{part}.json",doc)
        print("Protected",part,doc["estimates"]["NDCG@10"]["protected_minus_graph"],flush=True)


def verify(part,arrays,full):
    from .freeze import LOCK
    from .verify import compare,same
    doc=load(OUT/f"protected_{part}.json")
    require(sha(LOCK)==doc["lock"] and sha(CONFIG/"protected.json")==doc["protocol"] and
            sha(ROOT/"src/transfer/protection.py")==doc["implementation"],"Supplemental protection provenance")
    rows={}
    for d,x in arrays.items():
        p=OUT/d/"heldout"/f"protected_{part}.npz"
        require(doc["files"][d]==sha(p),"Changed protection data")
        b=read(p.parent/f"rollover_{part}.npz")
        o=stratified(x,b,read(p)["protected"])
        o["cluster"]=x["cluster"]
        rows[d]=o
        for m,lookup in METRICS.items():
            for name,raw in contribution(o,lookup).items():
                same(doc["estimates"]["domains"][d][m][name]["delta"],raw.mean())
    if full:
        compare(doc["estimates"],estimate(rows,part))


if __name__=="__main__":
    analyze()
