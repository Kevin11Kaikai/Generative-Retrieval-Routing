"""Transport the original TIGER router to two pre-2017 graph snapshots.

Generate from frozen models once. The verification path requires NumPy only.
"""
import argparse
import numpy as np
from .io import CONFIG, OUT, DATA, NAMES, load, read, require, write, store, sha
from .freeze import verify_lock, LOCK
from .statistics import load_arrays, clustered_macro, paired, METRICS, MAIN, P, SEEDS

VERSIONS=("fixed","expanded")
PARTS=("future","late")


def path(d,part):
    return OUT/d/"heldout"/f"rollover_{part}.npz"


def refreshed_graph(raw,option):
    from scipy.sparse import csr_matrix
    n=int(raw["n"])
    limit=n if option=="fixed" else len(raw["items"])
    adj=csr_matrix((raw[option+"_data"],raw[option+"_idx"],raw[option+"_ptr"]),shape=(n,limit))
    return adj,raw["support"][:limit],None,float(raw["decay"])


def infer(domain,part,original):
    from threadpoolctl import threadpool_limits
    from src.evaluation.beauty_hybrid import rank, fuse, valid
    from .graph import graph_features, plain_request, requests
    from .predict import prediction, TEST
    from .learn import restore
    from . import routing
    verify_lock()
    r=requests(domain,part)
    y=read(DATA/domain/f"rollover_{part}.npz")
    require(str(y["inputs"])==sha(DATA/domain/f"{part}.npz"),"Changed request index")
    src=DATA/domain/"refresh.npz"
    require(load(OUT/domain/"refresh_fit.json")["sha256"]==sha(src),"Changed graph")
    raw=read(src)
    order=np.random.default_rng(P["bootstrap_seed"]+71*NAMES.index(domain)+TEST.index(part)).permutation(len(r["y"]))
    tie=routing.ties(part,len(r["y"]))
    cache={}
    for option in VERSIONS:
        graph=refreshed_graph(raw,option)
        c=graph_features(graph,plain_request(r))
        np.testing.assert_array_equal(rank(c["pred"],y["target"])[order],original["refresh_"+option])
        rows={"fusion":[],"stream":[],"half":[]}
        for seed in SEEDS:
            model,policy=restore(domain,seed,"tiger")
            rr=load(OUT/domain/"settings"/f"rrf_{seed}.json")["selected"]
            chosen=policy["selected"]
            with threadpool_limits(limits=3):
                priority=routing.score(model,routing.features(c),chosen["method"])
                stream=routing.apply_rule(priority,tie,chosen["rule"])
                half,_=routing.at_budget(priority,tie,P["main_budget"])
            t=prediction(domain,seed,"tiger",part,r["x"])
            joined=fuse(t,c["pred"],rr["weight"],rr["offset"])
            valid(joined,graph[0].shape[1])
            rows["fusion"].append(rank(joined,y["target"])[order])
            rows["stream"].append(stream[order])
            rows["half"].append(half[order])
        cache.update({option+"_"+k:np.stack(v) for k,v in rows.items()})
    store(path(domain,part),**cache)
    print("Rollover",domain,part,len(tie),flush=True)


def changes(base,current,version,allocation,lookup):
    g=lookup[base["refresh_"+version]]
    f=lookup[current[version+"_fusion"]]
    active=current[version+"_"+allocation]
    n=len(g)
    require(active.shape==f.shape==(len(SEEDS),n) and active.dtype==bool,"Policy dimensions")
    mapped=base["mapped"] if version=="fixed" else base["expanded_known"]
    require(not f[:,~mapped].any(),"Unknown target")
    if allocation=="half":
        require((active.sum(axis=1)==n//2).all(),"Half quota")
    old=base["call_stream" if allocation=="stream" else "call_learned_50"]
    d=f-g
    q=active.mean(axis=1,keepdims=True)
    v=g+active*d
    scores=dict(n=n,graph=float(g.mean()),full=float(f.mean()),gated=float(v.mean()),
                expected=float((g+q*d).mean()),rate=float(q.mean()),rate_by_seed=q[:,0].tolist(),
                flipped=float((old!=active).mean()),old_rate=float(old.mean()))
    return scores,(active-q)*d,active*d


def summarize(part,arrays,advanced,draws):
    rng=np.random.default_rng(P["bootstrap_seed"]+419+PARTS.index(part))
    out={}
    for v in VERSIONS:
        out[v]={}
        for method in ("half","stream"):
            out[v][method]={}
            for metric,lookup in METRICS.items():
                all_rows={}
                delta,net={},{}
                for d,base in arrays.items():
                    a,b,c=changes(base,advanced[d],v,method,lookup)
                    delta[d],net[d]=b,c
                    a.update(vs_random=paired(b,rng,draws),vs_graph=paired(c,rng,draws))
                    all_rows[d]=a
                groups=[arrays[k]["cluster"] for k in MAIN]
                macro={key:float(np.mean([all_rows[k][key] for k in MAIN])) for key in
                       ("graph","full","gated","expected","rate","flipped","old_rate")}
                macro["vs_random"]=clustered_macro([delta[d] for d in MAIN],groups,rng,draws)
                macro["vs_graph"]=clustered_macro([net[d] for d in MAIN],groups,rng,draws)
                all_rows["macro"]=macro
                for row in all_rows.values():
                    np.testing.assert_allclose(row["gated"]-row["expected"],row["vs_random"]["delta"],atol=1e-12)
                    np.testing.assert_allclose(row["gated"]-row["graph"],row["vs_graph"]["delta"],atol=1e-12)
                out[v][method][metric]=all_rows
    return out


def verify(part,original,full):
    from .verify import compare, same
    doc=load(OUT/f"rollover_{part}.json")
    require(doc["lock"]==sha(LOCK) and doc["draws"]==P["bootstrap_draws"],"Graph refresh lock")
    advanced={}
    for d in NAMES:
        require(sha(path(d,part))==doc["evidence"][d],"Graph refresh evidence")
        a=read(path(d,part))
        advanced[d]=a
        for v in VERSIONS:
            for method in ("half","stream"):
                for metric,table in METRICS.items():
                    actual,delta,net=changes(original[d],a,v,method,table)
                    row=doc["results"][v][method][metric][d]
                    for k,y in actual.items():
                        same(row[k],y)
                    same(row["vs_graph"]["delta"],net.mean())
                    same(row["vs_random"]["delta"],delta.mean())
    for v in VERSIONS:
        for method in ("half","stream"):
            for metric in METRICS:
                a=doc["results"][v][method][metric]
                for k in ("graph","full","gated","expected","rate","flipped","old_rate"):
                    same(a["macro"][k],np.mean([a[d][k] for d in MAIN]))
    if full:
        compare(doc["results"],summarize(part,original,advanced,P["bootstrap_draws"]))


def main():
    verify_lock()
    for part in PARTS:
        arrays=load_arrays(part)
        for domain in NAMES:
            infer(domain,part,arrays[domain])
        advanced={d:read(path(d,part)) for d in NAMES}
        info=dict(part=part,lock=sha(LOCK),evidence={d:sha(path(d,part)) for d in NAMES},
                  draws=P["bootstrap_draws"],results=summarize(part,arrays,advanced,P["bootstrap_draws"]))
        write(OUT/f"rollover_{part}.json",info)
        verify(part,arrays,False)
        print(part,"rollover verified",flush=True)


if __name__=="__main__":
    main()
