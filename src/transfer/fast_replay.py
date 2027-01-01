"""Post-lock B=1 engineering control. No model selection, fitting or post-2016 input.

Use prepared adjacency rows and direct evaluation of the frozen CPU estimators.
Re-use the exact neural and fusion code from the original validation replay.
"""
import argparse
import gc
import time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import routing, serve
from .io import DATA, NAMES, OUT, digest, load, read, require, sha, store, write
from .freeze import LOCK, verify_lock
from .graph import requests, plain_request, graph_cache, load_graph
from .learn import restore as load_gate
from .predict import restore, Beam, policy_tag
from .serve import SEED, METHODS, COUNT, SAMPLE, WARM, Replay, DenseReplay
from src.evaluation.beauty_hybrid import valid, fuse


class OneGraph:
    """Keep views of CSR rows and one private score vector per worker. No request cache."""
    def __init__(self,graph):
        matrix,support,_,decay=graph
        self.scores=np.zeros(matrix.shape[1],dtype=np.float64)
        self.rows=[(matrix.indices[i:j],matrix.data[i:j].astype(np.float64))
                   for i,j in zip(matrix.indptr,matrix.indptr[1:])]
        self.degrees=np.diff(matrix.indptr)
        self.support=np.log1p(support)
        self.powers=(np.float64(decay)**np.arange(5)).tolist()
        require(matrix.has_canonical_format and matrix.shape[0]==matrix.shape[1],"Expected original graph")

    def top(self,h):
        seq=h["x"][0]
        length=int(np.count_nonzero(seq))
        recent=seq[max(0,length-5):length][::-1]-1
        weights={}
        for item,p in zip(recent.tolist(),self.powers):
            weights[item]=weights.get(item,0.)+p
        scores=self.scores
        scores.fill(0.)
        # Match the increasing source order of the reference sparse matrix product.
        for i,w in sorted(weights.items()):
            ids,edge=self.rows[i]
            scores[ids]+=w*edge
        hit=np.flatnonzero(scores)
        if len(hit)<20:
            hit=np.union1d(hit,np.arange(20))
        ids=hit[np.argsort(-scores[hit],kind="stable")[:20]]
        return ids.astype(np.int32)[None,:],scores[ids],recent,length

    def features(self,h,ids,v,recent,length):
        first=recent[0]
        recent_support=np.zeros(5,dtype=self.support.dtype)
        recent_support[:len(recent)]=self.support[recent]
        top=self.support[ids[0]]
        mass=v.sum()
        weights=v/(mass+1e-10)
        ent=-(weights*np.log(weights+1e-12)).sum()
        s=v[0]+1e-9
        dates=h["history_days"][0,:length]
        same_day=1-((np.diff(dates)>0).sum()+1)/length
        f=[length,recent_support[0],float(recent_support.sum())/len(recent),recent_support.max(),
           self.degrees[first],v[0],v[0]-v[1],(v[0]-v[1])/s,v[9]/s,v[19]/s,mass,
           np.count_nonzero(v),ent,top[0],top[:5].mean(),top[10:].mean(),top.std(),
           (ids[0][:,None]==recent).any(axis=1).sum(),np.log1p(h["total"][0]),
           np.log1p(h["days"][0]-dates[-1]),np.log1p(dates[-1]-dates[0]),same_day]
        return np.asarray(f,dtype=np.float32)


def export_node(nodes,i):
    """Extract numerical thresholds from sklearn 1.9.1. Supply finite features only."""
    row=nodes[i]
    require(not row["is_categorical"],"Unsupported categorical feature")
    if row["is_leaf"]:
        return float(row["value"])
    return (int(row["feature_idx"]),float(row["num_threshold"]),
            export_node(nodes,row["left"]),export_node(nodes,row["right"]))


class OneGate:
    def __init__(self,gate,policy):
        self.name=policy["selected"]["method"]
        self.rule=policy["selected"]["rule"]
        self.item=gate["shrink_item"]
        if self.name=="ridge":
            transform,reg=gate["ridge"].steps
            self.location,self.scale=transform[1].mean_,transform[1].scale_
            self.coef,self.bias=reg[1].coef_,reg[1].intercept_
        elif self.name!="shrink_item":
            require(self.name in {"shallow","tree","blend"},"Unexpected learner")
            reg=gate["shallow" if self.name=="blend" else self.name]
            self.baseline=float(reg._baseline_prediction[0,0])
            self.trees=[export_node(it[0].nodes,0) for it in reg._predictors]

    def predict(self,vector,last):
        if self.name=="shrink_item":
            return self.item[last]
        if self.name=="ridge":
            return ((vector-self.location)/self.scale)@self.coef+self.bias
        features=vector.tolist()
        result=self.baseline
        for tree in self.trees:
            node=tree
            while type(node) is tuple:
                j,threshold,left,right=node
                node=left if features[j]<=threshold else right
            result+=node
        return .5*(result+self.item[last]) if self.name=="blend" else result


def decision(v,tie,rule):
    return v>rule["threshold"] or (v==rule["threshold"] and tie<rule["probability"])


def serve_one(mode,h,tie,g,gate,margin,rrf,expert):
    p,v,recent,length=g.top(h)
    if mode=="learned":
        vector=None if gate.name=="shrink_item" else g.features(h,p,v,recent,length)
        use=decision(gate.predict(vector,recent[0]),tie,gate.rule)
    elif mode=="margin":
        use=decision(v[1]-v[0],tie,margin)
    else:
        use=mode=="fusion"
    if use:
        return fuse(expert(h["x"]),p,rrf["weight"],rrf["offset"])
    return p[:,:10]


def setup(d):
    r=requests(d,"calibrate")
    x=plain_request(r)
    n=len(r["x"])
    ix=np.random.default_rng(SAMPLE).choice(n,COUNT,replace=False)
    g=OneGraph(load_graph(d))
    ties=routing.ties("calibrate",n)
    c=graph_cache(d,"calibrate",r)
    return x,ix,g,ties,c


def smoke(d):
    x,ix,g,ties,c=setup(d)
    # Include longer histories as well as the measured serving sample.
    extra=np.argsort(-x["total"],kind="stable")[:COUNT]
    chosen=np.unique(np.r_[ix,extra])
    vec=[]
    for j in chosen:
        h={k:v[j:j+1] for k,v in x.items()}
        ids,v,recent,n=g.top(h)
        if not np.array_equal(ids[0],c["pred"][j]):
            raise ValueError(f"Graph prediction mismatch at {j}")
        np.testing.assert_allclose(v[0]-v[1],c["margin"][j],rtol=0,atol=1e-13)
        vec.append(g.features(h,ids,v,recent,n))
    features=np.asarray(vec)
    np.testing.assert_array_equal(features,c["features"][chosen])
    reduced={k:v[chosen] if k!="names" else v for k,v in routing.features(c).items()}
    for seed in serve.P["seeds"]:
        for name in ("tiger","sasrec"):
            gate,policy=load_gate(d,seed,name)
            one=OneGate(gate,policy)
            ref=routing.score(gate,reduced,one.name)
            result=np.array([one.predict(v,j) for v,j in zip(features,reduced["last"])])
            np.testing.assert_allclose(result,ref,rtol=0,atol=1e-13)
            np.testing.assert_array_equal(routing.apply_rule(result,ties[chosen],one.rule),
                                          routing.apply_rule(ref,ties[chosen],one.rule))
    print("Matched graphs, features and all six gates",d,len(chosen),flush=True)


def run(d,family):
    tag=policy_tag(family)
    record=OUT/d/f"{tag}serving.json"
    ref=load(record)
    require(ref["lock"]==sha(LOCK) and ref["seed"]==SEED,"Reference mismatch")
    reference=read(record.with_suffix(".npz"))
    x,ix,g,ties,c=setup(d)
    require(digest(ix)==ref["sample_digest"],"Different evaluation sample")
    histories=[{k:v[j:j+1] for k,v in x.items()} for j in ix]
    tie=ties[ix]
    gate,policy=load_gate(d,SEED,family)
    one=OneGate(gate,policy)
    margin=next(z["rule"] for z in policy["grid"] if z["method"]=="margin")
    rrf=load(OUT/d/"settings"/f"{tag}rrf_{SEED}.json")["selected"]
    codes=np.load(DATA/d/"semantic_ids.npy")
    torch.set_float32_matmul_precision("high")
    net=restore(d,SEED,family)
    expert=Replay(Beam(net,codes)) if family=="tiger" else DenseReplay(net)
    args=g,one,margin,rrf,expert
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n=len(METHODS)
    ns=np.zeros((n,n,COUNT),np.uint64)
    calls=np.zeros_like(ns,dtype=bool)
    out=np.empty((COUNT,10),np.int32)
    summaries={}
    for rep in range(n):
        for j in np.roll(np.arange(n),-rep):
            mode=METHODS[j]
            for h,t in zip(histories[:WARM],tie[:WARM]):
                serve_one(mode,h,t,*args)
            torch.cuda.synchronize()
            for i,(h,t) in enumerate(zip(histories,tie)):
                before=expert.calls
                start=time.perf_counter_ns()
                ids=serve_one(mode,h,t,*args)
                dt=time.perf_counter_ns()-start
                ns[j,rep,i]=dt
                out[i]=ids[0]
                require(expert.calls-before in (0,1),"Repeated network call")
                calls[j,rep,i]=expert.calls>before
            np.testing.assert_array_equal(calls[j,rep],reference["calls"][j,rep])
            valid(out,len(codes))
            digest_out=digest(out)
            require(ref["output_digests"][mode]==digest_out,"Output mismatch against B=1")
            summaries[mode]=digest_out
    timing=dict(ns=ns,calls=calls)
    p=OUT/d/f"{tag}fast_serving.npz"
    store(p,**timing)
    result=dict(domain=d,expert=family,algorithm=one.name,post_lock=True,split="calibrate",batch=1,
                warmup_per_mode_per_pass=WARM,n=COUNT,passes=n,order=list(METHODS),
                torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),lock=sha(LOCK),
                source=sha(Path(__file__)),reference=sha(record),sha256=sha(p),sample_digest=digest(ix),
                output_digests=summaries,timings=serve.summarize(timing),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                note="B=1 validation profiling after primary analysis. Reuses original neural, policy and fusion choices. No cached query results.")
    write(p.with_suffix(".json"),result)
    print("Matched replay",d,family,[(k,round(y["mean_ms"],4),round(y["p95_ms"],4))
                                    for k,y in result["timings"].items()],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--domains",nargs="+",choices=NAMES,default=list(NAMES))
    args=parser.parse_args()
    verify_lock()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for domain in args.domains:
            if args.check:
                smoke(domain)
            else:
                for family in ("tiger","sasrec"):
                    run(domain,family)
                    gc.collect()
                    torch.cuda.empty_cache()
