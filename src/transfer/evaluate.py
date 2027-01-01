"""Evaluate frozen per-domain experiments and retain only shuffled paired ranks and decisions."""
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from src.evaluation.beauty_hybrid import rank, fuse, metrics, valid
from .graph import KEYS, cache, requests, graph_cache, load_graph
from .io import DATA, OUT, NAMES, load, require, store, read, write, sha
from .predict import TEST, P, prediction
from .freeze import LOCK, verify_lock
from .learn import restore
from .routing import features, evaluate_gate, ties, score as gain_score, at_budget, apply_rule, summarize_policy
from .sensitivity import opaque_calendar, allocation
from .online import replay


def interleave(t,g):
    """Alternate T and G starting with TIGER, deleting repeats, independent of labels."""
    out=np.empty((len(t),10),dtype=np.int32)
    blocks=np.stack([t,g],axis=2).reshape(len(t),-1)
    for i,row in enumerate(blocks):
        out[i]=list(dict.fromkeys(row))[:10]
    return out


def base_ranks(domain,part,seed,r,c):
    t, sas, gru = [prediction(domain,seed,name,part,r["x"]) for name in ("tiger","sasrec","gru")]
    graph=c["pred"]
    y=r["y"]
    choice=load(OUT/domain/"settings"/f"rrf_{seed}.json")["selected"]
    dense=load(OUT/domain/"settings"/f"sas_rrf_{seed}.json")["selected"]
    n_items=load(OUT/domain/"catalog.json")["items"]
    pred=dict(tiger=t,sasrec=sas,gru=gru,
              sas_fusion=fuse(sas,graph,dense["weight"],dense["offset"]),
              fusion=fuse(t,graph,choice["weight"],choice["offset"]),
              equal=fuse(t,graph,.5,10),
              interleave=interleave(t,graph))
    if part=="test":
        for ep in P["save_epochs"]:
            pred[f"ep{ep}"]=prediction(domain,seed,"tiger",part,r["x"],f"e{ep}")
    results={}
    for method,p in pred.items():
        valid(p,n_items)
        results[method]=rank(p,y)
    return results


def subgroups(part, arrays):
    if part=="test":
        return {"all":np.ones(len(arrays["graph"]),bool), "strict":arrays["strict"],"tied":~arrays["strict"]}
    return {"all":np.ones(len(arrays["graph"]),bool), "mapped":arrays["mapped"],
            "no_seen":~arrays["repeated"], "returning":arrays["returning"],"new":~arrays["returning"],
            "short":arrays["single"],"long":~arrays["single"],
            "unseen_gate":arrays["unseen_gate"]}


def paired_ids(part):
    """Build a temporary common row index for shared-reviewer inference, then discard identifiers."""
    shared={}
    for domain in NAMES:
        r=requests(domain,part)
        if part=="test":
            continue
        shared[domain]=r["user"]
    if part=="test":
        return {}
    users=np.unique(np.concatenate(list(shared.values())))
    permutation=np.random.default_rng(P["bootstrap_seed"]+TEST.index(part)).permutation(len(users))
    return {domain:permutation[np.searchsorted(users,ids)].astype(np.int32) for domain,ids in shared.items()}


def evaluate(domain,part,pair_index):
    verify_lock()
    if not (DATA/domain/f"graph_{part}.npz").exists():
        cache(domain,part,all_graphs=part=="test")
    r=requests(domain,part)
    c=graph_cache(domain,part,r)
    y=r["y"]
    graph=rank(c["pred"],y)
    pop=load_graph(domain)[2]
    ranks={"graph":graph,"popular":rank(np.broadcast_to(pop,(len(y),len(pop))),y)}
    flags={}
    if part=="test":
        flags["strict"]=r["strict"]
        ranks.update({k:c[k] for k in KEYS})
    else:
        rr=read(DATA/domain/f"refresh_{part}.npz")
        for k,v in rr.items():
            if v.dtype.kind=="b":
                flags[k]=v
            else:
                ranks["refresh_"+k]=v
        flags.update(mapped=y>=0, repeated=(r["x"]==y[:,None]+1).any(axis=1)&(y>=0),single=r["total"]==1)
        prior=np.concatenate([read(DATA/domain/f"{k}.npz")["user"] for k in ("learn","calibrate")])
        flags["returning"]=np.isin(r["user"],prior)
        all_prior=np.concatenate([read(DATA/d/f"{k}.npz")["user"]
                                  for d in NAMES for k in ("learn","calibrate")])
        flags["unseen_gate"]=~np.isin(r["user"],all_prior)
        require(not (flags["unseen_gate"]&flags["returning"]).any(),"Reviewers not isolated")
        require(np.all(~flags["mapped"] | flags["expanded_known"]),"Expanded universe")
        require(np.all((graph==0)|flags["mapped"]),"OOV graph hit")
        require(np.all((ranks["refresh_fixed"]==0)|flags["mapped"]),"OOV with old catalog")
        require(np.all((ranks["refresh_expanded"]==0)|flags["expanded_known"]),"Expanded OOV hit")
    calendar={} if part=="test" else opaque_calendar(r["days"],P["router_seed"]+TEST.index(part))
    if part!="test" and domain in ("toys","sports"):
        first,stop=map(lambda day:int(np.datetime64(day,"D").astype(int)),P["windows"][part])
        np.testing.assert_array_equal(np.unique(r["days"]),np.arange(first,stop))
    seeded={}
    actions={}
    gate_info={}
    priorities=[]
    sas_priorities=[]
    for seed in P["seeds"]:
        result=base_ranks(domain,part,seed,r,c)
        if part!="test":
            require(all(np.all(a[~flags["mapped"]]==0) for a in result.values()),"Unknown item hit")
            model,choice=restore(domain,seed)
            other={"toys":"sports","sports":"toys","beauty":"toys"}[domain]
            source=restore(other,seed)[0]
            with threadpool_limits(limits=3):
                masks,checks,score=evaluate_gate(part,model,choice,features(c),graph,result["fusion"],source)
            gate_info[str(seed)]=checks
            sas_model,sas_choice=restore(domain,seed,"sasrec")
            with threadpool_limits(limits=3):
                sas_score=gain_score(sas_model,features(c),sas_choice["selected"]["method"])
            sas_priorities.append(sas_score)
            tie=ties(part,len(y))
            masks["sas_learned_50"],_=at_budget(sas_score,tie,P["main_budget"])
            masks["sas_stream"]=apply_rule(sas_score,tie,sas_choice["selected"]["rule"])
            for key in ("sas_learned_50","sas_stream"):
                result[key]=np.where(masks[key],result["sas_fusion"],graph)
                checks[key]=summarize_policy(graph,result["sas_fusion"],masks[key])
            masks.update(allocation(score,ties(part,len(y)),masks["stream"],calendar))
            result["local_shallow_50"]=np.where(masks["candidate_shallow"],result["fusion"],graph)
            masks["local_shallow_50"]=masks["candidate_shallow"]
            for key,mask in masks.items():
                actions.setdefault("call_"+key,[]).append(mask)
            priorities.append(score)
            for key in ("learned_50","stream","stream_margin","margin_50","difficulty_50","static_50","transfer_50",
                        "daily","positive"):
                result[key]=np.where(masks[key],result["fusion"],graph)
        for key,row in result.items():
            seeded.setdefault(key,[]).append(row)
    ranks.update({key:np.stack(v) for key,v in seeded.items()})
    all_arrays={**flags,**ranks}
    groups=subgroups(part,all_arrays)
    summaries={}
    for group,mask in groups.items():
        if not mask.any():
            continue
        block={}
        for name,row in ranks.items():
            v=np.atleast_2d(row)[:,mask]
            measured=[metrics(a) for a in v]
            block[name]=dict(per_seed=measured,mean={k:float(np.mean([a[k] for a in measured])) for k in measured[0]},
                             sd={k:float(np.std([a[k] for a in measured],ddof=1)) if len(v)>1 else None
                                 for k in measured[0]},hits=[int((a>0).sum()) for a in v])
        summaries[group]=dict(n=int(mask.sum()),metrics=block)
    all_arrays.update({k:np.stack(v) for k,v in actions.items()})
    if part!="test":
        if domain in ("toys","sports"):
            original={"pair":all_arrays["call_stream"],"pair_margin":all_arrays["call_stream_margin"]}
            extra=replay(r["days"],original,NAMES.index(domain),TEST.index(part))
            all_arrays.update(extra)
        all_arrays.update(calendar)
        all_arrays["cluster"]=pair_index[domain]
        all_arrays["priority"]=np.stack(priorities)
        all_arrays["sas_priority"]=np.stack(sas_priorities)
        all_arrays["graph_margin"]=c["margin"]
    order=np.random.default_rng(P["bootstrap_seed"]+71*NAMES.index(domain)+TEST.index(part)).permutation(len(y))
    compact=OUT/domain/"heldout"/f"{part}.npz"
    store(compact,**{k:v[...,order] for k,v in all_arrays.items()})
    detail=dict(domain=domain,part=part,n=len(y),seeds=P["seeds"],lock=sha(LOCK),ranks=sha(compact),
                counts={k:int(v.sum()) for k,v in flags.items()},groups=summaries,gate=gate_info)
    write(compact.with_suffix(".json"),detail)
    print("Evaluated",domain,part,len(y),{k:round(q["mean"]["NDCG@10"],6) for k,q in
          summaries["all"]["metrics"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--parts",nargs="+",choices=TEST,default=TEST)
    args=parser.parse_args()
    verify_lock()
    for part in args.parts:
        ids=paired_ids(part)
        for name in NAMES:
            evaluate(name,part,ids)
