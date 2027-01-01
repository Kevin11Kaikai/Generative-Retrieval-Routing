"""Verify the saved gate decisions and selected experts against development-only requests."""
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from .io import require, sha, digest, load, OUT, NAMES
from . import routing, learn
from .graph import requests, graph_cache
from .predict import prediction, weights, policy_tag, P
from src.evaluation.beauty_hybrid import rank, metrics, fuse


def validate(domain,seed,family):
    tag=policy_tag(family)
    folder=OUT/domain
    gate,policy=learn.restore(domain,seed,family)
    rr=load(folder/"settings"/f"{tag}rrf_{seed}.json")
    rec=load(folder/"settings"/f"{tag}gate_{seed}.json")
    wp,name,fit=weights(domain,seed,family)
    require(name.startswith("tiger" if family=="tiger" else "sas"),"Incorrect expert")
    record=load(folder/"inference"/f"{family}_{seed}_best_tune.json")
    require(sha(wp)==record["checkpoint"],"Expert changed")
    req=requests(domain,"tune")
    graph=graph_cache(domain,"tune",req)["pred"]
    t=prediction(domain,seed,family,"tune",req["x"])
    y=req["y"]
    require(len(y)==rr["n"] and metrics(rank(t,y))==rr["standalone"] and metrics(rank(graph,y))==rr["graph"],
            "Base validation metrics")
    for row in rr["candidates"]:
        ranks=rank(fuse(t,graph,row["weight"],row["offset"]),y)
        require(all(row[k]==v for k,v in metrics(ranks).items()),"RRF grid result")
    with threadpool_limits(limits=3):
        x,g,f=learn.outcomes(domain,seed,"learn",rr["selected"],family)
        require(metrics(g)==rec["labels"]["learn"]["graph"] and metrics(f)==rec["labels"]["learn"]["fusion"],
                "Training labels")
        gain=routing.DCG[f]-routing.DCG[g]
        require((gain>0).sum()==gate["positive"] and (gain<0).sum()==gate["negative"] and
                (gain==0).sum()==gate["unchanged"],"Incremental gain counts")
        require(not {"user","y","target","asin","mapped","tiger"}.intersection(policy["features"]),
                "Features are not pre-call")
        v,a,b=learn.outcomes(domain,seed,"calibrate",rr["selected"],family)
        require(metrics(a)==rec["labels"]["calibrate"]["graph"] and metrics(b)==rec["labels"]["calibrate"]["fusion"],
                "2016 outcomes")
        recalculated=routing.tune_gate(gate,v,a,b)
        require(recalculated==policy,"Calibration could not be reconstructed")
        masks,stats,score=routing.evaluate_gate("calibrate",gate,policy,v,a,b,other=gate)
        np.testing.assert_array_equal(masks["learned_50"],masks["stream"])
        np.testing.assert_array_equal(masks["margin_50"],masks["stream_margin"])
        require(digest(score)==policy["selected"]["priority"],"Changed priorities")
        require(metrics(np.where(masks["stream"],b,a))["NDCG@10"]==policy["selected"]["NDCG@10"],
                "2016 reproduction")
    print("Replayed development",domain,seed,family,policy["selected"]["method"],len(g),len(a),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--domains",nargs="+",choices=NAMES,default=list(NAMES))
    p.add_argument("--seeds",nargs="+",type=int,default=P["seeds"])
    args=p.parse_args()
    for domain in args.domains:
        for seed in args.seeds:
            for expert in ("tiger","sasrec"):
                validate(domain,seed,expert)
