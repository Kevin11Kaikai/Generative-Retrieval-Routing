"""Fit and calibrate only on post-retriever development periods. Keep model files local."""
import argparse
from pathlib import Path
import joblib
from threadpoolctl import threadpool_limits
from src.evaluation.beauty_hybrid import metrics
from . import routing
from .graph import graph_cache, requests
from .io import OUT, CKPT, CONFIG, NAMES, load, require, sha, write
from .predict import prediction, policy_tag, P


def outcomes(domain,seed,part,choice,family):
    require(part in ("learn","calibrate"),"No test labels in routing")
    req = requests(domain,part)
    c = graph_cache(domain,part,req)
    t = prediction(domain,seed,family,part,req["x"])
    graph, fusion = routing.given_ranks(t,c["pred"],req["y"],choice)
    return routing.features(c),graph,fusion


def paths(domain,seed,family="tiger"):
    name=f"{policy_tag(family)}gate_{seed}"
    return CKPT/domain/f"{name}.joblib", OUT/domain/"settings"/f"{name}.json"


def fit_one(domain,seed,family="tiger"):
    from .freeze import LOCK
    require(not LOCK.exists(),"Development is already frozen")
    rf = OUT/domain/"settings"/f"{policy_tag(family)}rrf_{seed}.json"
    choice = load(rf)["selected"]
    x,g,f = outcomes(domain,seed,"learn",choice,family)
    v,a,b = outcomes(domain,seed,"calibrate",choice,family)
    path,summary = paths(domain,seed,family)
    with threadpool_limits(limits=3):
        model = routing.fit(x,g,f,load(OUT/domain/"catalog.json")["items"])
        settings = routing.tune_gate(model,v,a,b)
    temp = path.with_suffix(".tmp")
    joblib.dump(model,temp,compress=3)
    temp.replace(path)
    info = dict(domain=domain,seed=seed,expert=family,policy=settings,rrf=sha(rf),gate_sha256=sha(path),
                labels=dict(learn=dict(graph=metrics(g),fusion=metrics(f)),
                            calibrate=dict(graph=metrics(a),fusion=metrics(b))),
                config=sha(CONFIG/"routing.json"),code=sha(Path(routing.__file__)))
    write(summary,info)
    print("Gate validation",domain,seed,family,settings["selected"],flush=True)


def restore(domain,seed,family="tiger"):
    path,summary = paths(domain,seed,family)
    info = load(summary)
    require(info["expert"]==family and info["rrf"]==sha(OUT/domain/"settings"/f"{policy_tag(family)}rrf_{seed}.json"),
            "Base policy changed")
    require(sha(path)==info["gate_sha256"] and sha(CONFIG/"routing.json")==info["config"]
            and sha(Path(routing.__file__))==info["code"],"Policy artifact or code changed")
    # Only load locally fitted trusted artifacts, never a third-party pickle.
    return joblib.load(path),info["policy"]


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains",nargs="+",default=list(NAMES),choices=NAMES)
    parser.add_argument("--seeds",nargs="+",type=int,default=P["seeds"])
    args=parser.parse_args()
    for domain in args.domains:
        for seed in args.seeds:
            for family in ("tiger","sasrec"):
                fit_one(domain,seed,family)
