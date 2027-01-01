"""Fourth-domain independent follow-up. Never alter the original selection manifest."""
import argparse
from datetime import datetime,timezone
import gc
from pathlib import Path
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.evaluation.beauty_hybrid import rank, metrics, fuse, valid
from .io import OUT, ROOT, CKPT, CONFIG, load, read, store, sha, write, require, digest
from .games_fit import D, BASE, DEST, SEALED, F, setup
from . import graph, predict, routing, rollover, training
from .statistics import SEEDS, METRICS
from .sensitivity import opaque_calendar

FAMILIES=("tiger","sasrec")
VERSIONS=("old","expanded")


def sample(part):
    return graph.requests(D,part)


def tie(part,n):
    return np.random.default_rng(F["tie_seed"]+list(F["windows"]).index(part)).random(n)


def graph_info(part):
    require(part!="final" or SEALED.exists(),"Unsealed evaluation")
    r=sample(part)
    src=BASE/"refresh.npz"
    require(sha(src)==load(DEST/"refresh_fit.json")["sha256"],"Changed graph")
    gs=dict(old=graph.load_graph(D),expanded=rollover.refreshed_graph(read(src),"expanded"))
    return {k:graph.graph_features(g,graph.plain_request(r)) for k,g in gs.items()}


def joined(g,t,rr,y):
    f=fuse(t,g,rr["weight"],rr["offset"])
    valid(f,load(DEST/"windows.json")["expanded_size"])
    return rank(g,y),rank(f,y)


def saved_gate(family,seed,version):
    return CKPT/D/f"policy_{family}_{seed}_{version}.joblib"


def policy_path(family,seed):
    return DEST/"settings"/f"policy_{family}_{seed}.json"


def fit_policy(family,seed,samples,features):
    tag=predict.policy_tag(family)
    p=DEST/"settings"/f"{tag}rrf_{seed}.json"
    rr=load(p)["selected"]
    output={}
    for version in VERSIONS:
        blocks={}
        for k,r in samples.items():
            c=features[k][version]
            t=predict.prediction(D,seed,family,k,r["x"])
            g,f=joined(c["pred"],t,rr,r["expanded"])
            blocks[k]=(routing.features(c),g,f)
        c,g,f=blocks["fit"]
        model=routing.fit(c,g,f,load(DEST/"catalog.json")["items"])
        model_file=saved_gate(family,seed,version)
        joblib.dump(model,model_file,compress=3)
        a,b,u=blocks["cal"]
        v=routing.score(model,a,F["method"])
        mask,rule=routing.at_budget(v,tie("cal",len(b)),.5)
        base=metrics(b)
        chosen=metrics(np.where(mask,u,b))
        output[version]=dict(learner=F["method"],threshold=rule,graph=base,full=metrics(u),routed=chosen,
                             enable=bool(chosen["NDCG@10"]>base["NDCG@10"]),calls=int(mask.sum()),
                             calibration=len(b),values=digest(v),model_sha256=sha(model_file),
                             training={key:model[key] for key in ("training_rows","positive","negative","unchanged","global_gain")})
        print("Games validation",family,seed,version,round(chosen["NDCG@10"]-base["NDCG@10"],7),
              "allow",output[version]["enable"],flush=True)
    write(policy_path(family,seed),dict(expert=family,seed=seed,weight=rr,rrf_hash=sha(p),snapshots=output))


def develop():
    require(not SEALED.exists(),"Settings already sealed")
    for s in SEEDS:
        for family in FAMILIES:
            predict.predict_many(D,s,family,("tune","fit","cal"))
            predict.tune_fusion(D,s,family)
    samples={k:sample(k) for k in ("fit","cal")}
    features={k:graph_info(k) for k in ("fit","cal")}
    with threadpool_limits(limits=3):
        for seed in SEEDS:
            for family in FAMILIES:
                fit_policy(family,seed,samples,features)


def plain_fit(s):
    run=f"tiger_plain_{s}"
    r=load(DEST/"fits"/(run+".json"))
    require(r["done"] and r["config"]["codes_sha256"]==load(DEST/"plain/tokenizer.json")["codes"],
            "No matching original-text training")
    require(r["best"]==max((a for a in r["history"] if "validation" in a),key=training.score_key),
            "Unexpected plain checkpoint")
    p=CKPT/D/run/"best.pt"
    require(r["weights"]["best"]==sha(p),"Plain ablation weights")
    return p,r


def seal():
    from .games_audit import tracked,verify_seal,verify_preparation
    if SEALED.exists():
        verify_seal()
        return
    require(not (DEST/"heldout").exists(),"Prior held-out file")
    require(not any((BASE/"pred").glob("*_test.npz")) and not any((BASE/"pred").glob("*_final.npz")),
            "Prior test predictions")
    require(not (BASE/"graph_test.npz").exists(),"Existing graph test cache")
    verify_preparation()
    require(load(DEST/"refresh_fit.json")["max_train_timestamp"]<1483228800,"Late graph")
    validate=sample("cal")
    c=graph_info("cal")
    data=load(DEST/"catalog.json")
    n=data["users"]
    np.testing.assert_array_equal(np.sort(np.r_[training.checkpoint_subset(n),graph.subset(n)]),np.arange(n))
    choices={}
    with threadpool_limits(limits=3):
        for seed in SEEDS:
            row={}
            for family in ("tiger","sasrec","gru"):
                file,run,r=predict.weights(D,seed,family)
                row[family]=dict(run=run,epoch=r["best"]["epoch"],checkpoint=sha(file))
            _,f=plain_fit(seed)
            row["plain"]=dict(run=f"tiger_plain_{seed}",epoch=f["best"]["epoch"],checkpoint=f["weights"]["best"])
            for e in training.P["save_epochs"]:
                predict.weights(D,seed,"tiger",f"e{e}")
            for family in FAMILIES:
                tag=predict.policy_tag(family)
                policy=load(policy_path(family,seed))
                rrpath=DEST/"settings"/f"{tag}rrf_{seed}.json"
                require(sha(rrpath)==policy["rrf_hash"] and load(rrpath)["selected"]==policy["weight"],"Changed RRF")
                meta=load(DEST/"inference"/f"{family}_{seed}_best_tune.json")
                for part,out in meta["outputs"].items():
                    require(sha(predict.prediction_path(D,seed,family,part))==out,"Development predictions changed")
                t=predict.prediction(D,seed,family,"cal",validate["x"])
                for version in VERSIONS:
                    p=policy["snapshots"][version]
                    src=saved_gate(family,seed,version)
                    require(sha(src)==p["model_sha256"],"Gate changed")
                    m=joblib.load(src)
                    scores=routing.score(m,routing.features(c[version]),F["method"])
                    require(digest(scores)==p["values"],"Priorities changed")
                    use,rule=routing.at_budget(scores,tie("cal",len(scores)),.5)
                    require(rule==p["threshold"] and p["calls"]==use.sum(),"Changed threshold")
                    g,b=joined(c[version]["pred"],t,policy["weight"],validate["expanded"])
                    require(metrics(np.where(use,b,g))==p["routed"] and p["graph"]==metrics(g),"Gate labels")
            choices[str(seed)]=row
    doc={"utc":datetime.now(timezone.utc).isoformat(),"files":tracked(),"selected":choices,
         "purpose":"Independent fourth-domain post-study test. Cohort counts and calibration observed, no test predictions."}
    write(SEALED,doc)
    verify_seal()
    print("Games frozen",sha(SEALED),doc["utc"])


def plain_prediction(seed,x):
    p,fit=plain_fit(seed)
    codes=np.load(BASE/"plain/semantic_ids.npy")
    require(digest(codes)==fit["config"]["codes_sha256"],"Token mismatch")
    net=training.tiger_model(codes)
    net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
    unique,inv=np.unique(x,axis=0,return_inverse=True)
    pred=predict.Beam(net.eval(),codes).predict(unique)[inv]
    valid(pred,len(codes))
    write(DEST/"inference"/f"tiger_plain_{seed}_test.json",
          dict(prediction_sha256=digest(pred),input_sha256=digest(x),checkpoint=sha(p),n=len(x),lock=sha(SEALED)))
    return pred


def leave():
    if not (BASE/"graph_test.npz").exists():
        graph.cache(D,"test",all_graphs=True)
    from .evaluate import base_ranks
    r=sample("test")
    c=graph.graph_cache(D,"test",r)
    a={"strict":r["strict"],"graph":rank(c["pred"],r["y"]),**{k:c[k] for k in graph.KEYS}}
    pop=graph.load_graph(D)[2]
    a["popular"]=rank(np.broadcast_to(pop,(len(r["y"]),len(pop))),r["y"])
    neural=[]
    for seed in SEEDS:
        b=base_ranks(D,"test",seed,r,c)
        b["plain"]=rank(plain_prediction(seed,r["x"]),r["y"])
        neural.append(b)
        gc.collect()
        torch.cuda.empty_cache()
        print("Games 2014 evaluated",seed,flush=True)
    a.update({k:np.stack([v[k] for v in neural]) for k in neural[0]})
    return a


def test_policy(family,seed,c,r):
    from .protection import keep_positions
    setting=load(policy_path(family,seed))
    opts=setting["snapshots"]
    t=predict.prediction(D,seed,family,"final",r["x"])
    y=r["expanded"]
    u=tie("final",len(y))
    both={}
    for version in VERSIONS:
        features=routing.features(c[version])
        src=saved_gate(family,seed,version)
        require(sha(src)==opts[version]["model_sha256"],"Serving model changed")
        gate=joblib.load(src)
        g,f=joined(c[version]["pred"],t,setting["weight"],y)
        both[version]=dict(g=g,f=f,gate=gate,features=features)
    a={"standalone":rank(t,y),"full":both["expanded"]["f"],"old_full":both["old"]["f"]}
    option=setting["weight"]
    fixed=keep_positions(t,c["expanded"]["pred"],load(DEST/"catalog.json")["items"],
                         option["weight"],option["offset"])
    valid(fixed,load(DEST/"windows.json")["expanded_size"])
    a["protected"]=rank(fixed,y)
    for key,model_source,feature_source in (("transferred","old","expanded"),("refit","expanded","expanded"),
                                            ("old","old","old"),("difficulty","expanded","expanded")):
        b=both[feature_source]
        m=both[model_source]["gate"]
        score=routing.score(m,b["features"],"difficulty" if key=="difficulty" else F["method"])
        use,_=routing.at_budget(score,u,.5)
        a["call_"+key]=use
        a["priority_"+key]=score
        a[key]=np.where(use,b["f"],b["g"])
        if key=="difficulty":
            continue
        streaming=routing.apply_rule(score,u,opts[model_source]["threshold"])
        a["call_"+key+"_stream"]=streaming
        a[key+"_stream"]=np.where(streaming,b["f"],b["g"])
        if key=="refit":
            safe=streaming & opts["expanded"]["enable"]
            a["call_screened"]=safe
            a["screened"]=np.where(safe,b["f"],b["g"])
    return a


def future():
    r=sample("final")
    c=graph_info("final")
    earlier=np.concatenate([sample(k)["user"] for k in ("fit","cal")])
    a={"graph":rank(c["expanded"]["pred"],r["expanded"]),"old_graph":rank(c["old"]["pred"],r["expanded"]),
       "mapped":r["y"]>=0,"known":r["expanded"]>=0,"unseen":~np.isin(r["user"],earlier),
       **opaque_calendar(r["days"],F["tie_seed"])}
    with threadpool_limits(limits=3):
        for family in FAMILIES:
            all_rows=[test_policy(family,s,c,r) for s in SEEDS]
            for k in all_rows[0]:
                a[family+"_"+k]=np.stack([z[k] for z in all_rows])
    return a


def evaluate():
    from .games_audit import verify_seal,report
    verify_seal()
    for seed in SEEDS:
        for family in (*FAMILIES,"gru"):
            predict.predict_many(D,seed,family,("test","final") if family!="gru" else ("test",))
        for ep in training.P["save_epochs"]:
            predict.predict_many(D,seed,"tiger",("test",),f"e{ep}")
    for j,(key,fn) in enumerate((("test",leave),("final",future))):
        a=fn()
        n=len(a["graph"])
        order=np.random.default_rng(F["audit_seed"]+j).permutation(n)
        path=DEST/"heldout"/f"{key}.npz"
        store(path,**{k:v[...,order] for k,v in a.items()})
        write(path.with_suffix(".json"),dict(lock=sha(SEALED),sha256=sha(path),metrics=report(key,read(path))))
        print("Evaluated",key,n,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("develop","seal","evaluate"))
    setup()
    training.check_repos()
    {"develop":develop,"seal":seal,"evaluate":evaluate}[parser.parse_args().action]()
