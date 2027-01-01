"""Independent NumPy-only audit of selection, rank identities and the primary estimand."""
import argparse
import json
import numpy as np
from .io import ROOT, OUT, CONFIG, NAMES, load, read, require, digest, sha
from .freeze import verify_lock, LOCK
from . import statistics

P=load(CONFIG/"study.json")
SEEDS=P["seeds"]
S=len(SEEDS)
KEYS=("Recall@5","NDCG@5","Recall@10","NDCG@10")


def same(a,b,atol=1e-12):
    np.testing.assert_allclose(a,b,rtol=0,atol=atol)


def compare(obj,expected):
    if isinstance(expected,dict):
        require(isinstance(obj,dict) and set(obj)==set(expected),"Inconsistent fields")
        for k in expected:
            compare(obj[k],expected[k])
    elif isinstance(expected,list):
        require(isinstance(obj,list) and len(obj)==len(expected),"List length changed")
        for r,v in zip(obj,expected):
            compare(r,v)
    elif isinstance(expected,float):
        same(obj,expected)
    else:
        require(obj==expected,f"Expected {expected}, got {obj}")


def utility(ranks,k=10,gain=True):
    r=np.asarray(ranks,dtype=np.float64)
    hits=(r>0)&(r<=k)
    return hits/np.log2(1+r.clip(min=1)) if gain else hits.astype(float)


def score_key(v):
    return v["NDCG@10"],v["Recall@10"]


def epoch_key(v):
    return (*score_key(v["validation"]),-v["epoch"])


def audit_fit(domain,lock):
    base=OUT/domain
    data=load(base/"catalog.json")
    source=load(CONFIG/"sources.json")["sources"][domain]
    require(data["interactions"]==source["n"] and data["train"]+3*data["users"]==source["n"],"Train size")
    require(data["end"]<"2014-08-01","2014 release overlaps development")
    graph=load(base/"graph.json")
    require(graph["selected"]==max(graph["candidates"],key=score_key),"Graph selection")
    val=np.sort(np.random.default_rng(P["checkpoint_users_seed"]).choice(data["users"],P["checkpoint_users"],replace=False))
    tune=np.setdiff1d(np.arange(data["users"]),val)
    require(graph["indices"]==digest(tune) and graph["users"]==len(tune),"Fusion validation partition")
    tok=load(base/"tokenizer.json")
    rq=load(base/"rq_history.json")
    chosen=min([x for x in rq if x["epoch"]>=100],key=lambda x:(x["collision_rate"],x["eval_reconstruction"]))
    require(chosen==tok["selection"]==load(base/"rq_selected.json"),"RQ-VAE selection")
    same(chosen["collision_rate"],1-chosen["unique_ids"]/data["items"])
    require(tok["items"]==data["items"] and rq[-1]["epoch"]==1000,"Tokenizer data")
    extra=load(CONFIG/"continuation.json")
    branches=[load(base/f"continuation_{name}.json") for name in extra["schedules"]]
    origin=load(base/"fits"/f"tiger_{extra['seed']}.json")
    for branch,method in zip(branches,extra["schedules"]):
        cfg=branch["config"]
        require(branch["done"] and len(branch["steps"])==extra["additional_epochs"],"Continuation incomplete")
        require(cfg["original_weight"]==origin["weights"]["e150"] and
                cfg["base_validation"]==origin["history"][-1]["validation"] and
                cfg["config"]==sha(CONFIG/"continuation.json") and cfg["code"]==sha(ROOT/"src/transfer/continuation.py"),
                "Continuation provenance")
        require(branch["origin"]==branches[0]["origin"] and cfg["branch"]==method,"Different origins")
        lr=np.array([v["lr"] for v in branch["steps"]])
        same(lr[0],extra["start_lr"])
        same(lr[-1],extra["end_lr"] if method=="cosine" else extra["start_lr"])
        require(np.all(np.diff(lr)<=0) and branch["steps"][-1]["epoch"]==200,"Schedule ran incorrectly")
    for a,b in zip(*[v["steps"] for v in branches],strict=True):
        require(all(a[k]==b[k] for k in ("epoch","cpu","gpu","order")),"Continuation histories not paired")
    windows=load(base/"windows.json")["windows"]
    audit=load(base/"chronology_audit.json")
    require(audit["passed"] and audit["checked"]==len(windows)*512 and audit["windows"]==list(windows)
            and audit["source"]==sha(CONFIG/"sources.json"),"Independent chronology replay")
    previous=data["end"]
    for part,t in P["windows"].items():
        w=windows[part]
        require(previous<=w["start"]<w["end_exclusive"] and [w["start"],w["end_exclusive"]]==t,
                "Temporal ordering")
        require(w["n"]==w["mapped"]+w["oov"],"Missing requests")
        previous=w["end_exclusive"]
    for seed in SEEDS:
        decisions=lock["selected"][domain][str(seed)]
        for family,runs in (("tiger",("tiger",)),("sasrec",("sas20","sas50")),("gru",("gru20","gru50"))):
            trials={}
            for tag in runs:
                name=f"{tag}_{seed}"
                trial=load(base/"fits"/f"{name}.json")
                cfg=trial["config"]
                require(trial["done"] and cfg["seed"]==seed and cfg["domain"]==domain and
                        cfg["family"]==family and cfg["train"]==data["train"] and
                        cfg["split_sha256"]==data["splits_sha256"],"Run metadata")
                require(cfg["validation_index_sha256"]==digest(val) and cfg["validation"]==len(val),"Validation pool")
                rows=trial["history"]
                require([v["epoch"] for v in rows]==list(range(1,len(rows)+1)),"Training gap")
                require(np.isfinite([v["loss"] for v in rows]).all(),"Training loss")
                best=max((v for v in rows if "validation" in v),key=epoch_key)
                require(best==trial["best"],"Training selection mismatch")
                if family=="tiger":
                    require(cfg["codes_sha256"]==tok["codes"] and len(rows)==P["epochs"] and
                            all(f"e{k}" in trial["weights"] for k in P["save_epochs"]),"Convergence grid")
                trials[name]=trial
            winner=max(trials,key=lambda k:epoch_key(trials[k]["best"]))
            r=trials[winner]
            require(decisions[family]==dict(run=winner,epoch=r["best"]["epoch"],checkpoint=r["weights"]["best"]),
                    "Sealed neural model")
            for phase in (["test"] if family=="gru" else ["tune","test"]):
                path=base/"inference"/f"{family}_{seed}_best_{phase}.json"
                require(path.exists(),"Missing inference report")
                record=load(path)
                require(record["name"]==winner and record["checkpoint"]==r["weights"]["best"],"Prediction weights")
        for tag in ("","sas_"):
            name=f"{tag}rrf_{seed}.json"
            rr=load(base/"settings"/name)
            require(rr["selected"]==max(rr["candidates"],key=score_key)==decisions[tag+"rrf"],"RRF selection")
            require(len(rr["candidates"])==len(P["offset"])*len(P["fusion_weight"]) and rr["n"]==len(tune),
                    "RRF grid or tuning set")
            info=load(base/"settings"/f"{tag}gate_{seed}.json")
            require(sha(base/"settings"/name)==info["rrf"],"Gate underlying fusion mismatch")
            g=info["policy"]
            methods=load(CONFIG/"routing.json")["options"]
            pick=max((v for v in g["grid"] if v["method"] in methods),key=score_key)
            require(pick==g["selected"]==decisions[tag+"gate"],"Router calibration")
            require(pick["calls"]==windows["calibrate"]["n"]//2,"Calibration rate")
            tr=g["train"]
            require(tr["training_rows"]==windows["learn"]["n"]==tr["positive"]+tr["negative"]+tr["unchanged"],
                    "Router training labels")
            same(tr["global_gain"],info["labels"]["learn"]["fusion"]["NDCG@10"]-
                 info["labels"]["learn"]["graph"]["NDCG@10"])


def verify_decisions(d,a,meta,lock):
    n=meta["n"]
    if d in statistics.MAIN:
        from .online import audit
        audit(a)
    for key,z in a.items():
        if key.startswith("call_"):
            require(z.shape==(S,n) and z.dtype==bool,"Bad decision array")
            if key.rsplit("_",1)[-1] in ("10","25","50","75"):
                require((z.sum(axis=1)==int(n*(int(key.rsplit("_",1)[-1])/100))).all(),"Budget mismatch")
            if key.startswith("call_candidate_"):
                require((z.sum(axis=1)==n//2).all(),"Gate ablation count")
    np.testing.assert_array_equal(a["call_local_shallow_50"],a["call_candidate_shallow"])
    for key in ("learned_50","local_shallow_50","margin_50","difficulty_50","static_50","transfer_50","stream","stream_margin",
                "positive","daily","sas_learned_50","sas_stream"):
        expert=a["sas_fusion" if key.startswith("sas_") else "fusion"]
        np.testing.assert_array_equal(a[key],np.where(a["call_"+key],expert,a["graph"]))
    for label in ("learned","margin","difficulty","static","transfer","oracle"):
        masks=[a[f"call_{label}_{k}"] for k in (10,25,50,75)]
        require(all((~x|y).all() for x,y in zip(masks,masks[1:])),"Nested budget breach")
    diff=utility(a["fusion"])-utility(a["graph"])
    np.testing.assert_array_equal(a["call_positive"],a["call_stream"]&(a["priority"]>0))
    x=a["day_group"]
    sizes=np.bincount(x)
    require(np.all(sizes>0) and np.max(a["quarter"])<=(4 if meta["part"]=="future" else 3),
            "Invalid UTC groups")
    for i,s in enumerate(SEEDS):
        chosen=lock["selected"][d][str(s)]
        policy=meta["gate"][str(s)]
        for tag in ("","sas_"):
            method=chosen[tag+"gate"]
            pr=a[tag+"priority"][i]
            use=a["call_"+tag+"learned_50"][i]
            require(np.isfinite(pr).all() and pr[use].min()>=pr[~use].max(),"Ranking by expected gain")
            rule=method["rule"]
            live=a["call_"+tag+"stream"][i]
            require((pr[live]>=rule["threshold"]).all() and (pr[~live]<=rule["threshold"]).all(),
                    "Stream threshold")
            if rule["probability"]==0:
                np.testing.assert_array_equal(live,pr>rule["threshold"])
        np.testing.assert_array_equal(a["call_learned_50"][i],a["call_candidate_"+chosen["gate"]["method"]][i])
        m=a["call_margin_50"][i]
        require(a["graph_margin"][m].max()<=a["graph_margin"][~m].min(),"Margin order")
        same(policy["mse"],((diff[i]-a["priority"][i])**2).mean())
        require(sum(row["n"] for row in policy["deciles"])==n,"Decile count")
        same(sum(row["observed"]*row["n"] for row in policy["deciles"])/n,diff[i].mean())
        call=a["call_daily"][i]
        np.testing.assert_array_equal(np.bincount(x,weights=call),sizes//2)
        for budget in (10,25,50,75):
            oracle=a[f"call_oracle_{budget}"][i]
            require(diff[i,oracle].min()>=diff[i,~oracle].max(),"Oracle sort")
            for opt in ("learned","margin","difficulty","static","transfer","oracle"):
                act=a[f"call_{opt}_{budget}"][i]
                info=policy["policies"][opt][str(budget)]
                same(info["NDCG@10"],(utility(a["graph"])+diff[i]*act).mean())
                same(info["over_random"]["NDCG@10"],((act-act.mean())*diff[i]).mean())


def check_arrays(d,a,part,lock):
    base=OUT/d
    meta=load(base/"heldout"/f"{part}.json")
    n=meta["n"]
    require(meta["seeds"]==SEEDS and meta["domain"]==d and meta["part"]==part,"Identities")
    require(not set(a)&{"user","y","x","history_days","days","ASIN","reviewerID","timestamp"},"Unexpected identifying columns")
    for family in ("tiger","sasrec","gru"):
        for seed in SEEDS:
            inf=load(base/"inference"/f"{family}_{seed}_best_test.json")
            require(inf["parts"]==["test","future","late"] and set(inf["outputs"])==set(inf["parts"]),
                    "Missing test prediction files")
            require(inf["checkpoint"]==lock["selected"][d][str(seed)][family]["checkpoint"],"Inference drift")
    if part=="test":
        catalog=load(base/"catalog.json")
        require(n==catalog["test"] and (~a["strict"]).sum()==catalog["same_day_test"],"2014 cohort")
        np.testing.assert_array_equal(a["graph"],a[load(base/"graph.json")["selected"]["tag"]])
        for i,s in enumerate(SEEDS):
            rec=load(base/"fits"/f"tiger_{s}.json")
            for k in P["save_epochs"]:
                check=load(base/"inference"/f"tiger_{s}_e{k}_test.json")
                require(check["checkpoint"]==rec["weights"][f"e{k}"],"Fixed epoch mismatch")
                if rec["best"]["epoch"]==k:
                    np.testing.assert_array_equal(a[f"ep{k}"][i],a["tiger"][i])
        masks={"strict":a["strict"],"tied":~a["strict"]}
    else:
        w=load(base/"windows.json")["windows"][part]
        require(n==w["n"]==len(np.unique(a["cluster"])) and w["mapped"]==a["mapped"].sum(),
                "New cohort count or reviewer identity")
        require((~a["mapped"]|a["expanded_known"]).all() and (~a["train_seen"]|a["expanded_known"]).all(),
                "Invalid expanded inventory")
        require(w["repeated_last20"]==a["repeated"].sum() and w["one_prior"]==a["single"].sum(),"History groups")
        masks={"mapped":a["mapped"],"no_seen":~a["repeated"],"returning":a["returning"],
               "new":~a["returning"],"short":a["single"],"long":~a["single"],"unseen_gate":a["unseen_gate"]}
        require(not (a["unseen_gate"]&a["returning"]).any(),"Gate training cohort overlap")
        verify_decisions(d,a,meta,lock)
    masks["all"]=np.ones(n,bool)
    for key,count in meta["counts"].items():
        require(a[key].dtype==bool and a[key].shape==(n,) and count==int(a[key].sum()),"Invalid group mask")
    for method in meta["groups"]["all"]["metrics"]:
        r=np.atleast_2d(a[method])
        require(r.dtype==np.uint8 and r.max()<=10 and r.shape in ((1,n),(S,n)),"Invalid ranks")
        if part!="test":
            outside=~a["expanded_known" if method.endswith("_expanded") else "mapped"]
            require(not r[:,outside].any(), "OOV hit "+method)
        for label,mask in masks.items():
            if not mask.any():
                continue
            group=meta["groups"][label]
            require(int(mask.sum())==group["n"],"Subgroup size")
            row=group["metrics"][method]
            v=r[:,mask]
            np.testing.assert_array_equal(row["hits"],(v>0).sum(axis=1))
            for k in KEYS:
                vals=utility(v,int(k.split("@")[1]),k.startswith("NDCG")).mean(axis=1)
                same(vals,[y[k] for y in row["per_seed"]])
                same(vals.mean(),row["mean"][k])
                if len(vals)>1:
                    same(vals.std(ddof=1),row["sd"][k])
    return n


def check_serving(d,tag=""):
    report=load(OUT/d/f"{tag}serving.json")
    path=OUT/d/f"{tag}serving.npz"
    require(report["expert"]==("sasrec" if tag else "tiger"),"Wrong serving network")
    if tag:
        require(report["sample_digest"]==load(OUT/d/"serving.json")["sample_digest"],"Unpaired histories")
    require(sha(path)==report["sha256"] and report["lock"]==sha(LOCK),"Replay integrity")
    arr=read(path)
    same(arr["same_top20"].mean(),report["matched_top20_fraction"])
    same(arr["same_top10"].mean(),report["matched_top10_fraction"])
    same(arr["same_fusion"].mean(),report["matched_fusion_fraction"])
    require(arr["ns"].shape==arr["calls"].shape==(4,4,1024),"Replay dimensions")
    require(not arr["calls"][0].any() and arr["calls"][1].all(),"Unconditional path")
    for i,key in enumerate(report["order"]):
        t=report["timings"][key]
        ms=arr["ns"][i]/1e6
        same(t["mean_ms"],ms.mean())
        same([t[k] for k in ("p50_ms","p95_ms","p99_ms")],np.percentile(ms,[50,95,99]))
        same(t["rate"],arr["calls"][i].mean())
        require((arr["calls"][i].sum(axis=1)==t["calls_each_pass"]).all(),"Deployment call count")


def check_optimized(d,tag):
    original=OUT/d/f"{tag}serving.json"
    base=load(original)
    ref=read(original.with_suffix(".npz"))
    f=OUT/d/f"{tag}fast_serving.json"
    info=load(f)
    require(info["source"]==sha(ROOT/"src/transfer/fast_replay.py") and info["post_lock"],
            "Different optimized implementation")
    require(info["reference"]==sha(original) and info["sha256"]==sha(f.with_suffix(".npz")),
            "Reference or optimized timing changed")
    for k in ("sample_digest","output_digests","domain","expert","split","algorithm","batch","order",
              "passes","warmup_per_mode_per_pass","n","lock","torch","gpu"):
        require(info[k]==base[k],"B=1 mismatch "+k)
    data=read(f.with_suffix(".npz"))
    np.testing.assert_array_equal(ref["calls"],data["calls"])
    require(data["ns"].shape==ref["ns"].shape and np.all(data["ns"]>0),"Timing integrity")
    for j,key in enumerate(info["order"]):
        row=info["timings"][key]
        ms=data["ns"][j]/1e6
        mask=data["calls"][j]
        same(row["rate"],mask.mean())
        same(row["calls_each_pass"],mask[0].sum())
        same(row["mean_ms"],ms.mean())
        same([row[k] for k in ("p50_ms","p95_ms","p99_ms")],np.percentile(ms,[50,95,99]))
        same(row["mean_speedup_vs_fusion"],data["ns"][1].mean()/data["ns"][j].mean())
        for name,chosen in (("skipped",~mask),("invoked",mask)):
            if chosen.any():
                same(row[name]["mean_ms"],ms[chosen].mean())
            else:
                require(row[name] is None,"Empty replay group")
        for rep,r in enumerate(row["rounds"]):
            same(r["mean_ms"],ms[rep].mean())
            same(r["p95_ms"],np.percentile(ms[rep],95))


def primary(arrays,record):
    # Compute directly by counting discounted hits, independently of paired bootstrap code.
    effects=[]
    for d in ("toys","sports"):
        a=arrays[d]
        z=utility(a["fusion"])-utility(a["graph"])
        mask=a["call_learned_50"]
        effects.append(((mask-mask.mean(axis=1,keepdims=True))*z).mean(axis=1))
    target=record["macro"]["NDCG@10"]["learned_50_vs_random"]
    same(record["additional"]["NDCG@10"]["calendar_day"]["delta"],target["delta"])
    for group,entry in record["additional"]["NDCG@10"].items():
        if group!="calendar_day":
            same(entry["left"]-entry["right"],entry["delta"])
    actual=np.mean(effects,axis=0)
    same(target["seeds"],actual)
    same(target["delta"],actual.mean())
    same(target["left"]-target["right"],target["delta"])
    require(target["overlap"]==len(np.intersect1d(arrays["toys"]["cluster"],arrays["sports"]["cluster"])),
            "Cross-category reviewer overlap")
    return target


def run(full=False,serving=True):
    from .rollover import verify as rollover_verify
    from .protection import verify as protection_verify
    lock=verify_lock()
    for domain in NAMES:
        audit_fit(domain,lock)
        if serving:
            check_serving(domain)
            check_serving(domain,"sas_")
            check_optimized(domain,"")
            check_optimized(domain,"sas_")
    totals={}
    for part in ("test","future","late"):
        a=statistics.load_arrays(part)
        n=sum(check_arrays(d,a[d],part,lock) for d in NAMES)
        report=load(OUT/f"statistics_{part}.json")
        require(report["draws"]==P["bootstrap_draws"] and report["part"]==part,"Resampling protocol")
        if part!="test":
            target=primary(a,report)
            rollover_verify(part,a,full)
            protection_verify(part,a,full)
            print(part, "paired NDCG@10",target["delta"],target["ci95"],flush=True)
        if full:
            compare(statistics.summarize(a,part),report)
        totals[part]=n
        print("Verified",part,n,flush=True)
    return dict(fits=len(NAMES)*len(SEEDS)*5,routers=len(NAMES)*len(SEEDS)*2,requests=totals,bootstrap=full,
                replay=serving,manifest=sha(LOCK))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",action="store_true",help="Replay all paired resampling with the pinned NumPy")
    p.add_argument("--skip-serving",action="store_true")
    args=p.parse_args()
    print(json.dumps(run(args.full,not args.skip_serving),indent=2))
