"""Post-lock paired inference with shared-reviewer resampling. NumPy-only."""
import numpy as np
from .sensitivity import analyze
from .online import CFG as ONLINE
from .io import CONFIG, OUT, NAMES, read, load, require, write, sha

P=load(CONFIG/"study.json")
SEEDS=P["seeds"]
DRAWS=P["bootstrap_draws"]
METRICS={"NDCG@10":np.r_[0.,1/np.log2(np.arange(2,12))],"Recall@10":np.r_[0.,np.ones(10)]}
MAIN=("toys","sports")
CORE=[("fusion","graph"),("fusion","tiger"),("fusion","sasrec"),("fusion","gru"),
      ("tiger","sasrec"),("graph","sasrec"),("fusion","equal"),("fusion","interleave"),
      ("fusion","sas_fusion"),("sas_fusion","graph"),("sas_fusion","sasrec")]
LEAVE=CORE+[("tiger","ep25"),("tiger","ep75"),("tiger","ep150"),("ep75","ep25"),("ep150","ep75"),
            ("decay","knn"),("support","knn"),("both","knn"),("both","decay"),("both","support")]
LATER=CORE+[("learned_50","random"),("learned_50","margin_50"),("learned_50","difficulty_50"),
            ("learned_50","static_50"),("learned_50","transfer_50"),("learned_50","graph"),
            ("learned_50","fusion"),("stream","stream_random"),("stream","stream_margin"),
            ("refresh_fixed","graph"),("refresh_expanded","refresh_fixed"),
            ("refresh_expanded","fusion"),("refresh_fallback_expanded","refresh_expanded"),
            ("daily","daily_random"),("positive","positive_random"),("positive","graph"),
            ("learned_50","average_ties"),("average_ties","random"),
            ("sas_learned_50","sas_random"),("learned_50","sas_learned_50"),("sas_learned_50","graph"),
            ("local_shallow_50","transfer_50"),("local_shallow_50","static_50"),
            ("local_shallow_50","difficulty_50"),("transfer_50","random")]


def intervals(samples):
    return np.percentile(samples,[2.5,97.5],axis=0).tolist()


def scores(a,key,lookup):
    if key in ("pair","pair_margin","pair_first"):
        g=lookup[a["graph"]]
        q=a["call_pair"] if key=="pair_first" else a["count_"+key]/ONLINE["permutations"]
        return g+q*(lookup[a["fusion"]]-g)
    if key=="sas_random":
        q=a["call_sas_learned_50"].mean(axis=1,keepdims=True)
        g=lookup[a["graph"]]
        return g+q*(lookup[a["sas_fusion"]]-g)
    if key in ("random","stream_random","daily_random","positive_random","average_ties"):
        if key=="daily_random":
            size=np.bincount(a["day_group"])
            q=(size//2/size)[a["day_group"]]
        elif key=="average_ties":
            from .sensitivity import tie_expectation
            q=np.stack([tie_expectation(row,mask)[0] for row,mask in zip(a["priority"],a["call_learned_50"])])
        else:
            policy={"random":"learned_50","stream_random":"stream","positive_random":"positive"}[key]
            q=a["call_"+policy].mean(axis=1)[:,None]
        g=lookup[a["graph"]]
        return g+q*(lookup[a["fusion"]]-g)
    return np.broadcast_to(lookup[a[key]],(len(SEEDS),len(a["graph"])))


def effect(a,left,right,lookup):
    return scores(a,left,lookup)-scores(a,right,lookup)


def paired(values,rng,draws):
    # Resample users, never seeds. Compression by empirical contribution is exact.
    means=values.mean(axis=0)
    keys,counts=np.unique(means,return_counts=True)
    n=len(means)
    samples=np.empty(draws)
    for start in range(0,draws,250):
        draw=rng.multinomial(n,counts/n,size=min(250,draws-start))
        samples[start:start+len(draw)]=draw@keys/n
    per_seed=values.mean(axis=1)
    return dict(delta=float(means.mean()),ci95=intervals(samples),seeds=per_seed.tolist(),
                seed_sd=float(np.std(per_seed,ddof=1)),n=n,
                positive=int((means>0).sum()),negative=int((means<0).sum()))


def clustered_macro(values,clusters,rng,draws):
    """Preserve cross-category dependence and random denominators for the two domain means."""
    require(len(values)==2 and len(clusters)==2, "Two primary categories")
    ids,inv=np.unique(np.concatenate(clusters),return_inverse=True)
    n=len(ids)
    table=np.zeros((n,4))
    row=0
    for i,(u,v) in enumerate(zip(clusters,values)):
        require(len(u)==len(np.unique(u))==v.shape[1], "Unique anonymous reviewers")
        where=inv[row:row+len(u)]
        table[where,i]=v.mean(axis=0)
        table[where,2+i]=1
        row+=len(u)
    # Each cell contains two paired differences and two eligibility flags.
    keys,counts=np.unique(table,axis=0,return_counts=True)
    samples=np.empty(draws)
    for start in range(0,draws,250):
        sums=rng.multinomial(n,counts/n,size=min(250,draws-start))@keys
        require(np.all(sums[:,2:]>0),"Degenerate cluster resample")
        samples[start:start+len(sums)]=(sums[:,:2]/sums[:,2:]).mean(axis=1)
    per_seed=np.stack([v.mean(axis=1) for v in values]).mean(axis=0)
    return dict(delta=float(per_seed.mean()),ci95=intervals(samples),seeds=per_seed.tolist(),
                seed_sd=float(np.std(per_seed,ddof=1)),unique_reviewers=n,overlap=int(table[:,2]@table[:,3]),
                n_by_category=[len(u) for u in clusters])


def random_null(a,lookup):
    """Null SD for uniformly selecting m of n requests given the realized signed gains.

    This conditions on potential outcomes. It is different from a user sampling interval.
    Per-seed variances are never combined as though the seeds were independent users.
    """
    gains=lookup[a["fusion"]]-lookup[a["graph"]]
    n=gains.shape[1]
    m=a["call_learned_50"].sum(axis=1)
    sd=np.sqrt(m*(n-m)/n*gains.var(axis=1,ddof=1))/n
    return dict(sd_by_seed=sd.tolist(),expected_calls=m.tolist())


def sensitivity(rows,metric):
    lookup=METRICS[metric]
    g=lookup[rows["graph"]]
    d=lookup[rows["fusion"]]-g
    out={}
    for budget in (10,25,50,75):
        methods={}
        for method in ("learned","difficulty","margin","oracle","static","transfer"):
            m=rows[f"call_{method}_{budget}"]
            q=m.mean(axis=1)[:,None]
            value=g+m*d
            before=g+q*d
            methods[method]=dict(score=float(value.mean()),random=float(before.mean()),
                                 delta=float((value-before).mean()),invocation=float(q.mean()))
        out[str(budget)]=methods
    return out


def additional_checks(arrays,part,draws):
    """Keep original actions; recompute the matched random rate within each subset."""
    rng=np.random.default_rng(193051+["future","late"].index(part))
    out={}
    for metric,lookup in METRICS.items():
        row={}
        for group in ("unseen_gate","short","long","mapped"):
            diff,ids,rate,left,right=[],[],[],[],[]
            for d in MAIN:
                a=arrays[d]
                mask={"short":a["single"],"long":~a["single"],"unseen_gate":a["unseen_gate"],
                      "mapped":a["mapped"]}[group]
                if not mask.any():
                    continue
                call=a["call_learned_50"][:,mask]
                g=lookup[a["graph"][mask]]
                z=lookup[a["fusion"][:,mask]]-g
                q=call.mean(axis=1,keepdims=True)
                diff.append((call-q)*z)
                ids.append(a["cluster"][mask])
                rate.append(float(q.mean()))
                left.append(float((g+call*z).mean()))
                right.append(float((g+q*z).mean()))
            if len(ids)==2:
                record=clustered_macro(diff,ids,rng,draws)
                record.update(rates=rate,left=float(np.mean(left)),right=float(np.mean(right)))
                row[group]=record
        rows=[]
        for d in MAIN:
            x=arrays[d]
            v=effect(x,"learned_50","random",lookup).mean(axis=0)
            rows.append(np.column_stack((np.bincount(x["day_group"],weights=v),np.bincount(x["day_group"]))))
        require(len(rows[0])==len(rows[1]),"Day pooling requires full temporal coverage")
        table=np.column_stack(rows)
        size=len(table)
        rep=rng.multinomial(size,np.ones(size)/size,size=draws)@table
        dist=(rep[:,0]/rep[:,1]+rep[:,2]/rep[:,3])/2.
        base=table.sum(axis=0)
        row["calendar_day"]=dict(days=size,ci95=intervals(dist),
                                 delta=float((base[0]/base[1]+base[2]/base[3])/2))
        out[metric]=row
    return out


def summarize(arrays,part,draws=DRAWS):
    rng=np.random.default_rng(P["bootstrap_seed"]+["test","future","late"].index(part))
    pairs=LEAVE if part=="test" else LATER
    result=dict(per_domain={},macro={},draws=draws,part=part,primary=P["primary"])
    for d in NAMES:
        a=arrays[d]
        rows={}
        for metric,lookup in METRICS.items():
            table={}
            for left,right in pairs:
                table[left+"_vs_"+right]=paired(effect(a,left,right,lookup),rng,draws)
            if part!="test":
                table["null"]=random_null(a,lookup)
                table["budgets"]=sensitivity(a,metric)
                table["checks"]=analyze(a,lookup)
            rows[metric]=table
        result["per_domain"][d]=rows
    if part!="test":
        for metric,lookup in METRICS.items():
            rows={}
            for left,right in [("learned_50","random"),("learned_50","margin_50"),
                               ("learned_50","difficulty_50"),("learned_50","static_50"),
                               ("learned_50","transfer_50"),("stream","stream_random"),
                               ("learned_50","fusion"),("learned_50","graph"),
                               ("fusion","graph"),("fusion","sasrec"),("fusion","gru"),
                               ("refresh_expanded","refresh_fixed"),("refresh_fixed","graph"),
                               ("daily","daily_random"),("positive","positive_random"),
                               ("average_ties","random"),("stream","stream_margin"),
                               ("fusion","sas_fusion"),("sas_learned_50","sas_random"),
                               ("learned_50","sas_learned_50"),("sas_learned_50","graph"),
                               ("local_shallow_50","transfer_50"),("local_shallow_50","static_50"),
                               ("local_shallow_50","difficulty_50"),("transfer_50","random"),
                               ("pair","random"),("pair_first","random"),("pair","pair_margin"),
                               ("pair","learned_50"),("pair","graph")]:
                diff=[effect(arrays[d],left,right,lookup) for d in MAIN]
                clusters=[arrays[d]["cluster"] for d in MAIN]
                est=clustered_macro(diff,clusters,rng,draws)
                est["left"]=float(np.mean([scores(arrays[d],left,lookup).mean() for d in MAIN]))
                est["right"]=float(np.mean([scores(arrays[d],right,lookup).mean() for d in MAIN]))
                np.testing.assert_allclose(est["left"]-est["right"],est["delta"],atol=1e-12)
                rows[left+"_vs_"+right]=est
            result["macro"][metric]=rows
        result["additional"]=additional_checks(arrays,part,draws)
    return result


def load_arrays(part):
    arrays={}
    for d in NAMES:
        path=OUT/d/"heldout"/f"{part}.npz"
        meta=load(path.with_suffix(".json"))
        require(sha(path)==meta["ranks"] and meta["lock"]==sha(OUT/"lock.json"),"Results mismatch")
        arrays[d]=read(path)
    return arrays


if __name__=="__main__":
    for label in ("test","future","late"):
        report=summarize(load_arrays(label),label)
        write(OUT/f"statistics_{label}.json",report)
        print(label,report["macro"].get("NDCG@10",{}).get("learned_50_vs_random","Paired intervals computed"),flush=True)
