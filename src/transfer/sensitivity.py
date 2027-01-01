"""Secondary allocation checks, with no outcome-dependent choice of deployed policy."""
import numpy as np
from .io import require


def opaque_calendar(days, seed):
    """Only quarter and a permuted day group are needed for the public paired audit."""
    days=np.asarray(days,dtype=np.int32)
    dates=days.astype("datetime64[D]")
    month=(dates.astype("datetime64[M]").astype(np.int64)%12).astype(np.uint8)
    unique, ix=np.unique(days,return_inverse=True)
    codes=np.random.default_rng(seed).permutation(len(unique))
    return {"day_group":codes[ix].astype(np.int16),"quarter":(month//3+1).astype(np.uint8)}


def daily(priority, tie, groups):
    """Prioritize within-day batches, including days with only one request."""
    _,ix,sizes=np.unique(groups,return_inverse=True,return_counts=True)
    order=np.lexsort((tie,-priority,ix))
    base=np.cumsum(sizes)-sizes
    pos=np.arange(len(order))-base[ix[order]]
    use=np.empty(len(order),dtype=bool)
    use[order]=pos<sizes[ix[order]]//2
    require(np.array_equal(np.bincount(ix,weights=use),sizes//2),"Daily budget")
    return use,(sizes//2/sizes)[ix]


def allocation(priority, tie, mask, calendar):
    daily_mask, _=daily(priority,tie,calendar["day_group"])
    return {"daily":daily_mask,"positive":(priority>0)&mask}


def tie_expectation(priority, chosen):
    """Expected action conditional on priority, averaged uniformly over ties at the boundary."""
    m=int(chosen.sum())
    require(0<m<len(chosen),"Nontrivial budget")
    cut=priority[chosen].min()
    before=priority>cut
    tied=priority==cut
    require(np.all(chosen[before]) and not np.any(chosen[priority<cut]),"Choice inconsistent with priority")
    count=int(tied.sum())
    k=m-int(before.sum())
    expected=before.astype(np.float64)+tied*(k/count)
    np.testing.assert_allclose(expected.sum(),m,atol=1e-9)
    return expected,count,k


def analyze(a, lookup):
    """Recomputable from anonymous rows. Values are in absolute NDCG/recall units."""
    g=lookup[a["graph"]]
    z=lookup[a["fusion"]]-g
    priority=a["priority"]
    selected=a["call_learned_50"]
    stream=a["call_stream"]
    counts=np.bincount(a["day_group"])
    daily_q=(counts//2/counts)[a["day_group"]]
    require(np.all(counts>0),"Unknown day group")
    expected=[]
    boundary=[]
    for score,use in zip(priority,selected):
        exp,n,m=tie_expectation(score,use)
        expected.append(exp)
        boundary.append(dict(tied=n,chosen=m))
    out={"boundary":boundary,"graph":float(g.mean()),"fusion":float((g+z).mean())}
    for name,mask,q in [
        ("selected",selected,selected.mean(axis=1,keepdims=True)),
        ("average_ties",np.asarray(expected),selected.mean(axis=1,keepdims=True)),
        ("daily",a["call_daily"],daily_q),
        ("positive",a["call_positive"],a["call_positive"].mean(axis=1,keepdims=True)),
        ("stream",stream,stream.mean(axis=1,keepdims=True))]:
        score=g+mask*z
        out[name]=dict(value=float(score.mean()),rate=float(mask.mean()),random=float((g+q*z).mean()),
                       delta=float(((mask-q)*z).mean()),net=float((mask*z).mean()),
                       gains_per_seed=(mask*(z>0)).sum(axis=1).astype(float).tolist(),
                       losses_per_seed=(mask*(z<0)).sum(axis=1).astype(float).tolist())
    series=[]
    for q in np.unique(a["quarter"]):
        ix=a["quarter"]==q
        chosen=stream[:,ix]
        observed=z[:,ix]
        pr=chosen.mean(axis=1,keepdims=True)
        series.append(dict(quarter=int(q),n=int(ix.sum()),mapped=float(a["mapped"][ix].mean()),
                           calls=float(pr.mean()),graph=float(g[ix].mean()),
                           fusion=float((g[ix]+observed).mean()),
                           stream=float((g[ix]+chosen*observed).mean()),
                           over_random=float(((chosen-pr)*observed).mean())))
    out["quarters"]=series
    return out
