"""A causal paired-allocation control with no completed-window score sorting."""
import numpy as np
from .io import CONFIG, load, require

CFG=load(CONFIG/"online.json")


def pairs(requests):
    """One invocation per completed pair. The second item never affects the first."""
    out=requests.copy()
    out[...,1::2]=~out[...,0:requests.shape[-1]-1:2]
    return out


def replay(days,calls,domain_index,part_index):
    """Simulate unobserved within-day order with no item, user, score or label sort key."""
    n=len(days)
    require(n%2==0 and all(row.shape[-1]==n for row in calls.values()),"Paired cohort")
    rng=np.random.default_rng(CFG["seed"]+domain_index*50+part_index)
    out={"count_"+k:np.zeros(v.shape,dtype=np.uint8) for k,v in calls.items()}
    for trial in range(CFG["permutations"]):
        perm=rng.permutation(n)
        idx=perm[np.argsort(days[perm],kind="stable")]
        for key,want in calls.items():
            ordered=pairs(want[:,idx])
            require((ordered.sum(axis=1)==n//2).all(),"Per-pair budget")
            out["count_"+key][:,idx]+=ordered
            if trial==0:
                mask=np.empty_like(ordered)
                mask[:,idx]=ordered
                out["call_"+key]=mask
                require(np.all(ordered[:,::2]!=ordered[:,1::2]),"Not complementary")
    return out


def audit(a):
    for tag in ("pair","pair_margin"):
        first=a["call_"+tag]
        count=a["count_"+tag]
        require(first.dtype==bool and count.dtype==np.uint8,"Action type")
        require(first.shape==count.shape==a["fusion"].shape,"Action shape")
        require((first.sum(axis=1)==first.shape[1]//2).all(),"First order budget")
        require(np.all(count>=first) and np.all(count<=CFG["permutations"]),"Order counts")
        require(np.all(count.sum(axis=1)==(count.shape[1]//2)*CFG["permutations"]),"Mean budget")
