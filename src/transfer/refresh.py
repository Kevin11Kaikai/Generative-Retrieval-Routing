"""Sensitivity study: update co-occurrences and the output catalog through 2016.

Only the externally supplied prior ASIN histories are held fixed. Rating magnitudes
and all events after the cutoff are excluded from graph construction.
"""
import argparse
from array import array
from hashlib import sha256
import time
import numpy as np
from scipy.sparse import csr_matrix, diags
from src.evaluation.beauty_hybrid import prune, rank, metrics
from .graph import P, top_rows, requests
from .windows import events, WINDOWS, DAY
from .io import CONFIG, NAMES, DATA, OUT, SOURCES, load, store, read, raw, require, write, sha

CUTOFF = WINDOWS["future"][0]


def paths(domain):
    return [raw(name) for name in SOURCES["sources"][domain]["rating_files"]]


def fit(domain):
    folder=DATA/domain
    old=load(folder/"catalog.json")["asins"]
    lookup={v:i for i,v in enumerate(old)}
    uids={}
    u,item=array("i"),array("i")
    newest=0
    start=time.perf_counter()
    for asin,user,t in events(paths(domain)):
        if t>=CUTOFF:
            continue
        newest=max(newest,t)
        item.append(lookup.setdefault(asin,len(lookup)))
        u.append(uids.setdefault(user,len(uids)))
    shape=(len(uids),len(lookup))
    del uids
    require(newest<CUTOFF,"Data after frozen cutoff")
    n=len(old)
    all_items=list(lookup)
    del lookup
    x=csr_matrix((np.ones(len(u),np.float32),(np.frombuffer(u,np.int32),np.frombuffer(item,np.int32))),
                 shape=shape)
    x.data.fill(1.)
    x.sort_indices()
    n_events=len(item)
    del u,item
    support=np.asarray(x.sum(axis=0)).ravel()
    old_rows=x[:,:n]
    keep=np.diff(old_rows.indptr)>0
    cross=(old_rows[keep].T@x[keep]).tocsr()
    cross.setdiag(0.)
    cross.eliminate_zeros()
    print(domain,"old x expanded",cross.shape,cross.nnz,flush=True)
    graph=load(OUT/domain/"graph.json")["selected"]
    factor=np.maximum(support,1.)**(-graph["exponent"])
    weighted=(diags(factor[:n])@cross@diags(factor)).tocsr()
    arrays={}
    for name,limit in [("fixed",n),("expanded",len(all_items))]:
        adj=prune(weighted[:,:limit],P["neighbors"])
        adj.sort_indices()
        arrays[name+"_ptr"]=adj.indptr
        arrays[name+"_idx"]=adj.indices
        arrays[name+"_data"]=adj.data
    dest=folder/"refresh.npz"
    store(dest,**arrays,support=support,items=np.asarray(all_items),decay=graph["decay"],n=n)
    doc=dict(cutoff_exclusive="2017-01-01",max_train_timestamp=newest,n_events=n_events,
             users=shape[0],distinct_pairs=int(x.nnz),old_size=n,training_observed=int((support>0).sum()),
             observed_old=int((support[:n]>0).sum()),union_size=shape[1],graph=graph,sha256=sha(dest),
             protocol=sha(CONFIG/"controls.json"),seconds=time.perf_counter()-start)
    print("REFRESH",domain,doc,flush=True)
    write(OUT/domain/"refresh_fit.json",doc)


def labels(domain,lookup,parts):
    """Match the original target by one-way local key, then first source entry on that day."""
    day_maps, outputs={},{}
    for part, r in parts.items():
        day_maps[part]={int(k):(j,int(r["days"][j])) for j,k in enumerate(r["user"])}
        outputs[part]=np.full(len(r["user"]),-2,dtype=np.int32)
    for asin,user,stamp in events(paths(domain)):
        if stamp<CUTOFF or stamp>=WINDOWS["late"][1]:
            continue
        part="future" if stamp<WINDOWS["future"][1] else "late"
        k=int.from_bytes(sha256(("temporal-pair/"+user).encode()).digest()[:8],"little")
        row=day_maps[part].get(k)
        if row and stamp//DAY==row[1] and outputs[part][row[0]]==-2:
            outputs[part][row[0]]=lookup.get(asin,-1)
    return outputs


def score(domain):
    from .freeze import verify_lock
    verify_lock()
    p=DATA/domain/"refresh.npz"
    require(sha(p)==load(OUT/domain/"refresh_fit.json")["sha256"],"Changed expanded catalog")
    s=read(p)
    n=int(s["n"])
    req={k:requests(domain,k) for k in ("future","late")}
    lookup={key:j for j,key in enumerate(s["items"])}
    y=labels(domain,lookup,req)
    for part,r in req.items():
        target=y[part]
        require(np.all(target>=-1),"Could not match targets")
        np.testing.assert_array_equal(np.where(target<n,target,-1),r["y"])
        store(DATA/domain/f"rollover_{part}.npz",target=target,inputs=np.array(sha(DATA/domain/f"{part}.npz")))
        scores={"expanded_known":target>=0,"train_seen":(target>=0)&(s["support"][np.maximum(target,0)]>0)}
        unique,inv=np.unique(r["x"],axis=0,return_inverse=True)
        for tag,limit in [("fixed",n),("expanded",len(s["items"]))]:
            adj=csr_matrix((s[tag+"_data"],s[tag+"_idx"],s[tag+"_ptr"]),shape=(n,limit))
            predicted,val=top_rows(adj,unique,float(s["decay"]))
            scores[tag]=rank(predicted[inv],target)
            popular=np.argsort(-s["support"][:limit],kind="stable")[:P["top"]]
            scores["pop_"+tag]=rank(np.broadcast_to(popular,(len(target),len(popular))),target)
            # Replace zero-signal slots with the most popular missing positive-support items.
            for i in np.flatnonzero(val[:,-1]==0):
                end=int(np.count_nonzero(val[i]))
                tail=popular[~np.isin(popular,predicted[i,:end])]
                predicted[i,end:]=tail[:P["top"]-end]
            scores["fallback_"+tag]=rank(predicted[inv],target)
        store(DATA/domain/f"refresh_{part}.npz",**scores)
        print(domain,part,int(scores["expanded_known"].sum()),metrics(scores["expanded"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["fit","evaluate"])
    p.add_argument("--domains",nargs="+",default=list(NAMES),choices=NAMES)
    args=p.parse_args()
    for name in args.domains:
        (fit if args.action=="fit" else score)(name)
