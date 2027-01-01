"""Training-only graph + fast batched scoring. All features precede the second-stage call."""
from itertools import product
import argparse
import numpy as np
from scipy.sparse import csr_matrix, diags
from src.evaluation.beauty_hybrid import interactions, prune, rank, metrics, select, valid
from .io import CONFIG, DATA, NAMES, OUT, load, read, write, digest, sha, store, require

P = load(CONFIG/"study.json")
GRID = tuple(product(P["graph_exponent"],P["graph_decay"]))
KEYS = ("knn","decay","support","both")


def subset(n):
    take = np.sort(np.random.default_rng(P["checkpoint_users_seed"]).choice(n,P["checkpoint_users"],replace=False))
    return np.setdiff1d(np.arange(n),take)


def upstream(domain, part):
    require(part in ("tune","test"),"Unexpected 2014 split")
    data = load(DATA/domain/"catalog.json")
    with np.load(DATA/domain/"splits.npz") as f:
        rows = f["validation"] if part=="tune" else f["test"]
    if part=="tune":
        rows=rows[subset(len(rows))]
    x = np.zeros((len(rows),P["history"]),np.int32)
    y = np.zeros(len(rows),np.int32)
    strict = np.zeros(len(rows),bool)
    for j,(u,pos) in enumerate(rows):
        seq = data["sequences"][u]
        ts = data["timestamps"][u]
        require(pos==len(seq)-(2 if part=="tune" else 1),"Wrong label position")
        h = seq[max(0,pos-P["history"]):pos]
        x[j,:len(h)] = np.asarray(h)+1
        y[j] = seq[pos]
        strict[j] = ts[pos-1]<ts[pos]
    return dict(x=x,y=y,strict=strict)


def requests(domain, part):
    if part in ("tune","test"):
        return upstream(domain,part)
    meta = load(OUT/domain/"windows.json")
    f = DATA/domain/f"{part}.npz"
    require(sha(f)==meta["windows"][part]["sha256"],"Window input changed")
    return read(f)


def adjacency(gram,support,exponent):
    fact = diags(np.maximum(support,1.)**(-exponent))
    adj = prune(fact@gram@fact,P["neighbors"])
    adj.sort_indices()
    return adj


def graph_inputs(domain):
    data = load(DATA/domain/"catalog.json")
    train = interactions(data,None)
    support = np.asarray(train.sum(axis=0)).ravel()
    gram = (train.T@train).tocsr()
    gram.setdiag(0)
    gram.eliminate_zeros()
    pop = np.bincount([i for seq in data["sequences"] for i in seq[:-2]], minlength=len(support))
    return gram, support, pop


def last_items(x,limit=5):
    sizes = (x!=0).sum(axis=1)
    require(np.all((sizes>0)&(sizes<=x.shape[1])),"Empty or corrupt history")
    reverse = sizes[:,None]-1-np.arange(limit)
    idx = np.arange(len(x))[:,None]
    return np.where(reverse>=0,x[idx,np.maximum(reverse,0)],0)


def top_rows(matrix,x,decay,batch=512):
    """Stable top-20 positive scores; pad zero-score ties in increasing catalog order."""
    recent = last_items(x,P["graph_history"])
    ids = np.empty((len(x),P["top"]),dtype=np.int32)
    values = np.empty_like(ids,dtype=np.float64)
    powers = np.asarray(decay,dtype=np.float64)**np.arange(recent.shape[1])
    for start in range(0,len(x),batch):
        block = recent[start:start+batch]
        r, c = np.nonzero(block)
        design = csr_matrix((powers[c],(r,block[r,c]-1)),shape=(len(block),matrix.shape[0]))
        scores = (design@matrix).tocsr()
        for k,(lo,hi) in enumerate(zip(scores.indptr[:-1],scores.indptr[1:])):
            row = scores.data[lo:hi]
            cols = scores.indices[lo:hi]
            order = np.lexsort((cols,-row))[:P["top"]]
            count = len(order)
            ids[start+k,:count]=cols[order]
            values[start+k,:count]=row[order]
            if count<P["top"]:
                rest = np.setdiff1d(np.arange(P["top"]+count),cols[order],assume_unique=True)
                ids[start+k,count:]=rest[:P["top"]-count]
                values[start+k,count:]=0
    valid(ids,matrix.shape[1])
    require(np.all(values>=0) and np.all(np.diff(values,axis=1)<=1e-12),"Graph order")
    return ids, values


def choose_graph(domain):
    req = upstream(domain,"tune")
    gram,support,pop = graph_inputs(domain)
    rows = []
    for i,(exponent,decay) in enumerate(GRID):
        matrix = adjacency(gram,support,exponent)
        pred,_ = top_rows(matrix,req["x"],decay)
        rows.append(dict(index=i,tag=KEYS[i],exponent=exponent,decay=decay,
                         **metrics(rank(pred,req["y"]))))
    best = select(rows)
    pop_ids = np.argsort(-pop,kind="stable")[:P["top"]]
    matrix = adjacency(gram,support,best["exponent"])
    path = DATA/domain/"graph.npz"
    store(path,data=matrix.data,indices=matrix.indices,indptr=matrix.indptr,support=support,
          pop=pop_ids,decay=np.asarray(best["decay"]),shape=np.asarray(matrix.shape))
    report = dict(candidates=rows,selected=best,metric="NDCG@10",users=len(req["x"]),
                  indices=digest(subset(load(OUT/domain/"catalog.json")["users"])),
                  matrix=sha(path),split=sha(DATA/domain/"splits.npz"),
                  study=sha(CONFIG/"study.json"),source=sha(CONFIG/"sources.json"))
    write(OUT/domain/"graph.json",report)
    print(domain,report,flush=True)


def load_graph(domain):
    path = DATA/domain/"graph.npz"
    require(sha(path)==load(OUT/domain/"graph.json")["matrix"],"Adjacency changed")
    g = read(path)
    matrix = csr_matrix((g["data"],g["indices"],g["indptr"]),shape=tuple(g["shape"]))
    return matrix, g["support"], g["pop"], float(g["decay"])


def graph_features(g,req):
    """Explicit allowlist: input history, prior observation times and request time only."""
    matrix, support, pop, decay = g
    x = req["x"]
    unique, inverse = np.unique(x,axis=0,return_inverse=True)
    pred0, val0 = top_rows(matrix,unique,decay)
    pred, v = pred0[inverse],val0[inverse]
    old = last_items(x)
    h = np.r_[0.,np.log1p(support)][old]
    top = np.log1p(support[pred])
    n = (old!=0).sum(axis=1)
    weights = v/(v.sum(axis=1,keepdims=True)+1e-10)
    entropy = -(weights*np.log(weights+1e-12)).sum(axis=1)
    s = v[:,0]+1e-9
    cols = {"length":(x!=0).sum(axis=1), "last_support":h[:,0],
            "recent_support":h.sum(axis=1)/n,"max_support":h.max(axis=1),
            "last_degree":np.diff(matrix.indptr)[old[:,0]-1],
            "first_score":v[:,0],"margin":v[:,0]-v[:,1],
            "relative_margin":(v[:,0]-v[:,1])/s,"tenth_ratio":v[:,9]/s,
            "twentieth_ratio":v[:,19]/s,"score_mass":v.sum(axis=1),
            "positive":(v>0).sum(axis=1),"entropy":entropy,
            "leader_support":top[:,0],"front_support":top[:,:5].mean(axis=1),
            "tail_support":top[:,10:].mean(axis=1),"dispersion":top.std(axis=1),
            "repeat_candidates":((pred[:,:,None]+1==old[:,None,:]).any(axis=2)).sum(axis=1)}
    if "history_days" in req:
        dates = req["history_days"]
        require(np.all(dates.max(axis=1)<req["days"]),"Future history")
        cols.update(total=np.log1p(req["total"]),age=np.log1p(req["days"]-dates.max(axis=1)),
                    span=np.log1p(dates.max(axis=1)-dates[:,0]),
                    fraction_same_day=1-((np.diff(dates,axis=1)>0).sum(axis=1)+1)/(x>0).sum(axis=1))
    feats = np.column_stack(list(cols.values())).astype(np.float32)
    require(np.isfinite(feats).all(),"Invalid gate feature")
    return dict(pred=pred,features=feats,names=np.asarray(list(cols)),last=old[:,0]-1,
                margin=np.asarray(cols["margin"],dtype=np.float64))


def plain_request(r):
    return {k:r[k] for k in ("x","days","history_days","total") if k in r}


def cache(domain,part,all_graphs=False):
    req = requests(domain,part)
    g = load_graph(domain)
    before = plain_request(req)
    result = graph_features(g,before)
    other = {}
    if all_graphs:
        gram,support,_ = graph_inputs(domain)
        for tag,(e,d) in zip(KEYS,GRID):
            pred,_ = top_rows(adjacency(gram,support,e),req["x"],d)
            other[tag] = rank(pred,req["y"])
        tag = load(OUT/domain/"graph.json")["selected"]["tag"]
        np.testing.assert_array_equal(other[tag],rank(result["pred"],req["y"]))
    path = DATA/domain/f"graph_{part}.npz"
    store(path,**result,**other,history_hash=digest(req["x"]),adjacency=sha(DATA/domain/"graph.npz"))
    print("Graph cached",domain,part,len(req["x"]),flush=True)


def graph_cache(domain,part,r):
    c = read(DATA/domain/f"graph_{part}.npz")
    require(digest(r["x"])==str(c["history_hash"]) and str(c["adjacency"])==sha(DATA/domain/"graph.npz"),
            "Graph predictions no longer match the history or weights")
    return c


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domains",nargs="+",choices=NAMES)
    args = parser.parse_args()
    for domain in args.domains:
        choose_graph(domain)
        for split in ("tune","learn","calibrate"):
            cache(domain,split)
