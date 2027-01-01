"""Pre-call incremental-utility prediction, calibration and honest budget accounting."""
import numpy as np
from src.evaluation.beauty_hybrid import rank, fuse, metrics
from .io import CONFIG, load, require, digest

P = load(CONFIG/"study.json")
R = load(CONFIG/"routing.json")
DCG = np.r_[0.,1/np.log2(np.arange(2,12))]
METHODS = R["options"]
SPLITS = ["learn","calibrate","future","late"]
BUDGETS = P["budgets"]


def utilities(r):
    return (r>0).astype(float), DCG[r]


def ties(part,n):
    """Break ties independently of outcome and source-file order."""
    return np.random.default_rng(P["router_seed"]+SPLITS.index(part)).random(n)


def at_budget(s, tie, q):
    """Choose exactly floor(n*q) in the batch and derive a threshold+tie rule."""
    s = np.asarray(s,dtype=float)
    require(s.ndim==1 and tie.shape==s.shape and np.isfinite(s).all(), "Priority scores")
    n = int(len(s)*q)
    require(0<n<len(s),"Degenerate budget")
    order = np.lexsort((tie,-s))
    use = np.zeros(len(s),bool)
    use[order[:n]]=True
    a,b = order[n-1],order[n]
    if s[a]==s[b]:
        cut = s[a]
        prob = (tie[a]+tie[b])/2
    else:
        cut, prob = (s[a]+s[b])/2,0.0
        if cut<=s[b] or cut>=s[a]:
            cut,prob=s[a],1.0
    rule = dict(threshold=float(cut),probability=float(prob))
    np.testing.assert_array_equal(apply_rule(s,tie,rule),use)
    return use, rule


def apply_rule(s,tie,rule):
    values = np.asarray(s,dtype=np.float64)
    return (values>rule["threshold"])|((values==rule["threshold"])&(tie<rule["probability"]))


def given_ranks(t,g,y,choice):
    mixed = fuse(t,g,choice["weight"],choice["offset"])
    return rank(g,y), rank(mixed,y)


def features(c):
    """Restrict learner inputs to prior observations and training-only graph lookups."""
    return {k:c[k] for k in ("features","names","last","margin")}


def make_tree(leaves):
    from sklearn.ensemble import HistGradientBoostingRegressor
    options = {k:v for k,v in R["trees"].items() if k!="max_leaf_nodes"}
    return HistGradientBoostingRegressor(max_leaf_nodes=leaves, random_state=P["router_seed"],**options)


def fit(c,g,f,n_items):
    """Each row has both outcomes computed offline. Signed discounts include rank changes."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x = c["features"].astype(np.float64)
    require(len(x)==len(g)==len(f) and np.isfinite(x).all(),"Training alignment")
    z = DCG[f]-DCG[g]
    last = c["last"]
    nums = np.bincount(last,minlength=n_items)
    sums = np.bincount(last,weights=z,minlength=n_items)
    prior = 50.
    item = (sums+prior*z.mean())/(nums+prior)
    static = int(list(c["names"]).index("total"))
    params = R["trees"]["max_leaf_nodes"]
    return dict(names=c["names"],shallow=make_tree(params[0]).fit(x,z),tree=make_tree(params[1]).fit(x,z),
                static=static,static_model=make_tree(params[0]).fit(x[:,:static],z),
                difficulty=make_tree(params[0]).fit(x,(g==0).astype(float)),
                ridge=make_pipeline(StandardScaler(),Ridge(alpha=R["ridge_alpha"])).fit(x,z),
                shrink_item=item,global_gain=float(z.mean()),training_rows=len(z),
                positive=int((z>0).sum()),negative=int((z<0).sum()),unchanged=int((z==0).sum()))


def score(model,c,method):
    """No G or F ground-truth utility, y or transformer outputs are passed."""
    require(np.array_equal(model["names"],c["names"]),"Feature order")
    if method=="shrink_item":
        return model["shrink_item"][c["last"]]
    if method=="blend":
        return .5*(score(model,c,"shallow")+score(model,c,"shrink_item"))
    if method=="margin":
        return -c["margin"].astype(np.float64)
    vals = c["features"].astype(np.float64)
    if method=="static":
        return model["static_model"].predict(vals[:,:model["static"]])
    return model[method].predict(vals)


def tune_gate(model, c, g, f):
    tie = ties("calibrate",len(g))
    rows=[]
    for method in METHODS+["margin","difficulty","static"]:
        priority=score(model,c,method)
        use,rule = at_budget(priority,tie,P["main_budget"])
        chosen = np.where(use,f,g)
        rows.append(dict(method=method,rule=rule,calls=int(use.sum()),n=len(g),priority=digest(priority),
                         **metrics(chosen)))
    best = max(rows[:len(METHODS)],key=lambda row:(row["NDCG@10"],row["Recall@10"]))
    return dict(selected=best,grid=rows,train={k:model[k] for k in
                ("training_rows","global_gain","positive","negative","unchanged")},
                features=model["names"].tolist(),train_objective=R["target"])


def random_metrics(g,f,q):
    a,b = metrics(g),metrics(f)
    return {k:(1-q)*a[k]+q*b[k] for k in a}


def summarize_policy(g,f,use):
    c = np.where(use,f,g)
    q = float(use.mean())
    m = metrics(c)
    random = random_metrics(g,f,q)
    for key,v in zip(("Recall@10","NDCG@10"),
                     ((f>0).astype(float)-(g>0).astype(float),DCG[f]-DCG[g])):
        np.testing.assert_allclose(m[key]-random[key], np.mean((use-q)*v),atol=1e-12)
    return dict(**m,n=len(g),calls=int(use.sum()),invocation=q,random=random,
                net_hits=int((c>0).sum()-(g>0).sum()),
                over_random={k:m[k]-random[k] for k in m})


def evaluate_gate(part,model,choice,c,g,f,other=None):
    """Compare equal-count policies. An oracle is for an offline upper bound only."""
    tie=ties(part,len(g))
    method = choice["selected"]["method"]
    predicted = score(model,c,method)
    methods = {"learned":predicted,"margin":score(model,c,"margin"),
               "difficulty":score(model,c,"difficulty"),"static":score(model,c,"static"),
               "oracle":DCG[f]-DCG[g]}
    if other is not None:
        methods["transfer"]=score(other,c,"shallow")
    masks, summaries = {}, {}
    for label,priority in methods.items():
        summaries[label]={}
        for budget in BUDGETS:
            use,_ = at_budget(priority,tie,budget)
            suffix = str(round(100*budget))
            masks[label+"_"+suffix]=use
            summaries[label][suffix]=summarize_policy(g,f,use)
    for method_name in METHODS:
        use,_=at_budget(score(model,c,method_name),tie,P["main_budget"])
        masks["candidate_"+method_name]=use
        summaries["candidate_"+method_name]=summarize_policy(g,f,use)
    for rule, label in [(choice["selected"],"stream"),
                        (next(v for v in choice["grid"] if v["method"]=="margin"),"stream_margin")]:
        priority=score(model,c,rule["method"])
        mask=apply_rule(priority,tie,rule["rule"])
        masks[label]=mask
        summaries[label]=summarize_policy(g,f,mask)
    np.testing.assert_array_equal(masks["candidate_"+method],masks["learned_50"])
    # Predicted-score deciles support a calibration diagnostic, not a hit probability.
    z=DCG[f]-DCG[g]
    groups=[]
    for ix in np.array_split(np.lexsort((tie,-predicted)),10):
        groups.append(dict(n=len(ix),predicted=float(predicted[ix].mean()),observed=float(z[ix].mean()),
                           graph_hit=float((g[ix]>0).mean()),gained=int((z[ix]>0).sum()),
                           lost=int((z[ix]<0).sum())))
    stats=dict(policies=summaries,deciles=groups,mse=float(np.mean((predicted-z)**2)),
               constant_mse=float(np.mean((model["global_gain"]-z)**2)),selected=method)
    return masks,stats,predicted
