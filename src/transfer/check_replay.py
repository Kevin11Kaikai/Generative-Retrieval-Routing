"""Exercise the GPU serving code before outcome evaluation, without policy selection."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .io import DATA, CKPT, require
from .training import tiger_model
from .predict import Beam
from .graph import requests, graph_cache, plain_request, load_graph
from .serve import Replay, retrieve
from . import routing
from src.evaluation.beauty_hybrid import fuse


def check():
    domain="toys"
    codes=np.load(DATA/domain/"semantic_ids.npy")
    model=tiger_model(codes)
    model.load_state_dict(torch.load(CKPT/domain/"tiger_2025/e25.pt",weights_only=True,map_location="cpu"))
    beam=Beam(model,codes)
    expert=Replay(beam)
    g=load_graph(domain)
    r=requests(domain,"calibrate")
    c=graph_cache(domain,"calibrate",r)
    ix=np.random.default_rng(42).choice(len(r["x"]),160,replace=False)
    v={k:value[ix] if k!="names" else value for k,value in routing.features(c).items()}
    req=plain_request(r)
    p=c["pred"][ix]
    rows=[{k:arr[i:i+1] for k,arr in req.items()} for i in ix]
    gen=np.concatenate([expert(h["x"]) for h in rows])
    eager=beam.predict(req["x"][ix])
    same=(gen==eager).all(axis=1).sum()
    overlap=(gen[:,:,None]==eager[:,None,:]).any(axis=2).mean()
    require(overlap>.95,"Unexpected disagreement between two GPU paths")
    fusion=fuse(gen,p,.5,10)
    cfg=dict(weight=.5,offset=10)
    # No observed labels in this execution test. Vary the binary target only to
    # ensure that none of the candidate gate implementations always routes.
    base=~(np.arange(len(ix))%2==0)
    tree=routing.fit(v,base.astype(int),(~base).astype(int),len(codes))
    test_tie=routing.ties("calibrate",len(ix))
    for method in routing.METHODS+["margin"]:
        values=routing.score(tree,v,method)
        calls,rule=routing.at_budget(values,test_tie,.5)
        selected=dict(method=method,rule=rule)
        policy=dict(selected=selected,grid=[selected])
        mode="margin" if method=="margin" else "learned"
        before=expert.calls
        pred=[retrieve(mode,h,np.array([t]),g,tree,policy,cfg,expert) for h,t in zip(rows,test_tie)]
        require(expert.calls-before==calls.sum(),"Unexpected GPU call count")
        np.testing.assert_array_equal(np.concatenate(pred),np.where(calls[:,None],fusion,p[:,:10]))
    print("GPU execution contracts passed.",len(ix),"histories",same,"identical lists, overlap",overlap,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        check()
