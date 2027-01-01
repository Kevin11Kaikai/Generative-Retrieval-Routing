"""Small development-only integration check for a saved intermediate checkpoint."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.evaluation.beauty_hybrid import rank, metrics, fuse
from src.models.vector_beam import beam_generate
from . import routing
from .training import tiger_model, P
from .graph import requests, graph_cache, graph_features, plain_request, load_graph
from .io import DATA,CKPT,load,OUT,write,require
from .predict import Beam


def run(domain="toys",seed=2025,ep=25):
    codes=np.load(DATA/domain/"semantic_ids.npy")
    model=tiger_model(codes)
    path=CKPT/domain/f"tiger_{seed}"/f"e{ep}.pt"
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    beam=Beam(model,codes)
    rows={}
    info=dict(domain=domain,seed=seed,epoch=ep,purpose="Development-only smoke, fixed intermediate weights. Excluded from selection and claims.")
    for part in ("learn","calibrate"):
        r=requests(domain,part)
        c=graph_cache(domain,part,r)
        ix=np.random.default_rng(27).choice(len(r["x"]),4096,replace=False)
        h={k:v[ix] for k,v in plain_request(r).items()}
        result=graph_features(load_graph(domain),h)
        for k in ("features","margin","last","pred"):
            np.testing.assert_array_equal(result[k],c[k][ix])
        x,y=h["x"],r["y"][ix]
        u,i=np.unique(x,axis=0,return_inverse=True)
        t=beam.predict(u)[i]
        g,f=routing.given_ranks(t,result["pred"],y,dict(weight=.5,offset=10))
        rows[part]=(routing.features(result),g,f)
        info[part]=dict(n=len(y),mapped=int((y>=0).sum()),unique=len(u),graph=metrics(g),fusion=metrics(f))
        # Independent tuple map against the integer path lookup on a uniform length batch.
        pick=u[(u!=0).sum(axis=1)==1][:32]
        tokens=torch.as_tensor(codes[pick[:,0]-1],device="cuda")
        paths,scores=beam_generate(model,tokens,tokens.ne(0).long(),beam.mask,beams=P["beam"],returns=P["top"])
        lookup={tuple(v):k for k,v in enumerate(codes)}
        expected=np.asarray([lookup[tuple(v[1:5])] for v in paths.cpu().numpy()]).reshape(len(pick),20)
        np.testing.assert_array_equal(beam.resolve(paths.cpu().numpy(),scores.cpu().numpy()),expected)
    with threadpool_limits(limits=2):
        model=routing.fit(*rows["learn"],n_items=len(codes))
        settings=routing.tune_gate(model,*rows["calibrate"])
        decisions,stats,_=routing.evaluate_gate("calibrate",model,settings,*rows["calibrate"],other=model)
        np.testing.assert_array_equal(decisions["stream"],decisions["learned_50"])
        require(int(decisions["stream"].sum())==2048,"Calls")
    info["calls"]=2048
    info["n_features"]=len(settings["features"])
    info["signed_train_counts"]=[model["positive"],model["negative"],model["unchanged"]]
    print("SMOKE OK",info,flush=True)
    write(OUT/"development_smoke.json",info)


if __name__=="__main__":
    run()
