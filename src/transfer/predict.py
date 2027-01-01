"""Full-catalog comparison with validated, prefix-deduplicated neural inference."""
import argparse
import gc
import time
import torch
import numpy as np
from src.models.vector_beam import beam_generate
from src.models.catalog_mask import CatalogMask
from src.evaluation.beauty_hybrid import metrics, rank, fuse, select, valid
from .training import P, tiger_model, sas_model, sas_predict, score_key, check_repos
from .gru import GRU4Rec, predict as gru_predict
from .graph import graph_cache, requests
from .io import CONFIG, DATA, OUT, CKPT, NAMES, load, write, require, sha, store, digest, read

DEV = ("tune","learn","calibrate")
TEST = ("test","future","late")


def choose(domain, seed, family):
    prefix = {"sasrec":"sas","gru":"gru","tiger":"tiger"}[family]
    variants = [""] if family=="tiger" else ["20","50"]
    candidates=[]
    for v in variants:
        name = f"{prefix}{v}_{seed}"
        record = load(OUT/domain/"fits"/(name+".json"))
        require(record.get("done") and record["config"]["seed"]==seed, "Incomplete fit "+name)
        require(record["config"]["split_sha256"]==sha(DATA/domain/"splits.npz"),"Split mismatch")
        best = max([r for r in record["history"] if "validation" in r],key=score_key)
        require(record["best"]==best,"Best epoch mismatch")
        candidates.append((name,record))
    return max(candidates,key=lambda pair:score_key(pair[1]["best"]))


def weights(domain,seed,family,which="best"):
    name,fit = choose(domain,seed,family)
    path = CKPT/domain/name/(which+".pt")
    require(sha(path)==fit["weights"][which], "Changed neural weights")
    return path,name,fit


def restore(domain,seed,family,which="best"):
    path,name,fit = weights(domain,seed,family,which)
    cfg = fit["config"]
    cat = load(OUT/domain/"catalog.json")
    if family=="sasrec":
        model=sas_model(cat["items"],cat["users"],cfg["dropout"])
    elif family=="gru":
        model=GRU4Rec(cat["items"],cfg["dropout"]).cuda()
    else:
        codes=np.load(DATA/domain/"semantic_ids.npy")
        require(digest(codes)==cfg["codes_sha256"],"Different tokenizer")
        model=tiger_model(codes)
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return model.eval()


class Beam:
    """Resolve only valid complete catalog paths; deduplicate inputs, never labels."""
    def __init__(self,model,codes):
        self.model=model.eval()
        self.codes=codes
        self.ix=np.vstack([np.zeros((1,4),dtype=np.int64),codes])
        self.mask=CatalogMask(codes,model.config.vocab_size,"cuda")
        self.mult=np.asarray([model.config.vocab_size**p for p in (3,2,1,0)],dtype=np.int64)
        hashes=codes @ self.mult
        self.mapping=np.argsort(hashes)
        self.hashes=hashes[self.mapping]
        require(len(np.unique(self.hashes))==len(codes),"Non-unique semantic IDs")

    def resolve(self,paths,scores):
        require(np.isfinite(scores).all() and (paths[:,0]==0).all() and (paths[:,-1]==1).all(),
                "Unmapped or non-finite path")
        keys=paths[:,1:5] @ self.mult
        pos=np.searchsorted(self.hashes,keys)
        require(np.all(pos<len(self.hashes)) and np.all(self.hashes[pos]==keys),"Invalid ID")
        return self.mapping[pos].reshape(-1,P["top"]).astype("int32")

    @torch.inference_mode()
    def predict(self,x,batch_size=96):
        require(x.min()>=0 and x.max()<=len(self.codes),"Catalog mismatch")
        lengths=(x>0).sum(axis=1)
        order=np.argsort(lengths,kind="stable")
        out=np.empty((len(x),P["top"]),dtype=np.int32)
        for j in range(0,len(x),batch_size):
            ix=order[j:j+batch_size]
            width=int(lengths[ix].max())
            tokens=torch.as_tensor(self.ix[x[ix,:width]].reshape(len(ix),-1),device="cuda")
            path,score=beam_generate(self.model,tokens,tokens.ne(0).long(),self.mask,beams=P["beam"],returns=P["top"])
            out[ix]=self.resolve(path.cpu().numpy(),score.cpu().numpy())
        valid(out,len(self.codes))
        return out


def prediction_path(domain,seed,family,part,which="best"):
    return DATA/domain/"pred"/f"{family}_{seed}_{which}_{part}.npz"


def prediction(domain,seed,family,part,x,which="best"):
    partfile=prediction_path(domain,seed,family,part,which)
    z=read(partfile)
    _,_,fit=weights(domain,seed,family,which)
    require(str(z["inputs"])==digest(x) and str(z["checkpoint"])==fit["weights"][which],
            f"Stale predictions {partfile.name}")
    valid(z["p"],load(OUT/domain/"catalog.json")["items"])
    require(z["p"].shape==(len(x),P["top"]), "Unaligned cache")
    return z["p"]


def predict_many(domain,seed,family,parts,which="best"):
    from .freeze import verify_lock
    if set(parts) & set(TEST):
        verify_lock()
    torch.set_float32_matmul_precision("high")
    file, name, fit=weights(domain,seed,family,which)
    summary=OUT/domain/"inference"/f"{family}_{seed}_{which}_{parts[0]}.json"
    arrays=[requests(domain,part)["x"] for part in parts]
    if summary.exists():
        details=load(summary)
        if details["parts"]==list(parts):
            for part,x in zip(parts,arrays):
                prediction(domain,seed,family,part,x,which)
                require(sha(prediction_path(domain,seed,family,part,which))==details["outputs"][part],"Cache hash mismatch")
            print("Already verified",domain,seed,family,parts,which,flush=True)
            return
    net=restore(domain,seed,family,which)
    unique,inverse=np.unique(np.concatenate(arrays),axis=0,return_inverse=True)
    print("Predict",domain,name,which,parts,len(unique),"unique histories",flush=True)
    started=time.perf_counter()
    if family=="tiger":
        beam=Beam(net,np.load(DATA/domain/"semantic_ids.npy"))
        ids=beam.predict(unique)
    elif family=="sasrec":
        ids=sas_predict(net,unique)
    else:
        ids=gru_predict(net,unique)
    elapsed=time.perf_counter()-started
    hashes={}
    offset=0
    for part,x in zip(parts,arrays):
        pred=ids[inverse[offset:offset+len(x)]]
        path=prediction_path(domain,seed,family,part,which)
        store(path,p=pred,inputs=digest(x),checkpoint=fit["weights"][which])
        hashes[part]=sha(path)
        offset+=len(x)
    require(offset==len(inverse),"Request count mismatch")
    info=dict(domain=domain,name=name,which=which,parts=list(parts),batch_tiger=96,checkpoint=sha(file),
              n=offset,unique=len(unique),outputs=hashes,prediction_seconds=elapsed)
    write(summary,info)
    print("Finished",name,parts,which,len(inverse),round(elapsed,2),flush=True)
    del net
    gc.collect()
    torch.cuda.empty_cache()


def policy_tag(family):
    return {"tiger":"","sasrec":"sas_"}[family]


def tune_fusion(domain,seed,family="tiger"):
    r=requests(domain,"tune")
    graph=graph_cache(domain,"tune",r)["pred"]
    t=prediction(domain,seed,family,"tune",r["x"])
    rows=[]
    for offset in P["offset"]:
        for w in P["fusion_weight"]:
            p=fuse(t,graph,w,offset)
            valid(p,load(OUT/domain/"catalog.json")["items"])
            rows.append(dict(weight=w,offset=offset,**metrics(rank(p,r["y"]))))
    summary = dict(n=len(t),domain=domain,seed=seed,selected=select(rows),candidates=rows,
                   graph=metrics(rank(graph,r["y"])),expert=family,standalone=metrics(rank(t,r["y"])))
    print("Fusion validation",domain,seed,family,summary["selected"],flush=True)
    write(OUT/domain/"settings"/f"{policy_tag(family)}rrf_{seed}.json",summary)


def run(domain,seed,stage):
    if stage=="development":
        from .freeze import LOCK
        require(not LOCK.exists(),"Development is already frozen")
        for family in ("tiger","sasrec"):
            predict_many(domain,seed,family,DEV)
            tune_fusion(domain,seed,family)
    else:
        for family in ("sasrec","gru","tiger"):
            predict_many(domain,seed,family,TEST)
        for ep in P["save_epochs"]:
            predict_many(domain,seed,"tiger",("test",),f"e{ep}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["development","heldout"])
    parser.add_argument("--domains",nargs="+",default=list(NAMES),choices=NAMES)
    parser.add_argument("--seeds",nargs="+",default=P["seeds"],type=int)
    args=parser.parse_args()
    check_repos()
    for seed in args.seeds:
        for target in args.domains:
            run(target,seed,args.stage)
