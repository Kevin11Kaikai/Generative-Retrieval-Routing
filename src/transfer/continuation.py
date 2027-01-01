"""Controlled continuation of one TIGER seed. Never exports a test checkpoint."""
import argparse
import gc
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from src.common import seed_all
from src.models.beauty_train import Examples, evaluate
from .io import CONFIG, DATA, CKPT, OUT, ROOT, NAMES, load, sha, digest, require, write
from .training import P, batches, tiger_model, checkpoint_subset, save_weights, check_repos
from .freeze import LOCK

CONFIG_PATH=CONFIG/"continuation.json"
C=load(CONFIG_PATH)


def lr_for(step,kind):
    require(kind in C["schedules"] and 1<=step<=C["additional_epochs"],"Continuation step")
    if kind=="constant":
        return C["start_lr"]
    phase=(step-1)/(C["additional_epochs"]-1)
    return C["end_lr"]+0.5*(C["start_lr"]-C["end_lr"])*(1+math.cos(math.pi*phase))


def check_alignment(a,b):
    require(a["origin"]==b["origin"],"Different initial fit")
    for x,y in zip(a["steps"],b["steps"],strict=True):
        for key in ("epoch","order","cpu","gpu"):
            require(x[key]==y[key],f"Unpaired branches at {x['epoch']} in {key}")
    require(a["steps"][0]["lr"]==b["steps"][0]["lr"],"First step learning rate")
    require(abs(a["steps"][0]["loss"]-b["steps"][0]["loss"])<1e-3,"First epoch should agree")


def run(domain,kind):
    seed=C["seed"]
    seed_all(seed)
    start=C["restore_epoch"]
    base=CKPT/domain/f"tiger_{seed}"
    initial=base/"last.pt"
    fit=load(OUT/domain/"fits"/f"tiger_{seed}.json")
    orig=fit["config"]
    require(fit["done"] and fit["history"][-1]["epoch"]==start==P["epochs"],"Fit incomplete")
    require(orig["seed"]==seed and orig["lr"]==C["start_lr"], "Unexpected training config")
    require(orig["training_sha256"]==sha(ROOT/"src/transfer/training.py"),"Training code changed")
    tmp=CKPT/domain/f"continuation_{kind}.pt"
    out=OUT/domain/f"continuation_{kind}.json"
    cfg=dict(origin=sha(initial),config=sha(CONFIG_PATH),code=sha(Path(__file__)),branch=kind,domain=domain,
             base_validation=fit["history"][-1]["validation"],seed=seed,start=start,
             original_weight=fit["weights"][f"e{start}"])
    if out.exists():
        prior=load(out)
        require(prior["config"]==cfg,"Different continuation run")
        if prior.get("done"):
            print("Complete",domain,kind,flush=True)
            return prior
    folder=DATA/domain
    info=load(OUT/domain/"catalog.json")
    require(info["catalog_sha256"]==sha(folder/"catalog.json") and info["splits_sha256"]==sha(folder/"splits.npz"),
            "Continuing on different data")
    codes=np.load(folder/"semantic_ids.npy")
    require(digest(codes)==orig["codes_sha256"],"Tokenizer changed")
    data=load(folder/"catalog.json")
    with np.load(folder/"splits.npz") as f:
        train_rows,val=f["train"],f["validation"]
    idx=checkpoint_subset(len(val))
    require(digest(idx)==orig["validation_index_sha256"],"Validation subset changed")
    train=Examples(data,train_rows,codes)
    validation=Examples(data,val[idx],codes)
    net=tiger_model(codes)
    optim=torch.optim.Adam(net.parameters(),lr=orig["lr"],fused=True)
    if tmp.exists():
        s=torch.load(tmp,map_location="cpu",weights_only=True)
        require(s["config"]==cfg,"Checkpoint provenance changed")
        steps=s["steps"]
    else:
        s=torch.load(initial,map_location="cpu",weights_only=True)
        require(s["config"]==orig and s["history"]==fit["history"],"Wrong restored Adam state")
        target=torch.load(base/f"e{start}.pt",map_location="cpu",weights_only=True)
        require(all(torch.equal(a,s["model"][k]) for k,a in target.items()),"Weight mismatch at branch")
        del target
        steps=[]
    net.load_state_dict(s["model"])
    optim.load_state_dict(s["optim"])
    torch.set_rng_state(s["cpu"])
    torch.cuda.set_rng_state(s["gpu"])
    del s
    print("CONTINUE",domain,kind,start+len(steps),flush=True)
    for j in range(len(steps)+1,C["additional_epochs"]+1):
        epoch=start+j
        np.random.seed(seed*1000+epoch)
        rate=lr_for(j,kind)
        for group in optim.param_groups:
            group["lr"]=rate
        net.train()
        started=time.perf_counter()
        groups=batches(np.random.permutation(len(train)),train.lengths,orig["batch"])
        total=torch.zeros((),device="cuda")
        n=0
        row=dict(epoch=epoch,lr=rate,order=digest(np.concatenate(groups)),
                 cpu=digest(torch.get_rng_state().numpy()),gpu=digest(torch.cuda.get_rng_state().numpy()))
        for ii in groups:
            optim.zero_grad(set_to_none=True)
            x,mask,y=train.batch(ii)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=net(input_ids=x,attention_mask=mask,labels=y,use_cache=False).loss
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optim.step()
            total+=loss.detach()*len(ii)
            n+=len(ii)
        row["loss"]=float(total/n)
        row["seconds"]=time.perf_counter()-started
        require(n==len(train) and np.isfinite(row["loss"]),"Bad continuation")
        steps.append(row)
        if j%C["validation_every"]==0:
            scores,_=evaluate(net,validation,codes,beams=P["beam"])
            row["validation"]={k:scores[k] for k in cfg["base_validation"]}
            print("CONTINUATION",domain,kind,epoch,rate,row["loss"],row["validation"],flush=True)
            save_weights(dict(config=cfg,steps=steps,model=net.state_dict(),optim=optim.state_dict(),
                              cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),tmp)
            write(out,dict(config=cfg,origin=cfg["origin"],steps=steps,done=False))
    report=dict(config=cfg,origin=cfg["origin"],steps=steps,done=True)
    write(out,report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--domains",nargs="+",default=list(NAMES),choices=NAMES)
    args=parser.parse_args()
    require(not LOCK.exists(),"Study already sealed")
    check_repos()
    for category in args.domains:
        branches=[]
        for schedule in C["schedules"]:
            branches.append(run(category,schedule))
            gc.collect()
            torch.cuda.empty_cache()
        check_alignment(*branches)
        print("Paired continuation verified",category,flush=True)
