"""Three independent seeds, fixed validation users, no test construction during fitting."""
import argparse
import copy
import gc
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.common import seed_all, upstream_models
from src.evaluation.beauty_hybrid import metrics, rank, valid
from src.models.beauty_train import Examples, evaluate
from .io import DATA, CKPT, OUT, ROOT, CONFIG, NAMES, load, require, digest, sha, write

P = load(CONFIG/"study.json")
SAS_COMMIT = "26a8fa880f312c3700f8dcca5512d5854b257f4e"
TIGER_COMMIT = "f1e30af675a8ffec47220f323581e4aed1aabafa"


def check_repos():
    for folder, expected in (("SASRec.pytorch", SAS_COMMIT), ("TIGER", TIGER_COMMIT)):
        base = ROOT/"upstream"/folder
        actual = subprocess.check_output(["git","-C",str(base),"rev-parse","HEAD"], text=True).strip()
        require(actual == expected, "Unexpected upstream revision")
        require(subprocess.call(["git","-C",str(base),"diff","--quiet","HEAD"]) == 0, "Upstream source changed")


def checkpoint_subset(n):
    require(n > P["checkpoint_users"], "Not enough independent tuning users")
    return np.sort(np.random.default_rng(P["checkpoint_users_seed"]).choice(n, P["checkpoint_users"], replace=False))


def row_arrays(data, indices):
    """Right padding is invisible to SASRec's causal last valid state. Zero is padding only."""
    n = len(indices)
    matrix = np.zeros((n, P["history"]), dtype=np.int64)
    target = np.empty(n, dtype=np.int64)
    for i, (u, pos) in enumerate(indices):
        seq = data["sequences"][u]
        h = seq[max(0, pos-P["history"]):pos]
        matrix[i,:len(h)] = h
        matrix[i,:len(h)] += 1
        target[i] = seq[pos]
    return matrix, target


def sas_model(n, num_users, dropout, device="cuda"):
    source = ROOT/"upstream/SASRec.pytorch/python/model.py"
    spec = importlib.util.spec_from_file_location("transfer_sas", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = P["sasrec"]
    args = SimpleNamespace(device=device, maxlen=P["history"], hidden_units=cfg["width"],
                           dropout_rate=dropout, norm_first=cfg["norm_first"],
                           num_heads=cfg["heads"], num_blocks=cfg["blocks"])
    model = mod.SASRec(num_users,n,args).to(device)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)
        model.item_emb.weight[0].zero_()
        model.pos_emb.weight[0].zero_()
    return model


def sas_logits(model, batch):
    length = (batch != 0).sum(axis=1)
    require((length > 0).all(), "Empty SASRec prefix")
    z = model.log2feats(batch[:,:int(length.max())].copy())
    last = z[torch.arange(len(z),device=z.device), torch.as_tensor(length-1,device=z.device)]
    return last @ model.item_emb.weight[1:].T


@torch.inference_mode()
def sas_predict(model, x):
    model.eval()
    groups = []
    for start in range(0,len(x),P["sasrec"]["batch"]):
        value, idx = sas_logits(model,x[start:start+P["sasrec"]["batch"]]).topk(P["top"],dim=1)
        require(bool(value.isfinite().all()), "SASRec scores")
        groups.append(idx.cpu().numpy())
    out = np.concatenate(groups).astype("int32")
    valid(out,model.item_num)
    return out


def tiger_config(codes):
    base = load(ROOT/"configs/beauty/reference.json")
    fields = "num_layers num_decoder_layers d_model d_ff num_heads d_kv dropout_rate pad_token_id eos_token_id feed_forward_proj"
    cfg = {k:base[k] for k in fields.split()}
    cfg["vocab_size"] = max(1026,int(codes.max()+1))
    return cfg


def tiger_model(codes):
    torch.set_float32_matmul_precision("high")
    return upstream_models()[1](tiger_config(codes)).model.cuda()


def batches(order, lengths, size):
    parts=[]
    for start in range(0,len(order),size*50):
        block = order[start:start+size*50]
        block = block[np.argsort(-lengths[block],kind="stable")]
        parts.extend(block[i:i+size] for i in range(0,len(block),size))
    np.random.shuffle(parts)
    return parts


def save_weights(obj, path):
    part = path.with_suffix(".part")
    torch.save(obj,part)
    os.replace(part,path)


def score_key(record):
    return (record["validation"]["NDCG@10"],record["validation"]["Recall@10"],-record["epoch"])


def run(domain, family, seed, dropout=0., smoke=False, variant=""):
    seed_all(seed)
    torch.set_float32_matmul_precision("high")
    folder = DATA/domain
    cfg = P[family]
    is_tiger = family == "tiger"
    label = family if is_tiger else f"sas{int(dropout*100)}"
    if variant:
        label += "_"+variant
    run_tag = f"{label}_{seed}"
    weights = CKPT/domain/run_tag
    report = OUT/domain/"fits"/f"{run_tag}.json"
    if smoke:
        weights = CKPT/"smoke"/domain/run_tag
        report = weights/"smoke.json"
    weights.mkdir(parents=True,exist_ok=True)
    info = load(OUT/domain/"catalog.json")
    for part in ("catalog","splits"):
        require(sha(folder/(part+(".json" if part=="catalog" else ".npz"))) == info[part+"_sha256"], part)
    data = load(folder/"catalog.json")
    with np.load(folder/"splits.npz") as f:
        rows, val = f["train"], f["validation"]
    vix = checkpoint_subset(len(val))
    if smoke:
        rows, vix = rows[:1536], vix[:128]
    if is_tiger:
        codes = np.load(folder/variant/"semantic_ids.npy")
        require(digest(codes)==load(OUT/domain/variant/"tokenizer.json")["codes"],"SID cache mismatch")
        model = tiger_model(codes)
        train = Examples(data,rows,codes)
        lengths = train.lengths
        held = Examples(data,val[vix],codes)
        def predict():
            scores, _ = evaluate(model,held,codes,beams=P["beam"])
            return {k:scores[k] for k in ["Recall@5","NDCG@5","Recall@10","NDCG@10"]}
    else:
        model = sas_model(len(data["asins"]),len(data["sequences"]),dropout)
        train, target = row_arrays(data,rows)
        y = torch.tensor(target,device="cuda")
        lengths = np.sum(train > 0,axis=1)
        vx, vy = row_arrays(data,val[vix])
        def predict():
            return metrics(rank(sas_predict(model,vx),vy))
    run_cfg = dict(domain=domain,family=family,seed=seed,dropout=dropout if not is_tiger else .1,
                   model=tiger_config(codes) if is_tiger else cfg,train=len(rows),validation=len(vix),
                   validation_index_sha256=digest(vix),split_sha256=info["splits_sha256"],
                   codes_sha256=digest(codes) if is_tiger else None,
                   optimizer="Adam",lr=cfg["lr"],batch=cfg["batch"],epochs=2 if smoke else P["epochs"],
                   protocol=sha(CONFIG/"study.json"),training_sha256=sha(Path(__file__)),
                   params=sum(p.numel() for p in model.parameters()),device=torch.cuda.get_device_name(),
                   torch=str(torch.__version__),cuda=str(torch.version.cuda),autocast_bf16=is_tiger,
                   commit=TIGER_COMMIT if is_tiger else SAS_COMMIT)
    if report.exists() and not smoke:
        old = load(report)
        require(old["config"]==run_cfg, f"Run configuration changed {run_tag}")
        if old.get("done"):
            require(sha(weights/"best.pt")==old["weights"]["best"], "Best checkpoint")
            print("Complete",domain,run_tag,flush=True)
            return
    optim = torch.optim.Adam(model.parameters(),lr=cfg["lr"],fused=True)
    best, stale, history = None, 0, []
    last = weights/"last.pt"
    if last.exists() and not smoke:
        saved = torch.load(last, map_location="cpu",weights_only=True)
        require(saved["config"]==run_cfg,"Checkpoint configuration changed")
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optim"])
        history,best,stale = saved["history"],saved["best"],saved["stale"]
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["gpu"])
        del saved
    print("BEGIN",run_cfg,"start_epoch",len(history),flush=True)
    for epoch in range(len(history)+1,run_cfg["epochs"]+1):
        if (not is_tiger and len(history)>=cfg["min_epochs"] and stale>=cfg["validation_patience"]):
            break
        # A reproducible within-epoch generator makes restarts independent of earlier RNG consumption.
        np.random.seed(seed*1000+epoch)
        model.train()
        started = time.perf_counter()
        order = np.random.permutation(len(rows))
        total = torch.zeros((),device="cuda")
        n = 0
        for ix in batches(order,lengths,cfg["batch"]):
            optim.zero_grad(set_to_none=True)
            if is_tiger:
                x,mask,labels=train.batch(ix)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss = model(input_ids=x, attention_mask=mask,labels=labels,use_cache=False).loss
            else:
                scores = sas_logits(model,train[ix])
                labels = y[torch.as_tensor(ix,device="cuda")]
                loss = F.cross_entropy(scores,labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
            n += len(ix)
            total += loss.detach()*len(ix)
        mean = float(total/n)
        require(n==len(rows) and math.isfinite(mean), "Invalid training progress")
        rec = dict(epoch=epoch,loss=mean,seconds=time.perf_counter()-started)
        history.append(rec)
        if epoch==1 or epoch%P["eval_every"]==0 or smoke:
            then = time.perf_counter()
            rec["validation"] = predict()
            rec["validation_seconds"] = time.perf_counter()-then
            if best is None or score_key(rec)>score_key(best):
                best = copy.deepcopy(rec)
                stale = 0
                save_weights(model.state_dict(),weights/"best.pt")
            else:
                stale += 1
            if epoch in P["save_epochs"]:
                save_weights(model.state_dict(),weights/f"e{epoch}.pt")
            print("VAL",domain,run_tag,rec,"best",best["epoch"],flush=True)
            save_weights(dict(config=run_cfg,model=model.state_dict(),optim=optim.state_dict(),
                              history=history,best=best,stale=stale,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),last)
            write(report,dict(config=run_cfg,history=history,best=best,done=False))
    ck = {f.stem:sha(f) for f in sorted(weights.glob("*.pt")) if f!=last}
    if is_tiger and not smoke:
        require(all(f"e{ep}" in ck for ep in P["save_epochs"]), "Missing fixed budgets")
    write(report,dict(config=run_cfg,history=history,best=best,weights=ck,done=True))
    print("DONE",domain,run_tag,best,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--domains",nargs="+",choices=NAMES,default=list(NAMES))
    parser.add_argument("--seeds",nargs="+",type=int,default=P["seeds"])
    parser.add_argument("--family",choices=["tiger","sasrec","both"],default="both")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--variant",default="")
    args=parser.parse_args()
    require(torch.cuda.is_available(),"NVIDIA GPU required for training")
    check_repos()
    for seed in args.seeds:
        for domain in args.domains:
            if args.family in ("tiger","both"):
                run(domain,"tiger",seed,smoke=args.smoke,variant=args.variant)
                gc.collect()
                torch.cuda.empty_cache()
            if args.family in ("sasrec","both"):
                for dropout in P["sasrec"]["dropout"]:
                    run(domain,"sasrec",seed,dropout=dropout,smoke=args.smoke)
                    gc.collect()
                    torch.cuda.empty_cache()
