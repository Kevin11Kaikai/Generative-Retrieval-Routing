"""GRU4Rec-CE baseline. Layers and initialization adapted from RUCAIBox/RecBole.

Copyright (c) 2020 RUCAIBox. See RECBole_LICENSE.txt. Revision and changes in docs.
Use an ordinary nn.Module to avoid importing the framework's dataset and trainer.
"""
import argparse
import gc
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.common import seed_all
from src.evaluation.beauty_hybrid import metrics, rank, valid
from .io import NAMES, DATA, CONFIG, CKPT, OUT, load, require, write, sha, digest
from .training import P, checkpoint_subset, row_arrays, score_key, save_weights

G = load(CONFIG/"controls.json")["gru"]


class GRU4Rec(nn.Module):
    def __init__(self, n_items, dropout):
        super().__init__()
        dim = G["embedding_size"]
        hidden = G["hidden_size"]
        self.item_embedding = nn.Embedding(n_items+1, dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(dropout)
        self.gru_layers = nn.GRU(input_size=dim, hidden_size=hidden, num_layers=G["num_layers"],
                                 bias=False, batch_first=True)
        self.dense = nn.Linear(hidden, dim)
        nn.init.xavier_normal_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.gru_layers.weight_hh_l0)
        nn.init.xavier_uniform_(self.gru_layers.weight_ih_l0)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def forward(self, items):
        h = self.emb_dropout(self.item_embedding(items))
        seq, _ = self.gru_layers(h)
        last = (items > 0).sum(1)-1
        representation = self.dense(seq[torch.arange(len(items),device=items.device),last])
        return representation @ self.item_embedding.weight[1:].T


@torch.inference_mode()
def predict(model, x):
    model.eval()
    preds = []
    for start in range(0,len(x),G["batch"]):
        batch = torch.as_tensor(x[start:start+G["batch"]],device=model.item_embedding.weight.device)
        values, ix = model(batch).topk(P["top"], dim=1)
        require(bool(values.isfinite().all()), "Non-finite GRU4Rec logits")
        preds.append(ix.cpu().numpy())
    out = np.concatenate(preds).astype("int32")
    valid(out,model.item_embedding.num_embeddings-1)
    return out


def fit(domain, seed, dropout, data, rows, val):
    seed_all(seed)
    torch.set_float32_matmul_precision("high")
    tag = f"gru{int(dropout*100)}_{seed}"
    report = OUT/domain/"fits"/(tag+".json")
    folder = CKPT/domain/tag
    folder.mkdir(parents=True,exist_ok=True)
    ck = folder/"best.pt"
    vix = checkpoint_subset(len(val))
    cfg = dict(domain=domain,seed=seed,family="gru",dropout=dropout,model=G,
               training_sha256=sha(Path(__file__)),split_sha256=sha(DATA/domain/"splits.npz"),
               validation_index_sha256=digest(vix),train=len(rows),validation=len(vix),
               optimizer="Adam",device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if report.exists() and load(report).get("done"):
        r = load(report)
        require(r["config"]==cfg and sha(ck)==r["weights"]["best"], "GRU checkpoint mismatch")
        return
    train, y = row_arrays(data,rows)
    train, y = (torch.tensor(a,device="cuda") for a in (train,y))
    vx, vy = row_arrays(data,val[vix])
    model = GRU4Rec(len(data["asins"]),dropout).cuda()
    optim = torch.optim.Adam(model.parameters(),lr=G["lr"],fused=True)
    history, best, stale = [], None, 0
    for epoch in range(1,G["max_epochs"]+1):
        model.train()
        started = time.perf_counter()
        total = torch.zeros((),device="cuda")
        for ix in torch.randperm(len(train), device="cuda").split(G["batch"]):
            optim.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train[ix]),y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
            total += loss.detach()*len(ix)
        avg = float(total/len(train))
        require(np.isfinite(avg),"GRU4Rec diverged")
        row = dict(epoch=epoch,loss=avg,seconds=time.perf_counter()-started)
        history.append(row)
        if epoch==1 or epoch%G["eval_every"]==0:
            row["validation"] = metrics(rank(predict(model,vx),vy))
            if best is None or score_key(row)>score_key(best):
                best, stale = row, 0
                save_weights(model.state_dict(),ck)
            else:
                stale += 1
            print("VAL",domain,tag,row,flush=True)
            if epoch>=G["min_epochs"] and stale>=G["patience"]:
                break
    write(report,dict(config=cfg,best=best,history=history,params=sum(p.numel() for p in model.parameters()),
                      done=True,weights={"best":sha(ck)}))
    print("DONE",domain,tag,best,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains",nargs="+",choices=NAMES,default=list(NAMES))
    parser.add_argument("--seeds",nargs="+",type=int,default=P["seeds"])
    args = parser.parse_args()
    for category in args.domains:
        dataset = load(DATA/category/"catalog.json")
        with np.load(DATA/category/"splits.npz") as f:
            train_rows, validation = f["train"], f["validation"]
        for seed in args.seeds:
            for dropout in G["dropout_prob"]:
                fit(category,seed,dropout,dataset,train_rows,validation)
                gc.collect()
                torch.cuda.empty_cache()
