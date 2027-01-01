"""Prepare and fit an independent fourth category with the frozen base recipe."""
import argparse
import gc
from .io import ROOT, OUT, DATA, CONFIG, SOURCES, sha, raw, load, write, require
from .freeze import LOCK

D="games"
F=load(CONFIG/"games.json")
DEST=OUT/D
BASE=DATA/D
SEALED=DEST/"games_lock.json"


def setup():
    """Extend only the active process's download lookup. Never touch main-study files."""
    require(sha(CONFIG/"study.json")==F["old_study_sha256"],"Protocol mismatch")
    if LOCK.exists():
        from .freeze import verify_lock
        verify_lock()
    SOURCES["sources"][D]=F["source"]
    SOURCES["sha256"].update(F["sha256"])


def enrich():
    import ast
    import gzip
    data=load(BASE/"catalog.json")
    blank=load(DEST/"catalog.json")
    write(BASE/"plain/catalog.json",{"texts":data["texts"],"asins":data["asins"]})
    meta={}
    with gzip.open(raw("meta_Video_Games.json.gz"),"rt",encoding="utf8") as f:
        for line in f:
            m=ast.literal_eval(line)
            meta[m["asin"]]=(bool(m.get("title")),str(m.get("description") or ""))
    source=[meta[item] for item in data["asins"]]
    counts=dict(with_title=sum(v for v,_ in source),with_description=sum(bool(v) for _,v in source),
                replaced=sum(not t and bool(d) for t,d in source),unique_before=blank["unique_texts"])
    data["texts"]=[s if title or not desc else s.replace("title: Unknown product","description: "+desc,1)
                   for s,(title,desc) in zip(data["texts"],source)]
    write(BASE/"catalog.json",data)
    blank.update(catalog_sha256=sha(BASE/"catalog.json"),unique_texts=len(set(data["texts"])),
                 diagnostics=counts,plain_text_sha256=sha(BASE/"plain/catalog.json"))
    write(DEST/"catalog.json",blank)
    print("Description fallback",counts,blank["unique_texts"],flush=True)


def run(step):
    setup()
    require(not SEALED.exists(),"Study already sealed")
    if step in ("download","prepare"):
        for name in F["sha256"]:
            print("Verified",raw(name,step=="download").name,flush=True)
        if step=="prepare":
            from .prepare import initial
            initial(D)
            enrich()
        return
    import torch
    import numpy as np
    from . import training as train
    from . import gru
    train.check_repos()
    if step in ("tokenize","tokenize_plain"):
        from . import tokenize
        key=D if step=="tokenize" else D+"/plain"
        tokenize.encode([key])
        gc.collect()
        torch.cuda.empty_cache()
        tokenize.run(key)
        return
    dataset=load(BASE/"catalog.json")
    with np.load(BASE/"splits.npz") as f:
        data,val=f["train"],f["validation"]
    for seed in train.P["seeds"]:
        if step in ("tiger","all"):
            train.run(D,"tiger",seed)
            gc.collect()
            torch.cuda.empty_cache()
        if step in ("plain","all"):
            train.run(D,"tiger",seed,variant="plain")
            gc.collect()
            torch.cuda.empty_cache()
        if step in ("baselines","all"):
            for dropout in train.P["sasrec"]["dropout"]:
                train.run(D,"sasrec",seed,dropout=dropout)
                gc.collect()
                torch.cuda.empty_cache()
            for dropout in gru.G["dropout_prob"]:
                gru.fit(D,seed,dropout,dataset,data,val)
                gc.collect()
                torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=("download","prepare","tokenize","tokenize_plain","tiger","plain","baselines","all"))
    run(parser.parse_args().step)
