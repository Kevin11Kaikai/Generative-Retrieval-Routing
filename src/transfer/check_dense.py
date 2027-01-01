"""Verify the dense serving adapter against the unchanged upstream implementation."""
import numpy as np
import torch
from .serve import DenseReplay, check_dense
from .predict import restore, sas_predict
from .graph import requests
from .io import NAMES, require


@torch.inference_mode()
def validate(d):
    x=requests(d,"calibrate")["x"]
    model=restore(d,2025,"sasrec")
    engine=DenseReplay(model)
    ix=np.r_[np.arange(128),np.argsort(-np.count_nonzero(x,axis=1))[:128]]
    xs=x[ix]
    check_dense(engine,xs)
    fast=np.concatenate([engine(row[None,:]) for row in xs])
    ref=sas_predict(model,xs)
    overlap=(fast[:,:,None]==ref[:,None,:]).any(axis=2).mean()
    require(overlap>.98,"Different recommendations from the dense serving engine")
    print(d,len(xs),float(overlap),float((fast==ref).all(axis=1).mean()),flush=True)


if __name__=="__main__":
    torch.set_float32_matmul_precision("high")
    for domain in NAMES:
        validate(domain)
