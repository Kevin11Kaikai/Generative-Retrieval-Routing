"""Serial end-to-end retrieval replay on validation requests. No label is loaded by a policy."""
import argparse
import gc
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from src.models.vector_beam import beam_generate
from src.evaluation.beauty_hybrid import fuse, valid
from . import routing
from .freeze import LOCK, verify_lock
from .graph import graph_features, plain_request, requests, load_graph, top_rows, graph_cache
from .io import DATA, NAMES, OUT, CKPT, sha, store, require, write, digest, load
from .learn import restore as load_policy
from .predict import P, prediction, restore, Beam, weights, policy_tag

COUNT, WARM, SEED, SAMPLE = 1024, 32, 2025, 1729
METHODS = ("graph","fusion","margin","learned")


class Replay:
    """B=1, fixed 80-token encoder buffer. Exactly one CUDA graph replay per invoked request."""
    @torch.inference_mode()
    def __init__(self,beam):
        self.beam=beam
        self.calls=0
        self.tokens=torch.as_tensor(beam.ix[[1]*P["history"]].reshape(1,-1),device="cuda")
        def forward():
            x=self.tokens
            return beam_generate(beam.model,x,x.ne(0).long(),beam.mask,beams=P["beam"],returns=P["top"])
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.capture=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.capture):
            self.output,self.values=forward()

    @torch.inference_mode()
    def __call__(self,x):
        self.tokens.copy_(torch.from_numpy(self.beam.ix[x].reshape(1,-1)))
        self.capture.replay()
        self.calls+=1
        # These blocking device-to-host transfers synchronize every actual expert call.
        row=self.beam.resolve(self.output.cpu().numpy(),self.values.cpu().numpy())
        valid(row,len(self.beam.codes))
        return row


class DenseReplay:
    """Capture the upstream pre-LN SASRec submodules with a tensor-only input adapter."""
    @torch.inference_mode()
    def __init__(self,model):
        self.calls=0
        self.model=model.eval()
        require(self.model.norm_first,"Expected pre-layer norm")
        self.items=torch.ones((1,P["history"]),dtype=torch.long,device="cuda")
        self.pos=torch.arange(1,P["history"]+1,device="cuda").view(1,-1)
        self.mask=torch.ones(P["history"],P["history"],dtype=torch.bool,device="cuda").triu(1)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.capture=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.capture):
            self.values,self.indices=self.forward()

    def logits(self,x):
        m=self.model
        valid=x.ne(0)
        z=m.emb_dropout(m.item_emb(x)*m.item_emb.embedding_dim**.5+m.pos_emb(self.pos*valid))
        for i,attn in enumerate(m.attention_layers):
            z=z.transpose(0,1)
            q=m.attention_layernorms[i](z)
            h,_=attn(q,q,q,attn_mask=self.mask)
            z=(z+h).transpose(0,1)
            z=z+m.forward_layers[i](m.forward_layernorms[i](z))
        normalized=m.last_layernorm(z)
        idx=(valid.sum(dim=1)-1).view(-1,1,1).expand(-1,1,normalized.shape[2])
        state=normalized.gather(1,idx).squeeze(1)
        return state @ m.item_emb.weight[1:].T

    def forward(self):
        return self.logits(self.items).topk(P["top"],dim=1)

    @torch.inference_mode()
    def __call__(self,x):
        self.items.copy_(torch.from_numpy(x))
        self.capture.replay()
        self.calls+=1
        ids=self.indices.cpu().numpy().astype(np.int32)
        require(np.isfinite(self.values.cpu().numpy()).all(),"Invalid dense prediction")
        valid(ids,self.model.item_num)
        return ids


def retrieve(mode,h,tie,graph,gate,policy,rrf,expert):
    """Return ten recommendations. No generated candidate is available before the decision."""
    if mode=="learned":
        which=policy["selected"]
        if which["method"]=="shrink_item":
            from .graph import last_items
            pred,_=top_rows(graph[0],h["x"],graph[3])
            value=gate["shrink_item"][last_items(h["x"])[:,0]-1]
        else:
            c=graph_features(graph,h)
            pred=c["pred"]
            value=routing.score(gate,routing.features(c),which["method"])
        use=bool(routing.apply_rule(value,tie,which["rule"])[0])
    else:
        pred,v=top_rows(graph[0],h["x"],graph[3])
        if mode=="margin":
            rule=next(r for r in policy["grid"] if r["method"]=="margin")["rule"]
            use=bool(routing.apply_rule(v[:,1]-v[:,0],tie,rule)[0])
        else:
            require(mode in ("graph","fusion"),"Unknown mode")
            use=mode=="fusion"
    if not use:
        return pred[:,:10]
    t=expert(h["x"])
    return fuse(t,pred,rrf["weight"],rrf["offset"])


def describe(ns):
    ms=ns.astype(float)/1e6
    p50,p95,p99=np.percentile(ms,[50,95,99])
    return dict(n=int(ms.size),mean_ms=float(ms.mean()),p50_ms=float(p50),p95_ms=float(p95),
                p99_ms=float(p99),serial_qps=float(1000/ms.mean()))


def summarize(arrays):
    report={}
    for i,key in enumerate(METHODS):
        mask=arrays["calls"][i]
        timing=arrays["ns"][i]
        require((timing>0).all() and np.all(mask==mask[0]),"Invalid replay")
        report[key]=dict(**describe(timing),calls_each_pass=int(mask[0].sum()),
                         rate=float(mask.mean()),rounds=[describe(row) for row in timing],
                         skipped=describe(timing[~mask]) if not mask.all() else None,
                         invoked=describe(timing[mask]) if mask.any() else None)
    for s in report.values():
        s["mean_speedup_vs_fusion"]=report["fusion"]["mean_ms"]/s["mean_ms"]
    return report


def run(domain,family="tiger"):
    verify_lock()
    tag=policy_tag(family)
    req=requests(domain,"calibrate")
    g=load_graph(domain)
    rrf=load(OUT/domain/"settings"/f"{tag}rrf_{SEED}.json")["selected"]
    gate,policy=load_policy(domain,SEED,family)
    rng=np.random.default_rng(SAMPLE)
    ix=rng.choice(len(req["x"]),COUNT,replace=False)
    histories=[{k:v[j:j+1] for k,v in plain_request(req).items()} for j in ix]
    ties=routing.ties("calibrate",len(req["x"]))[ix,None]
    c=graph_cache(domain,"calibrate",req)
    cut={k:c[k][ix] if k!="names" else c[k] for k in routing.features(c)}
    graph_ref=c["pred"][ix]
    desired={"graph":np.zeros(COUNT,bool),"fusion":np.ones(COUNT,bool)}
    for key,which in (("learned",policy["selected"]),("margin",next(v for v in policy["grid"] if v["method"]=="margin"))):
        desired[key]=routing.apply_rule(routing.score(gate,cut,which["method"]),ties[:,0],which["rule"])
    batched=prediction(domain,SEED,family,"calibrate",req["x"])[ix]
    codes=np.load(DATA/domain/"semantic_ids.npy")
    torch.set_float32_matmul_precision("high")
    net=restore(domain,SEED,family)
    expert=Replay(Beam(net,codes)) if family=="tiger" else DenseReplay(net)
    if family=="sasrec":
        check_dense(expert,req["x"][ix])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n=len(METHODS)
    ns=np.zeros((n,n,COUNT),dtype=np.uint64)
    calls=np.zeros_like(ns,dtype=bool)
    pred=np.empty((n,n,COUNT,10),np.int32)
    for rep in range(n):
        for j in np.roll(np.arange(n),-rep):
            mode=METHODS[j]
            args=(g,gate,policy,rrf,expert)
            for h,t in zip(histories[:WARM],ties[:WARM]):
                retrieve(mode,h,t,*args)
            torch.cuda.synchronize()
            for i,(h,t) in enumerate(zip(histories,ties)):
                before=expert.calls
                start=time.perf_counter_ns()
                ids=retrieve(mode,h,t,*args)
                elapsed=time.perf_counter_ns()-start
                ns[j,rep,i]=elapsed
                pred[j,rep,i]=ids[0]
                require(expert.calls-before in (0,1),"Extra call")
                calls[j,rep,i]=expert.calls>before
            np.testing.assert_array_equal(calls[j,rep],desired[mode])
            np.testing.assert_array_equal(pred[j,rep],pred[j,0])
            valid(pred[j,rep],len(codes))
            print("Replay",domain,mode,rep,describe(ns[j,rep]),flush=True)
    np.testing.assert_array_equal(pred[0,0],graph_ref[:,:10])
    for j in (2,3):
        np.testing.assert_array_equal(pred[j,0],np.where(calls[j,0,:,None],pred[1,0],pred[0,0]))
    replayed=np.concatenate([expert(h["x"]) for h in histories])
    np.testing.assert_array_equal(pred[1,0],fuse(replayed,graph_ref,rrf["weight"],rrf["offset"]))
    equal=(batched==replayed).all(axis=1)
    overlap=(batched[:,:,None]==replayed[:,None,:]).any(axis=2).mean()
    ref_fusion=fuse(batched,graph_ref,rrf["weight"],rrf["offset"])
    same_fusion=(pred[1,0]==ref_fusion).all(axis=1)
    same_top10=(batched[:,:10]==replayed[:,:10]).all(axis=1)
    arrays={"ns":ns,"calls":calls,"same_top20":equal,"same_fusion":same_fusion,"same_top10":same_top10}
    dest=OUT/domain/f"{tag}serving.npz"
    store(dest,**arrays)
    config=dict(domain=domain,split="calibrate",batch=1,sample=SAMPLE,n=COUNT,warmup_per_mode_per_pass=WARM,
                passes=n,order=list(METHODS),algorithm=policy["selected"]["method"],seed=SEED,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                sample_digest=digest(ix),sha256=sha(dest),lock=sha(LOCK),
                matched_top20_fraction=float(equal.mean()),mean_overlap=float(overlap),
                matched_top10_fraction=float(same_top10.mean()),matched_fusion_fraction=float(same_fusion.mean()),
                expert=family,model_bytes=weights(domain,SEED,family)[0].stat().st_size,
                output_digests={key:digest(pred[j,0]) for j,key in enumerate(METHODS)},
                timings=summarize(arrays),
                scope="All methods share the resident GPU process. Static CUDA graph, pre-loaded histories. Includes sparse graph, decision, expert when invoked, blocking transfers, ID validation and fusion. Excludes warmup, service queues and network.")
    write(dest.with_suffix(".json"),config)


@torch.inference_mode()
def check_dense(expert,x):
    n=min(256,len(x))
    source=x[:n].astype(np.int64)
    m=expert.model
    h=m.log2feats(source)
    rows=torch.arange(n,device=h.device)
    last=torch.tensor((source>0).sum(axis=1)-1,device=h.device)
    reference=h[rows,last] @ m.item_emb.weight[1:].T
    actual=expert.logits(torch.as_tensor(source,device=h.device))
    torch.testing.assert_close(actual,reference,atol=1e-5,rtol=1e-5)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--domains",nargs="+",choices=NAMES,default=list(NAMES))
    args=parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for d in args.domains:
            for kind in ("tiger","sasrec"):
                run(d,kind)
                gc.collect()
                torch.cuda.empty_cache()
