"""A standard item-cosine baseline fitted only to protocol training interactions."""
import argparse,json
import numpy as np
from scipy.sparse import csr_matrix,diags
from src.common import ROOT
from src.data.beauty import dump
from src.models.beauty_train import ranking_metrics

def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',choices=['upstream','global'],default='upstream');p.add_argument('--split',choices=['validation','test'],default='validation');args=p.parse_args()
    base=ROOT/'data'/('beauty' if args.protocol=='upstream' else 'beauty_global');data=json.loads((base/'sequences.json').read_text(encoding='utf-8'));splits=np.load(base/'splits.npz');nitems=len(data['asins'])
    if args.protocol=='global':cutoff=json.loads((ROOT/'results/beauty/global_data_protocol.json').read_text())['train_before']
    users=[];items=[]
    for u,seq in enumerate(data['sequences']):
        observed=seq[:-2] if args.protocol=='upstream' else [i for i,t in zip(seq,data['timestamps'][u]) if t<cutoff]
        for item in set(observed):users.append(u);items.append(item)
    x=csr_matrix((np.ones(len(users),dtype=np.float32),(users,items)),shape=(len(data['sequences']),nitems))
    norm=np.sqrt(np.asarray(x.power(2).sum(0)).ravel());inv=1/np.maximum(norm,1)
    cosine=(diags(inv)@x.T@x@diags(inv)).tocsr();cosine.setdiag(0);cosine.eliminate_zeros()
    # Retain K=100 neighbors per item; fixed a priori, no test tuning.
    for item in range(nitems):
        start,end=cosine.indptr[item:item+2];values=cosine.data[start:end]
        if len(values)>100:
            keep=np.argpartition(values,-100)[-100:];drop=np.ones(len(values),dtype=bool);drop[keep]=False;values[drop]=0
    cosine.eliminate_zeros();predictions=[];targets=[]
    for index in splits[args.split]:
        u,pos=index[:2];end=index[2] if len(index)>2 else pos;history=data['sequences'][u][max(0,end-5):end]
        score=np.asarray(cosine[history].sum(0)).ravel();predictions.append(np.argsort(-score,kind='stable')[:20].tolist());targets.append(data['sequences'][u][pos])
    result=ranking_metrics(predictions,targets);result.update({'n':len(targets),'method':'Training-only binary user-item cosine, diagonal zero, top100 neighbors/item, sum last5 similarities; full protocol catalog, no seen-item filtering; fixed a priori'})
    dump(ROOT/f'results/beauty/{args.protocol}_itemknn_{args.split}.json',result);print(result,flush=True)
if __name__=='__main__':main()
