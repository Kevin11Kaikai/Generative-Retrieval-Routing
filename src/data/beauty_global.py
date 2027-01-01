"""Strict global-time companion evaluation; no cross-user future training labels."""
import json
import numpy as np
from src.common import ROOT
from src.data.beauty import BASE,dump

def main():
    original=json.loads((BASE/'sequences.json').read_text(encoding='utf-8'));all_times=np.concatenate(original['timestamps'])
    t1=int(np.quantile(all_times,.8));t2=int(np.quantile(all_times,.9))
    catalog=sorted({i for seq,ts in zip(original['sequences'],original['timestamps']) for i,t in zip(seq,ts) if t<t1});mapping={item:j for j,item in enumerate(catalog)}
    sequences=[];timestamps=[];train=[];val=[];test=[];excluded={'validation_oov':0,'test_oov':0};pop=np.zeros(len(catalog),dtype=int)
    for u,(seq,ts) in enumerate(zip(original['sequences'],original['timestamps'])):
        filtered=[(mapping[i],t) for i,t in zip(seq,ts) if i in mapping];newseq=[x[0] for x in filtered];newts=np.array([x[1] for x in filtered]);sequences.append(newseq);timestamps.append(newts.tolist())
        for pos,(i,t) in enumerate(filtered):
            end=int(np.searchsorted(newts,t,side='left'))
            if t<t1:
                pop[i]+=1
                if end>0:train.append([u,pos,end])
        for name,low,high,dest in [('validation',t1,t2,val),('test',t2,np.iinfo(np.int64).max,test)]:
            for i,t in zip(seq,ts):
                if not low<=t<high:continue
                end=int(np.searchsorted(newts,t,side='left'))
                if end==0:continue
                if i not in mapping:excluded[name+'_oov']+=1;break
                positions=[p for p in range(end,len(newseq)) if newts[p]==t and newseq[p]==mapping[i]];dest.append([u,positions[0],end]);break
    directory=ROOT/'data/beauty_global';directory.mkdir(exist_ok=True)
    dump(directory/'sequences.json',{'sequences':sequences,'timestamps':timestamps,'user_ids':original['user_ids'],'asins':[original['asins'][i] for i in catalog],'titles':[original['titles'][i] for i in catalog],'popularity':pop.tolist()})
    np.savez_compressed(directory/'splits.npz',train=train,validation=val,test=test)
    np.save(directory/'semantic_ids.npy',np.load(BASE/'semantic_ids.npy')[catalog])
    info={'protocol':'Strict global event-time split at timestamp quantiles80/90; first evaluable event per user/window; all same-timestamp context excluded; training observed catalog only; no negatives or seen filtering. Shared frozen content tokenizer trained on metadata only (transductive metadata, no interaction labels).','train_before':t1,'validation_before':t2,'catalog_items':len(catalog),'train':len(train),'validation':len(val),'test':len(test),'excluded':excluded}
    dump(ROOT/'results/beauty/global_data_protocol.json',info);print(info,flush=True)
if __name__=='__main__':main()
