"""Prepare original Amazon Beauty data without review-text or held-out-label features."""
import ast,gzip,json,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.common import ROOT
BASE=ROOT/'data/beauty'
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def prepare():
    users=defaultdict(list);items={};interactions=0
    raw=BASE/'raw/reviews_Beauty_5.json.gz'
    with gzip.open(raw,'rt',encoding='utf-8') as f:
        for order,line in enumerate(f):
            r=json.loads(line);asin=r['asin']
            if asin not in items:items[asin]=len(items)
            users[r['reviewerID']].append((int(r['unixReviewTime']),order,items[asin]));interactions+=1
    assert len(users)==22363 and len(items)==12101 and interactions==198502
    sequences=[];timestamps=[];user_ids=[];train=[];validation=[];test=[];ties={'validation':0,'test':0}
    for uid,events in users.items():
        events.sort(key=lambda e:(e[0],e[1]));ts=[e[0] for e in events];seq=[e[2] for e in events]
        user=len(sequences);sequences.append(seq);timestamps.append(ts);user_ids.append(uid)
        # Standard upstream benchmark: all training prefixes, no max-prefix cap.
        for position in range(1,len(seq)-2):train.append([user,position])
        validation.append([user,len(seq)-2]);test.append([user,len(seq)-1])
        ties['validation']+=ts[-3]==ts[-2];ties['test']+=ts[-2]==ts[-1]
    titles=['']*len(items);texts=['']*len(items);meta_found=0
    with gzip.open(BASE/'raw/meta_Beauty.json.gz','rt',encoding='utf-8') as f:
        for line in f:
            r=ast.literal_eval(line)
            if r.get('asin') not in items:continue
            i=items[r['asin']];title=str(r.get('title') or 'Unknown product');titles[i]=title
            # Do not incorporate salesRank, reviews, or also_bought: they encode future behavior.
            texts[i]=f"title: {title}\nbrand: {r.get('brand','')}\ncategories: {r.get('categories',[])}"
            meta_found+=1
    for i in range(len(items)):
        if not texts[i]:texts[i]='Unknown product';titles[i]='Unknown product'
    pop=np.bincount([i for seq in sequences for i in seq[:-2]],minlength=len(items))
    dump(BASE/'sequences.json',{'sequences':sequences,'timestamps':timestamps,'user_ids':user_ids,'asins':list(items),'titles':titles,'texts':texts,'popularity':pop.tolist()})
    np.savez_compressed(BASE/'splits.npz',train=np.array(train),validation=np.array(validation),test=np.array(test))
    info={'dataset':'Amazon Beauty 2014 5-core','users':len(users),'items':len(items),'interactions':interactions,'train_examples':len(train),'validation_examples':len(validation),'test_examples':len(test),'metadata_records_found':meta_found,'boundary_timestamp_ties':ties,
          'protocol':'Upstream per-user leave-last-two benchmark, stable input-order tie break, full 12101-item catalog, no negative sampling, no seen filtering. No user validation/test targets used as training labels. Item metadata catalog is transductive. NOT a globally time-disjoint online simulation: another user may train at a later timestamp; timestamp ties do not establish causal order. Report strictly earlier-target subset separately. Do not compare numerically with old MovieLens global split.',
          'features':'sentence-t5-base(title, brand, categories); exclude salesRank, price, review text and behavioral related-item fields; static metadata snapshot has no historical version guarantee',
          'raw_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE/'raw').glob('*.gz')}}
    dump(ROOT/'results/beauty/data_protocol.json',info);print(info,flush=True)
if __name__=='__main__':prepare()
