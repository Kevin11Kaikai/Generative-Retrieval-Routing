"""Shared reproducible experiment utilities; upstream model code stays unchanged."""
import json, sys, random, hashlib
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]

def save(path, obj):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)

def upstream_models():
    sys.path.insert(0, str(ROOT/'upstream/TIGER/rqvae'))
    from models.rqvae import RQVAE
    sys.path.insert(0, str(ROOT/'upstream/TIGER/model'))
    import importlib.util
    spec = importlib.util.spec_from_file_location('upstream_tiger', ROOT/'upstream/TIGER/model/main.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return RQVAE, mod.TIGER

def metrics(predictions, targets):
    ranks = np.array([next((j+1 for j,p in enumerate(ps) if p==t), 100000) for ps,t in zip(predictions, targets)])
    out = {}
    for k in [5,10]:
        out[f'Recall@{k}'] = float(np.mean(ranks<=k))
        out[f'NDCG@{k}'] = float(np.mean(np.where(ranks<=k, 1/np.log2(ranks+1), 0)))
    out['HitRate@10'] = out['Recall@10']
    return out

def batch(rows, codes):
    histories = [codes[r['history'][-10:]].flatten().tolist() for r in rows]
    x = torch.zeros(len(rows), max(map(len,histories)), dtype=torch.long)
    for i,h in enumerate(histories): x[i,:len(h)] = torch.tensor(h)
    y = torch.tensor([codes[r['target']].tolist()+[1] for r in rows])
    return x, x.ne(0).long(), y

class CatalogDecoder:
    def __init__(self, codes):
        self.codes = codes
        self.lookup = {tuple(c): i for i,c in enumerate(codes.tolist())}
        self.trie = {}
        for c in codes.tolist():
            for j in range(len(c)+1):
                self.trie.setdefault(tuple(c[:j]), set()).add(c[j] if j<len(c) else 1)
    def allowed(self, batch_id, prefix):
        return sorted(self.trie[tuple(prefix.tolist()[1:])])
    @torch.inference_mode()
    def predict(self, model, rows, confidence=True):
        x,mask,_ = batch(rows,self.codes)
        output = model.generate(input_ids=x,attention_mask=mask,num_beams=10,num_return_sequences=10,
            max_new_tokens=5,prefix_allowed_tokens_fn=self.allowed,
            return_dict_in_generate=True,output_scores=True,length_penalty=1.0,use_cache=True)
        seq=output.sequences.reshape(len(rows),10,-1)
        predictions=[[self.lookup[tuple(s[1:5].tolist())] for s in group] for group in seq]
        assert all(len(set(p))==10 for p in predictions)
        result=[]
        if confidence:
            # Teacher forcing the generated top-1 path gives original full-vocabulary entropy/log likelihood.
            y=seq[:,0,1:].contiguous()
            logits=model(input_ids=x,attention_mask=mask,labels=y).logits
            logp=logits.log_softmax(-1)
            ll=logp.gather(-1,y.unsqueeze(-1)).squeeze(-1).mean(-1)
            entropy=-(logp.exp()*logp).sum(-1).mean(-1)
            scores=output.sequences_scores.reshape(len(rows),10)
            result=[{'log_probability':float(ll[i]),'negative_entropy':float(-entropy[i]),
                     'margin':float(scores[i,0]-scores[i,1])} for i in range(len(rows))]
        return predictions,result
