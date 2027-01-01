"""GPU-vectorized equivalent of catalog trie constraints."""
import numpy as np
import torch
from transformers import LogitsProcessor

class CatalogMask(LogitsProcessor):
    def __init__(self,codes,vocab_size,device):
        self.radix=vocab_size;self.tables=[];self.keys=[]
        for depth in range(4):
            prefix=np.zeros(len(codes),dtype=np.int64)
            for j in range(depth):prefix=prefix*vocab_size+codes[:,j]
            keys,inverse=np.unique(prefix,return_inverse=True)
            table=np.zeros((len(keys),vocab_size),dtype=bool);table[inverse,codes[:,depth]]=True
            self.keys.append(torch.tensor(keys,device=device));self.tables.append(torch.tensor(table,device=device))
        self.eos=torch.zeros(1,vocab_size,dtype=torch.bool,device=device);self.eos[:,1]=True
    def __call__(self,input_ids,scores):
        depth=input_ids.shape[1]-1
        if depth==4:return scores.masked_fill(~self.eos,-torch.inf)
        key=torch.zeros(len(input_ids),dtype=torch.long,device=input_ids.device)
        for j in range(depth):key=key*self.radix+input_ids[:,j+1]
        rows=torch.searchsorted(self.keys[depth],key).clamp(max=len(self.keys[depth])-1)
        valid=self.keys[depth][rows]==key
        return scores.masked_fill(~(self.tables[depth][rows]&valid[:,None]),-torch.inf)
