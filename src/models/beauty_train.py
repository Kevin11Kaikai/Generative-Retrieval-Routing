"""Full-data upstream-scale TIGER training; validation-only checkpoint selection."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from transformers import LogitsProcessorList
from src.common import ROOT,seed_all,upstream_models
from src.data.beauty import BASE,dump
from src.models.catalog_mask import CatalogMask
from src.models.vector_beam import beam_generate

class Examples:
    def __init__(self,data,indices,codes,device='cuda'):
        n=len(indices);x=np.zeros((n,80),dtype=np.int64);y=np.zeros((n,5),dtype=np.int64)
        lengths=[];strict=[]
        for j,index in enumerate(indices):
            u,pos=index[:2];end=index[2] if len(index)>2 else pos
            seq=data['sequences'][u];h=codes[seq[max(0,end-20):end]].flatten();x[j,:len(h)]=h;y[j,:4]=codes[seq[pos]];y[j,4]=1
            lengths.append(len(h));strict.append(data['timestamps'][u][end-1]<data['timestamps'][u][pos])
        self.x=torch.tensor(x,device=device);self.y=torch.tensor(y,device=device);self.lengths=np.array(lengths);self.strict=np.array(strict)
        self.targets=np.array([data['sequences'][index[0]][index[1]] for index in indices]);self.indices=indices
    def __len__(self):return len(self.targets)
    def batch(self,ix):
        width=int(self.lengths[ix].max());idx=torch.as_tensor(ix,device=self.x.device)
        x=self.x[idx,:width].contiguous();return x,x.ne(0).long(),self.y[idx]

def ranking_metrics(predictions,targets):
    ranks=np.array([next((j+1 for j,p in enumerate(ps) if p==t),100000) for ps,t in zip(predictions,targets)])
    return {f'{m}@{k}':float(np.mean((ranks<=k) if m=='Recall' else np.where(ranks<=k,1/np.log2(ranks+1),0))) for k in [5,10,20] for m in ['Recall','NDCG']}

@torch.inference_mode()
def evaluate(model,examples,codes,indices=None,batch_size=64,beams=30):
    model.eval();indices=np.arange(len(examples)) if indices is None else np.array(indices)
    processor=CatalogMask(codes,model.config.vocab_size,'cuda');lookup={tuple(c):i for i,c in enumerate(codes)};predictions=[]
    started=time.perf_counter()
    for start in range(0,len(indices),batch_size):
        ix=indices[start:start+batch_size];x,mask,y=examples.batch(ix)
        generated,_=beam_generate(model,x,mask,processor,beams=beams,returns=20)
        generated=generated[:,1:5].reshape(len(ix),20,4).cpu().numpy()
        for group in generated:
            p=[lookup[tuple(c)] for c in group];assert len(set(p))==20;predictions.append(p)
    results=ranking_metrics(predictions,examples.targets[indices]);strict=examples.strict[indices]
    results['strict_timestamp_subset']={'n':int(strict.sum()),**ranking_metrics([p for p,s in zip(predictions,strict) if s],examples.targets[indices][strict])}
    results['n']=len(indices);results['seconds']=time.perf_counter()-started
    return results,predictions

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='reference',choices=['reference','tiny_control']);parser.add_argument('--epochs',type=int);parser.add_argument('--evaluate-test',action='store_true');parser.add_argument('--continue-training',action='store_true');parser.add_argument('--protocol',choices=['upstream','global'],default='upstream');args=parser.parse_args()
    seed_all(2025);torch.set_float32_matmul_precision('high');assert torch.cuda.is_available()
    _,TIGER=upstream_models();dataset_base=BASE if args.protocol=='upstream' else ROOT/'data/beauty_global'
    codes=np.load(dataset_base/'semantic_ids.npy');data=json.loads((dataset_base/'sequences.json').read_text(encoding='utf-8'));splits=np.load(dataset_base/'splits.npz')
    tiny=args.run=='tiny_control';run_name=args.run if args.protocol=='upstream' else 'global_'+args.run;epochs=args.epochs or (12 if tiny else (200 if args.protocol=='upstream' else 100))
    cfg={'num_layers':1 if tiny else 4,'num_decoder_layers':1 if tiny else 4,'d_model':64 if tiny else 128,'d_ff':128 if tiny else 1024,
         'num_heads':2 if tiny else 6,'d_kv':32 if tiny else 64,'dropout_rate':.1,'vocab_size':max(1026,int(codes.max()+1)),
         'pad_token_id':0,'eos_token_id':1,'feed_forward_proj':'relu','seed':2025,'protocol':args.protocol,'epochs':epochs,'lr':.001 if tiny else .0001,
         'max_history_items':20,'batch_size':256,'eval_beams':30,'eval_every':2 if tiny else 5,'validation_subset_size':4096,
         'batching':('random permutation batches' if tiny else 'shuffle sortish length buckets, all training samples exactly once per epoch'),'checkpoint_selection':'NDCG@10 on fixed validation-only 4096-user subset; no test during fitting','precision':('FP32 weights with TF32 allowed' if tiny else 'FP32 master weights; BF16 autocast training; FP32 TF32-allowed evaluation'),'decoding':'GPU-vectorized fixed-length beam30, equivalent scores checked against HF generate; encoder reused, decoder prefixes recomputed (no KV cache for only5steps)' }
    folder=ROOT/'checkpoints/beauty'/run_name;folder.mkdir(parents=True,exist_ok=True)
    model=TIGER(cfg).model.cuda();cfg['parameters']=sum(p.numel() for p in model.parameters())
    validation=Examples(data,splits['validation'],codes)
    if args.evaluate_test:
        ckpt=folder/'best.pt';model.load_state_dict(torch.load(ckpt,weights_only=True));test=Examples(data,splits['test'],codes)
        result,preds=evaluate(model,test,codes);pop=np.array(data['popularity']);popular=np.argsort(-pop,kind='stable')[:20].tolist()
        result['popularity']=ranking_metrics([popular]*len(test),test.targets);result['checkpoint_sha256']=hashlib.sha256(ckpt.read_bytes()).hexdigest()
        dump(ROOT/f'results/beauty/{run_name}_test.json',result);np.savez_compressed(ROOT/f'results/beauty/{run_name}_test_predictions.npz',predictions=preds,targets=test.targets,strict_timestamp=test.strict)
        print('FINAL TEST',args.run,result,flush=True);return
    dump(ROOT/f'configs/beauty/{run_name}.json',cfg)
    train=Examples(data,splits['train'],codes);optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'],fused=not tiny)
    rng=np.random.default_rng(2025);vix=np.sort(rng.choice(len(validation),min(4096,len(validation)),replace=False));np.save(ROOT/f'configs/beauty/{args.protocol}_validation_subset.npy',vix)
    best=-1;stale=0;history=[];epoch_start=1
    if args.continue_training and (folder/'last.pt').exists():
        state=torch.load(folder/'last.pt',weights_only=False);model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);best=state['best'];stale=state['stale'];history=state['history'];epoch_start=state['epoch']+1
        torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
    print('TRAIN CONFIG',cfg,'train',len(train),flush=True)
    for epoch in range(epoch_start,epochs+1):
        model.train();started=time.perf_counter();loss_sum=torch.zeros((),device='cuda');n=0
        order=np.random.permutation(len(train))
        batches=[]
        for start in range(0,len(order),cfg['batch_size']*50):
            mega=order[start:start+cfg['batch_size']*50]
            mega=mega[np.argsort(-train.lengths[mega],kind='stable')]
            batches.extend(mega[j:j+cfg['batch_size']] for j in range(0,len(mega),cfg['batch_size']))
        if tiny:
            batches=np.array_split(order,int(np.ceil(len(train)/cfg['batch_size'])))
        else:
            np.random.shuffle(batches)
        for ix in batches:
            x,mask,y=train.batch(ix)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=not tiny):
                output=model(input_ids=x,attention_mask=mask,labels=y,use_cache=False)
            optimizer.zero_grad(set_to_none=True);output.loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();loss_sum+=output.loss.detach()*len(ix);n+=len(ix)
        train_loss=float(loss_sum/n);assert np.isfinite(train_loss)
        record={'epoch':epoch,'train_loss':train_loss,'train_seconds':time.perf_counter()-started}
        if epoch==1 or epoch%cfg['eval_every']==0:
            result,_=evaluate(model,validation,codes,vix);record['validation']=result
            if result['NDCG@10']>best:
                best=result['NDCG@10'];stale=0;torch.save(model.state_dict(),folder/'best.pt');dump(ROOT/f'results/beauty/{run_name}_selection.json',{'epoch':epoch,'validation':result,'train_loss':train_loss})
            else:stale+=1
        history.append(record);dump(ROOT/f'results/beauty/{run_name}_history.json',history);print(args.run,record,flush=True)
        if epoch%5==0 or epoch==epochs:
            torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'best':best,'stale':stale,'history':history,'epoch':epoch,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'cuda_rng':torch.cuda.get_rng_state()},folder/'last.pt')
        if not tiny and epoch>=50 and stale>=10:print('Validation early stop',epoch,flush=True);break
    model.load_state_dict(torch.load(folder/'best.pt',weights_only=True));result,preds=evaluate(model,validation,codes)
    dump(ROOT/f'results/beauty/{run_name}_validation.json',result);np.savez_compressed(ROOT/f'results/beauty/{run_name}_validation_predictions.npz',predictions=preds,targets=validation.targets)
    print('FULL VALIDATION',args.run,result,flush=True)
if __name__=='__main__':main()
