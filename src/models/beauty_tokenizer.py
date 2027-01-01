"""Train upstream 3x256 RQ-VAE on original neural item embeddings."""
import argparse,json,time,copy
import numpy as np
import torch
from src.common import ROOT,seed_all,upstream_models
from src.data.beauty import BASE,dump

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=1000);p.add_argument('--warmstart',action='store_true');args=p.parse_args()
    if args.epochs < 100:
        p.error("At least 100 epochs are required for tokenizer checkpoint selection.")
    fit(args, BASE, ROOT/'checkpoints/beauty', ROOT/'results/beauty', ROOT/'configs/beauty/rqvae.json')

def fit(args, base, checkpoint_dir, result_dir, config_path, seed=2024):
    """Use the same training and checkpoint policy for each independent catalog."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    seed_all(seed);RQVAE,_=upstream_models();assert torch.cuda.is_available()
    features=torch.tensor(np.load(base/'sentence_t5_features.npy'),device='cuda')
    config={'in_dim':768,'num_emb_list':[256]*3,'e_dim':32,'layers':[512,256,128,64], 'sk_epsilons':[0,0,.003],'sk_iters':50,'kmeans_init':True,'kmeans_iters':100,'quant_loss_weight':1,'beta':.25}
    model=RQVAE(**config).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    if args.warmstart:
        ae_optimizer=torch.optim.AdamW(list(model.encoder.parameters())+list(model.decoder.parameters()),lr=.001)
        for warm_epoch in range(100):
            for ix in torch.randperm(len(features),device='cuda').split(1024):
                out=model.decoder(model.encoder(features[ix]));loss=torch.nn.functional.mse_loss(out,features[ix]);ae_optimizer.zero_grad();loss.backward();ae_optimizer.step()
        with torch.no_grad():
            residual=model.encoder(features)
            for quantizer in model.rq.vq_layers:
                quantizer.init_emb(residual)
                quantized,_,_=quantizer(residual,use_sk=False);residual=residual-quantized
        print('AUTOENCODER WARMSTART AND FULL-CATALOG KMEANS COMPLETE',flush=True)
    best=(float('inf'),float('inf'));history=[];start=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();losses=[];recons=[];qlosses=[]
        # Smooth warmup and decay rather than comparing changing noisy minibatch totals alone.
        lr=(.0002 if args.warmstart else .001)*min(1,epoch/50)*max(.1,1-epoch/args.epochs)
        for group in optimizer.param_groups:group['lr']=lr
        for ix in torch.randperm(len(features),device='cuda').split(1024):
            out,ql,_=model(features[ix]);loss,recon=model.compute_loss(out,ql,features[ix]);assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            losses.append(loss.detach());recons.append(recon.detach());qlosses.append(ql.detach())
        if epoch==1 or epoch%25==0:
            model.eval()
            with torch.inference_mode():
                ids=[];mse=[];dist=[]
                for x in features.split(1024):
                    out,ql,indices=model(x,use_sk=False);ids.append(indices.cpu().numpy());mse.append(((out-x)**2).mean().item())
                    z=model.encoder(x);zq,_,_=model.rq(z,use_sk=False);dist.append(((z-zq)**2).mean().item())
            ids=np.concatenate(ids);unique=len(np.unique(ids,axis=0));collision=1-unique/len(ids);reconstruction=float(np.mean(mse))
            record={'epoch':epoch,'train_loss':float(torch.stack(losses).mean()),'train_reconstruction':float(torch.stack(recons).mean()),'train_quantization':float(torch.stack(qlosses).mean()),'eval_reconstruction':reconstruction,'distortion':float(np.mean(dist)),'collision_rate':collision,'unique_ids':unique,'utilization':[len(np.unique(ids[:,j]))/256 for j in range(3)],'elapsed_seconds':time.perf_counter()-start}
            history.append(record);print('RQ',record,flush=True);dump(result_dir/'rq_history.json',history)
            if epoch>=100 and (collision,reconstruction)<best:
                best=(collision,reconstruction);torch.save(model.state_dict(),checkpoint_dir/'rqvae_best.pt');np.save(base/'rq_raw_ids.npy',ids);dump(result_dir/'rq_selected.json',record)
    raw=np.load(base/'rq_raw_ids.npy');counts={};codes=[]
    for c in raw:
        key=tuple(c);suffix=counts.get(key,0);counts[key]=suffix+1
        codes.append([int(c[0])+2,int(c[1])+258,int(c[2])+514,770+suffix])
    codes=np.array(codes,dtype='int64');assert len(np.unique(codes,axis=0))==len(codes)
    np.save(base/'semantic_ids.npy',codes);dump(config_path,{**config,'epochs':args.epochs,'warmstart':args.warmstart,'autoencoder_warmup_epochs':100 if args.warmstart else 0,'seed':seed,'selection':'minimum raw collision rate, reconstruction tie-break; item features only, no recommendation validation/test labels','maximum_collision_group':max(counts.values()),'final_vocab_size':int(codes.max()+1),'deviations':'1000 vs upstream3000 epochs default; floor10% learning rate; deterministic suffix instead of iterative Sinkhorn reassignments'})
if __name__=='__main__':main()
