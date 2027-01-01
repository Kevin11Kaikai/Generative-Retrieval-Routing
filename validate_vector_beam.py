import json,time,argparse
import numpy as np
import torch
from transformers import LogitsProcessorList
from src.common import ROOT,seed_all,upstream_models
from src.models.beauty_train import Examples
from src.models.catalog_mask import CatalogMask
from src.models.vector_beam import beam_generate
from src.data.beauty import BASE,dump
parser=argparse.ArgumentParser();parser.add_argument('--run',default='tiny_control');parser.add_argument('--matmul',default='highest',choices=['high','highest']);args=parser.parse_args()
seed_all(2025);torch.set_float32_matmul_precision(args.matmul);_,TIGER=upstream_models()
cfg=json.loads((ROOT/f'configs/beauty/{args.run}.json').read_text());model=TIGER(cfg).model.cuda().eval();model.load_state_dict(torch.load(ROOT/f'checkpoints/beauty/{args.run}/best.pt',weights_only=True))
data=json.loads((BASE/'sequences.json').read_text(encoding='utf-8'));codes=np.load(BASE/'semantic_ids.npy');splits=np.load(BASE/'splits.npz');rows=Examples(data,splits['validation'][:64],codes);x,mask,y=rows.batch(np.arange(64));processor=CatalogMask(codes,model.config.vocab_size,'cuda')
with torch.inference_mode():
    torch.cuda.synchronize();start=time.perf_counter();ref=model.generate(input_ids=x,attention_mask=mask,max_new_tokens=5,num_beams=30,num_return_sequences=20,logits_processor=LogitsProcessorList([processor]),use_cache=True,length_penalty=1.,return_dict_in_generate=True,output_scores=True);torch.cuda.synchronize();ref_time=time.perf_counter()-start
    torch.cuda.synchronize();start=time.perf_counter();pred,scores=beam_generate(model,x,mask,processor);torch.cuda.synchronize();new_time=time.perf_counter()-start
agreement=float((ref.sequences==pred).all(1).float().mean());error=float((ref.sequences_scores.reshape(64,20)-scores).abs().max())
# Save observed differences before enforcing the strict FP32 diagnostic.
strict_pass=agreement>=.99 and error<1e-4
result={'matmul_precision':args.matmul,'strict_check_passed':strict_pass,'requests':64,'exact_sequence_agreement':agreement,'max_normalized_score_error':error,'hf_seconds':ref_time,'vectorized_seconds':new_time,'speedup':ref_time/new_time,'scope':'Same FP32 checkpoint, inputs, full catalog and beam30; differences limited to floating-point ordering. No probability renormalization after constraint masking.'}
dump(ROOT/('results/beauty/decoder_equivalence.json' if args.run=='tiny_control' else f'results/beauty/decoder_equivalence_{args.run}_{args.matmul}.json'),result);print(result,flush=True)

if args.matmul=='highest':assert strict_pass,(agreement,error)
