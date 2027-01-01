"""Download pinned Sentence-T5 weights and extract neural content representations."""
import json,os
import numpy as np
import torch
from huggingface_hub import HfApi,snapshot_download
from sentence_transformers import SentenceTransformer
from src.common import ROOT,seed_all
from src.data.beauty import BASE,dump

def main():
    seed_all();assert torch.cuda.is_available(), 'CUDA smoke check must pass first'
    print('GPU',torch.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_capability(),flush=True)
    probe=torch.randn(512,512,device='cuda');print('CUDA matmul',float((probe@probe).mean()),flush=True)
    model_id='sentence-transformers/sentence-t5-base';revision='fc5d4628481afbbaaacd7af6bb07cf9d3865f781'
    path=snapshot_download(model_id,revision=revision,local_dir=str(ROOT/'models/sentence-t5-base'),ignore_patterns=['*.bin','*.h5','*.msgpack','onnx/*','openvino/*'])
    model=SentenceTransformer(path,device='cuda');model.max_seq_length=128
    data=json.loads((BASE/'sequences.json').read_text(encoding='utf-8'))
    features=model.encode(data['texts'],batch_size=128,show_progress_bar=True,convert_to_numpy=True,normalize_embeddings=True)
    assert features.shape==(12101,768) and np.isfinite(features).all()
    np.save(BASE/'sentence_t5_features.npy',features.astype('float32'))
    dump(ROOT/'results/beauty/embedding_manifest.json',{'model':model_id,'revision':revision,'shape':list(features.shape),'max_seq_length':128,'normalized':True,'device':torch.cuda.get_device_name(),'torch':torch.__version__})
if __name__=='__main__':main()
