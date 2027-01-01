"""Vectorized fixed-length beam search over the unchanged Hugging Face T5."""
import torch
from transformers.modeling_outputs import BaseModelOutput
from src.models.catalog_mask import CatalogMask

@torch.inference_mode()
def beam_generate(model,x,mask,processor,beams=30,returns=20):
    # Every item has exactly 4 SID tokens + EOS. No length-dependent stopping is needed.
    batch=len(x);device=x.device;vocab=model.config.vocab_size
    encoded=model.encoder(input_ids=x,attention_mask=mask,return_dict=True).last_hidden_state
    prefix=torch.zeros((batch,1,1),dtype=torch.long,device=device)
    beam_scores=torch.zeros((batch,1),device=device)
    for depth in range(5):
        width=prefix.shape[1]
        hidden=encoded[:,None].expand(-1,width,-1,-1).reshape(batch*width,encoded.shape[1],encoded.shape[2])
        attention=mask[:,None].expand(-1,width,-1).reshape(batch*width,-1)
        flat=prefix.reshape(batch*width,-1)
        out=model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),attention_mask=attention,decoder_input_ids=flat,use_cache=False,return_dict=True)
        logp=out.logits[:,-1].float().log_softmax(-1)
        constrained=processor(flat,logp).reshape(batch,width,vocab)
        scores=beam_scores[:,:,None]+constrained
        best,indices=scores.flatten(1).topk(beams,dim=-1)
        parents=indices//vocab;tokens=indices%vocab
        prefix=torch.cat([prefix.gather(1,parents[:,:,None].expand(-1,-1,prefix.shape[-1])),tokens[:,:,None]],dim=-1)
        beam_scores=best
    return prefix[:,:returns].reshape(batch*returns,-1),beam_scores[:,:returns]/5
