"""Encode matched ASR in the same feature order as the manuscript."""
from pathlib import Path
import json,time,os,sys
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
root=Path(__file__).resolve().parents[2]
cache=root/'experiments/asrscore'
torch.set_num_threads(1)
models=[]
for mid,cls in [('siebert/sentiment-roberta-large-english',True),
                ('cardiffnlp/twitter-roberta-base-sentiment-latest',True),
                ('sentence-transformers/all-MiniLM-L6-v2',False)]:
    print('Loading',mid,flush=True)
    tok=AutoTokenizer.from_pretrained(mid,local_files_only=True)
    model=(AutoModelForSequenceClassification if cls else AutoModel).from_pretrained(mid,local_files_only=True).eval()
    models.append((tok,model,cls))

@torch.inference_mode()
def encode(texts):
    order=np.argsort([len(t) for t in texts])
    blocks=[]
    for tok,model,cls in models:
        batches=[]
        for chunk in range(0,len(order),32):
            inputs=tok([texts[j] or '[empty]' for j in order[chunk:chunk+32]],padding=True,
                      truncation=True,max_length=128,return_tensors='pt')
            out=model(**inputs,output_hidden_states=cls)
            h=out.hidden_states[-1] if cls else out.last_hidden_state
            mask=inputs['attention_mask'].unsqueeze(-1).float()
            emb=(h*mask).sum(1)/mask.sum(1).clamp(min=1.)
            batches.append(torch.cat([emb,out.logits],1) if cls else torch.nn.functional.normalize(emb,dim=1))
        blocks.append(torch.cat(batches).numpy()[np.argsort(order)])
    raw=np.concatenate(blocks,axis=1)
    assert raw.shape==(len(texts),2181) and np.isfinite(raw).all()
    return raw


src=sys.argv[1]
changes=json.loads((cache/f'{src}_changes.json').read_text())
x=encode([t for i,h,o,t in changes]) if changes else np.empty((0,2181))
pr=np.load(cache/'transform.npz')
def project(x):
    x=x.copy()
    x-=pr['mean']
    x/=pr['scale']
    return (x@pr['pc'].T-pr['center']@pr['pc'].T).astype('float32')
with np.load(root/f'experiments/{src}_speech/text_0000.npz') as old:
    v=old['x']
    proj=project(v.reshape(-1,2181)).reshape(*v.shape[:2],-1)
    ref=np.load(root/f'experiments/{src}_speech/projected.npz')['t'][:len(v)]
    np.testing.assert_allclose(proj,ref.reshape(proj.shape),atol=3e-5)
np.savez(cache/f'{src}_new.npz',t=project(x))
print('updated',len(x))
