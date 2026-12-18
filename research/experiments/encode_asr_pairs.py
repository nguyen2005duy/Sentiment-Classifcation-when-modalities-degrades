"""Encode matched ASR in the same feature order as the manuscript."""
from pathlib import Path
import json,time,os,sys
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
root=Path(__file__).resolve().parents[2]
cache=root/'experiments/features_asr_pairs'
torch.set_num_threads(4)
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

parts=[]
# Optional workers can fill later batches while the coordinator processes the prefix.
worker='--last' in sys.argv or '--middle' in sys.argv
indices=range(960,767,-64) if '--last' in sys.argv else range(704,575,-64) if '--middle' in sys.argv else range(0,1024,64)
for start in indices:
    path=cache/f'encoded_{start:04d}.npz'
    if not path.exists():
        for _ in range(900):
            if all((cache/f'part_{i:04d}.json').exists() for i in range(start,start+64,8)): break
            time.sleep(1)
        rows=sum([json.loads((cache/f'part_{i:04d}.json').read_text()) for i in range(start,start+64,8)],[])
        texts=[r[k] for r in rows for k in ['filtered','noise']]
        features=encode(texts).reshape(len(rows),2,-1)
        temp=path.with_suffix(f'.{os.getpid()}.npz')
        np.savez_compressed(temp,sample_id=[r['sid'] for r in rows],features=features)
        if not path.exists(): temp.replace(path)
        else: temp.unlink()
    with np.load(path) as part:
        parts.append((part['sample_id'],part['features']))
    print('Encoded',start+64,flush=True)
if worker: sys.exit(0)
ids=np.concatenate([p[0] for p in parts])
features=np.concatenate([p[1] for p in parts])
assert len(set(ids))==1024
np.savez_compressed(cache/'tmp_complete.npz',sample_id=ids,features=features)
(cache/'tmp_complete.npz').replace(cache/'complete.npz')
