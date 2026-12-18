"""Encode matched ASR in the same feature order as the manuscript."""
from pathlib import Path
import json,time,os,sys
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
root=Path(__file__).resolve().parents[2]
cache=root/'experiments/enhance_speech'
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


for start in reversed(range(24*int(sys.argv[1]),1584,24*int(sys.argv[2]))):
    path=cache/f'text_{start:04}.npz'
    if path.exists():continue
    files=[cache/f'decode_{i:04}.json' for i in range(start,start+24,8)]
    for _ in range(7200):
        if all(f.exists() for f in files):break
        time.sleep(1)
    rows=sum([json.loads(f.read_text()) for f in files],[])
    if path.exists():continue
    x=encode([r['text'] for r in rows])
    tmp=path.with_suffix('.helper.npz')
    np.savez_compressed(tmp,x=x,ids=[r['sid'] for r in rows],hashes=[r['enhanced_sha'] for r in rows])
    if path.exists():
        with np.load(path) as other:
            np.testing.assert_array_equal(other['ids'],[r['sid'] for r in rows])
            np.testing.assert_array_equal(other['hashes'],[r['enhanced_sha'] for r in rows])
            print('redundant batch rms',np.sqrt(np.mean((other['x']-x)**2)))
        tmp.unlink()
    else:tmp.replace(path)
    print('encoded',start)
