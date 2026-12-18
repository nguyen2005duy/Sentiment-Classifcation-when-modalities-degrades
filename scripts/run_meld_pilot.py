"""Paired MELD emotion pilot with official MER2024 attention-fusion code.

Uses only the saved source-balanced subset and official train/dev/test membership.
Not a full benchmark or reproduction of MER2024 dataset results.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from masked_mer.mer_attention import MERAttentionRegression

CLASSES = ['anger','disgust','fear','joy','neutral','sadness','surprise']
CONDITIONS = ('clean','lower_face','lower_rectangle','upper_face','missing_visual')


def scores(y,pred):
    return dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=range(7),average='macro',zero_division=0),
                weighted_f1=f1_score(y,pred,labels=range(7),average='weighted',zero_division=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features',type=Path,default=ROOT/'data/processed/meld_pilot.npz')
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = time.time()
    data = np.load(args.features,allow_pickle=False)
    rows = [json.loads(line) for line in args.features.with_suffix('.jsonl').read_text().splitlines()]
    if list(data['sample_id'])!=[row['sample_id'] for row in rows]: raise ValueError('Feature/label IDs do not align')
    masks = {split:data['split']==split for split in ('train','dev','test')}
    texts = [row['text'] for row in rows]
    vectorizer = TfidfVectorizer(ngram_range=(1,2),max_features=10000,min_df=1,sublinear_tf=True)
    vectorizer.fit([texts[i] for i in np.flatnonzero(masks['train'])])
    sparse = vectorizer.transform(texts)
    svd = TruncatedSVD(n_components=min(64,int(masks['train'].sum())-1,sparse.shape[1]-1),random_state=42)
    svd.fit(sparse[masks['train']]); text=svd.transform(sparse).astype(np.float32)
    text_scale = StandardScaler().fit(text[masks['train']]); text = np.clip(text_scale.transform(text),-10,10)
    audio_scale = StandardScaler().fit(data['audio'][masks['train']])
    audio = np.clip(audio_scale.transform(data['audio']),-10,10)
    audio[~data['audio_present']] = 0
    visual_scale = StandardScaler().fit(data['clean'][masks['train']])
    visuals = {c:np.clip(visual_scale.transform(data[c]),-10,10) for c in CONDITIONS}
    visuals['missing_visual'][:] = 0
    for v in visuals.values(): v[~data['visual_present']] = 0
    text = torch.tensor(text,dtype=torch.float32)[:,None,:]
    audio = torch.tensor(audio,dtype=torch.float32)[:,None,:]
    visuals = {c:torch.tensor(v,dtype=torch.float32)[:,None,:] for c,v in visuals.items()}
    y = torch.tensor([CLASSES.index(row['emotion']) for row in rows])
    indices = {s:torch.tensor(np.flatnonzero(mask)) for s,mask in masks.items()}
    out = ROOT/'results/meld_attention_pilot'; out.mkdir(exist_ok=True)
    def inputs(index,modalities,condition):
        return (text[index] if 'T' in modalities else torch.zeros_like(text[index]),
                audio[index] if 'A' in modalities else torch.zeros_like(audio[index]),
                visuals[condition][index] if 'V' in modalities else torch.zeros_like(visuals[condition][index]))
    def infer(model,index,modalities,condition):
        model.eval(); preds = []
        with torch.no_grad():
            for batch in index.split(128): preds.extend(model(*inputs(batch,modalities,condition))['M'].argmax(1).tolist())
        return np.asarray(preds)
    runs = []
    for modalities,training in [('T','clean'),('A','clean'),('AT','clean'),('AVT','clean'),('AVT','augmented')]:
        for seed in args.seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model = MERAttentionRegression((text.shape[-1],audio.shape[-1],data['clean'].shape[-1]),task='classification',num_classes=7)
            optimizer = torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
            best_f1,best,wait,history = -1,None,0,[]
            for epoch in range(40):
                model.train(); losses=[]
                for batch in indices['train'][torch.randperm(len(indices['train']))].split(32):
                    t,a,v=inputs(batch,modalities,'clean')
                    if training=='augmented':
                        choices = torch.randint(len(CONDITIONS),(len(batch),))
                        candidates = torch.stack([visuals[c][batch] for c in CONDITIONS])
                        v=candidates[choices,torch.arange(len(batch))]
                    optimizer.zero_grad()
                    loss = torch.nn.functional.cross_entropy(model(t,a,v)['M'],y[batch])
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
                    losses.append(float(loss.detach()))
                validation=scores(y[indices['dev']].numpy(),infer(model,indices['dev'],modalities,'clean'))
                history.append(dict(epoch=epoch+1,train_ce=float(np.mean(losses)),validation=validation))
                if validation['macro_f1']>best_f1:
                    best_f1,best,best_epoch,wait=validation['macro_f1'],copy.deepcopy(model.state_dict()),epoch+1,0
                else: wait+=1
                if wait>=8: break
            model.load_state_dict(best)
            predictions={c:infer(model,indices['test'],modalities,c) for c in CONDITIONS}
            test_y=y[indices['test']].numpy()
            result=dict(modalities=modalities,training=training,seed=seed,best_epoch=best_epoch,
                        validation_macro_f1=best_f1,conditions={c:scores(test_y,pred) for c,pred in predictions.items()},history=history)
            runs.append(result)
            stem=f'{modalities}_{training}_{seed}'
            (out/f'{stem}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            np.savez_compressed(out/f'{stem}_predictions.npz',sample_id=data['sample_id'][masks['test']],y=test_y,**predictions)
            torch.save(dict(state_dict=best,classes=CLASSES,modalities=modalities,training=training),out/f'{stem}.pt')
            print(json.dumps(dict(modalities=modalities,training=training,seed=seed,conditions=result['conditions'])),flush=True)
    aggregate=[]
    for modalities,training in [('T','clean'),('A','clean'),('AT','clean'),('AVT','clean'),('AVT','augmented')]:
        group=[r for r in runs if r['modalities']==modalities and r['training']==training]
        aggregate.append(dict(modalities=modalities,training=training,conditions={c:{k:dict(mean=float(np.mean([r['conditions'][c][k] for r in group])),std=float(np.std([r['conditions'][c][k] for r in group]))) for k in group[0]['conditions'][c]} for c in CONDITIONS}))
    report=dict(scope='source-balanced limited-subset MELD emotion pilot; official split membership, not full benchmark',
                classes=CLASSES,counts={s:int(mask.sum()) for s,mask in masks.items()},config=dict(seeds=args.seeds,epochs_max=40,patience=8,checkpoint_metric='clean validation macro-F1'),
                feature_metadata=json.loads(args.features.with_suffix('.meta.json').read_text()),
                runtime_adapter='official MER2024 attention modules; CPU constant-zero compatibility patch; project TF-IDF/SVD/MFCC/ResNet18 features',
                elapsed_seconds=time.time()-started,runs=runs,aggregate=aggregate)
    (out/'pilot_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
