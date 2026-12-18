"""Upstream LMF/TFN on actual clean/masked raw-video features + cached BERT.

Full MOSI paired evaluation. Architectures are unmodified; harness and encoders
are adapted. This is not a paper reproduction or a physical-mask experiment.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys
import time
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_feature_baselines import upstream_model, prepare, metrics

CONDITIONS = ('clean','lower_face','lower_rectangle','upper_face','missing_visual')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features',type=Path,default=ROOT/'data/processed/mosi_full.npz')
    parser.add_argument('--model',choices=['LMF','TFN','MER_ATTENTION'],default='LMF')
    parser.add_argument('--training',choices=['clean','augmented'],default='clean')
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--patience',type=int,default=8)
    parser.add_argument('--threads',type=int,default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    feature_path = ROOT/'data/raw/mosi/aligned_50.pkl'
    expected = json.loads((ROOT/'configs/datasets.json').read_text())['mosi_features']['sha256']
    with feature_path.open('rb') as stream: digest = hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=expected: raise ValueError('Unverified source BERT feature file')
    with feature_path.open('rb') as stream: original = pickle.load(stream)
    source = prepare(original)
    lookup = {str(sample_id):(split,i) for split in original for i,sample_id in enumerate(original[split]['id'])}
    raw = np.load(args.features,allow_pickle=False)
    rows = [json.loads(line) for line in args.features.with_suffix('.jsonl').read_text().splitlines()]
    ids,split = raw['sample_id'],raw['split']
    if list(ids)!=[r['sample_id'] for r in rows]: raise ValueError('Feature/label alignment failure')
    if set(ids)!=set(lookup): raise ValueError('Full canonical MOSI set required; not a subset')
    for index,sample_id in enumerate(ids):
        s,i = lookup[sample_id]
        if s!=split[index] or not np.isclose(float(source[s]['y'][i,0]),rows[index]['sentiment']):
            raise ValueError('Official split/label mismatch')
    train = split=='train'
    text = torch.stack([source[lookup[sample_id][0]]['text'][lookup[sample_id][1]] for sample_id in ids])
    audio_scaler = StandardScaler().fit(raw['audio'][train])
    audio = np.clip(audio_scaler.transform(raw['audio']),-10,10).astype(np.float32)
    audio[~raw['audio_present']] = 0
    visual_scaler = StandardScaler().fit(raw['clean'][train])
    vision = {c:np.clip(visual_scaler.transform(raw[c]),-10,10).astype(np.float32) for c in CONDITIONS}
    vision['missing_visual'][:] = 0
    for values in vision.values(): values[~raw['visual_present']] = 0
    parts = {}
    for s in ('train','valid','test'):
        mask = split==s
        parts[s] = dict(text=text[mask],audio=torch.tensor(audio[mask,None,:]),
                        y=torch.tensor([rows[i]['sentiment'] for i in np.flatnonzero(mask)],dtype=torch.float32).view(-1,1),
                        vision={c:torch.tensor(v[mask,None,:]) for c,v in vision.items()},ids=ids[mask])
    dims = (text.shape[-1],audio.shape[-1],raw['clean'].shape[-1])
    out = ROOT/f'results/mosi_spatial_{args.model.lower()}_{args.training}'
    out.mkdir(parents=True,exist_ok=True)
    def infer(model,part,condition):
        model.eval(); predictions = []
        with torch.no_grad():
            for start in range(0,len(part['y']),128):
                predictions.append(model(part['text'][start:start+128],part['audio'][start:start+128],
                    part['vision'][condition][start:start+128])['M'].flatten().numpy())
        return np.concatenate(predictions)
    reports = []
    for seed in args.seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = upstream_model(args.model,dims)
        optimizer = torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
        best_mae,best,wait,history = float('inf'),None,0,[]
        for epoch in range(args.epochs):
            model.train(); losses = []
            for batch in torch.randperm(len(parts['train']['y'])).split(32):
                if len(batch)<2: continue
                part = parts['train']
                v = part['vision']['clean'][batch]
                if args.training=='augmented':
                    # Paired per-example random visual condition; audio/text intact.
                    choices = torch.randint(len(CONDITIONS),(len(batch),))
                    candidates = torch.stack([part['vision'][c][batch] for c in CONDITIONS])
                    v = candidates[choices,torch.arange(len(batch))]
                optimizer.zero_grad()
                loss = nn.functional.l1_loss(model(part['text'][batch],part['audio'][batch],v)['M'],part['y'][batch])
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
                losses.append(float(loss.detach()))
            valid_pred = infer(model,parts['valid'],'clean')
            valid_mae = float(np.mean(np.abs(valid_pred-parts['valid']['y'].numpy().flatten())))
            history.append(dict(epoch=epoch+1,train_mae=float(np.mean(losses)),validation_mae=valid_mae))
            if valid_mae<best_mae:
                best_mae,best,best_epoch,wait = valid_mae,copy.deepcopy(model.state_dict()),epoch+1,0
            else: wait += 1
            if wait>=args.patience: break
        model.load_state_dict(best)
        truth = parts['test']['y'].numpy().flatten()
        predictions = {c:infer(model,parts['test'],c) for c in CONDITIONS}
        scores = {c:metrics(truth,pred) for c,pred in predictions.items()}
        for c in CONDITIONS[1:]: scores[c]['mae_increase_from_clean'] = scores[c]['mae']-scores['clean']['mae']
        report = dict(seed=seed,best_epoch=best_epoch,validation_mae=best_mae,conditions=scores,history=history)
        (out/f'seed_{seed}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(out/f'predictions_{seed}.npz',sample_id=parts['test']['ids'],y=truth,**predictions)
        torch.save(dict(state_dict=best,config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},feature_dims=dims),out/f'seed_{seed}.pt')
        reports.append(report)
        print(json.dumps(dict(seed=seed,best_epoch=best_epoch,conditions=scores),allow_nan=False),flush=True)
    aggregate = {c:{key:dict(mean=float(np.mean([r['conditions'][c][key] for r in reports])),
                           std=float(np.std([r['conditions'][c][key] for r in reports]))) for key in reports[0]['conditions'][c]
                    if all(r['conditions'][c][key] is not None for r in reports)} for c in CONDITIONS}
    result = dict(model=args.model,training=args.training,scope='full-split MOSI paired synthetic visual occlusion; adapted architecture/encoders, not paper reproduction',
                  architecture_adapter='MER2024 attention: runtime CUDA-zero compatibility patch; mean-pooled text; regression head' if args.model=='MER_ATTENTION' else 'MMSA unchanged architecture module; adapted training harness',
                  config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},counts={s:len(p['y']) for s,p in parts.items()},
                  feature_metadata=json.loads(args.features.with_suffix('.meta.json').read_text()),
                  bert_feature_sha256=digest,feature_dims=dims,elapsed_seconds=time.time()-started,runs=reports,aggregate=aggregate)
    (out/'spatial_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
