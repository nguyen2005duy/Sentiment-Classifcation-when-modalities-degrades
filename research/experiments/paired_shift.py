"""Estimate a single visual offset on disjoint MOSEI training groups. CPU only."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
import json

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "experiments"))
import run_submission_benchmark as b

torch.set_num_threads(2)
recipe = json.loads(b.STEM.with_suffix('.json').read_text())
args = SimpleNamespace(width=recipe['model_width'], epochs=recipe['epochs'], batch_size=recipe['batch_size'])
archive = np.load(b.STEM.with_suffix('.npz'))
ids, ds, y, emo, groups, fit, cal, val, test, t, a, v, _ = b.load_data()
for index, key in [(cal,'calibration_ids'),(fit,'fit_ids'),(test,'sample_id'),(val,'validation_ids')]:
    assert np.array_equal(ids[index],archive[key])
styles = ['s1','s3','dark']
offsets = {k:(v['clean'][cal]-v[k][cal]).mean(0) for k in styles}
for k in styles:
    v[k+'_shared'] = v[k]+offsets['s1']
    v[k+'_specific'] = v[k]+offsets[k]
inputs = b.Inputs(t,a,v,torch.device('cpu'))
out = {}
for seed_i, seed in enumerate(recipe['seeds']):
    for name in b.MODELS:
        model = b.train_model(name,seed,inputs,fit,val,y,emo,args)
        for k in styles:
            cond = (k,'muffled','whisper')
            ref = archive['probabilities'][seed_i,archive['model'].tolist().index(name),list(b.CONDITIONS.values()).index(cond)]
            assert np.allclose(ref,b.infer(model,inputs,test,cond),atol=1e-4,rtol=1e-4)
            for suffix in ['_shared','_specific']:
                out.setdefault(name+'_'+k+suffix,[]).append(b.infer(model,inputs,test,(k+suffix,*cond[1:])))
np.savez_compressed(b.STEM.parent/'paired_shift.npz',sample_id=ids[test],seeds=recipe['seeds'],
                    **{'offset_'+k:d for k,d in offsets.items()},**out)
print('Verified all original masked predictions and saved shifted predictions')
