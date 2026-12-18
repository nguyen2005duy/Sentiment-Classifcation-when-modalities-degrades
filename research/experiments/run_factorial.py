"""Replay fixed benchmark models on 2x2x2 views, then test two TMC penalties."""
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
assert np.array_equal(y[test], archive['label'])
inputs = b.Inputs(t,a,v,torch.device('cpu'))
cells = ['C','V','A','T','VA','VT','AT','VAT']
views = [('s1' if 'V' in c else 'clean','muffled' if 'A' in c else 'clean',
          'whisper' if 'T' in c else 'reference') for c in cells]
cells += ['N95+AT','Dark+AT','VAT+noiseASR']
views += list(b.CONDITIONS.values())[6:9]
for name, penalty in [('TMC',None),('Softmax',None),('EF-TMC',None),('TMC','global'),('TMC','class')]:
    tag = name if penalty is None else name+'_'+penalty
    args.shift_penalty = penalty
    results = []
    for i, seed in enumerate(recipe['seeds']):
        print(tag,seed,flush=True)
        model = b.train_model(name,seed,inputs,fit,val,y,emo,args)
        p = np.stack([b.infer(model,inputs,test,c) for c in views])
        if penalty is None:
            for j,c in enumerate(views):
                if c in b.CONDITIONS.values():
                    ref=archive['probabilities'][i,archive['model'].tolist().index(name),list(b.CONDITIONS.values()).index(c)]
                    np.testing.assert_allclose(p[j],ref,atol=1e-4,rtol=1e-4)
        results.append(p)
    np.savez_compressed(b.STEM.parent/f'factorial_{tag}.npz',probabilities=results,condition=cells,
                        model=tag,seeds=recipe['seeds'],sample_id=ids[test],dataset=ds[test],
                        label=y[test],source_group=groups[test])
    print('Saved',tag,flush=True)
