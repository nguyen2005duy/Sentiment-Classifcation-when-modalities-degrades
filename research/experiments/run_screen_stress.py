"""Extra stress views for the fixed 5% screening audit."""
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
cells += ['N95','Dark','NoiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']
views += [('s3','clean','reference'),('dark','clean','reference'),('clean','clean','noisy_whisper'),
          ('s3','muffled','noisy_whisper'),('dark','muffled','noisy_whisper')]
for name in b.MODELS:
    original=np.load(b.STEM.parent/f'factorial_{name}.npz')
    assert list(original['condition'])==cells[:11]
    results=[]
    for i,seed in enumerate(recipe['seeds']):
        model=b.train_model(name,seed,inputs,fit,val,y,emo,args)
        p=np.stack([b.infer(model,inputs,test,c) for c in views])
        np.testing.assert_allclose(p[:11],original['probabilities'][i],atol=1e-4,rtol=1e-4)
        results.append(p)
    np.savez_compressed(b.STEM.parent/f'screen_{name}.npz',probabilities=results,condition=cells,
                        model=name,seeds=recipe['seeds'],sample_id=ids[test],dataset=ds[test],
                        label=y[test],source_group=groups[test])
    print('Saved',name,flush=True)
