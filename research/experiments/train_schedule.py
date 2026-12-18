"""Modality degradation schedules with no extra inference components."""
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
allowed = np.zeros(len(ids),dtype=bool)
allowed[fit]=True


patterns=np.array([[f in c for f in 'TAV'] for c in cells[1:8]])
class Schedule:
    def __init__(self,tag,seed):
        self.tag=tag
        self.rng=np.random.default_rng(2000+seed)
        design=np.random.default_rng(1000+seed)
        self.rotation=[]
        for start in range(0,args.epochs,7):
            phase=design.permutation(len(fit))%7
            order=design.permutation(7)
            self.rotation.extend(order[(phase+i)%7] for i in range(7))
        self.assign=np.full((args.epochs,len(y)),-1,dtype=np.int8)
        self.active=np.zeros((args.epochs,len(y)),dtype=np.int8)
        self.validation=[]
        self.damage=[]
    def begin(self,epoch):
        self.e=epoch-1
        tag=self.tag
        if tag=='paired':
            idx=np.full(len(fit),6)
        elif tag=='balanced':
            idx=self.rotation[self.e]
        elif tag=='shuffle':
            idx=self.rng.permutation(self.rotation[self.e])
        elif tag=='random':
            idx=self.rng.integers(7,size=len(fit))
        else:
            assert tag=='adaptive'
            p=np.full(7,1/7)
            if self.e:
                last=self.assign[self.e-1,fit]
                means=np.bincount(last,weights=self.cost[fit],minlength=7)/np.bincount(last,minlength=7)
                self.damage.append(means)
                excess=np.maximum(means,0.)
                if excess.sum()>0:
                    p=.5*p+.5*excess/excess.sum()
            idx=self.rng.choice(7,size=len(fit),p=p)
        self.assign[self.e,fit]=idx
        self.cost=np.full(len(y),np.nan)
    def batch(self,inputs,ix,keep):
        assert allowed[ix].all() and np.isnan(self.cost[ix]).all()
        selected=patterns[self.assign[self.e,ix]]
        self.active[self.e,ix]=(selected & keep[:,:,0].numpy().T) @ np.array([1,2,4])
        clean=inputs.batch(ix,*views[0])
        all_deg=inputs.batch(ix,*views[7])
        return tuple(torch.where(torch.from_numpy(selected[:,j:j+1]),all_deg[j],clean[j])
                     for j in range(3))+clean[3:]
    def observe(self,ix,compared,target):
        with torch.no_grad():
            c,z=[out['probs'].gather(1,target[:,None]).flatten().clamp_min(1e-7) for out in compared]
            self.cost[ix]=(c.log()-z.log()).numpy()

ref=np.load(b.STEM.parent/'screen_TMC.npz')
assert np.array_equal(ref['condition'],cells) and np.array_equal(ref['sample_id'],ids[test])
for tag in ['paired','balanced','shuffle','random','adaptive']:
    results,assign,active,validation,damage=[],[],[],[],[]
    for i,seed in enumerate(recipe['seeds']):
        print(tag,seed,flush=True)
        chooser=args.view_schedule=Schedule(tag,seed)
        model=b.train_model("TMC",seed,inputs,fit,val,y,emo,args)
        assert np.isfinite(chooser.cost[fit]).all()
        p=np.stack([b.infer(model,inputs,test,c) for c in views])
        if tag=='paired':
            np.testing.assert_allclose(p,ref['probabilities'][i],rtol=1e-4,atol=1e-4)
        results.append(p)
        assign.append(chooser.assign[:,fit])
        active.append(chooser.active[:,fit])
        validation.append(chooser.validation)
        damage.append(chooser.damage)
    np.savez_compressed(b.STEM.parent/f'schedule_{tag}.npz',probabilities=results,condition=cells,
                        model=tag,seeds=recipe['seeds'],sample_id=ids[test],dataset=ds[test],
                        label=y[test],source_group=groups[test],fit_ids=ids[fit],assigned=assign,
                        active=active,validation=validation,damage=damage)
    print('Saved',tag,flush=True)
