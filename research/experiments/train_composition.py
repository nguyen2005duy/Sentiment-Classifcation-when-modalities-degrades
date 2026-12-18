"""Fixed-epoch matched-exposure training with no extra inference components."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
import json

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "experiments"))
import run_submission_benchmark as b

parser=argparse.ArgumentParser()
parser.add_argument("--no-modality-dropout", action="store_true")
parser.add_argument("--swap-text", action="store_true")
flags=parser.parse_args()
disable=flags.no_modality_dropout
if disable and flags.swap_text:
    parser.error("Text replacement requires the dropout mask")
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
args.fixed_final_epoch=True
args.disable_modality_dropout=disable
args.swap_dropped_text=flags.swap_text
class Schedule:
    def __init__(self,tag,seed):
        self.tag=tag
        self.assign=np.full((args.epochs,len(y)),-1,dtype=np.int8)
        self.active=np.zeros_like(self.assign)
        self.rng=np.random.default_rng(8700+seed)
        # Each block of six gives each clip exactly four degradations per input.
        # The residual four clips cycle a four-row matched block instead.
        rows={'pairs':[3,4,5,3,4,5], 'mixed':[0,1,2,6,6,6],
              'full':[6]*6, 'clean':[7]*6}[tag]
        for start in range(0,args.epochs,6):
            perm=self.rng.permutation(fit)
            assert len(perm)%6==4
            for i in range(6):
                self.assign[start+i,perm[:-4]]=np.roll(rows,i).tolist()*((len(perm)-4)//6)
                self.assign[start+i,perm[-4:]]=np.roll(np.array(rows)[[0,1,3,5]],i)
    def begin(self,epoch):
        self.e=epoch-1
    def batch(self,inputs,ix,keep):
        assert allowed[ix].all()
        selected=patterns[self.assign[self.e,ix]]
        self.active[self.e,ix]=(selected & keep[:,:,0].numpy().T) @ np.array([1,2,4])
        clean=inputs.batch(ix,*views[0])
        all_deg=inputs.batch(ix,*views[7])
        return tuple(torch.where(torch.from_numpy(selected[:,j:j+1]),all_deg[j],clean[j])
                     for j in range(3))+clean[3:]
    def observe(self,ix,compared,target):
        pass

patterns=np.vstack([patterns,[False]*3])
for arch in ['TMC','Softmax']:
    for tag in (['full'] if flags.swap_text else ['full','clean'] if disable else ['pairs','mixed','full','clean']):
        key='swap' if flags.swap_text else tag+'_nodrop' if disable else tag
        results,assign,active=[],[],[]
        for seed in recipe['seeds']:
            print(arch,tag,seed,flush=True)
            chooser=args.view_schedule=Schedule(tag,seed)
            model=b.train_model(arch,seed,inputs,fit,val,y,emo,args)
            results.append(np.stack([b.infer(model,inputs,test,c) for c in views]))
            assign.append(chooser.assign[:,fit])
            active.append(chooser.active[:,fit])
        np.savez_compressed(b.STEM.parent/f'composition_{arch}_{key}.npz',probabilities=results,condition=cells,
                            model=arch,method=key,seeds=recipe['seeds'],sample_id=ids[test],dataset=ds[test],
                            label=y[test],source_group=groups[test],fit_ids=ids[fit],assigned=assign,active=active)
        print('Saved',arch,key,flush=True)
