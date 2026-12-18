"""Run fixed training comparisons. Each subprocess uses one CPU thread."""
from pathlib import Path
from functools import partial
from types import SimpleNamespace
import json,sys,os,subprocess
os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np
import torch
from directional_loss import METHODS,EXTENSION,margin_loss
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments'))
import run_submission_benchmark as b
R=b.STEM.parent
dest=R/'directional_runs'
cache=root/'experiments'/'directional_inputs.npz'
torch.set_num_threads(1)
seeds=list(range(42,48))

def prepare():
    ids,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data()
    archive=np.load(b.STEM.with_suffix('.npz'))
    for idx,key in [(cal,'calibration_ids'),(fit,'fit_ids'),(test,'sample_id'),(val,'validation_ids')]:
        np.testing.assert_array_equal(ids[idx],archive[key])
    np.testing.assert_array_equal(y[test],archive['label'])
    assert (ds[fit]=='CMU-MOSEI').all()
    arrays={prefix+'_'+k:z for prefix,block in [('t',t),('a',a),('v',v)] for k,z in block.items()}
    np.savez(cache,ids=ids.astype(str),y=y,emo=emo,fit=fit,val=val,test=test,**arrays)

def worker(seed,extension):
    cfg=json.loads(b.STEM.with_suffix('.json').read_text())
    args=SimpleNamespace(width=cfg['model_width'],epochs=12,batch_size=cfg['batch_size'],fixed_final_epoch=True)
    with np.load(cache) as data:
        y,emo,fit,val,test=[data[k] for k in ['y','emo','fit','val','test']]
        inputs=b.Inputs(*[{k[2:]:data[k] for k in data.files if k.startswith(prefix+'_')} for prefix in 'tav'],torch.device('cpu'))
        ids=data['ids'][test]
    cells=['C','V','A','T','VA','VT','AT','VAT']
    views=[('s1' if 'V' in c else 'clean','muffled' if 'A' in c else 'clean',
            'whisper' if 'T' in c else 'reference') for c in cells]
    cells+=['N95+AT','Dark+AT','VAT+noiseASR','N95','Dark','NoiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']
    views+=list(b.CONDITIONS.values())[6:9]+[('s3','clean','reference'),('dark','clean','reference'),
        ('clean','clean','noisy_whisper'),('s3','muffled','noisy_whisper'),('dark','muffled','noisy_whisper')]
    for arch in ['TMC','Softmax']:
        ref=np.load(R/f'composition_{arch}_full.npz')
        np.testing.assert_array_equal(ids,ref['sample_id'])
        np.testing.assert_array_equal(cells,ref['condition'])
        weights=torch.tensor(len(fit)/(2*np.bincount(y[fit])),dtype=torch.float32)
        for method in (EXTENSION if extension else METHODS):
            args.margin_loss=None if method=='base' else partial(margin_loss,method,weights=weights)
            model=b.train_model(arch,seed,inputs,fit,val,y,emo,args)
            p=np.stack([b.infer(model,inputs,test,c) for c in views])
            if method=='base' and seed<45:
                np.testing.assert_allclose(p,ref['probabilities'][seed-42],atol=1e-4,rtol=1e-4)
            np.savez_compressed(dest/f'{arch}_{seed}_{method}.npz',sample_id=ids,condition=cells,probabilities=p,seed=seed,method=method,arch=arch)
            print('Saved',arch,method,seed,flush=True)

if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    extension='--extension' in sys.argv
    if len(sys.argv)>1 and sys.argv[1].isdigit():
        worker(int(sys.argv[1]),extension)
    else:
        if not extension or not cache.exists(): prepare()
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(seed)]+sys.argv[1:]) for seed in seeds]
        codes=[j.wait() for j in jobs]
        if any(codes): raise RuntimeError(codes)
        print('Finished', 24 if extension else 72, 'runs',flush=True)
