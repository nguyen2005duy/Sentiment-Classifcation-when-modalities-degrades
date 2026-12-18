"""Compare training-only ASR policies with a locked development pick before test scoring."""
import sys, json, time, argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments'))
import run_submission_benchmark as b
parser=argparse.ArgumentParser()
parser.add_argument('arch',choices=['TMC','Softmax'])
parser.add_argument('--assist',action='store_true',help='Precompute later model checkpoints in reverse order')
args=parser.parse_args()
arch=args.arch
torch.set_num_threads(2)
R=b.STEM.parent
cache=root/'experiments/features_asr_pairs'
out=cache/'weights'
out.mkdir(exist_ok=True)
cfg=json.loads(b.STEM.with_suffix('.json').read_text())
args.width=cfg['model_width']
args.epochs=cfg['epochs']
args.batch_size=cfg['batch_size']
args.fixed_final_epoch=True
transform=[]
ids,ds,y,emo,groups,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=transform)
archive=np.load(b.STEM.with_suffix('.npz'))
for idx,key in [(fit,'fit_ids'),(cal,'calibration_ids'),(val,'validation_ids'),(test,'sample_id')]:
    np.testing.assert_array_equal(ids[idx],archive[key])
assert np.all(ds[fit]=='CMU-MOSEI') and np.all(ds[val]=='CMU-MOSEI')
inputs=b.Inputs(t,a,v,torch.device('cpu'))
allowed=np.zeros(len(ids),bool)
allowed[fit]=True
methods=['base','zero','swap','blend','extend','filtered','noise','random','isotropic','nearest']

def load_pairs():
    for _ in range(2400):
        if (cache/'complete.npz').exists() and (cache/'pairs.json').exists(): break
        time.sleep(1)
    with np.load(cache/'complete.npz') as z:
        raw=z['features']
        lookup={s:i for i,s in enumerate(ids)}
        ix=np.array([lookup[s] for s in z['sample_id']])
    assert len(np.unique(ix))==1024 and set(ix[:768])<=set(fit) and set(ix[768:])<=set(val)
    scaler,pca=transform
    proj=pca.transform(scaler.transform(raw.reshape(-1,2181))).astype('float32').reshape(len(ix),2,256)
    assert np.isfinite(proj).all()
    for j,name in enumerate(['filtered_pair','noise_pair']):
        inputs.text[name]=torch.zeros_like(inputs.text['whisper'])
        inputs.text[name][ix]=torch.from_numpy(proj[:,j])
    bank=ix[:768]
    delta=proj[:768,1]-proj[:768,0]
    def unit(x):
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
    sim=unit(t['whisper'][fit])@unit(proj[:768,0]).T
    sim[groups[fit,None]==groups[bank]]= -np.inf
    neighbors=np.zeros((len(ids),8),dtype=int)
    neighbors[fit]=np.argpartition(-sim,7,axis=1)[:,:8]
    assert not np.any(groups[fit,None]==groups[bank[neighbors[fit]]])
    selected=np.zeros(len(ids),bool)
    selected[bank]=True
    return ix[768:],selected,torch.from_numpy(delta),neighbors

def policy(x,keep,ix,branch):
    assert allowed[ix].all()
    if method=='base': return x*keep
    if branch==0: return x
    if method=='swap': return torch.where(keep,x,x.roll(1,0))
    if method=='blend': return torch.where(keep,x,.75*x+.25*x.roll(1,0))
    if method=='extend': return keep*(x+.5*(x-inputs.text['reference'][ix]))
    if method in ['filtered','noise']:
        return keep*torch.where(torch.from_numpy(selected[ix,None]),inputs.text[method+'_pair'][ix],x)
    if method in ['random','isotropic','nearest']:
        j=neighbors[ix,rng.integers(8,size=len(ix))] if method=='nearest' else rng.integers(len(delta),size=len(ix))
        residual=delta[j]
        if method=='isotropic':
            r=torch.from_numpy(iso.standard_normal(x.shape,dtype=np.float32))
            residual=torch.nn.functional.normalize(r,dim=1)*residual.norm(dim=1,keepdim=True)
        return keep*(x+.5*residual)
    assert method=='zero'
    return keep*x

def path(name,seed): return out/f'{arch}_{name}_{seed}.pt'
def load_model(name,seed):
    model=b.MODELS[arch](256,192,128,1,1,1,h=args.width)
    model.load_state_dict(torch.load(path(name,seed),map_location='cpu',weights_only=True))
    return model.eval()

args.text_policy=policy
for method in (['nearest','isotropic','random'] if args.assist else methods):
    if method==('nearest' if args.assist else 'filtered'):
        print('Loading matched ASR pairs',flush=True)
        dev,selected,delta,neighbors=load_pairs()
    for seed in cfg['seeds']:
        if path(method,seed).is_file(): continue
        print(arch,method,seed,flush=True)
        rng=np.random.default_rng(2900+seed)
        iso=np.random.default_rng(3900+seed)
        model=b.train_model(arch,seed,inputs,fit,val,y,emo,args)
        file=path(method,seed)
        tmp=file.with_suffix('.assist.tmp' if args.assist else '.tmp')
        torch.save(model.state_dict(),tmp)
        if file.exists(): tmp.unlink()
        else: tmp.replace(file)

if args.assist: sys.exit(0)

scores=[]
for method in methods:
    for seed in cfg['seeds']:
        model=load_model(method,seed)
        record=dict(arch=arch,method=method,seed=seed)
        for name,idx,condition in [('clean',val,('clean','clean','reference')),('filtered',dev,('s1','muffled','filtered_pair')),('noise',dev,('s1','muffled','noise_pair'))]:
            record[name]=balanced_accuracy_score(y[idx],b.infer(model,inputs,idx,condition).argmax(1))
        scores.append(record)
tmp=R/f'asr_dev_{arch}.tmp'
tmp.write_text(json.dumps(scores,indent=2))
tmp.replace(R/f'asr_dev_{arch}.json')
print('Development scores saved',arch,flush=True)
for _ in range(2400):
    if (R/'asr_pick.json').exists(): break
    time.sleep(1)
assert (R/'asr_pick.json').exists()
cells=['C','V','A','T','VA','VT','AT','VAT']
views=[('s1' if 'V' in c else 'clean','muffled' if 'A' in c else 'clean',
        'whisper' if 'T' in c else 'reference') for c in cells]
cells+=['N95+AT','Dark+AT','VAT+noiseASR','N95','Dark','NoiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']
views+=list(b.CONDITIONS.values())[6:9]+[('s3','clean','reference'),('dark','clean','reference'),
    ('clean','clean','noisy_whisper'),('s3','muffled','noisy_whisper'),('dark','muffled','noisy_whisper')]
ref=np.load(R/f'composition_{arch}_full.npz')
np.testing.assert_array_equal(ref['condition'],cells)
np.testing.assert_array_equal(ref['sample_id'],ids[test])
for method in methods:
    preds=[]
    for i,seed in enumerate(cfg['seeds']):
        model=load_model(method,seed)
        pred=np.stack([b.infer(model,inputs,test,mode) for mode in views])
        if method=='base': np.testing.assert_allclose(ref['probabilities'][i],pred,rtol=1e-4,atol=1e-4)
        preds.append(pred)
    np.savez_compressed(R/f'asr_{arch}_{method}.npz',probabilities=preds,condition=cells,
                        model=arch,method=method,seeds=cfg['seeds'],sample_id=ids[test],dataset=ds[test],
                        label=y[test],source_group=groups[test],fit_ids=ids[fit])
    print('Saved test',arch,method,flush=True)
