"""Resample seeds and sources independently, pairing arms and retaining both architectures."""
import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
ref=np.load(R/'submission_benchmark.npz')
methods=['base','t','a','v','ta','tv','av','tav','diagonal','rotated']
views={'clean':[0],'triple':[7],'noise':[10,14,15]}
def read(m,arch,seed):
    q='directional' if m=='base' else 'noise' if m=='tav' and seed<45 else 'channel'
    k='plain' if q=='noise' else m
    with np.load(R/f'{q}_runs'/f'{arch}_{seed}_{k}.npz') as f:
        np.testing.assert_array_equal(ref['sample_id'],f['sample_id'])
        return f['probabilities'].argmax(-1)==ref['label']
hits={m:np.stack([[read(m,arch,s) for s in range(42,48)] for arch in ['TMC','Softmax']]) for m in methods}
old=pd.read_csv(R/'channel_effects.csv')
rows=[]
def paired(d,scope,view,name,values,y,src):
    groups,g=np.unique(src,return_inverse=True)
    n=len(groups)
    arr=np.stack([np.bincount(g[y==c],minlength=n) for c in [0,1]])
    grouped=np.array([[np.bincount(g[y==c],weights=row[y==c],minlength=n) for c in [0,1]] for row in values])
    est=100*(grouped.sum(-1)/arr.sum(-1)).mean(1)
    sample=np.random.default_rng(107)
    draws=[]
    for _ in range(16):
        ws=sample.multinomial(n,np.ones(n)/n,500).astype(float)
        wt=sample.multinomial(6,np.ones(6)/6,500)/6
        denom=ws@arr.T
        assert np.min(denom)>0
        per_seed=(ws@grouped.reshape(12,n).T).reshape(-1,6,2)
        draws.extend(100*((per_seed/denom[:,None,:]).mean(2)*wt).sum(1))
    lo,hi=np.percentile(draws,[2.5,97.5])
    omit=(grouped.sum(-1,keepdims=True)-grouped)/(arr.sum(-1,keepdims=True)-arr)
    om=100*omit.mean((0,1))
    if scope=='archive':
        r=old[(old.dataset==d)&(old.arch=='mean')&(old.view==view)&(old.contrast==name)]
        np.testing.assert_allclose(est,r[[f'seed{i}' for i in range(42,48)]].values.flatten(),atol=1e-6)
    rows.append(dict(dataset=d,scope=scope,view=view,contrast=name,estimate=est.mean(),low=lo,high=hi,seed_min=est.min(),
                     seed_max=est.max(),first_three=est[:3].mean(),last_three=est[3:].mean(),positive_seeds=int((est>0).sum()),
                     leave_source_min=om.min(),leave_source_max=om.max(),n_sources=n))
for d in np.unique(ref['dataset']):
    mask=ref['dataset']==d
    y=ref['label'][mask];src=ref['source_group'][mask]
    for v,ix in views.items():
        z={k:h[:,:,ix,:][:,:,:,mask].mean((0,2)) for k,h in hits.items()}
        contrasts={k:z[k]-z['base'] for k in methods[1:]}
        for ch in 'tav':
            pairs=[(m,''.join(h for h in m if h!=ch) or 'base') for m in methods[1:8] if ch in m]
            contrasts['marginal '+ch]=np.mean([z[a]-z[b] for a,b in pairs],0)
        for k,delta in contrasts.items():paired(d,'archive',v,k,delta,y,src)
z=np.load(R.parent.parent/'experiments/shared_speech/projected.npz')
y=z['label'][:256]
def probe(m,arch,seed):
    with np.load(R/'shared_runs'/f'{arch}_{seed}_{m}.npz') as f:
        p=f['p'][1].argmax(-1)==y
        return {name:np.mean([p[a,b] for a,b in ix],0) for name,ix in [('same',[(1,1),(2,2)]),('cross',[(1,2),(2,1)]),
          ('audio',[(1,0),(2,0)]),('text',[(0,1),(0,2)])]}
scores={(m,a,s):probe(m,a,s) for m in ['base','matched','crossed'] for a in ['TMC','Softmax'] for s in range(42,48)}
def data(m,c):return np.mean([[scores[m,a,s][c] for s in range(42,48)] for a in ['TMC','Softmax']],0)
for d in np.unique(z['dataset'][:256]):
    mask=z['dataset'][:256]==d
    for name,delta in [('audio minus text',data('base','audio')-data('base','text')),('same minus cross',data('base','same')-data('base','cross')),
                       ('matched minus crossed',data('matched','same')-data('crossed','same')),('matched minus base',data('matched','same')-data('base','same'))]:
        paired(d,'probe','mask',name,delta[:,mask],y[mask],z['source'][:256][mask])
df=pd.DataFrame(rows)
df.to_csv(R/'seed_source.csv',index=False)
print(df[(df.contrast.isin(['marginal v','audio minus text','matched minus crossed']))].round(3).to_string(index=False))
