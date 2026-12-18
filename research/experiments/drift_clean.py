"""Measure what is lost by suppressing the audio channel on clean inputs."""
from train_directional import b,cache,root,R,torch,np
import pandas as pd
with np.load(cache) as data:
    ix=data['test']
    ref=np.load(R/'submission_benchmark.npz')
    np.testing.assert_array_equal(data['ids'][ix],ref['sample_id'])
    mz=np.load(root/'experiments/mosi_speech/projected.npz')
    text=np.concatenate([data['t_reference'][ix],mz['text'][:,0]])
    audio=np.concatenate([data['a_clean'][ix],mz['audio'][:,0]])
    vision=np.concatenate([data['v_clean'][ix],mz['vision'][:,0]])
    ds=np.r_[ref['dataset'],np.repeat('CMU-MOSI',656)]
    group=np.r_[ref['source_group'],mz['source']]
    y=np.r_[ref['label'],mz['label']]
inp=b.Inputs({'t':text},{'a':audio},{'v':vision},torch.device('cpu'))
out=[];rows=[]
for arch in ['TMC','Softmax']:
    for seed in range(42,48):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',weights_only=True,map_location='cpu'))
        p=np.stack([b.infer(net,inp,np.arange(len(y)),('v',k,'t')) for k in ['a',None]])
        out.append(p)
        for d in np.unique(ds):
            sel=ds==d
            for h,m in enumerate(['base','muted']):
                sc=b.scores(y[sel],p[h,sel])
                rows.append(dict(dataset=d,arch=arch,seed=seed,method=m,**{k:100*sc[k] for k in ['uar','macro_f1','acc2','ece']}))
df=pd.DataFrame(rows)
df.to_csv(R/'drift_muted_clean.csv',index=False)
print(df.groupby(['dataset','method']).uar.mean())
hits=np.stack(out).reshape(2,6,2,len(y),2).argmax(-1)==y
a=hits.mean(0)
rows=[]
for d in np.unique(ds):
    sel=ds==d;labels=y[sel]
    delta=100*(a[:,1]-a[:,0])[:,sel]
    groups,g=np.unique(group[sel],return_inverse=True);n=len(groups)
    rng=np.random.default_rng(918)
    pts=[];draws=[]
    for _ in range(8):
        w=rng.multinomial(n,np.ones(n)/n,1000).astype(float)
        u=rng.multinomial(6,np.ones(6)/6,1000)/6
        both=[]
        for c in [0,1]:
            mask=labels==c
            h=np.stack([np.bincount(g[mask],weights=r[mask],minlength=n) for r in delta])
            den=w@np.bincount(g[mask],minlength=n)
            both.append(((w@h.T)*u).sum(1)/den)
        draws.extend(np.mean(both,0))
    lo,hi=np.percentile(draws,[2.5,97.5])
    rows.append(dict(dataset=d,delta=np.mean([delta[:,labels==c].mean() for c in [0,1]]),low=lo,high=hi))
pd.DataFrame(rows).to_csv(R/'drift_clean_effects.csv',index=False)
print(rows)
