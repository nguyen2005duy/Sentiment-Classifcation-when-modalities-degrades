"""Resample whole eight-clip decode batches to allow within-batch dependence."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'alignment.npz')
effects=pd.read_csv(R/'alignment_effects.csv')
rows=[]
for ds in np.unique(z['dataset']):
    sel=z['dataset']==ds
    y=z['label'][sel]
    groups,g=np.unique(np.flatnonzero(sel)//8,return_inverse=True)
    n=len(groups)
    rng=np.random.default_rng(91270)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)[:,g]
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    for c in [0,1]:
        den=w[:,y==c].sum(1)[:,None]
        assert den.min()>0
        w[:,y==c]/=2*den
    p=z['p'][...,sel,:]
    hits=(p.argmax(-1)==y).mean(0)
    for m,q in [(1,0),(1,2),(1,3),(1,5),(6,5)]:
        delta=100*(hits[:,m]-hits[:,q])
        method,control=z['method'][[m,q]]
        for name,x in [('joint',delta[:,1:].mean(1)),('original',delta[:,0]),('white',delta[:,1]),('speech',delta[:,2])]:
            point=np.mean([x[:,y==c].mean() for c in [0,1]])
            draws=((w@x.T)*u).sum(1)
            lo,hi=np.percentile(draws,[2.5,97.5])
            if name in ['joint','original']:
                sub=effects[(effects.dataset==ds)&(effects.method==method)&(effects.control==control)&(effects.metric==name)]
                np.testing.assert_allclose(point,sub.iloc[0].delta,atol=1e-7)
            rows.append(dict(dataset=ds,batches=n,method=method,control=control,metric=name,delta=point,low=lo,high=hi))
df=pd.DataFrame(rows)
df.to_csv(R/'alignment_batch.csv',index=False)
print(df[(df.method=='blend')&((df.metric=='joint')|(df.control=='matched'))].round(2).to_string(index=False))
