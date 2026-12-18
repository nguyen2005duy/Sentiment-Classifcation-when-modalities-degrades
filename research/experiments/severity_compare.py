"""Averaging severities inside each observation avoids treating the same clip as three."""
import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'severity.npz')
rows=[]
for j,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128);y=z['label'][ix]
    src,g=np.unique(z['source'][ix],return_inverse=True);n=len(src)
    rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    p=z['p'][...,ix,:];pred=p.argmax(-1);hit=pred==y
    vals={'mean UAR':hit.mean(4),'both correct':hit.all(4),'switch':pred[...,1,:]!=pred[...,0,:],
          'probability shift':abs(p[...,1,:,1]-p[...,0,:,1]),'all six correct':hit.all((3,4))[:,:,:,None,:]}
    for k,v in vals.items():
        a=100*v.astype(float).mean((0,3))
        for i,m in enumerate(z['method']):
            if m=='contrast':continue
            delta=a[:,1]-a[:,i]
            pts=[];draws=[]
            for c in [0,1]:
                sel=y==c
                h=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in delta])
                draws.append(((w@h.T)*u).sum(1)/den[c])
                pts.append(delta[:,sel].mean(1))
            lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
            rows.append(dict(dataset=d,metric=k,control=m,delta=np.mean(pts),low=lo,high=hi,positive_seeds=int((np.mean(pts,0)>0).sum())))
df=pd.DataFrame(rows)
e=pd.read_csv(R/'severity_effects.csv')
for r in df[df.metric!='all six correct'].itertuples():
    sub=e[(e.metric==r.metric)&(e.dataset==r.dataset)].groupby('method').score.mean()
    np.testing.assert_allclose(r.delta,sub.contrast-sub[r.control],atol=1e-6)
df.to_csv(R/'severity_compare.csv',index=False)
print(df[df.control.isin(['base','speech'])].round(2).to_string(index=False))
