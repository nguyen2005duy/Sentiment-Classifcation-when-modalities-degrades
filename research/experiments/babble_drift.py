"""Decompose class interactions by changed input at the fixed decision threshold."""
import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'babble.npz')
q=z['p'][:,:,0]
rows=[]
for j,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128);y=z['label'][ix]
    src,g=np.unique(z['source'][ix],return_inverse=True)
    n=len(src);rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    valid=(den[0]>0)&(den[1]>0)
    for metric,arr in [('positive decisions',q.argmax(-1)),('positive probability',q[...,1])]:
        p=100*arr[:,:,:,ix].astype(float).mean(0)
        for h,channel in enumerate(['audio','text','joint'],1):
            speech=p[:,h]-p[:,0]
            white=(p[:,h+3] if j==2 else (p[:,h+3]+p[:,h+6])/2)-p[:,0]
            for name,a in [('speech',speech),('white',white),('speech_minus_white',speech-white)]:
                pts=[];draws=[]
                for c in [0,1]:
                    sel=y==c
                    group=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in a])
                    pts.append(a[:,sel].mean(1))
                    draws.append(((w[valid]@group.T)*u[valid]).sum(1)/den[c][valid])
                lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
                rows.append(dict(dataset=d,channel=channel,metric=metric,noise=name,delta=np.mean(pts),low=lo,high=hi,
                                 negative=pts[0].mean(),positive=pts[1].mean(),positive_seeds=int((np.mean(pts,0)>0).sum())))
df=pd.DataFrame(rows)
cc=pd.read_csv(R/'babble_class.csv')
for r in cc.itertuples():
    t=df[(df.dataset==r.dataset)&(df.noise==r.noise)&(df.metric=='positive decisions')].set_index('channel')
    np.testing.assert_allclose(r.difference,2*(t.loc['text'].delta-t.loc['audio'].delta),atol=1e-6)
df.to_csv(R/'babble_drift.csv',index=False)
print(df[(df.metric=='positive decisions')&(df.noise=='speech_minus_white')].round(2).to_string(index=False))
