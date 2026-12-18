"""Individual stability diagnostics and paired worst-case recall across two interference types."""
import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'drift_probe.npz')
rows=[]
for j,ds in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128)
    p=z['p'][:,:,:,:,ix]
    y=z['label'][ix]
    groups,g=np.unique(z['source'][ix],return_inverse=True)
    n=len(groups);rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    assert all((k>0).all() for k in den)
    for key,h in [('audio',1),('joint',3)]:
        B=p[:,:,:,h]
        acc={}
        for b in ([h+3] if j==2 else [h+3,h+6]):
            W=p[:,:,:,b]
            bp,wp=B.argmax(-1),W.argmax(-1)
            for k,a in [('switch',bp!=wp),('to_positive',bp>wp),('to_negative',bp<wp),
                        ('absolute_probability',abs(B[...,1].astype(float)-W[...,1])),
                        ('both_correct',(bp==y)&(wp==y)),('either_correct',(bp==y)|(wp==y))]:
                acc.setdefault(k,[]).append(a)
        vals={k:100*np.mean(v,axis=(0,1)) for k,v in acc.items()}
        np.testing.assert_allclose(vals['switch'],vals['to_positive']+vals['to_negative'],atol=1e-7)
        np.testing.assert_allclose(vals['switch'],vals['either_correct']-vals['both_correct'],atol=1e-7)
        for metric,a in vals.items():
            for i,m in enumerate(z['method']):
                diff=a[:,i]-a[:,0]
                pts=[];draws=[]
                for c in [0,1]:
                    sel=y==c
                    pts.append(a[:,i,sel].mean())
                    hsum=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in diff])
                    draws.append(((w@hsum.T)*u).sum(1)/den[c])
                lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
                rows.append(dict(dataset=ds,channel=key,method=m,metric=metric,score=np.mean(pts),
                                 delta=np.mean([diff[:,y==c].mean() for c in [0,1]]),low=lo,high=hi,neg=pts[0],pos=pts[1]))
df=pd.DataFrame(rows)
df.to_csv(R/'drift_switch.csv',index=False)
print(df[(df.method=='contrast')&df.metric.isin(['switch','absolute_probability','both_correct'])].round(3).to_string(index=False))
