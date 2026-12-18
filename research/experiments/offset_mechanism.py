"""Describe the contribution of the nonlinear classifier to two-transcript fusion."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
rows=[]
for name in ['alignment','alignment_mosi']:
    z=np.load(R/f'{name}.npz')
    assert list(z['method'][:4])==['matched','blend','shift','mean']
    effects=pd.read_csv(R/f'{name}_effects.csv')
    if name=='alignment_mosi':
        effects=effects[effects.excluded==-1]
        data=np.full(len(z['label']),'CMU-MOSI')
    else:data=z['dataset']
    for ds in np.unique(data):
        sub=effects if name=='alignment_mosi' else effects[effects.dataset==ds]
        sel=data==ds
        y=z['label'][sel]
        p=z['p'][... ,sel,:]
        pred=p.argmax(-1)[:,:,:4,2 if name=='alignment_mosi' else 1:]
        a,b,u,m=pred.transpose(2,0,1,3,4)
        score=lambda x:100*np.mean([x[...,y==c].mean() for c in [0,1]])
        assert (m[a==u]==a[a==u]).all()
        for x,method in [(b,'blend'),(m,'mean')]:
            for v,control in [(a,'matched'),(m,'mean')]:
                if method==control:continue
                total=0
                for h,mask in [('agree',a==u),('disagree',a!=u)]:
                    gain=score(mask&(x==y)&(v!=y))
                    loss=score(mask&(x!=y)&(v==y))
                    total+=gain-loss
                    rows.append(dict(dataset=ds,method=method,control=control,stratum=h,mass=score(mask),gain=gain,loss=loss,net=gain-loss))
                ref=sub[(sub.method==method)&(sub.control==control)&(sub.metric=='joint')].iloc[0]
                np.testing.assert_allclose(total,ref.delta,atol=1e-7)
df=pd.DataFrame(rows)
df.to_csv(R/'alignment_mechanism.csv',index=False)
print(df.round(3).to_string(index=False))
