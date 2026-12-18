"""Recompute all drift comparisons from predictions with independent score aggregation."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'drift_probe.npz')
b=np.load(R/'babble.npz')
np.testing.assert_array_equal(z['sample_id'],b['sample_id'])
np.testing.assert_allclose(z['p'][:,:,0],b['p'][:,:,0],atol=1e-5)
m=pd.read_csv(R/'drift_probe_metrics.csv')
e=pd.read_csv(R/'drift_probe_effects.csv')
assert len(m)==1944 and len(e)==180
for j,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(128*j,128*j+128)
    y=z['label'][ix]
    p=z['p'][:,:,:,:,ix]
    pred=p.argmax(-1)
    hits=pred==y
    uar=np.mean([hits[...,y==c].mean(-1) for c in [0,1]],0)*100
    a=m[m.dataset==d].set_index(['arch','seed','method','condition'])
    for i,s,k,h in np.ndindex(uar.shape):
        if j==2 and h>=7:continue
        r=a.loc[(z['arch'][i],42+s,z['method'][k],z['condition'][h])]
        np.testing.assert_allclose([uar[i,s,k,h],uar[i,s,k,0]-uar[i,s,k,h],100*hits[i,s,k,h].mean()],[r.uar,r.gap,r.acc2],atol=1e-6)
    def balanced(x):
        return 100*np.mean([x[...,y==c].astype(float).mean((0,1,-1)) for c in [0,1]],0)
    avg=uar.mean((0,1))
    calc={'original':avg[:,0],'speech':avg[:,3],'white':avg[:,6] if j==2 else avg[:,[6,9]].mean(1)}
    calc['joint']=(calc['speech']+calc['white'])/2
    for what,t in [('drift',pred),('probability drift',p[...,1])]:
        x=balanced(t)
        calc[what]=x[:,1]-(x[:,4] if j==2 else x[:,[4,7]].mean(1))
    for r in e[e.dataset==d].itertuples():
        k,l=[list(z['method']).index(v) for v in [r.method,r.control]]
        np.testing.assert_allclose(calc[r.metric][k]-calc[r.metric][l],r.delta,atol=1e-6)
    print(d,'decision drift',np.round(calc['drift'],2),'joint',np.round(calc['joint'],2))
print('Verified all 1944 probe metric rows and 180 paired comparisons')
