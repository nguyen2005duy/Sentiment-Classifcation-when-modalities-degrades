"""Verify closed-form paired filters against stationarity and an independent spectral solution."""
import numpy as np,csv
from pathlib import Path
from scipy.linalg import orth
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
z=np.load(root/'experiments/directional_inputs.npz')
old=np.load(R/'noise_filters.npz')
fit=z['fit']
y=z['y'][fit]
def diff(x,y):
    return x[y==1].mean(0)-x[y==0].mean(0)
fs={};rows=[]
for k,c,d in [('t','reference','whisper'),('a','clean','muffled'),('v','clean','s1')]:
    a,b=[z[k+'_'+i][fit].astype(float) for i in [c,d]]
    m=(a+b)/2
    C=np.cov(m,rowvar=False,bias=True)
    I=np.eye(len(C))
    C+=.01*np.trace(C)/len(C)*I
    D=(a-b).T@(a-b)/len(y)
    H=C+D
    F0=np.linalg.solve(H,C)
    np.testing.assert_allclose(F0,old[k+'_plain'],atol=1e-6)
    def loss(F):return np.sum((F-I)*(C@(F-I))+F*(D@F))
    for method in ['mid','both','shuffled']:
        labels=np.random.default_rng(2168).permutation(y) if method=='shuffled' else y
        V=orth(np.stack([diff(x,labels) for x in ([m] if method=='mid' else [a,b])],axis=1))
        W=np.linalg.solve(H,V)
        F=F0+W@np.linalg.solve(V.T@W,V.T@(I-F0))
        residual=np.linalg.norm(V.T@(F-I))
        stat=np.linalg.norm((I-V@V.T)@(H@F-C))/np.linalg.norm(C)
        Eu=F0+V@V.T@(I-F0)
        if method=='mid':np.testing.assert_allclose(Eu,old[k+'_protected'],atol=1e-6)
        assert residual<1e-8 and stat<1e-8 and loss(F)<=loss(Eu)+1e-7
        shift=[np.linalg.norm(diff(x,y)@(F-I))/np.linalg.norm(diff(x,y)) for x in [a,b]]
        if method=='both':assert max(shift)<1e-8
        rows.append(dict(channel=k,method=method,constraint=residual,optimality=stat,objective=loss(F),
                         euclidean=loss(Eu),plain=loss(F0),clean_change=shift[0],degraded_change=shift[1]))
        fs[k+'_'+method]=F.astype('float32')
        print(k,method,'relative class changes',np.round(shift,4),'objective vs Euclidean',round(loss(F)/loss(Eu),4))
np.savez(R/'exact_filters.npz',**fs)
with (R/'exact_fit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
