from pathlib import Path
import numpy as np,csv
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
cache=np.load(root/'experiments/directional_inputs.npz')
fit,val=cache['fit'],cache['val']
fs={};rows=[]
def moment(x):return x.T@x/len(x)
for k,c,d in [('t','reference','whisper'),('a','clean','muffled'),('v','clean','s1')]:
    x,y=[cache[k+'_'+mode].astype(float) for mode in (c,d)]
    a,b=x[fit],y[fit]
    delta=b-a
    I=np.eye(a.shape[1])
    for control in ['anchor','full','midpoint','pc','average','unpaired']:
        m=(a+b)/2
        C=moment(m-m.mean(0)) if control=='midpoint' else moment(a)
        C+=.01*C.trace()/len(I)*I
        D=moment(delta)
        if control=='average': D=np.outer(delta.mean(0),delta.mean(0))
        if control=='unpaired': D=moment(b[np.random.default_rng(490).permutation(len(b))]-a)
        L=np.linalg.cholesky(C+D)
        Z=np.linalg.solve(L,D)
        u,s,v=np.linalg.svd(Z,full_matrices=False)
        A=np.linalg.solve(L.T,s[0]*np.outer(u[:,0],v[0]))
        full=np.linalg.solve(C+D,D)
        def obj(A):return np.sum(A*(C@A)+(I-A)*(D@(I-A)))
        np.testing.assert_allclose(obj(A),obj(full)+sum(s[1:]**2),rtol=1e-8)
        if control=='full':A=full
        if control=='pc':
            p=np.linalg.eigh(D)[1][:,-1]
            A=np.outer(p,p)
        if control=='midpoint':
            with np.load(R/'noise_filters.npz') as other:
                np.testing.assert_allclose(I-full,other[k+'_plain'],atol=1e-6)
        F=I-A
        fs[k+'_'+control]=F.astype('float32')
        def frac(x,y):return np.sum(x**2)/np.sum(y**2)
        for part,ix in [('fit',fit),('validation',val)]:
            diff=y[ix]-x[ix]
            rows.append(dict(channel=k,method=control,split=part,rank=np.linalg.matrix_rank(A,tol=1e-8),
                objective_fraction=s[0]**2/np.sum(s**2),clean_distortion=frac(x[ix]@A,x[ix]),
                delta_remaining=frac(diff@F,diff),mean_remaining=frac(diff.mean(0)@F,diff.mean(0))))
        print(k,control,'validation',np.round([rows[-1][v] for v in ['clean_distortion','delta_remaining','mean_remaining']],5))
np.savez(R/'anchor_filters.npz',**fs)
with (R/'anchor_fit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
