"""Linear attenuation in coordinates with high within-clip degradation relative to clip variation."""
import numpy as np
from scipy.linalg import eigh
def matrix(x,y,label,kind):
    x=x.astype(float);y=y.astype(float)
    delta=y-x
    mid=(x+y)/2
    mid-=mid.mean(0)
    C=mid.T@mid/len(x)
    C+=np.eye(len(C))*.01*np.trace(C)/len(C)
    D=delta.T@delta/len(delta)
    e,U=eigh(D,C)
    e=e.clip(min=0)
    gain=1/(1+e)
    # C-orthonormal basis. Right multiplication acts on row vectors.
    removed=(U*(1-gain))@U.T@C
    if kind=='plain':pass
    elif kind=='protected':
        u=mid[label==1].mean(0)-mid[label==0].mean(0)
        u/=np.linalg.norm(u)
        removed-=np.outer(u,u@removed)
        assert np.linalg.norm(u@removed)<1e-7
    elif kind=='permuted':
        return matrix(x,y[np.random.default_rng(310).permutation(len(y))],label,'protected')
    elif kind=='mean':
        u=delta.mean(0)
        u/=np.linalg.norm(u)
        removed=np.outer(u,u)
    else:raise ValueError(kind)
    F=np.eye(x.shape[1])-removed
    def energy(Z):return (Z**2).sum()
    v=mid[label==1].mean(0)-mid[label==0].mean(0)
    diagnostics=dict(rank=len(e),high=int((e>=1).sum()),mean_gain=gain.mean(),shift_remaining=energy(delta@F)/energy(delta),
                     mid_remaining=energy(mid@F)/energy(mid),centroid_change=np.linalg.norm(v@F-v)/np.linalg.norm(v))
    return F.astype('float32'),diagnostics
if __name__=='__main__':
    from pathlib import Path
    import csv
    root=Path(__file__).resolve().parents[2]
    z=np.load(root/'experiments/directional_inputs.npz')
    fit=z['fit'];rows=[];fs={}
    for k,c,d in [('t','reference','whisper'),('a','clean','muffled'),('v','clean','s1')]:
        for kind in ['plain','protected','permuted','mean']:
            M,dg=matrix(z[k+'_'+c][fit],z[k+'_'+d][fit],z['y'][fit],kind)
            rows.append(dict(channel=k,method=kind,**dg))
            fs[k+'_'+kind]=M
            print(k,kind,*[round(float(x),4) for x in dg.values()])
    with (root/'research/results/noise_filter_fit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    np.savez(root/'research/results/noise_filters.npz',**fs)
