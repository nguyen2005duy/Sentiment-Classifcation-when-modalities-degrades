import numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score,f1_score
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'phase.npz')
sev=np.load(R/'severity.npz')
np.testing.assert_array_equal(z['ids'],sev['ids'])
np.testing.assert_allclose(z['p'][:,:,:,[0,2]],sev['p'][:,:,:,1],atol=1e-5)
audit=pd.read_csv(R/'phase_audit.csv')
np.testing.assert_array_equal(audit.sample_id,z['ids'])
assert audit.relative_error.max()<1e-6 and abs(audit.snr-5).max()<1e-4
F=np.load(R/'drift_filters.npz')['contrast']
# Recover sign-independent coordinates, oriented toward competing speech.
_,U=np.linalg.eigh(np.eye(len(F))-F)
axis=U[:,-1]
x=z['audio']@axis
if (x[2]-x[0]).mean()<0:x=-x
assert ((x[2]-x[0])>0).all()
records=[];effects=[];geom=[]
for j,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128);y=z['label'][ix]
    src,g=np.unique(z['source'][ix],return_inverse=True);n=len(src)
    rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    assert all((a>0).all() for a in den)
    X=x[:,ix]
    a1=w@np.bincount(g,weights=X[1]-X[0],minlength=n)
    a2=w@np.bincount(g,weights=X[2]-X[0],minlength=n)
    lo,hi=np.quantile(a1/a2,[.025,.975])
    geom.append(dict(dataset=d,fraction=(X[1]-X[0]).mean()/(X[2]-X[0]).mean(),low=lo,high=hi,
                    closer_to_speech=int((abs(X[1]-X[2])<abs(X[1]-X[0])).sum())))
    p=z['p'][...,ix,:]
    pred=p.argmax(-1)
    for a,s,k,h in np.ndindex(p.shape[:4]):
        r=pred[a,s,k,h];conf=p[a,s,k,h].max(1).astype(float)
        ec=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=(r==y)-conf)).sum()/len(y)
        records.append(dict(dataset=d,arch=z['arch'][a],seed=s+42,method=z['method'][k],noise=z['noise'][h],
            uar=100*balanced_accuracy_score(y,r),macro_f1=100*f1_score(y,r,average='macro'),acc2=100*(r==y).mean(),ece=100*ec))
    for metric,v in [('positive decisions',pred),('positive probability',p[...,1]),('UAR',pred==y)]:
        arr=100*v.astype(float).mean(0)
        for k,m in enumerate(z['method']):
            for l,r in [(1,0),(2,1),(2,0)]:
                delta=arr[:,k,l]-arr[:,k,r]
                pts=[];draws=[]
                for c in [0,1]:
                    sel=y==c
                    counts=np.stack([np.bincount(g[sel],weights=t[sel],minlength=n) for t in delta])
                    draws.append(((w@counts.T)*u).sum(1)/den[c]);pts.append(delta[:,sel].mean())
                lo,hi=np.quantile(np.mean(draws,0),[.025,.975])
                effects.append(dict(dataset=d,metric=metric,method=m,comparison=z['noise'][l]+' minus '+z['noise'][r],
                                    delta=np.mean(pts),low=lo,high=hi,negative=pts[0],positive=pts[1]))
df=pd.DataFrame(effects);mm=pd.DataFrame(records);gg=pd.DataFrame(geom)
mm['gap_from_white']=mm.groupby(['dataset','arch','seed','method']).uar.transform('first')-mm.uar
for r in df[df.metric=='UAR'].itertuples():
    tab=mm[(mm.dataset==r.dataset)&(mm.method==r.method)].groupby('noise').uar.mean()
    a,b=r.comparison.split(' minus ')
    np.testing.assert_allclose(tab[a]-tab[b],r.delta,atol=1e-6)
mm.to_csv(R/'phase_metrics.csv',index=False);df.to_csv(R/'phase_effects.csv',index=False);gg.to_csv(R/'phase_geometry.csv',index=False)
lines=['# Randomizing the phase of the background speech','',
       'The surrogate preserves the interference magnitude spectrum, with maximum relative error %.2g across 384 examples. Each example uses the same foreground signal, 5 dB SNR, face overlay and unperturbed transcript. White noise uses the first draw only. The comparison is exploratory. [Protocol](../experiments/phase_protocol.md).'%audit.relative_error.max(),'',
       'The fraction measures mean movement along the fitted acoustic direction between white noise and the surrogate, divided by mean movement between white noise and competing speech. It is a ratio of signed projected distances. The direction sign cancels. A value near 100%% indicates similar average projections for the surrogate and competing speech. Prediction shifts are class-balanced percentage points from the paired baseline. Intervals resample sources and seeds for predictions, and sources for the geometry.','',
       '| Corpus | Fraction [95% interval] | Surrogate minus white | Speech minus surrogate | Speech minus white |','|---|---:|---:|---:|---:|']
for r in gg.itertuples():
    sub=df[(df.dataset==r.dataset)&(df.method=='base')&(df.metric=='positive decisions')]
    lines.append(f'| {r.dataset} | {r.fraction*100:.1f}% [{r.low*100:.1f}, {r.high*100:.1f}] | '+' | '.join(f'{x.delta:+.2f} [{x.low:+.2f}, {x.high:+.2f}]' for x in sub.itertuples())+' |')
lines+=['','Phase randomization alters temporal structure and higher-order statistics. This control alone cannot isolate the effect of words or intelligibility. [Per-run metrics](phase_metrics.csv) · [Effects](phase_effects.csv) · [Waveform audit](phase_audit.csv)']
(R/'phase.md').write_text('\n'.join(lines).replace('100%%','100%')+'\n')
print('Verified 384 noise spectra, 5 dB replay,',len(mm),'metric rows and',len(df),'effects')
