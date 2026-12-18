from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'joint_speech.npz')
extra=np.load(R/'paired_probe.npz')
for key in ['ids','label','source','dataset','noise','arch','seed']:np.testing.assert_array_equal(z[key],extra[key])
names=np.r_[z['method'],extra['method'][1:]]
assert len(set(names))==len(names)
rows=[]
for ds in np.unique(z['dataset']):
    sel=z['dataset']==ds
    y=z['label'][sel]
    n=len(y)
    assert len(np.unique(z['source'][sel]))==n
    rng=np.random.default_rng(58129)
    w=rng.multinomial(n,np.full(n,1/n),8000).astype(float)
    u=rng.multinomial(6,np.full(6,1/6),8000)/6
    for c in [0,1]:w[:,y==c]/=2*w[:,y==c].sum(1)[:,None]
    prob=np.concatenate([z['p'],extra['p'][:,:,1:]],2)[...,sel,:].astype(float)
    p=prob[...,1]
    hit=prob.argmax(-1)==y
    F,G=hit[:,:,:,0,1],hit[:,:,:,0,2]
    W,B=hit[:,:,:,1,1],hit[:,:,:,2,2]
    S=F^G
    J=W^B
    x,a,t,b=[p[:,:,:,i,j] for i,j in [(1,1),(2,1),(1,2),(2,2)]]
    A=(a-x+b-t)/2
    T=(t-x+b-a)/2
    np.testing.assert_allclose(4*A*T,(b-x)**2-(a-t)**2,atol=1e-12)
    def energy(v):
        return 10000*(v*v).mean(0)
    for k,m in enumerate(names):
        a2,t2=[energy(v)[:,k] for v in [A,T]]
        def mean(x):return np.mean([x[:,y==c].mean() for c in [0,1]])
        def boot(x):return ((w@x.T)*u).sum(1)
        if np.all(a2==0):continue
        low,high=np.percentile(boot(t2)/boot(a2),[2.5,97.5])
        rows.append(dict(dataset=ds,method=m,control='none',metric='text/audio squared ratio',score=mean(t2)/mean(a2),low=low,high=high))
    for metric,d in {'new switch':J&~S,'removed switch':S&~J,'switch change':J.astype(float)-S,
                     'lost both':F&G&~(W&B),'gained both':W&B&~(F&G),'both change':(W&B).astype(float)-(F&G),
                     'matched minus crossed switch':J.astype(float)-(hit[:,:,:,1,2]^hit[:,:,:,2,1]),
                     '4AT (pp squared)':400*A*T,'acoustic squared (pp squared)':100*A*A,'transcript squared (pp squared)':100*T*T}.items():
        avg=100*d.mean(0)
        for k,m in enumerate(names):
            for control in (['none','base'] if k else ['none']):
                v=avg[:,k]-(avg[:,0] if control=='base' else 0)
                score=np.mean([v[:,y==c].mean() for c in [0,1]])
                low,high=np.percentile(((w@v.T)*u).sum(1),[2.5,97.5])
                rows.append(dict(dataset=ds,method=m,control=control,metric=metric,score=score,low=low,high=high))
df=pd.DataFrame(rows)
df.to_csv(R/'path_balance.csv',index=False)
print(df[(df.method.isin(['base','contrast']))&(df.control=='none')].round(2).to_string(index=False))
