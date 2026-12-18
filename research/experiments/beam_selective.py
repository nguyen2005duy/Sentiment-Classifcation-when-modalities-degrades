"""Post-hoc contrasts of training-calibrated confidence against the strongest controls."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
rows=[]
for name in ['alignment','alignment_mosi']:
    z=np.load(R/f'redecode_{name}.npz')
    p=z['p'];methods=list(z['method'])
    if name=='alignment':
        b=np.load(R/'beam.npz')
        for key in ['ids','source','dataset','label','arch','seed']:np.testing.assert_array_equal(z[key],b[key])
        np.testing.assert_array_equal(p[:,:,:2],b['p'][:,:,:2,...,1])
        methods+=list(b['method'][5:])
        p=np.concatenate([p,b['p'][:,:,5:,...,1]],2)
    for ds in np.unique(z['dataset']):
        sel=z['dataset']==ds
        y=z['label'][sel]
        groups,g=np.unique(z['source'][sel],return_inverse=True)
        n=len(groups)
        rng=np.random.default_rng(57140)
        w=rng.multinomial(n,np.full(n,1/n),8000).astype(float)[:,g]
        u=rng.multinomial(6,np.ones(6)/6,8000)/6
        valid=(w[:,y==0].sum(1)>0)&(w[:,y==1].sum(1)>0)
        w=w[valid];u=u[valid]
        for c in [0,1]:w[:,y==c]/=2*w[:,y==c].sum(1,keepdims=True)
        hit=((p[...,sel]>.5)==y).astype(float)
        for m in ['confidence','batch_confidence']:
            for control in ['never','always','batch_random' if m.startswith('batch') else 'random','beam_first','beam_embed','beam_mean']:
                if control not in methods:continue
                delta=(hit[:,:,methods.index(m)]-hit[:,:,methods.index(control)]).mean(0)
                for metric,d in [('original',delta[:,0]),('joint',delta[:,1:].mean(1)),('gap reduction',delta[:,1:].mean(1)-delta[:,0])]:
                    means=[100*d[:,y==k].mean(1) for k in [0,1]]
                    val=np.mean(means,0)
                    draws=100*((w@d.T)*u).sum(1)
                    low,high=np.percentile(draws,[2.5,97.5])
                    rows.append(dict(dataset=ds,method=m,control=control,metric=metric,delta=val.mean(),low=low,high=high,
                             negative=means[0].mean(),positive=means[1].mean(),positive_seeds=(val>0).sum()))
df=pd.DataFrame(rows)
out=pd.read_csv(R/'redecode_effects.csv')
for r in df[(df.control=='never')&(df.metric=='joint')].itertuples():
    base=out[(out.dataset==r.dataset)&(out.method==r.method)&(out.control==r.control)&(out.metric==r.metric)].iloc[0]
    np.testing.assert_allclose([r.delta,r.low,r.high],[base.delta,base.low,base.high],atol=1e-8)
df.to_csv(R/'beam_selective.csv',index=False)
print(df[(df.metric=='joint')&(df.method=='confidence')].round(2).to_string(index=False))
