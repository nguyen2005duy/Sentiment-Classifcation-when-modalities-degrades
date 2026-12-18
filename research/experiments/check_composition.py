"""Replay dropout, verify exposure, per-seed metrics and directional contrasts."""
import numpy as np
import pandas as pd
import json
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
recipe=json.loads((R/'submission_benchmark.json').read_text())
step=recipe['batch_size']
x=pd.read_csv(R/'composition_exposure.csv')
m=pd.read_csv(R/'composition_metrics.csv')
e=pd.read_csv(R/'composition_contrasts.csv')
assert (len(x),len(m),len(e))==(504,1344,1056)
for df in (x,m,e):
    assert np.isfinite(df.select_dtypes('number')).all().all()
assert not m.duplicated(['architecture','dataset','arm','condition','seed']).any()
for arch in ('TMC','Softmax'):
    u=x[x.architecture==arch]
    for field in ['assignedV','assignedA','assignedT']:
        pair=u[u.arm=='pairs'][field].values
        np.testing.assert_array_equal(pair,u[u.arm=='mixed'][field].values)
        assert abs(pair.mean()/6478-2/3)<.0002
    assert (u[u.arm=='pairs'].assignedVAT==0).all()
    assert (u[u.arm=='mixed'].assignedVAT==3239).all()
    for arm in u.arm.unique():
        b=np.load(R/f'composition_{arch}_{arm}.npz')
        for i,seed in enumerate(b['seeds']):
            rng=np.random.default_rng(seed)
            for epoch in range(12):
                order=rng.permutation(6478)
                active=np.zeros(6478,dtype=int)
                for start in range(0,len(order),step):
                    ix=order[start:start+step]
                    keep=rng.random((3,len(ix)))>=np.array([.25,.15,.15])[:,None]
                    active[ix]=np.array([1,2,4])@keep
                if arm.endswith('nodrop'):
                    active[:]=7
                assigned=np.array([4,2,1,6,5,3,7,0])[b['assigned'][i,epoch]]
                np.testing.assert_array_equal(active & assigned,b['active'][i,epoch])
            for d in np.unique(b['dataset']):
                block=m[(m.architecture==arch)&(m.arm==arm)&(m.seed==seed)&(m.dataset==d)]
                np.testing.assert_array_equal(b['condition'],block.condition)
                ix=b['dataset']==d
                y=b['label'][ix]
                pred=b['probabilities'][i][:,ix].argmax(-1)
                ok=pred==y
                uar=sum(ok[:,y==k].mean(1) for k in [0,1])/2
                np.testing.assert_allclose(block.uar,uar)
                np.testing.assert_allclose(block.gap,uar[0]-uar,atol=1e-8)
                np.testing.assert_allclose(block.acc2,ok.mean(1))
np.testing.assert_allclose(e.delta,e[['seed_42','seed_43','seed_44']].mean(axis=1),atol=1e-8)
for (arch,d),df in m.groupby(['architecture','dataset']):
    z=df.groupby(['condition','arm']).uar.mean().unstack()*100
    two=e[(e.architecture==arch)&(e.dataset==d)]
    for (a,b),vals in two.groupby(['a','b']):
        f,c,fn,cn=z.full,z.clean,z.full_nodrop,z.clean_nodrop
        expected=(z[a]-z[b]) if b!='effect' else {'dropout':(c+f-cn-fn)/2,'corruption':(f+fn-c-cn)/2,
               'interaction':f-fn-c+cn,'dropout VAT':f-fn,'dropout clean':c-cn,'corruption no dropout':fn-cn}[a]
        out=vals.set_index('view').delta
        np.testing.assert_allclose(out.loc[z.index],expected,atol=1e-8)
        np.testing.assert_allclose(out.loc['Triple vs clean'],expected.VAT-expected.C,atol=1e-8)
        noise=expected.loc[['VAT+noiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']].mean()
        ref=expected.loc[['VAT','N95+AT','Dark+AT']].mean()
        np.testing.assert_allclose(out.loc['Noise contrast'],noise-ref,atol=1e-8)
print('Verified per-epoch matching, dropout masks, 1,344 metric rows and 1,056 paired effect means.')
print(x[x.architecture=='TMC'].groupby('arm')[['assignedV','assignedA','assignedT','activeV','activeA','activeT','activeVAT']].mean().div(64.78).round(3).to_string())
