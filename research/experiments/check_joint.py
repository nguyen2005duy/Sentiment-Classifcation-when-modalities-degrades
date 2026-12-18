"""Verify screening overlap, budgets and independent mining comparisons."""
import pandas as pd
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(R/'screen_joint.csv')
s=pd.read_csv(R/'screen_stress.csv')
m=pd.read_csv(R/'mining_metrics.csv')
assert (len(a),len(s),len(m))==(90,432,264)
for df in [a,s,m]:
    assert np.isfinite(df.select_dtypes('number')).all().all()
for df in [a,s]:
    assert (df.tests==np.ceil(df.eligible*.05)).all()
    assert (df.hits<=df.failures).all()
    np.testing.assert_allclose(df.hits/df.tests,df.precision)
    np.testing.assert_allclose(df.hits/df.failures,df.recall)
keys=['model','dataset','seed','method']
overlap=s.query("mask=='S1' and asr=='Filtered'").merge(a,on=keys,validate='one_to_one')
assert len(overlap)==54
for k in ['eligible','tests','hits','failures']:
    assert (overlap[k+'_x']==overlap[k+'_y']).all()
for model in ['TMC','Softmax','EF-TMC']:
    b=np.load(R/f'screen_{model}.npz')
    for d in np.unique(b['dataset']):
        keep=b['dataset']==d
        y=b['label'][keep]
        for seed,p in zip(b['seeds'],b['probabilities'][:,:,keep]):
            for mask,v in [('S1','V'),('S3','N95'),('Dark','Dark')]:
                for asr,t in [('Filtered','T'),('Noise','NoiseASR')]:
                    joint={('V','T'):'VAT',('N95','T'):'N95+AT',('Dark','T'):'Dark+AT',
                           ('V','NoiseASR'):'VAT+noiseASR',('N95','NoiseASR'):'N95+A+NoiseASR',
                           ('Dark','NoiseASR'):'Dark+A+NoiseASR'}[v,t]
                    def margin(c):
                        z=p[list(b['condition']).index(c)].astype(float)
                        return (2*y-1)*np.log(z[:,1]/z[:,0])
                    c0,c1,c2,c3=map(margin,['C',v,'A',t])
                    idx=np.where(np.minimum.reduce([c0,c1,c2,c3])>0)[0]
                    order=np.argsort((c1+c2+c3-2*c0)[idx])
                    row=s.query("model==@model and dataset==@d and seed==@seed and mask==@mask and asr==@asr and method=='logit'").iloc[0]
                    assert len(idx)==row.eligible
                    assert (margin(joint)[idx[order[:row.tests]]]<0).sum()==row.hits
old=pd.read_csv(R/'factorial_metrics.csv').query("model=='TMC'")
comp=m.query("model=='base'").merge(old,on=['dataset','seed','condition'])
assert len(comp)==66
for key in ['uar','macro_f1','acc2','ece']:
    np.testing.assert_allclose(comp[key+'_x'],comp[key+'_y'],atol=1e-6)
print('Verified mining baseline, screening counts, budgets and independent log-odds rankings.')
