"""Validate aggregated scores against independent per-seed tables for all follow-ups."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1]/'results'
def read(k):return pd.read_csv(R/f'{k}.csv')
import sys
for study,n,m in ([('anchor',6,10)] if '--anchor' in sys.argv else [('exact',3,6),('channel',6,10),('rank',6,5)]):
    a=read(study+'_metrics')
    assert len(a)==n*m*2*2*16 and not a.duplicated(['dataset','arch','method','seed','condition']).any()
    x=100 if study=='exact' else 1
    assert np.isfinite(a.select_dtypes(include='number')).all().all()
    for col in ['uar','macro_f1','acc2','ece']:
        assert (x*a[col]).between(0,100).all()
    q=a.pivot(index=['arch','method','seed','dataset'],columns='condition',values='uar')
    np.testing.assert_allclose(a.pivot(index=q.index.names,columns='condition',values='gap').to_numpy(),
                               q.rsub(q.C,axis=0).to_numpy(),atol=1e-6)
    e=read(study+'_effects')
    for d in a.dataset.unique():
        for view,keys in [('clean',['C']),('triple',['VAT']),('noise',['VAT+noiseASR','N95+A+NoiseASR','Dark+A+NoiseASR'])]:
            t=a[(a.dataset==d)&a.condition.isin(keys)].groupby('method').mean(numeric_only=True)
            for method in t.index.drop('base'):
                for metric in (['uar','auc','positive_rate'] if study in ('rank','anchor') else ['uar']):
                    if study=='channel':
                        r=e[(e.dataset==d)&(e.arch=='mean')&(e.contrast==method)&(e.view==view)]
                    elif study in ('rank','anchor'):
                        r=e[(e.dataset==d)&(e.arch=='mean')&(e.method==method)&(e.control=='base')&(e.view==view)&(e.metric==metric)]
                    else:
                        v=dict(clean='Clean',triple='Triple',noise='Noisy ASR')[view]
                        r=e[(e.dataset==d)&(e.arch=='Average')&(e.method==method)&(e.control=='base')&(e.view==v)]
                    assert len(r)==1
                    np.testing.assert_allclose(r.delta.iloc[0],x*(t.loc[method,metric]-t.loc['base',metric]),atol=1e-6)
    probe=read(('filter' if study=='exact' else study)+'_probe_metrics')
    for u,v in [('C','clean'),('VAT','triple')]:
        keys=['dataset','method','arch','seed']
        both=a[a.condition==u].merge(probe[probe.condition==v],on=keys,validate='one_to_one')
        assert len(both)==4*m*n
        for col in ['uar','macro_f1','acc2']:
            np.testing.assert_allclose(both[col+'_x']*x,both[col+'_y'],atol=1e-6)
    print(study,'validated',len(a),'score rows and paired contrasts, clean and triple replay')
