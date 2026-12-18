"""Report the locked source-disjoint check separately from the discovery probe."""
import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
datasets=['CMU-MOSEI','MELD']
rows=[];decisions=[]
for study in ['beam','holdout']:
    z=np.load(R/f'{study}.npz')
    frame=pd.read_csv(R/f'{study}_effects.csv')
    metrics=pd.read_csv(R/f'{study}_metrics.csv')
    for ds in datasets:
        sub=frame[frame.dataset==ds]
        met=metrics[(metrics.dataset==ds)&(metrics.condition!='original')].groupby('method').mean(numeric_only=True)
        def effect(m,c,metric):
            a=sub[(sub.method==m)&(sub.control==c)&(sub.metric==metric)]
            assert len(a)==1
            return a.iloc[0]
        for key,c in [('joint','matched'),('joint','beam_embed'),('joint','mean'),('original','matched'),('both','matched')]:
            r=effect('blend',c,key)
            if key=='joint':np.testing.assert_allclose(r.delta,met.loc['blend','uar']-met.loc[c,'uar'],atol=1e-6)
            rows.append(dict(study=study,dataset=ds,control=c,metric=key,delta=r.delta,low=r.low,high=r.high,
                         positive_seeds=r.positive_seeds,tmc=r.tmc,softmax=r.softmax))
        if study=='holdout':
            guard=effect('blend','matched','original').delta>=-.5
            primary=effect('blend','matched','joint').low>0
            strong=all(effect('blend',c,'joint').low>0 for c in ['beam_embed','mean'])
            decisions.append(dict(dataset=ds,guardrail=guard,positive_primary_interval=primary,beats_both_controls=strong))
out=pd.DataFrame(rows)
out.to_csv(R/'holdout_summary.csv',index=False)
flags=pd.DataFrame(decisions)
flags.to_csv(R/'holdout_decision.csv',index=False)
d=np.load(R/'beam.npz')
assert set(d['source']).isdisjoint(z['source']) and set(d['ids']).isdisjoint(z['ids'])
print(flags.to_string(index=False))
print(out[out.study=='holdout'].round(2).to_string(index=False))
