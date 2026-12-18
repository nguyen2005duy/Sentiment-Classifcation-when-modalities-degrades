"""Check controlled comparisons and assemble the cross-study table."""
import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
rows=[]
paired=np.load(R/'paired_probe.npz')
orient=np.load(R/'orient_probe.npz')
for k in ['ids','source','label','dataset','arch','seed','noise']:np.testing.assert_array_equal(paired[k],orient[k])
np.testing.assert_array_equal(paired['p'][:,:,1],orient['p'][:,:,-1])
path=pd.read_csv(R/'path_balance.csv')
for ds in np.unique(paired['dataset']):
    sel=paired['dataset']==ds
    y=paired['label'][sel]
    p=paired['p'][:,:,0,...,1][...,sel].astype(float)
    a,t=[np.diff(x,axis=2).squeeze(2) for x in (p[:,:,1:,1:].mean(3),p[:,:,1:,1:].mean(2))]
    score=lambda x:np.mean([(x[...,y==c]**2).mean() for c in [0,1]])
    ratio=path[(path.dataset==ds)&(path.method=='base')&(path.metric=='text/audio squared ratio')].iloc[0]
    np.testing.assert_allclose(score(t)/score(a),ratio.score)
    for prefix,z in [('paired',paired),('orient',orient)]:
        clean=pd.read_csv(R/f'{prefix}_effects.csv')
        noisy=pd.read_csv(R/f'{prefix}_probe_effects.csv')
        m=pd.read_csv(R/f'{prefix}_probe_metrics.csv')
        for method in z['method'][1:]:
            if prefix=='orient' and method=='shared':continue
            c=clean[(clean.dataset==ds)&(clean.arch=='mean')&(clean.method==method)&(clean.control=='base')&(clean.metric=='uar')].set_index('view')
            q=noisy[(noisy.dataset==ds)&(noisy.method==method)&(noisy.control=='base')].set_index('metric')
            joint=m[(m.dataset==ds)&(m.audio==m.text)&(m.audio!='original')].groupby(['arch','seed','method']).uar.mean().unstack()
            delta=joint[method]-joint.base
            np.testing.assert_allclose(delta.mean(),q.loc['joint','delta'],atol=1e-7)
            rows.append(dict(dataset=ds,method=method,clean=c.loc['clean','delta'],guard_pass=bool(c.loc['clean','delta']>=-.5),
                archive_noise=c.loc['noise','delta'],joint=q.loc['joint','delta'],low=q.loc['joint','low'],high=q.loc['joint','high'],
                both=q.loc['both correct','delta'],tmc=delta.loc['TMC'].mean(),softmax=delta.loc['Softmax'].mean(),positive_seeds=(delta.groupby(level='seed').mean()>0).sum()))
frame=pd.DataFrame(rows)
assert len(frame)==20
frame.to_csv(R/'transcript_summary.csv',index=False)
print(frame.round(2).to_string(index=False))
