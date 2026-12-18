from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score,f1_score
R=Path(__file__).resolve().parents[1]/'results'
names=['repair','preference','order']
metrics={k:pd.read_csv(R/f'{k}_metrics.csv') for k in names}
fit=np.load(R/'repair_fit.npz')
np.testing.assert_array_equal(fit['ids'],np.load(R/'preference_fit.npz')['ids'])
assert (fit['perm']!=np.arange(len(fit['ids']))).all()
if (R/'submission_benchmark.npz').exists():
    ref=np.load(R/'submission_benchmark.npz')
    assert set(fit['ids'])<=set(ref['fit_ids'])
    assert set(fit['ids']).isdisjoint(np.r_[ref['calibration_ids'],ref['validation_ids'],ref['sample_id']])
for k,d in metrics.items():
    assert d[['uar','acc2','macro_f1','ece']].apply(lambda s:s.between(0,100)).all().all()
    keys=['split','dataset','method','arch','seed']+(['order'] if k=='order' else [])
    assert not d.duplicated(keys+['condition']).any()
    clean=d[d.condition=='original'].set_index(keys).uar
    np.testing.assert_allclose(d.uar+d.gap,clean.loc[pd.MultiIndex.from_frame(d[keys])],atol=1e-7)
    if k!='order':
        u=pd.read_csv(R/f'{k}_utility.csv')
        np.testing.assert_allclose(u.fixed-u.broken,u.net,atol=1e-7)
        effects=pd.read_csv(R/f'{k}_effects.csv')
        for metric,mask in [('joint',d.condition!='original'),('original',d.condition=='original')]:
            ss=d[mask].groupby(keys[:3]).uar.mean()
            for a in effects[effects.metric==metric].itertuples():
                assert abs(ss[a.split,a.dataset,a.method]-ss[a.split,a.dataset,a.control]-a.delta)<1e-7
print('metric rows',sum(map(len,metrics.values())))
sources=set();count=0
for src in ['beam','holdout','alignment_mosi']:
    z=np.load(R/f'{src}.npz');raw=z['p']
    H=2 if src=='alignment_mosi' else 3
    sets=z['dataset'] if H==3 else np.full(len(z['ids']),'CMU-MOSI')
    assert set(z['ids']).isdisjoint(fit['ids'])
    assert sources.isdisjoint(z['source']);sources.update(z['source'])
    for ds in np.unique(sets):
        t=sets==ds;y=z['label'][t];n=len(y);k=round(n/4)
        lookup={m:d[(d.split==src)&(d.dataset==ds)].set_index(['method','arch','seed','condition']+(['order'] if m=='order' else [])) for m,d in metrics.items()}
        for i,arch in enumerate(z['arch']):
            for j,s in enumerate(z['seed']):
                stem=f'{src}_{arch}_{s}.npz'
                a=np.load(R/'repair_runs'/stem)['p']
                w=np.load(R/('preference_'+stem))['p']
                for h,cond in enumerate(['original','white','speech'][:H]):
                    p=a[0,h,t];r=a[1,h,t];q=raw[i,j,1,h-H,t,1]
                    for file,m,score,alt in [('repair','repair',np.where(p>.5,r,1-r),q),('repair','confidence',abs(p-.5),q),('preference','pair',abs(p-.5),w[1,h,t]),('order','confidence',abs(p-.5),q)]:
                        g=score.argsort(kind='stable')[:k]
                        pred=p.copy();pred[g]=alt[g]
                        labels=(pred>.5).astype(int);c=np.maximum(pred,1-pred);hit=labels==y
                        bins=np.digitize(c,np.linspace(0,1,11),right=True)
                        ece=sum(abs((hit-c)[bins==l].sum()) for l in np.unique(bins))/n
                        row=lookup[file].loc[(m,arch,s,cond)+(('first',) if file=='order' else ())]
                        assert row.requests==k
                        np.testing.assert_allclose(row[['uar','acc2','macro_f1','ece']].to_numpy(float),100*np.array([balanced_accuracy_score(y,labels),hit.mean(),f1_score(y,labels,average='macro'),ece]),atol=2e-5)
                        count+=1
print('independent metric checks',count,'sources',len(sources))
