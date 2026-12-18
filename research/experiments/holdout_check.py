from pathlib import Path
import json,time,pandas as pd,numpy as np
from sklearn.metrics import f1_score,balanced_accuracy_score
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
z=np.load(R/'holdout.npz')
assert len(set(z['source']))==342
assert list(z['method'])==['matched','blend','shift','mean','beam_first','beam_second','beam_embed','beam_mean','confidence','ratio']
p=z['p']
assert np.isfinite(p).all() and p.min()>=0
np.testing.assert_allclose(p.sum(-1),1)
np.testing.assert_allclose(p[:,:,3],p[:,:,[0,2]].mean(2))
np.testing.assert_allclose(p[:,:,7],p[:,:,[4,5]].mean(2))
pred=p.argmax(-1)
m=pd.read_csv(R/'holdout_metrics.csv')
e=pd.read_csv(R/'holdout_effects.csv')

a=pd.read_csv(R/'holdout_audit.csv')
assert len(m)==720 and len(e)==184 and len(a)==1026
ref=np.load(R/'submission_benchmark.npz')
assert set(z['source']).isdisjoint(ref['source_group'])
assert set(z['ids']).isdisjoint(np.r_[ref['fit_ids'],ref['calibration_ids'],ref['sample_id']])
for name in z['noise']:
    sub=a[a.noise==name]
    np.testing.assert_array_equal(sub.sample_id,z['ids'])
    np.testing.assert_array_equal(sub.source,z['source'])
    assert sub.sha.str.len().eq(64).all()
np.testing.assert_array_equal(p[:,:,8:],np.where(z['gate'][...,None],p[:,:,1:2],p[:,:,:1]))
th=pd.read_csv(R/'redecode_thresholds.csv').set_index(['arch','seed'])
for i,arch in enumerate(z['arch']):
    for j,seed in enumerate(z['seed']):
        x=p[i,j,0,:,:,1]
        d=abs(x-.5)
        np.testing.assert_array_equal(-d>th.loc[(arch,seed)].confidence,z['gate'][i,j,0])
        np.testing.assert_array_equal(abs(x-z['muted'][i,j])/(d+1e-6)>th.loc[(arch,seed)].ratio,z['gate'][i,j,1])
for ds in np.unique(z['dataset']):
    ix=z['dataset']==ds
    y=z['label'][ix]
    tab=m[m.dataset==ds].set_index(['arch','seed','method','condition'])
    for i,j,k,h in np.ndindex(pred.shape[:4]):
        out=pred[i,j,k,h,ix]
        q=p[i,j,k,h,ix].max(-1)
        correct=out==y
        ece=sum(abs((correct-q)[(q>lo)&(q<=hi)].sum()) for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]))/len(q)
        row=tab.loc[(z['arch'][i],42+j,z['method'][k],z['noise'][h])]
        np.testing.assert_allclose([row.uar,row.macro_f1,row.acc2,row.ece],100*np.array([balanced_accuracy_score(y,out),f1_score(y,out,average='macro'),correct.mean(),ece]),atol=1e-6)
    score=e[(e.dataset==ds)&(e.control=='matched')].pivot(index='method',columns='metric',values='score')
    np.testing.assert_allclose(score.joint,score.both+score.switch/2)
    for row in e[e.dataset==ds].itertuples():
        np.testing.assert_allclose(row.delta,score.loc[row.method,row.metric]-score.loc[row.control,row.metric],atol=1e-7)



print('Verified 720 metric rows, 184 contrasts, threshold masks and identities for 342 sources')
