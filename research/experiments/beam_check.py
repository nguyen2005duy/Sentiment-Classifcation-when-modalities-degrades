from pathlib import Path
import json,time,pandas as pd,numpy as np
from sklearn.metrics import f1_score,balanced_accuracy_score
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
z=np.load(R/'beam.npz')
assert len(set(z['source']))==586
assert list(z['method'])==['matched','blend','shift','mean','repeat_blend','beam_first','beam_second','beam_embed','beam_mean']
p=z['p']
assert np.isfinite(p).all() and p.min()>=0
np.testing.assert_allclose(p.sum(-1),1)
np.testing.assert_allclose(p[:,:,3],p[:,:,[0,2]].mean(2))
np.testing.assert_allclose(p[:,:,8],p[:,:,[5,6]].mean(2))
pred=p.argmax(-1)
m=pd.read_csv(R/'beam_metrics.csv')
e=pd.read_csv(R/'beam_effects.csv')

a=pd.read_csv(R/'beam_audit.csv')
old=pd.read_csv(R/'alignment_audit.csv')
assert len(m)==648 and len(e)==144 and len(a)==1758
for name,key in zip(z['noise'],['orig','white','speech']):
    sub=a[a.noise==name]
    np.testing.assert_array_equal(sub.sha,old[old.noise==name].sha)
    np.testing.assert_array_equal(sub.greedy,old[old.noise==name].shift_errors)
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


prior=np.load(R/'alignment.npz')
np.testing.assert_array_equal(p[:,:,:5],prior['p'][:,:,[0,1,2,3,5]])
assert set(z['source'])==set(prior['source'])
assert a[['align_change','beam_change']].isin([0,1]).all().all()
assert (a.beam_distance.gt(0)==a.beam_change).all()
print('Verified 648 metrics rows, 144 paired contrasts, 1758 waveform hashes and fixed-model predictions')
