"""Check retained source, donor, accuracy and stability results."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score,f1_score
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'replication.npz')
five=np.load(R/'drift_probe.npz')
audit=pd.read_csv(R/'replication_audit.csv')
ref=np.load(R/'submission_benchmark.npz')
assert set(z['source'])==set(ref['source_group'])-set(five['source'][:256])
assert len(set(z['source']))==586
np.testing.assert_array_equal(z['ids'],audit.sample_id)
np.testing.assert_array_equal(z['source'],audit.source)
np.testing.assert_array_equal(z['dataset'],audit.dataset)
assert set(' '.join(audit.donors).split())<=set(ref['calibration_ids'])
assert not set(ref['fit_ids'])&set(ref['calibration_ids'])
assert audit.white_sha.is_unique and audit.speech_sha.is_unique
e=pd.read_csv(R/'replication_effects.csv')
m=pd.read_csv(R/'replication_metrics.csv')
assert len(e)==140 and len(m)==1008
for d in np.unique(z['dataset']):
    ix=z['dataset']==d;y=z['label'][ix]
    p=z['p'][...,ix,:]
    t=m[m.dataset==d].set_index(['arch','seed','method','text','audio'])
    for a,s,k,j,h in np.ndindex(p.shape[:5]):
        r=t.loc[(z['arch'][a],42+s,z['method'][k],z['text'][j],z['audio'][h])]
        pred=p[a,s,k,j,h].argmax(1)
        np.testing.assert_allclose([r.uar,r.macro_f1,r.acc2],100*np.array([balanced_accuracy_score(y,pred),f1_score(y,pred,average='macro'),(pred==y).mean()]))
    for j,text in enumerate(z['text']):
        sub=e[(e.dataset==d)&(e.text==text)].pivot(index='method',columns='metric',values='score')
        np.testing.assert_allclose(sub['mean UAR'],sub['both correct']+sub.switch/2)
        assert (abs(sub.drift)<=sub.switch+1e-6).all()
        assert sub.loc['muted','switch']==0
        for k,method in enumerate(z['method']):
            q=p[:,:,k,j]
            delta=100*(q[:,:,2].argmax(-1)-q[:,:,1].argmax(-1))
            shift=100*abs(q[:,:,2,:,1].astype(float)-q[:,:,1,:,1].astype(float))
            for metric,v in [('drift',delta),('probability shift',shift)]:
                np.testing.assert_allclose(sub.loc[method,metric],np.mean([v[...,y==c].mean() for c in [0,1]]),atol=1e-5)
print('Verified 586 disjoint test sources, donor partition, 1008 per-run metric rows and paired stability calculations')
