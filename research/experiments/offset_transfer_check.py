from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score,f1_score
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'alignment_mosi.npz')
prior=np.load(R/'mosi_transfer.npz')
raw=np.load(R.parents[1]/'experiments/mosi_speech/projected.npz')
audit=pd.read_csv(R/'alignment_mosi_audit.csv')
for i,c in enumerate(['original','white']):
    x=audit[audit.condition==c]
    np.testing.assert_array_equal(x.sha,raw['hashes'][:,i])
    np.testing.assert_array_equal(x.sid,z['ids'])
    np.testing.assert_array_equal(z['label'],raw['label'])
    np.testing.assert_array_equal(z['source'],raw['source'])
p=z['p'];y=z['label']
assert p.min()>=0 and p.shape==(2,6,8,3,656,2)
np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
np.testing.assert_allclose(p[:,:,3],(p[:,:,0]+p[:,:,2])/2)
np.testing.assert_allclose(p[:,:,7],(p[:,:,0]+p[:,:,4])/2)
np.testing.assert_allclose(p[:,:,4],prior['probabilities'][:,:,0][:,:,[0,2,5]],atol=1e-5)
m=pd.read_csv(R/'alignment_mosi_metrics.csv').set_index(['arch','seed','method','condition'])
e=pd.read_csv(R/'alignment_mosi_effects.csv')
assert len(m)==288 and len(e)==126 and len(audit)==1312
for i,j,k,h in np.ndindex(p.shape[:4]):
    q=p[i,j,k,h]
    pred=q.argmax(-1)
    conf=q.max(-1)
    ok=pred==y
    ece=sum(abs((ok-conf)[(conf>lo)&(conf<=hi)].sum()) for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]))/len(y)
    row=m.loc[(z['arch'][i],42+j,z['method'][k],z['condition'][h])]
    np.testing.assert_allclose([row.uar,row.acc2,row.macro_f1,row.ece],100*np.array([balanced_accuracy_score(y,pred),ok.mean(),f1_score(y,pred,average='macro'),ece]),atol=1e-6)
for skip,tab in e.groupby('excluded'):
    keep=np.arange(len(y))!=skip
    hit=(p.argmax(-1)==y)
    score=100*np.mean([hit[...,keep&(y==c)].mean((0,1,4)) for c in range(2)],0)
    for r in tab.itertuples():
        d=score[list(z['method']).index(r.method)]-score[list(z['method']).index(r.control)]
        np.testing.assert_allclose(r.delta,{'joint':d[2],'original':d[1],'masked gap reduction':d[2]-d[1]}[r.metric],atol=1e-6)
print('Verified 1312 waveform hashes, 288 metrics rows and 126 contrasts including duplicate exclusions')
