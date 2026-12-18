from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score,f1_score
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'joint_speech.npz')
prev=np.load(R/'replication.npz')
for k in ['ids','source','dataset','label']:np.testing.assert_array_equal(z[k],prev[k])
a=pd.read_csv(R/'joint_speech_audit.csv')
r=pd.read_csv(R/'replication_audit.csv')
for x,y in [('sample_id','sample_id'),('hash_white','white_sha'),('hash_speech','speech_sha')]:np.testing.assert_array_equal(a[x],r[y])
e=pd.read_csv(R/'joint_speech_effects.csv')
m=pd.read_csv(R/'joint_speech_metrics.csv')
paths=pd.read_csv(R/'joint_speech_paths.csv')
assert len(m)==1944 and len(e)==128 and len(paths)==16
for ds in np.unique(z['dataset']):
    ix=z['dataset']==ds
    y=z['label'][ix]
    p=z['p'][...,ix,:]
    np.testing.assert_allclose(p[:,:,8],(p[:,:,0]+p[:,:,6])/2,atol=1e-6)
    np.testing.assert_array_equal(p[:,:,6:8,0],p[:,:,6:8,1])
    np.testing.assert_array_equal(p[:,:,6:8,1],p[:,:,6:8,2])
    t=m[m.dataset==ds].set_index(['arch','seed','method','audio','text'])
    for a,s,k,i,j in np.ndindex(p.shape[:5]):
        row=t.loc[(z['arch'][a],42+s,z['method'][k],z['noise'][i],z['noise'][j])]
        pred=p[a,s,k,i,j].argmax(-1)
        np.testing.assert_allclose([row.uar,row.macro_f1,row.acc2],100*np.array([balanced_accuracy_score(y,pred),f1_score(y,pred,average='macro'),(pred==y).mean()]),atol=1e-6)
    tab=e[(e.dataset==ds)&(e.control=='base')].pivot(index='method',columns='metric',values='score')
    np.testing.assert_allclose(tab.joint,tab['both correct']+tab.switch/2)
    joint=m[(m.dataset==ds)&(m.audio!='original')&(m.audio==m.text)].groupby('method').uar.mean()
    np.testing.assert_allclose(tab.joint,joint)
    for q in e[e.dataset==ds].itertuples():np.testing.assert_allclose(q.delta,tab.loc[q.method,q.metric]-tab.loc[q.control,q.metric],atol=1e-6)
    for h in ['speech','white']:
        vals=paths[(paths.dataset==ds)&(paths.noise==h)].set_index('path').delta
        np.testing.assert_allclose(vals['Extra transcript loss'],vals.Transcript-vals.Audio,atol=1e-6)
print('Verified 586 source assignments, 1172 paired waveform hashes, 1944 metric rows, 128 contrasts and path identities')
