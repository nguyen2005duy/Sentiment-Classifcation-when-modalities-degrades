"""Independently verify severity predictions and summary metrics."""
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score,f1_score
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'severity.npz')
five=np.load(R/'drift_probe.npz')
np.testing.assert_array_equal(z['ids'],five['sample_id'])
np.testing.assert_allclose(z['p'][:,:,:,1],five['p'][:,:,:,[4,1]],atol=1e-5)
mm=pd.read_csv(R/'severity_metrics.csv')
e=pd.read_csv(R/'severity_effects.csv')
assert len(e)==270 and len(mm)==1296 and len(z['ids'])==384
assert all(len(set(h))==4 for h in z['hashes'])
for j,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128);y=z['label'][ix]
    p=z['p'][...,ix,:]
    df=mm[mm.dataset==d].set_index(['arch','seed','method','snr','noise'])
    for a,s,k,h,n in np.ndindex(p.shape[:5]):
        row=df.loc[(z['arch'][a],42+s,z['method'][k],z['snr'][h],z['noise'][n])]
        r=p[a,s,k,h,n].argmax(-1)
        np.testing.assert_allclose([row.uar,row.acc2,row.macro_f1],100*np.array([balanced_accuracy_score(y,r),(r==y).mean(),f1_score(y,r,average='macro')]))
    summary=e[e.dataset==d].pivot(index=['snr','method'],columns='metric',values='score')
    np.testing.assert_allclose(summary['both correct']+.5*summary['switch'],summary['mean UAR'],atol=1e-6)
    np.testing.assert_allclose(summary['mean UAR'],mm[mm.dataset==d].groupby(['snr','method']).uar.mean(),atol=1e-6)
    assert (summary['positive drift'].abs()<=summary['switch']+1e-6).all()
print('Verified 384 waveform sets, 5 dB replay, 1296 score rows and stability identities')
