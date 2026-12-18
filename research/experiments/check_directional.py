"""Check directional metrics, bootstrap point estimates and transition accounting."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
R=Path(__file__).resolve().parents[1]/'results'
m=pd.read_csv(R/'directional_metrics.csv')
e=pd.read_csv(R/'directional_effects.csv')
s=pd.read_csv(R/'directional_summary.csv')
assert len(m)==3072 and len(e)==2184 and len(s)==288
for f in [m,e,s]:
    assert np.isfinite(f.select_dtypes('number')).all().all()
np.testing.assert_allclose(e.delta,e[[f'seed_{i}' for i in range(42,48)]].mean(axis=1),atol=1e-9)
ref=np.load(R/'submission_benchmark.npz')
for (arch,method,seed),block in m.groupby(['arch','method','seed']):
    f=np.load(R/f'directional_runs/{arch}_{seed}_{method}.npz')
    for d,group in block.groupby('dataset'):
        mask=ref['dataset']==d
        y=ref['label'][mask]
        pred=f['probabilities'][:,mask].argmax(2)
        uar=np.array([balanced_accuracy_score(y,p) for p in pred])
        np.testing.assert_array_equal(group.condition,f['condition'])
        np.testing.assert_allclose(group.uar,uar,atol=1e-9)
        np.testing.assert_allclose(group.gap,uar[0]-uar,atol=1e-9)
        np.testing.assert_allclose(group.acc2,(pred==y).mean(1),atol=1e-9)
for (arch,d),block in e.groupby(['arch','dataset']):
    z=s[(s.arch==arch)&(s.dataset==d)]
    u=z.pivot(index='view',columns='method',values='uar')
    a=z.pivot(index='view',columns='method',values='acc2')
    for (method,ctrl),g in block.groupby(['method','control']):
        estimates=g.set_index('view').delta
        np.testing.assert_allclose(estimates.loc[u.index],u[method]-u[ctrl],atol=1e-8)
        diff=a[method]-a[ctrl]
        np.testing.assert_allclose(estimates['Triple recovery']-estimates['Triple harm'],diff.Triple-diff.Clean,atol=1e-8)
        np.testing.assert_allclose(estimates['Noisy recovery']-estimates['Noisy harm'],
            diff['Noisy ASR']-(diff.Triple+2*diff['Unseen masks'])/3,atol=1e-8)
print('Checked 96 runs, 3072 metrics rows, 2184 effect means and paired error transitions.')
