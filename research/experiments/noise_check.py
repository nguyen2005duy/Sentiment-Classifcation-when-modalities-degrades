"""Test the preservation identity, stored scores and held-out shift suppression."""
import numpy as np,csv
from pathlib import Path
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
fs=np.load(R/'noise_filters.npz')
z=np.load(root/'experiments/directional_inputs.npz')
ref=np.load(R/'submission_benchmark.npz')
changes=[]
for k,c,d in [('t','reference','whisper'),('a','clean','muffled'),('v','clean','s1')]:
    x=z[k+'_'+c].astype(float);y=z[k+'_'+d].astype(float)
    fit=z['fit']
    mid=(x+y)/2
    def difference(ix):return mid[ix][z['y'][ix]==1].mean(0)-mid[ix][z['y'][ix]==0].mean(0)
    for m in ['protected','plain','mean','permuted']:
        F=fs[k+'_'+m]
        for ds in ['fit','CMU-MOSEI','MELD']:
            ix=fit if ds=='fit' else z['test'][ref['dataset']==ds]
            delta=y[ix]-x[ix]
            v=difference(ix)
            e=np.linalg.norm(v@F-v)/np.linalg.norm(v)
            if m=='protected' and ds=='fit':assert e<1e-6
            changes.append(dict(channel=k,method=m,dataset=ds,centroid_change=e,
                                shift_remaining=np.sum((delta@F)**2)/np.sum(delta**2)))
with (R/'noise_check.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=changes[0]);w.writeheader();w.writerows(changes)
with (R/'noise_metrics.csv').open() as f:metrics=list(csv.DictReader(f))
assert len(metrics)==2*5*2*3*16
errors=[]
for path in sorted((R/'noise_runs').glob('*.npz')):
    with np.load(path) as b:
        errors.append(float(b['max_error']))
        for ds in ['CMU-MOSEI','MELD']:
            take=ref['dataset']==ds
            y=ref['label'][take]
            p=b['probabilities'][7,take]
            hits=p.argmax(-1)==y
            uar=np.mean([hits[y==j].mean() for j in [0,1]])
            r,=[r for r in metrics if r['condition']=='VAT' and r['dataset']==ds and all(r[k]==str(b[k]) for k in ['arch','method','seed'])]
            np.testing.assert_allclose([uar,hits.mean()],[float(r['uar']),float(r['acc2'])])
assert len(errors)==24
print('Verified 24 models and 48 triple score pairs. Maximum folding error',max(errors))
