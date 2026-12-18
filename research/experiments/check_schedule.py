"""Independent checks for condition metrics, gaps, controls and archived baseline."""
import numpy as np
import pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
rows=pd.read_csv(R/'schedule_metrics.csv')
delta=pd.read_csv(R/'schedule_contrasts.csv')
assert len(rows)==480 and len(delta)==704
assert not rows.duplicated(['model','dataset','seed','condition']).any()
for df in [rows,delta]:
    assert np.isfinite(df.select_dtypes('number')).all().all()
old=pd.read_csv(R/'factorial_metrics.csv').query("model=='TMC'")
joint=old.merge(rows.query("model=='paired'"),on=['dataset','seed','condition'],validate='one_to_one')
assert len(joint)==66
for k in ['uar','macro_f1','ece','acc2']:
    np.testing.assert_allclose(joint[k+'_x'],joint[k+'_y'],atol=1e-6)
for (name,d,seed),block in rows.groupby(['model','dataset','seed']):
    path=f'schedule_{name}.npz'
    with np.load(R/path) as b:
        ix=b['dataset']==d
        y=b['label'][ix]
        pred=b['probabilities'][b['seeds'].tolist().index(seed)][:,ix].argmax(-1)
        ok=pred==y
        uar=sum(ok[:,y==c].mean(1) for c in [0,1])/2
        np.testing.assert_array_equal(block.condition,b['condition'])
        np.testing.assert_allclose(uar,block.uar)
        np.testing.assert_allclose(uar[0]-uar,block.clean_gap,atol=1e-8)
        np.testing.assert_allclose(ok.mean(1),block.acc2)
for (d,method,ctrl),block in delta.groupby(['dataset','method','control']):
    z=rows[rows.dataset==d].groupby(['condition','model']).uar.mean().unstack()
    expected=100*(z[method]-z[ctrl])
    np.testing.assert_allclose(block.set_index('view').loc[z.index].uar_delta,expected,atol=1e-8)
print('Verified 480 per-seed metrics rows, clean gaps, archived baseline and all per-view UAR contrasts.')

# Independently replay the original dropout stream and every assignment mask.
import json
recipe=json.loads((R/'submission_benchmark.json').read_text())
size=recipe['batch_size']
patterns=['V','A','T','VA','VT','AT','VAT']
lookup=np.array([sum(1<<i for i,k in enumerate("TAV") if k in c) for c in patterns])
fit=6478
slots=np.zeros((3,12,fit),dtype=np.int8)
for i,seed in enumerate(recipe['seeds']):
    rng=np.random.default_rng(seed)
    for epoch in range(12):
        order=rng.permutation(fit)
        for start in range(0,fit,size):
            ix=order[start:start+size]
            keep=rng.random((3,len(ix)))>=np.array([.25,.15,.15])[:,None]
            slots[i,epoch,ix]=np.array([1,2,4])@keep
for name in rows.model.unique():
    a=np.load(R/f'schedule_{name}.npz')
    np.testing.assert_array_equal(lookup[a['assigned']]&slots,a['active'])
    if name=='adaptive':
        for i,seed in enumerate(recipe['seeds']):
            rng=np.random.default_rng(seed+2000)
            for epoch in range(12):
                weights=np.ones(7)/7
                if epoch:
                    excess=a['damage'][i,epoch-1].clip(min=0)
                    if excess.sum():
                        weights=.5*(weights+excess/excess.sum())
                np.testing.assert_array_equal(rng.choice(7,size=fit,p=weights),a['assigned'][i,epoch])
print('Replayed all dropout masks and adaptive sampling draws.')
