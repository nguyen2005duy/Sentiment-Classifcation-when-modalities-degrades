"""Validate endpoints against independent aggregation, recipe, split and WER checks."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
root=Path(__file__).resolve().parents[2]
R=root/'research/results'
m=pd.read_csv(R/'asr_metrics.csv')
e=pd.read_csv(R/'asr_contrasts.csv')
assert len(m)==1920 and not m.duplicated(['arch','seed','dataset','method','condition']).any()
for df in [m,e]:
    assert np.isfinite(df.select_dtypes('number')).all().all()
np.testing.assert_allclose(e.delta,e[['seed_42','seed_43','seed_44']].mean(axis=1),atol=1e-9)
archive=np.load(R/'submission_benchmark.npz')
rng=np.random.default_rng(23007)
selected=np.r_[rng.permutation(archive['fit_ids'])[:768],rng.permutation(archive['validation_ids'])[:256]]
pairs=np.load(root/'experiments/features_asr_pairs/complete.npz')
np.testing.assert_array_equal(pairs['sample_id'],selected)
assert not set(selected)&(set(archive['sample_id'])|set(archive['calibration_ids']))
old=pd.read_csv(R/'composition_metrics.csv').query("arm=='full'")
j=m.query("method=='base'").merge(old,left_on=['arch','dataset','seed','condition'],right_on=['architecture','dataset','seed','condition'],validate='one_to_one')
assert len(j)==192
for k in ['uar','macro_f1','acc2','ece','gap']:
    np.testing.assert_allclose(j[k+'_x'],j[k+'_y'],atol=1e-6)
for (arch,name),group in m.groupby(['arch','method']):
    f=np.load(R/f'asr_{arch}_{name}.npz')
    for (d,s),block in group.groupby(['dataset','seed']):
        mask=f['dataset']==d
        y=f['label'][mask]
        p=f['probabilities'][list(f['seeds']).index(s)][:,mask]
        pred=p.argmax(2)
        recall=np.stack([(pred[:,y==k]==k).mean(1) for k in [0,1]])
        f1=np.mean([2*((pred==k)&(y==k)).sum(1)/((pred==k).sum(1)+(y==k).sum()) for k in [0,1]],axis=0)
        uar=recall.mean(0)
        np.testing.assert_array_equal(block.condition,f['condition'])
        np.testing.assert_allclose(block.uar,uar)
        np.testing.assert_allclose(block.gap,uar[0]-uar,atol=1e-9)
        np.testing.assert_allclose(block.acc2,(pred==y).mean(1))
        np.testing.assert_allclose(block.macro_f1,f1)
for (d,arch),block in e.groupby(['dataset','arch']):
    scores=m[m.dataset==d]
    if arch!='Average': scores=scores[scores.arch==arch]
    z=scores.groupby(['condition','method']).uar.mean().unstack()*100
    for (name,control),vals in block.groupby(['method','control']):
        expected=z[name]-z[control]
        tab=vals.set_index('view').delta
        np.testing.assert_allclose(tab.loc[z.index],expected,atol=1e-8)
        noise=expected.loc[['VAT+noiseASR','N95+A+NoiseASR','Dark+A+NoiseASR']].mean()
        usual=expected.loc[['VAT','N95+AT','Dark+AT']].mean()
        np.testing.assert_allclose(tab['Noisy combined'],noise,atol=1e-8)
        np.testing.assert_allclose(tab['Noise contrast'],noise-usual,atol=1e-8)
dev=pd.concat([pd.read_json(R/f'asr_dev_{a}.json') for a in ['TMC','Softmax']]).groupby('method')[['clean','filtered','noise']].mean()
assert dev[dev.clean>=dev.loc['base','clean']-.005].mean(axis=1).idxmax()==json.loads((R/'asr_pick.json').read_text())['pick']
print('Checked split sample, development choice, 192 baseline rows, all 1920 metrics rows and',len(e),'effect means.')
