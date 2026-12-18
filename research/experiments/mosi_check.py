"""Cross-check full transfer results without fitting anything on the external corpus."""
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score,f1_score
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'mosi_transfer.npz')
a=pd.read_csv(R/'mosi_audit.csv')
m=pd.read_csv(R/'mosi_metrics.csv')
e=pd.read_csv(R/'mosi_effects.csv')
assert a.sample_id.is_unique and len(a)==656 and a.source.nunique()==31
for k in ['sample_id','source','label']:np.testing.assert_array_equal(a[k],z[k])
assert len(m)==2*6*15*7 and len(e)==3*15*7
assert not m.duplicated(['arch','seed','method','condition']).any()
idx=m.set_index(['arch','seed','method','condition'])
for i,arch in enumerate(z['arch']):
    for j,seed in enumerate(z['seed']):
        for k,method in enumerate(z['method']):
            for h,c in enumerate(z['condition']):
                p=z['probabilities'][i,j,k,h]
                y=z['label'];pred=p.argmax(1)
                clean=idx.loc[(arch,seed,method,'clean')].uar
                row=idx.loc[(arch,seed,method,c)]
                uar=100*balanced_accuracy_score(y,pred)
                np.testing.assert_allclose([row.uar,row.macro_f1,row.acc2,row.gap],[uar,100*f1_score(y,pred,average='macro'),100*(pred==y).mean(),clean-uar],atol=1e-6)
for r in e.itertuples():
    take=m[m.condition==r.condition]
    if r.arch!='mean':take=take[take.arch==r.arch]
    diff=take[take.method==r.method].uar.mean()-take[take.method=='base'].uar.mean()
    np.testing.assert_allclose(diff,r.delta,atol=1e-6)
print('Verified 656 IDs and labels, 1260 model scores and 315 paired comparisons')
dups=pd.read_csv(R/'mosi_duplicates.csv')
s=a.merge(dups[['sample_id','sha256']],on='sample_id',how='left',validate='one_to_one')
ids=s.sha256.fillna(s.sample_id)
sensitivity=[]
for keep in ['first','last']:
    take=~ids.duplicated(keep=keep).to_numpy()
    y=z['label'][take]
    pred=z['probabilities'].argmax(-1)[...,take]
    hits=pred==y
    uar=100*np.mean([hits[...,y==c].mean(-1) for c in [0,1]],0).mean((0,1))
    for i,method in enumerate(z['method']):
        for j,cond in enumerate(z['condition']):
            delta=uar[i,j]-uar[0,j]
            original=e[(e.arch=='mean')&(e.condition==cond)&(e.method==method)].delta.item()
            sensitivity.append(dict(keep=keep,n=take.sum(),method=method,condition=cond,uar=uar[i,j],delta=delta,official=original,change=delta-original))
df=pd.DataFrame(sensitivity)
df.to_csv(R/'mosi_sensitivity.csv',index=False)
path=R/'mosi_transfer.md'
text=path.read_text().split('## Duplicate sensitivity')[0].rstrip()
text+=f"""

## Duplicate sensitivity

Two test IDs share a byte-identical video and transcript from the same source. Both have negative labels. Official results retain both and the bootstrap keeps them in one group. After counting the clip only once, retaining either ID, the largest absolute change in any architecture-averaged joint UAR contrast was {df[df.condition=='joint'].change.abs().max():.3f} percentage points. [Sensitivity results](mosi_sensitivity.csv) · [Exact duplicates](mosi_duplicates.csv).
"""
path.write_text(text)
print('Checked duplicate sensitivity',df[df.condition=='joint'].change.abs().max())
