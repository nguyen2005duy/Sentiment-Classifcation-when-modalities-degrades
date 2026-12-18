"""Exploratory source and seed uncertainty after observing single-draw archive gains."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
ref=np.load(R/'submission_benchmark.npz')
rows=[]
for ds in np.unique(ref['dataset']):
    sel=ref['dataset']==ds
    y=ref['label'][sel]
    group,g=np.unique(ref['source_group'][sel],return_inverse=True)
    n=len(group)
    rng=np.random.default_rng(10815)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    def read(m):
        scores=[]
        for a in ['TMC','Softmax']:
            for s in range(42,48):
                folder='directional_runs' if m=='base' else 'paired_runs'
                with np.load(R/folder/f'{a}_{s}_{m}.npz') as f:
                    np.testing.assert_array_equal(f['sample_id'],ref['sample_id'])
                    scores.append((f['probabilities'][[0,10,14,15]][:,sel].argmax(-1)==y).astype(float))
        return np.array(scores).reshape(2,6,4,-1).mean(0)
    single=read('single')
    for control in ['base','isotropic','shared','repeat','mismatch','difference']:
        delta=single-read(control)
        for k,d in [('clean',delta[:,0]),('noise',delta[:,1:].mean(1)),('gap reduction',delta[:,1:].mean(1)-delta[:,0])]:
            pts=[];draws=[]
            for c in [0,1]:
                z=d[:,y==c]*100
                pts.append(z.mean(1))
                draws.append((w@np.stack([np.bincount(g[y==c],weights=r,minlength=n) for r in z],1)*u).sum(1)/den[c])
            v=np.mean(pts,0)
            low,high=np.percentile(np.mean(draws,0),[2.5,97.5])
            rows.append(dict(dataset=ds,control=control,metric=k,delta=v.mean(),low=low,high=high,positive_seeds=(v>0).sum()))
df=pd.DataFrame(rows)
df.to_csv(R/'single_check.csv',index=False)
print(df[df.control.isin(['base','isotropic'])].round(3).to_string(index=False))
