"""Equal-count comparison of disagreement and low confidence for ASR error triage."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'offset.npz')
rows=[]
for ds in np.unique(z['dataset']):
    sel=z['dataset']==ds
    y=z['label'][sel]
    p=z['p'][...,sel,1]
    for i,j in np.ndindex(p.shape[:2]):
        for h in [1,2]:
            a,b=p[i,j,[0,2],h]
            err=(a>.5)!=y
            flip=(a>.5)!=(b>.5)
            n=flip.sum()
            assert 0<n<len(y)
            conf=np.abs(a-.5)
            change=np.abs(a-b)
            for name,score in [('flip',flip.astype(float)),('low_confidence',-conf),('change',change)]:
                order=np.argsort(-score,kind='stable')
                chosen=order[:n]
                if name=='flip':assert flip[chosen].all()
                rows.append(dict(dataset=ds,arch=z['arch'][i],seed=z['seed'][j],noise=z['noise'][h],rule=name,
                    clips=len(err),flagged=n,errors=err.sum(),caught=err[chosen].sum(),precision=100*err[chosen].mean(),
                    recall=100*err[chosen].sum()/err.sum(),auc=100*roc_auc_score(err,score)))
df=pd.DataFrame(rows)
assert len(df)==144
df.to_csv(R/'offset_screen.csv',index=False)
print(df.groupby(['dataset','rule'])[['precision','recall','auc']].mean().round(2))
