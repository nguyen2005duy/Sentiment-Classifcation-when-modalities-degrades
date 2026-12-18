"""Rank and decision-bias decomposition, with tied ranks and paired cluster resampling."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R.parent.parent/'experiments/shared_speech/projected.npz')
rows=[];effects=[]
for d in ['CMU-MOSEI','MELD']:
    mask=z['dataset'][:256]==d
    y=z['label'][:256][mask]
    groups,g=np.unique(z['source'][:256][mask],return_inverse=True)
    n=len(groups)
    w=np.random.default_rng(492).multinomial(n,np.ones(n)/n,4000).astype(float)[:,g]
    P,N=w[:,y==1],w[:,y==0]
    P/=P.sum(1,keepdims=True);N/=N.sum(1,keepdims=True)
    results={}
    for method in ['base','original','crossed','matched','balanced','brier']:
        accum=[]
        for arch in ['TMC','Softmax']:
            for seed in range(42,48):
                with np.load(R/'shared_runs'/f'{arch}_{seed}_{method}.npz') as f:p=f['p'][1]
                for j in [1,2]:
                    score=p[j,j,mask,1].astype(float)
                    diff=score[y==1,None]-score[None,y==0]
                    auc=(diff>0)+.5*(diff==0)
                    np.testing.assert_allclose(auc.mean(),roc_auc_score(y,score))
                    pos=(p[j,j,mask].argmax(-1)==1).astype(float)
                    row=dict(dataset=d,method=method,arch=arch,seed=seed,draw=j,auc=auc.mean()*100,positive_rate=pos.mean()*100,
                             score1=score[y==1].mean()*100,score0=score[y==0].mean()*100)
                    rows.append(row)
                    accum.append([auc,pos,score])
        results[method]=[np.mean(a,axis=0) for a in zip(*accum)]
    for m,c in [('matched','base'),('crossed','base'),('matched','crossed'),('matched','original'),('balanced','base'),('brier','base')]:
        auc,pos,score=[(a-b)*100 for a,b in zip(results[m],results[c])]
        for k,point,draws in [('AUC',auc.mean(),((P@auc)*N).sum(1)),('positive_rate',pos.mean(),w@pos/w.sum(1)),
                             ('score1',score[y==1].mean(),P@score[y==1]),('score0',score[y==0].mean(),N@score[y==0]),
                             ('separation',score[y==1].mean()-score[y==0].mean(),P@score[y==1]-N@score[y==0])]:
            lo,hi=np.quantile(draws,[.025,.975])
            effects.append(dict(dataset=d,method=m,control=c,metric=k,delta=point,low=lo,high=hi))
pd.DataFrame(rows).to_csv(R/'shared_rank.csv',index=False)
e=pd.DataFrame(effects)
e.to_csv(R/'shared_rank_effects.csv',index=False)
print(e[(e.method=='matched')&(e.control=='base')].round(3).to_string(index=False))
