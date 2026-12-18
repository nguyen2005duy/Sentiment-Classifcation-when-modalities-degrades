from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score,f1_score
R=Path(__file__).resolve().parents[1]/'results'
m=pd.read_csv(R/'crossed_metrics.csv')
e=pd.read_csv(R/'crossed_effects.csv')
c=pd.read_csv(R/'crossed_comparisons.csv')
assert len(m)==3600 and len(e)==900 and len(c)==144
tab=m.set_index(['split','dataset','view','method','arch','seed','condition'])
assert tab.index.is_unique
rows=[]
for split in ['beam','holdout']:
    z=np.load(R/f'{split}.npz')
    for ds in np.unique(z['dataset']):
        sel=z['dataset']==ds;y=z['label'][sel]
        sub=e[(e.split==split)&(e.dataset==ds)].pivot(index=['view','method'],columns='metric',values='score')
        for row in c[(c.split==split)&(c.dataset==ds)].itertuples():
            np.testing.assert_allclose(row.score,sub.loc[(row.view,'blend'),row.metric]-sub.loc[(row.view,row.control),row.metric],atol=1e-7)
        for arch in z['arch']:
            for seed in z['seed']:
                f=np.load(R/'crossed_runs'/f'{split}_{arch}_{seed}.npz')
                p=f['p'][:,:,:,sel]
                np.testing.assert_array_equal(f['pairs'],[[0,0],[1,1],[1,2],[2,1],[2,2]])
                for i,view in enumerate(f['views']):
                    for j,method in enumerate(f['methods']):
                        for h,cond in enumerate(['original','WW','WS','SW','SS']):
                            row=tab.loc[(split,ds,view,method,arch,seed,cond)]
                            scores=p[i,j,h]
                            r=scores.argmax(-1);conf=scores.max(-1);ok=r==y
                            ece=sum(abs((ok-conf)[(conf>lo)&(conf<=hi)].sum()) for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]))/len(y)
                            np.testing.assert_allclose([row.uar,row.acc2,row.macro_f1,row.ece],100*np.array([balanced_accuracy_score(y,r),ok.mean(),f1_score(y,r,average='macro'),ece]),atol=1e-6)
                        codes=np.array([8,4,2,1])@p[i,j,1:].argmax(-1)
                        for label in [0,1]:
                            counts=np.bincount(codes[y==label],minlength=16)
                            n=counts.sum()
                            diff=100*(counts[5]+counts[10]-counts[3]-counts[12])/n
                            rows.append(dict(split=split,dataset=ds,view=view,method=method,arch=arch,seed=seed,label=label,n=n,difference=diff,
                                **{f'p{k:04b}':v for k,v in enumerate(counts)}))
df=pd.DataFrame(rows)
g=df.groupby(['split','dataset','view','method']).difference.mean().sort_index()
np.testing.assert_allclose(g,e[e.metric=='difference'].set_index(['split','dataset','view','method']).score.sort_index(),atol=1e-7)
df.to_csv(R/'crossed_patterns.csv',index=False)
print('Verified 3600 score rows and 144 contrasts. Truth-table counts recover all 60 switching gaps.')
for group in [['label'],['arch','seed'],['arch'],['seed']]:
    x=df.groupby(['split','dataset','view','method']+group).difference.mean()
    print(group,'min',round(x.min(),3),'positive',sum(x>0),'of',len(x))
print(df[(df.view=='mask')&(df.method=='matched')].groupby(['split','dataset','label']).difference.mean().round(2))
