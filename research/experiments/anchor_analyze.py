from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]/'results'
ref=np.load(R/'submission_benchmark.npz')
methods=['base','anchor','full','midpoint','pc','average','unpaired','mean','tav','diagonal']
archs=['TMC','Softmax']
views={'clean':[0],'triple':[7],'noise':[10,14,15]}
metrics=[];effects=[];cache={}
for arch in archs:
    for s in range(42,48):
        for m in methods:
            src='anchor'
            with np.load(R/f'{src}_runs'/f'{arch}_{s}_{m}.npz') as f:
                np.testing.assert_array_equal(f['sample_id'],ref['sample_id'])
                assert str(f['method'])==m and int(f['seed'])==s and str(f['arch'])==arch
                p=f['probabilities']
                np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
                assert p.min()>=0 and np.isfinite(p).all()
                cells=f['condition']
            for ds in np.unique(ref['dataset']):
                take=ref['dataset']==ds
                y=ref['label'][take]
                q=p[:,take]
                pred=q.argmax(-1);hits=pred==y
                rec=np.array([hits[:,y==i].mean(1) for i in [0,1]])
                uar=rec.mean(0)
                mf=np.mean([2*(hits&(y==i)).sum(1)/((y==i).sum()+(pred==i).sum(1)) for i in [0,1]],axis=0)
                for j,c in enumerate(cells):
                    conf=q[j].max(-1).astype(float)
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=hits[j]-conf)).sum()/len(y)
                    auc=roc_auc_score(y,q[j,:,1])
                    metrics.append(dict(dataset=ds,arch=arch,seed=s,method=m,condition=c,uar=uar[j]*100,macro_f1=mf[j]*100,
                        acc2=hits[j].mean()*100,ece=ece*100,gap=(uar[0]-uar[j])*100,neg=rec[0,j]*100,pos=rec[1,j]*100,
                        auc=auc*100,positive_rate=pred[j].mean()*100))
                for v,ix in views.items():
                    score=q[ix,:,1]
                    ranks=np.zeros_like(score,dtype=float)
                    for c in [0,1]:
                        for j,a in enumerate(score):
                            other=np.sort(a[y!=c])
                            r=sum(np.searchsorted(other,a[y==c],side=k) for k in ['left','right'])/(2*len(other))
                            ranks[j,y==c]=r if c else 1-r
                    np.testing.assert_allclose(ranks.mean(1),[roc_auc_score(y,a) for a in score])
                    cache.setdefault((ds,m,v),[]).append(np.stack([hits[ix].mean(0),ranks.mean(0),pred[ix].mean(0)]))
pd.DataFrame(metrics).to_csv(R/'anchor_metrics.csv',index=False)
dev=pd.concat([pd.read_csv(R/f'anchor_runs/validation_{s}.csv') for s in range(42,48)])
dev.to_csv(R/'anchor_validation.csv',index=False)
assert len(dev)==240
lines=['# Can a single correction preserve clean features?','','Six seeds per architecture. Numbers are UAR and ROC AUC differences in percentage points. The 95% source-group intervals use 4,000 paired resamples for UAR and a first-order approximation with per-class placement values for AUC. Both condition on the trained models. See the [protocol](../experiments/anchor_protocol.md).','']
lines+=['## MOSEI development UAR','','| Method | Clean | Triple |','|---|---:|---:|']
for m in methods:
    sub=dev[dev.method==m]
    lines.append('| '+m+' | '+' | '.join(f'{100*sub[sub.condition==c].uar.mean():.2f}' for c in ['clean','triple'])+' |')
lines+=['']
for ds in np.unique(ref['dataset']):
    take=ref['dataset']==ds;y=ref['label'][take]
    groups,g=np.unique(ref['source_group'][take],return_inverse=True)
    n=len(groups)
    w=np.random.default_rng(42).multinomial(n,np.ones(n)/n,4000).astype(float)
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    for arch,sl in [('mean',slice(None)),('TMC',slice(6)),('Softmax',slice(6,None))]:
        lines+=[f'## {ds} · {arch}','','| Method minus control | Condition | UAR | AUC | Positive rate |','|---|---|---:|---:|---:|']
        for m,c in [(m,'base') for m in methods[1:]]+[('anchor',k) for k in methods[2:]]:
            for v in views:
                d=np.stack(cache[ds,m,v])[sl]-np.stack(cache[ds,c,v])[sl]
                vals=[]
                for j,k in enumerate(['uar','auc','positive_rate']):
                    avg=100*d[:,j].mean(0)
                    if j==2:
                        point=avg.mean()
                        draws=(w@np.bincount(g,weights=avg,minlength=n))/(den[0]+den[1])
                    else:
                        point=np.mean([avg[y==i].mean() for i in [0,1]])
                        draws=np.mean([(w@np.bincount(g[y==i],weights=avg[y==i],minlength=n))/den[i] for i in [0,1]],0)
                        if j==1:draws=point+2*(draws-point)
                    lo,hi=np.percentile(draws,[2.5,97.5])
                    vals.append(f'{point:+.2f} [{lo:+.2f}, {hi:+.2f}]')
                    effects.append(dict(dataset=ds,arch=arch,method=m,control=c,view=v,metric=k,delta=point,low=lo,high=hi))
                lines.append('| '+m+' − '+c+' | '+v+' | '+' | '.join(vals)+' |')
        lines+=['']
pd.DataFrame(effects).to_csv(R/'anchor_effects.csv',index=False)
(R/'anchor.md').write_text('\n'.join(lines))
