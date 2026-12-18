from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
metrics=[];effects=[]
lines=['# Should a second transcript be requested?','',
'Frozen training-only thresholds target 25% of calibration inputs. Actual request rates can differ on test data. Ratio is the absolute change when muting text divided by the distance to the decision boundary. Confidence prioritizes uncertain predictions. Movement uses only the numerator. Batch controls rank a fixed set of first-pass outputs at a common budget. [Protocol](../experiments/redecode_protocol.md).','',
'All scores are percentages averaged over six seeds and two architectures. The noisy condition averages white noise and competing speech for MOSEI and MELD. MOSI has white noise only. Intervals resample source groups and seeds 8,000 times. Request rates are simulated.','']
for src in ['alignment','alignment_mosi']:
    z=np.load(R/f'redecode_{src}.npz')
    for ds in np.unique(z['dataset']):
        ix=z['dataset']==ds
        y=z['label'][ix]
        group,g=np.unique(z['source'][ix],return_inverse=True)
        n=len(group)
        rng=np.random.default_rng(57140)
        w=rng.multinomial(n,np.full(n,1/n),8000).astype(float)[:,g]
        u=rng.multinomial(6,np.ones(6)/6,8000)/6
        valid=(w[:,y==0].sum(1)>0)&(w[:,y==1].sum(1)>0)
        w=w[valid];u=u[valid]
        for c in [0,1]:w[:,y==c]/=2*w[:,y==c].sum(1,keepdims=True)
        p=z['p'][...,ix];gate=z['gate'][...,ix];pred=p>.5
        hit=(pred==y).astype(float)
        point=lambda x:100*np.mean([x[...,y==c].mean(-1) for c in [0,1]],0)
        uar=point(hit)
        for i,j,k,h in np.ndindex(p.shape[:4]):
            ok=hit[i,j,k,h];v=pred[i,j,k,h];conf=np.maximum(p[i,j,k,h],1-p[i,j,k,h])
            f1=np.mean([2*(ok*(y==c)).sum()/((v==c).sum()+(y==c).sum()) for c in [0,1]])
            ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/len(y)
            metrics.append(dict(dataset=ds,arch=z['arch'][i],seed=z['seed'][j],method=z['method'][k],condition=z['condition'][h],
                     requests=100*gate[i,j,k,h].mean(),uar=uar[i,j,k,h],acc2=ok.mean()*100,macro_f1=f1*100,ece=ece*100,gap=uar[i,j,k,0]-uar[i,j,k,h]))
        lines+=[f'## {ds} · {len(y)} clips from {n} sources','','| Strategy | Unperturbed UAR | Noisy UAR | Requests under noise | Noisy Δ vs never [95%] |','|---|---:|---:|---:|---:|']
        for k,m in enumerate(z['method']):
            for j in ([0,1,3,4,5] if k==2 else [0,1,7,8,9] if k==6 else [0]):
                for name,x in [('original',hit[:,:,:,0]),('joint',hit[:,:,:,1:].mean(3))]:
                    delta=(x[:,:,k]-x[:,:,j]).mean(0)
                    draws=100*((w@delta.T)*u).sum(1)
                    lo,hi=np.percentile(draws,[2.5,97.5])
                    vals=point(delta)
                    effects.append(dict(dataset=ds,method=m,control=z['method'][j],metric=name,delta=vals.mean(),low=lo,high=hi,positive_seeds=(vals>0).sum()))
                    if name=='joint' and j==0:summary=f'{vals.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]'
            lines.append(f'| {m} | {uar[:,:,k,0].mean():.2f} | {uar[:,:,k,1:].mean():.2f} | {100*gate[:,:,k,1:].mean():.2f} | {summary} |')
        lines.append('')
pd.DataFrame(metrics).to_csv(R/'redecode_metrics.csv',index=False)
df=pd.DataFrame(effects)
df.to_csv(R/'redecode_effects.csv',index=False)
print(df[(df.metric=='joint')&df.control.isin(['confidence','batch_confidence'])].round(2).to_string(index=False))
lines+=['[Run metrics](redecode_metrics.csv) · [Effects](redecode_effects.csv) · [Training thresholds](redecode_thresholds.csv)']
(R/'redecode.md').write_text('\n'.join(lines)+'\n')
