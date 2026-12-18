from repair_analysis import R,sources,estimates,top,np,pd
rows=[];effects=[]
for src in sources:
    z=np.load(R/f'{src}.npz')
    H=2 if src=='alignment_mosi' else 3
    sets=z['dataset'] if H==3 else np.full(len(z['ids']),'CMU-MOSI')
    raw=z['p'][:,:,:3,-H:,:,1].astype(float)
    for ds in np.unique(sets):
        take=sets==ds;y=z['label'][take]
        n=len(y);k=round(n/4)
        report=estimates(y,z['source'][take])
        avg=lambda a:100*np.mean([a[...,y==c].mean(-1) for c in [0,1]],0)
        key=dict(split=src,dataset=ds)
        out=[]
        for name,ix in [('first',0),('shifted',2)]:
            p=raw[:,:,ix][...,take];q=raw[:,:,1][...,take]
            score=-abs(p-.5)
            pred=p>.5;g=top(score,k)
            n0=np.rint(k*(~pred).mean(-1,keepdims=True)).astype(int)
            strat=top(np.where(pred,-np.inf,score),n0)|top(np.where(pred,score,-np.inf),k-n0)
            assert np.all(strat.sum(-1)==k)
            base=(pred==y).astype(float)
            change=((q>.5)==y)-base
            out.append(dict(confidence_random=(g-k/n)*change,confidence_once=g*change,strat_confidence=(strat.astype(float)-g)*change))
            for method,gate in [('never',np.zeros_like(g)),('confidence',g),('strat',strat)]:
                a=np.where(gate,q,p)
                ok=(a>.5)==y
                u=avg(ok)
                for i,j,h in np.ndindex(u.shape):
                    t=a[i,j,h];hit=ok[i,j,h];c=np.maximum(t,1-t)
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],c),weights=hit-c)).sum()/n
                    f1=np.mean([2*(hit&(y==l)).sum()/(((t>.5)==l).sum()+(y==l).sum()) for l in (0,1)])
                    rows.append(dict(**key,order=name,method=method,arch=z['arch'][i],seed=z['seed'][j],condition=['original','white','speech'][h],uar=u[i,j,h],gap=u[i,j,0]-u[i,j,h],macro_f1=100*f1,acc2=100*hit.mean(),ece=100*ece,requests=gate[i,j,h].sum()))
        for m in out[0]:
            a,b=[x[m] for x in out]
            for order,d in [('first',a),('shifted',b),('average',(a+b)/2)]:
                for h,v in [('joint',d[:,:,1:].mean(2)),('original',d[:,:,0])]:
                    effects.append(dict(**key,order=order,contrast=m,metric=h,**report(v)))
pd.DataFrame(rows).to_csv(R/'order_metrics.csv',index=False)
df=pd.DataFrame(effects)
df.to_csv(R/'order_effects.csv',index=False)
print(df.query("metric=='joint' and contrast=='confidence_random'").round(3).to_string(index=False))
