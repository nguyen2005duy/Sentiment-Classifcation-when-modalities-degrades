from utility_fit import D,R,sources,np,pd
from repair_analysis import top,estimates
from scipy.special import expit,logit
rows=[];effects=[]
for src in sources:
    z=np.load(D/f'grad_{src}.npz')
    ps=z['p'][:,:,[0,2]]
    norm=np.linalg.norm(z['g'].astype(float),axis=-1)+1e-7
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds;y=z['label'][t];n=len(y)
        p=ps[...,t];q=p[:,:,::-1]
        gate=top(-abs(p-.5),round(n/4))
        a=norm[...,t];w=a/(a+a[:,:,::-1])
        lp=logit(p);lq=logit(q)
        report=estimates(y,z['source'][t])
        candidates=dict(stability=expit(lp*(1-w)+lq*w),reverse=expit(lp*w+lq*(1-w)),probability=(p+q)/2,log_odds=expit((lp+lq)/2),embedding=z['p'][:,:,1,None][...,t],other=q,never=p)
        np.testing.assert_allclose(candidates['stability'],candidates['stability'][:,:,::-1],atol=1e-8)
        assert ((candidates['stability']>.5)==(lp/a+lq/a[:,:,::-1]>0)).all()
        values={}
        avg=lambda x:100*np.mean([x[...,y==c].mean(-1) for c in [0,1]],0)
        for name,b in candidates.items():
            r=np.where(gate,b,p)
            hit=(r>.5)==y;base=(p>.5)==y;values[name]=hit.astype(float)
            u=avg(hit);fix=avg(hit&~base);harm=avg(~hit&base)
            np.testing.assert_allclose(u-avg(base),fix-harm,atol=1e-8)
            for ix in np.ndindex(u.shape):
                i,j,o,h=ix
                pred=r[ix]>.5;ok=hit[ix];conf=np.maximum(r[ix],1-r[ix])
                ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/n
                f1=np.mean([2*(ok&(y==c)).sum()/((pred==c).sum()+(y==c).sum()) for c in [0,1]])
                rows.append(dict(split=src,dataset=ds,method=name,arch=['TMC','Softmax'][i],seed=j+42,order=o,condition=['original','white','speech'][h],uar=u[ix],macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ece,gap=u[i,j,o,0]-u[ix],fixed=fix[ix],broken=harm[ix],requests=int(gate[ix].sum()) if name!='never' else 0))
        for k in candidates:
            if k=='stability':continue
            diff=(values['stability']-values[k]).mean(2)
            for metric,v in [('joint',diff[:,:,1:].mean(2)),('original',diff[:,:,0])]:
                effects.append(dict(split=src,dataset=ds,control=k,metric=metric,**report(v)))
pd.DataFrame(rows).to_csv(R/'stability_metrics.csv',index=False)
out=pd.DataFrame(effects)
out.to_csv(R/'stability_effects.csv',index=False)
print(out.query("metric=='joint' and control in ['embedding','log_odds']").round(3).to_string(index=False))
