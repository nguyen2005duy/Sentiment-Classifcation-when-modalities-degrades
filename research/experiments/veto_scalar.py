from veto_analysis import R,pools,cases,top,estimates,np,pd
from scipy.special import logit,expit
f=np.load(R/'veto_scalar_fit.npz')
alpha=f['alpha']
np.testing.assert_allclose(alpha,(logit(f['p'][:,:,0])-logit(f['p'][:,:,1])).mean(-1)/2)
rows=[];stats=[]
for src in pools+['sibling']:
    z=np.load(R/f'veto_{src}.npz')
    a=np.load(R/f'veto_scalar_{src}.npz')
    np.testing.assert_array_equal(a['ids'],z['ids'])
    assert set(z['source']).isdisjoint(f['source'])
    for ds,y,group,p,raw,enter,modes,beam in cases(src):
        n=len(y);k=round(n/4)
        g=top(-abs(p-.5),k)
        t=z['dataset']==ds
        xyz=z['p'][:,:,0][...,t]
        delta=alpha[:,:,None,None,None]*a['coef'][:,t]
        adj=expit(logit(xyz)-delta)
        keep=(np.ptp((adj>.5).astype(int),axis=2,keepdims=True)==0)
        vals={}
        targets=dict(scalar=adj[:,:,1,None],scalar_veto=np.where(keep,adj[:,:,1,None],raw['equal']),veto=raw['veto'],equal=raw['equal'])
        report=estimates(y,group)
        avg=lambda x:100*np.mean([x[...,y==l].mean(-1) for l in [0,1]],0)
        for key,b in targets.items():
            q=np.where(g,b,p)
            ok=(q>.5)==y;vals[key]=ok.astype(float)
            u=avg(ok)
            for ix in np.ndindex(u.shape):
                i,j,o,h=ix;pred=q[ix]>.5;c=np.maximum(q[ix],1-q[ix]);hit=ok[ix]
                ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],c),weights=hit-c)).sum()/n
                f1=np.mean([2*(hit&(y==l)).sum()/((pred==l).sum()+(y==l).sum()) for l in [0,1]])
                rows.append(dict(split=src,dataset=ds,condition=modes[h],method=key,arch=['TMC','Softmax'][i],seed=42+j,order=o,uar=u[ix],macro_f1=100*f1,acc2=100*hit.mean(),ece=100*ece,gap=u[i,j,o,0]-u[ix] if src!='lock' else np.nan,requests=k))
        for key in ['scalar','scalar_veto','equal']:
            d=(vals['veto']-vals[key]).mean(2)
            for h,cond in enumerate(modes):stats.append(dict(split=src,dataset=ds,condition=cond,control=key,**report(d[:,:,h])))
out=pd.DataFrame(stats);out.to_csv(R/'veto_scalar_effects.csv',index=False)
pd.DataFrame(rows).to_csv(R/'veto_scalar_metrics.csv',index=False)
print(out.query("condition=='speech'").pivot(index=['split','dataset'],columns='control',values='delta').round(3).to_string())
