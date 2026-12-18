from repair_run import inputs,E,R,np,pd
from repair_analysis import estimates,sources
fit=np.load(R/'coupling_shift_fit.npz')
rows=[];features=[]
for src in sources:
    _,_,a,_=inputs(src)
    z=np.load(R/f'coupling_{src}.npz')
    f=np.load(R/f'coupling_shift_{src}.npz')
    clean=np.load(R/f'coupling_clean_{src}.npz')['p']
    p=f['p']
    orig=p[:,:,0]
    variants={'shift':p[:,:,1],'euclidean':p[:,:,4],'constant':p[:,:,5],'mute':z['p'][:,:,4]}
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds;y=z['label'][t]
        report=estimates(y,z['source'][t])
        group,idx=np.unique(z['source'][t],return_inverse=True)
        n=len(group)
        w=np.random.default_rng(11578).multinomial(n,np.ones(n)/n,12000)[:,idx]
        for h in range(a.shape[1]):
            condition=['original','white','speech'][h]
            key=dict(split=src,dataset=ds,condition=condition)
            if h:
                d=a[t,h].astype(float)-a[t,0]
                before=np.linalg.norm(d,axis=1)
                after=np.linalg.norm(d-f['score'][t,h,1,None]*fit['U'][1],axis=1)
                vals=100*(1-(w@after)/(w@before))
                l,r=np.percentile(vals,[.625,99.375])
                features.append(dict(**key,reduction=100*(1-after.mean()/before.mean()),low=l,high=r))
            for m,v in variants.items():
                for metric in ['abs_prob','mismatch']:
                    def loss(x):
                        q=x[:,:,h,t];b=clean[:,:,h,t]
                        return abs(q-b) if metric=='abs_prob' else ((q>.5)!=(b>.5)).astype(float)
                    def avg(x):return 100*np.mean([x[...,y==l].mean() for l in (0,1)])
                    b=loss(orig);x=loss(v)
                    result=report(b-x)
                    np.testing.assert_allclose(avg(b)-avg(x),result['delta'],atol=1e-8)
                    rows.append(dict(**key,method=m,metric=metric,before=avg(b),after=avg(x),**result))
out=pd.DataFrame(rows)
out.to_csv(R/'coupling_preserve.csv',index=False)
pd.DataFrame(features).to_csv(R/'coupling_preserve_features.csv',index=False)
print(out.query("condition=='speech' and method=='shift'").round(3).to_string(index=False))
