from protect_run import prep,corrections,R,np
from protect_analysis import methods,sources,estimates,pd
fit=np.load(R/'protect_fit.npz')
rows=[]
for src in sources:
    _,_,_,a,_=prep(src)
    z=np.load(R/f'coupling_{src}.npz')
    f=np.load(R/f'protect_{src}.npz')
    clean=np.load(R/f'coupling_clean_{src}.npz')['p']
    p=f['p']
    views,score,raw=corrections(a,fit)
    np.testing.assert_allclose(score,f['score'])
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds;y=z['label'][t]
        report=estimates(y,z['source'][t])
        for h in range(a.shape[1]):
            key=dict(split=src,dataset=ds,condition=['original','white','speech'][h])
            for k,m in enumerate(methods):
                dist=np.linalg.norm(views[k][t,h]-a[t,0],axis=1)
                q=p[:,:,k,h,t];b=clean[:,:,h,t];orig=p[:,:,0,h,t]
                avg=lambda x:100*np.mean([x[...,y==c].mean() for c in [0,1]])
                for metric,loss in [('probability',lambda x:abs(x-b)),('mismatch',lambda x:((x>.5)!=(b>.5)).astype(float))]:
                    d=loss(orig)-loss(q)
                    r=report(d)
                    np.testing.assert_allclose(avg(d),r['delta'],atol=1e-8)
                    rows.append(dict(**key,method=m,metric=metric,distance=dist.mean(),deviation=avg(loss(q)),**r))
out=pd.DataFrame(rows)
out.to_csv(R/'protect_preserve.csv',index=False)
print(out.query("condition=='speech' and metric=='probability'").pivot(index=['split','dataset'],columns='method',values='delta').round(3).to_string())
