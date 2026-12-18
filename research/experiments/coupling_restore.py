from coupling_analysis import R,np,pd,top,sources,estimates
def data(src):
    z=np.load(R/f'coupling_{src}.npz')
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds;x=z['p'][...,t]
        p=x[:,:,[0,2]]
        mute=x[:,:,[3,5]]
        full=x[:,:,1,None]
        m=x[:,:,4,None]
        cl=np.load(R/f'coupling_clean_{src}.npz')
        np.testing.assert_array_equal(z['ids'],cl['ids'])
        alt=dict(observed=full,removed=m,restored=cl['p'][:,:,None][...,t])
        yield ds,z['source'][t],z['label'][t],p,alt
def effects(v):
    return dict(restoration=v['restored']-v['observed'],removal_after=v['removed']-v['restored'],removal_before=v['removed']-v['observed'])
def run():
    rows=[];result=[]
    for src in sources:
        for ds,group,y,p,alt in data(src):
            n=len(y);k=round(n/4)
            report=estimates(y,group)
            gate=top(-abs(p-.5),k);rand=top(np.random.default_rng(11245).random(p.shape),k)
            avg=lambda a:100*np.mean([a[...,y==c].mean(-1) for c in [0,1]],0)
            base=(p>.5)==y
            vals={}
            for name,other in alt.items():
                g=gate
                a=np.where(g,other,p)
                hit=(a>.5)==y;vals[name]=hit.astype(float)
                u=avg(hit);fix=avg(hit&~base);harm=avg(~hit&base)
                np.testing.assert_allclose(u-avg(base),fix-harm,atol=1e-8)
                for ix in np.ndindex(u.shape):
                    i,j,o,h=ix;ok=hit[ix];pred=a[ix]>.5;c=np.maximum(a[ix],1-a[ix])
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],c),weights=ok-c)).sum()/n
                    f1=np.mean([2*(ok&(y==l)).sum()/((pred==l).sum()+(y==l).sum()) for l in [0,1]])
                    rows.append(dict(split=src,dataset=ds,method=name,arch=['TMC','Softmax'][i],seed=j+42,order=o,condition=['original','white','speech'][h],uar=u[ix],macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ece,gap=u[i,j,o,0]-u[ix],fixed=fix[ix],broken=harm[ix],requests=k))
            for contrast,d in effects(vals).items():
                d=d.mean(2);joint=d[:,:,1:].mean(2);orig=d[:,:,0]
                for metric,x in [('joint',joint),('original',orig),('white',d[:,:,1])]+([('speech',d[:,:,2])] if p.shape[3]==3 else []):
                    result.append(dict(split=src,dataset=ds,contrast=contrast,metric=metric,**report(x)))
    pd.DataFrame(rows).to_csv(R/'coupling_restore_metrics.csv',index=False)
    f=pd.DataFrame(result)
    f.to_csv(R/'coupling_restore.csv',index=False)
    print(f.query("metric=='joint'").pivot(index=['split','dataset'],columns='contrast',values='delta').round(3).to_string())
if __name__=='__main__':run()
