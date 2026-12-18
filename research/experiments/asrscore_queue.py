from quota import R,np,pd,pools,cases,top,take,rankdata,expit,logit,ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def features(p,r):
    return np.stack([np.log1p(abs(logit(p))),np.broadcast_to(r,p.shape)],-1).reshape(-1,2)
def fit():
    t=np.load(R/'asrscore_utility.npz')
    y=t['label'].astype(int);p=t['p'][:,:,[0,2]]
    d=((t['p'][:,:,1,None]>.5)==y).astype(int)-((p>.5)==y)
    X=features(p,t['score'])
    sc=StandardScaler().fit(X)
    weights=np.full(p.shape,len(y)/p.size)
    balanced=weights*len(y)/(2*np.bincount(y)[y])
    save=dict(mean=sc.mean_,scale=sc.scale_,source=t['source'])
    for name,out,w in [('switch',abs(d),weights),('utility',d,balanced)]:
        lr=LogisticRegression(C=1,tol=1e-8,max_iter=500).fit(sc.transform(X),out.ravel(),sample_weight=w.ravel())
        np.testing.assert_array_equal(lr.classes_,[0,1] if name=='switch' else [-1,0,1])
        assert lr.n_iter_.max()<500
        save[name]=lr.coef_;save[name+'_bias']=lr.intercept_
        print(name,lr.coef_,lr.intercept_)
    np.savez(R/'asrscore_queue_fit.npz',**save)
def run(src):
    rows=[];boot=[];diag=[]
    z=np.load(R/f'asrscore_{src}.npz')
    f=np.load(R/'asrscore_queue_fit.npz')
    assert set(z['source']).isdisjoint(f['source'])
    for ds in np.unique(z['dataset']):
        use=z['dataset']==ds
        x=z['p'][...,use]
        y=z['label'][use].astype(np.int32)
        group=z['source'][use]
        modes=dict(holdout=['original','white','speech'],sibling=['original','speech'],severity=['0','10'])[src]
        p=x[:,:,[0,2]];mid=x[:,:,1,None]
        raw={'equal':mid}
        beam=z['beam'][...,use]
        n=len(y);k=round(n/4)
        score=z['score'][...,use]
        X=(features(p,score)-f['mean'])/f['scale']
        switch=(X@f['switch'].T+f['switch_bias']).reshape(p.shape)
        from scipy.special import softmax
        pr=softmax(X@f['utility'].T+f['utility_bias'],axis=1)
        utility=(pr[:,2]-pr[:,0]).reshape(p.shape)
        ranks=dict(proposed=switch,utility=utility,asr=-np.broadcast_to(score,p.shape),confidence=-abs(p-.5),random=np.random.default_rng(8137).random(p.shape))
        gates={m:top(r,k) for m,r in ranks.items()}
        pred={m:np.where(g,raw['equal'],p) for m,g in gates.items()}
        b=pred['confidence']
        pred['first_only']=p
        if beam is not None:pred['beam_fallback']=np.where(gates['confidence'],beam[:,:,None],p)
        hit=(p>.5)==y;after=(raw['equal']>.5)==y
        for m,g in gates.items():
            for h,mode in enumerate(modes):
                avg=lambda t:100*np.mean([t[:,:,:,h,:][...,y==l].mean() for l in (0,1)])
                diag.append(dict(split=src,dataset=ds,condition=mode,method=m,fix=avg(g&~hit&after),harm=avg(g&hit&~after),overlap=(g&gates['confidence'])[:,:,:,h].sum(-1).mean()/k))
        for m,x in pred.items():
            pos=x>.5;ok=pos==y;old=(b>.5)==y
            rec=np.array([100*ok[...,y==c].mean(-1) for c in (0,1)])
            u=rec.mean(0)
            P=y.sum();auc=100*(rankdata(x,axis=-1)[...,y==1].sum(-1)-P*(P+1)/2)/(P*(n-P))
            for ix in np.ndindex(u.shape):
                i,j,o,h=ix
                c=np.maximum(x[ix],1-x[ix])
                ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],c),weights=ok[ix]-c)).sum()/n
                f1=np.mean([2*(ok[ix]&(y==l)).sum()/((pos[ix]==l).sum()+(y==l).sum()) for l in [0,1]])
                rows.append(dict(split=src,dataset=ds,n=n,condition=modes[h],method=m,arch=['TMC','Softmax'][i],seed=42+j,order=o,uar=u[ix],negative=rec[0][ix],positive=rec[1][ix],macro_f1=100*f1,acc2=100*ok[ix].mean(),ece=100*ece,auc=auc[ix],gap=u[i,j,o,0]-u[ix] if src not in ['lock','severity'] else np.nan,fix=(ok[ix]&~old[ix]).sum(),harm=(~ok[ix]&old[ix]).sum(),requests=0 if m=='first_only' else np.nan if m=='beam' else k))
        rng=np.random.default_rng(4932)
        groups,ix=np.unique(group,return_inverse=True)
        L=len(groups)
        W=np.vstack([np.ones(n),rng.multinomial(L,np.ones(L)/L,12000)[:,ix]]).astype(np.int32)
        U=np.vstack([np.ones(6),rng.multinomial(6,np.ones(6)/6,12000)])/6
        N=W.sum(1); K=np.rint(N/4).astype(np.int32)
        P=W@y
        assert ((P>0)&(P<N)).all()
        for h,condition in enumerate(modes):
            v={m:np.zeros(len(W)) for m in ranks}
            for i,j,o in np.ndindex(2,6,2):
                d=(after[i,j,0,h].astype(np.int32)-hit[i,j,o,h])
                if not d.any():continue
                for m,r in ranks.items():
                    q=np.argsort(-r[i,j,o,h],kind='stable')
                    pos=np.flatnonzero(d[q])
                    mat=np.column_stack([d[q[pos]]*y[q[pos]],d[q[pos]]*(1-y[q[pos]])])
                    for start in range(0,len(W),512):
                        sl=slice(start,start+512)
                        w=W[sl][:,q]
                        count=w[:,pos]
                        available=K[sl,None]-w.cumsum(1,dtype=np.int32)[:,pos]+count
                        change=np.minimum(count,np.maximum(available,0))@mat
                        v[m][sl]+=12.5*U[sl,j]*(change[:,0]/P[sl]+change[:,1]/(N[sl]-P[sl]))
            v['first_only']=np.zeros(len(W))
            for label,m in [('proposed',m) for m in v if m!='proposed']+[('utility','confidence'),('utility','first_only')]:
                delta=v[label]-v[m]
                lo,l,r,hi=np.percentile(delta[1:],[.625,2.5,97.5,99.375])
                boot.append(dict(split=src,dataset=ds,condition=condition,method=label,control=m,delta=delta[0],low=l,high=r,adjusted_low=lo,adjusted_high=hi))
        print(src,ds,flush=True)
    return rows,boot,diag
if __name__=='__main__':
    fit()
    with ProcessPoolExecutor(4) as pool:out=list(pool.map(run,['holdout','sibling','severity']))
    metrics,boot,diag=[pd.DataFrame([row for pair in out for row in pair[i]]) for i in range(3)]
    idx=['split','dataset','condition']
    table=metrics.pivot_table(index=idx,columns='method',values='uar')
    for row in boot.itertuples():
        v=table.loc[row.split,row.dataset,row.condition]
        np.testing.assert_allclose(row.delta,v[row.method]-v[row.control],atol=1e-8)
    for row in diag.itertuples():
        v=table.loc[row.split,row.dataset,row.condition]
        np.testing.assert_allclose(row.fix-row.harm,v[row.method]-v.first_only,atol=1e-8)
    ids=['dataset','arch','seed','order','method']
    clean=metrics[(metrics.split=='sibling')&(metrics.condition=='original')].set_index(ids).uar
    use=metrics.split=='severity'
    metrics.loc[use,'gap']=metrics[use].join(clean.rename('original'),on=ids).original-metrics[use].uar
    assert metrics[metrics.split!='lock'].gap.notna().all()
    for name,data in [('metrics',metrics),('boot',boot),('utility',diag)]:data.to_csv(R/f'asrscore_queue_{name}.csv',index=False)
    print(boot.query("condition in ['speech','0','10'] and control=='confidence'").round(3).to_string(index=False))
