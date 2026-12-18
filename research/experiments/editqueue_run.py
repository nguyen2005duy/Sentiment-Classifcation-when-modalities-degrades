from quota import R,np,pd,pools,cases,top,take,rankdata,expit,logit,ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def fit():
    t=np.load(R/'editqueue_utility.npz')
    sc=StandardScaler().fit(t['x'])
    lr=LogisticRegression(C=1,tol=1e-9,max_iter=500).fit(sc.transform(t['x']),t['miss'])
    assert lr.n_iter_.max()<500
    np.savez(R/'editqueue_fit.npz',mean=sc.mean_,scale=sc.scale_,coef=lr.coef_[0],bias=lr.intercept_[0],prior=t['miss'].mean(),source=t['source'])
    print('training prior',t['miss'].mean(),lr.coef_)
def scores(src):
    z=np.load(R/f'veto_{src}.npz')
    a=np.load(R/f'editqueue_{src}.npz')
    f=np.load(R/'editqueue_fit.npz')
    np.testing.assert_array_equal(a['ids'],z['ids'])
    assert not len(a['miss']) and set(a['source']).isdisjoint(f['source'])
    r=expit(((a['x']-f['mean'])/f['scale'])@f['coef']+f['bias'])
    n=len(a['ids']);H=int(a['H'])
    total=lambda x:np.bincount(a['index'],weights=x,minlength=2*H*n).reshape(2,H,n)
    return z['dataset'],total(r*a['w']),total(a['w']*f['prior']),total(r*abs(a['w']))
def run(src):
    rows=[];boot=[];diag=[]
    ds_all,D,C,A=scores(src)
    for ds,y,group,p,raw,_,modes,beam in cases(src):
        if src=='severity':modes=['0','10']
        sel=ds_all==ds
        n=len(y);k=round(n/4);y=y.astype(np.int32)
        z=logit(p);side=np.where(p>.5,1,-1);margin=-abs(z)
        signed=side*D[...,sel]/2
        ranks=dict(proposed=margin+signed,reverse=margin-signed,uniform=margin+side*C[...,sel]/2,unsigned=margin+A[...,sel]/2,confidence=-abs(p-.5),random=np.random.default_rng(8137).random(p.shape))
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
            for m,x in v.items():
                if m=='proposed':continue
                delta=v['proposed']-x
                lo,l,r,hi=np.percentile(delta[1:],[.625,2.5,97.5,99.375])
                boot.append(dict(split=src,dataset=ds,condition=condition,control=m,delta=delta[0],low=l,high=r,adjusted_low=lo,adjusted_high=hi))
        print(src,ds,flush=True)
    return rows,boot,diag
if __name__=='__main__':
    fit()
    with ProcessPoolExecutor(4) as pool:out=list(pool.map(run,['beam','holdout','lock','sibling','severity','alignment_mosi']))
    metrics,boot,diag=[pd.DataFrame([row for pair in out for row in pair[i]]) for i in range(3)]
    idx=['split','dataset','condition']
    table=metrics.pivot_table(index=idx,columns='method',values='uar')
    for row in boot.itertuples():
        v=table.loc[row.split,row.dataset,row.condition]
        np.testing.assert_allclose(row.delta,v.proposed-v[row.control],atol=1e-8)
    for row in diag.itertuples():
        v=table.loc[row.split,row.dataset,row.condition]
        np.testing.assert_allclose(row.fix-row.harm,v[row.method]-v.first_only,atol=1e-8)
    ids=['dataset','arch','seed','order','method']
    clean=metrics[(metrics.split=='sibling')&(metrics.condition=='original')].set_index(ids).uar
    use=metrics.split=='severity'
    metrics.loc[use,'gap']=metrics[use].join(clean.rename('original'),on=ids).original-metrics[use].uar
    assert metrics[metrics.split!='lock'].gap.notna().all()
    for name,data in [('metrics',metrics),('boot',boot),('utility',diag)]:data.to_csv(R/f'editqueue_{name}.csv',index=False)
    print(boot.query("condition in ['speech','0','10'] and control=='confidence'").round(3).to_string(index=False))
