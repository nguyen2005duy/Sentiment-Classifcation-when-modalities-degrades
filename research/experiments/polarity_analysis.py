from quota import R,np,pd,pools,cases,top,take,rankdata,expit,logit,ProcessPoolExecutor
import sys
from scipy.optimize import minimize_scalar
train=dict(np.load(R/'polarity_utility.npz'))
def move(p,d):
    return (logit(p[:,:,0])-logit(p[:,:,1]))*(d[1]-d[0])/2
def fit(train):
    y=train['label'].astype(int)
    p=train['p'][:,:,[0,2]]
    g=top(-abs(p-.5),round(len(y)/4))
    w=g.mean(2)/np.bincount(y)[y]
    a=logit(train['p'][:,:,1]);delta=move(p,train['disagree'])
    loss=lambda s:(w*np.logaddexp(0,(1-2*y)*(a+s*delta))).sum()/w.sum()
    result=minimize_scalar(loss,method='bounded',bounds=(-1,1))
    assert result.success
    return result.x
slope=fit(train)
def run(src):
    rows=[];boot=[]
    for ds,y,group,p,raw,_,modes,beam in cases(src):
        if src=="severity":modes=["0","10"]
        n=len(y);k=round(n/4);g=top(-abs(p-.5),k)
        b=np.where(g,raw['equal'],p)
        z=np.load(R/f'veto_{src}.npz')
        f=np.load(R/f'polarity_{src}.npz')
        assert set(train['source']).isdisjoint(group)
        np.testing.assert_array_equal(f['ids'],z['ids'])
        diss=f['disagree'][...,z['dataset']==ds]
        a=logit(raw['equal'][:,:,0])
        adj=move(p,diss)
        np.testing.assert_allclose(adj,move(p[:,:,::-1],diss[::-1]))
        margin=(logit(p[:,:,0])-logit(p[:,:,1]))*(abs(p[:,:,0]-.5)-abs(p[:,:,1]-.5))
        alt={m:np.broadcast_to(expit(x[:,:,None]),p.shape) for m,x in dict(unit=a+adj,reverse=a-adj,fitted=a+slope*adj,confidence=a+margin,logmean=logit(p).mean(2)).items()}
        pred={m:np.where(g,x,p) for m,x in alt.items()}
        pred.update(equal=b,first_only=p)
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
            v=np.zeros((2,len(W),len(alt)))
            for i,j,o in np.ndindex(2,6,2):
                q=np.argsort(abs(p[i,j,o,h]-.5),kind='stable')
                d=np.stack([(x[i,j,o,h,q]>.5).astype(int)-(raw['equal'][i,j,0,h,q]>.5) for x in alt.values()],1)
                delta=np.column_stack([d*y[q,None],-d*(1-y[q,None])]).astype(np.int32)
                for start in range(0,len(W),512):
                    sl=slice(start,start+512)
                    a=take(W[sl][:,q],K[sl])@delta
                    v[o,sl]+=(a[:,:len(alt)]/P[sl,None]+a[:,len(alt):]/(N-P)[sl,None])*25*U[sl,j,None]
            for order,draws in [('both',v.mean(0)),('unshifted',v[0]),('shifted',v[1])]:
                contrasts=dict(zip(alt,draws.T))
                for c in ['confidence','logmean','reverse']:contrasts['unit_vs_'+c]=contrasts['unit']-contrasts[c]
                for m,values in contrasts.items():
                    l,b1,b2,r=np.percentile(values[1:],[.625,2.5,97.5,99.375])
                    boot.append(dict(split=src,dataset=ds,condition=condition,order=order,method=m,delta=values[0],low=b1,high=b2,adjusted_low=l,adjusted_high=r))
        print(src,ds,flush=True)
    return rows,boot
if __name__=='__main__':
    extra=len(sys.argv)>1
    prefix='polarity_snr' if extra else 'polarity_heads'
    print('slope',slope)
    with ProcessPoolExecutor(2) as pool: out=list(pool.map(run,['severity'] if extra else ['beam','lock','holdout','sibling']))
    metrics,boot=[pd.DataFrame([row for pair in out for row in pair[i]]) for i in range(2)]
    for row in boot.itertuples():
        sub=metrics[(metrics.split==row.split)&(metrics.dataset==row.dataset)&(metrics.condition==row.condition)]
        if row.order!='both':sub=sub[sub.order==int(row.order=='shifted')]
        u=sub.groupby('method').uar.mean()
        d=u.unit-u[row.method[8:]] if row.method.startswith('unit_vs_') else u[row.method]-u.equal
        np.testing.assert_allclose(row.delta,d,atol=1e-8)
    if extra:
        prev=pd.read_csv(R/'polarity_heads_metrics.csv')
        clean=prev[(prev.split=='sibling')&(prev.condition=='original')].set_index(['dataset','arch','seed','order','method'])
        metrics['gap']=metrics.join(clean.uar.rename('original'),on=clean.index.names).original-metrics.uar
        assert metrics.gap.notna().all()
    metrics.to_csv(R/f'{prefix}_metrics.csv',index=False)
    boot.to_csv(R/f'{prefix}_boot.csv',index=False)
    print(boot.query("condition in ['speech','0','10'] and order=='both' and method=='unit'").round(3).to_string(index=False))
