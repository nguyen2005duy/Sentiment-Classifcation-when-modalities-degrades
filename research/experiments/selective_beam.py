from quota import R,np,pd,pools,cases,top,take,rankdata,expit,logit,ProcessPoolExecutor
data=dict(np.load(R/'length_counts.npz'))
cut=np.median(data['utility'])
def run(src):
    rows=[];boot=[]
    for ds,y,group,p,raw,_,modes,beam in cases(src):
        if beam is None:continue
        n=len(y);k=round(n/4);g=top(-abs(p-.5),k)
        b=np.where(g,raw['equal'],p)
        alt=dict(replace=np.broadcast_to(beam[:,:,None],p.shape),blend=expit((logit(p)+logit(beam[:,:,None]))/2))
        z=np.load(R/f'veto_{src}.npz')
        np.testing.assert_array_equal(z['ids'],data[src+'_ids'])
        short=data[src][...,z['dataset']==ds]<=cut
        assert short.shape==p.shape[2:]
        alt['short_beam']=np.broadcast_to(np.where(short,beam[:,:,None],raw['equal']),p.shape)
        alt['long_beam']=np.broadcast_to(np.where(~short,beam[:,:,None],raw['equal']),p.shape)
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
                rows.append(dict(split=src,dataset=ds,n=n,condition=modes[h],method=m,arch=['TMC','Softmax'][i],seed=42+j,order=o,uar=u[ix],negative=rec[0][ix],positive=rec[1][ix],macro_f1=100*f1,acc2=100*ok[ix].mean(),ece=100*ece,auc=auc[ix],gap=u[i,j,o,0]-u[ix] if src!='lock' else np.nan,fix=(ok[ix]&~old[ix]).sum(),harm=(~ok[ix]&old[ix]).sum(),requests=0 if m=='first_only' else np.nan if m=='beam' else k))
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
                contrasts['short_vs_replace']=contrasts['short_beam']-contrasts['replace']
                contrasts['short_vs_random_mix']=contrasts['short_beam']-.5*contrasts['replace']
                for m,values in contrasts.items():
                    l,b1,b2,r=np.percentile(values[1:],[.625,2.5,97.5,99.375])
                    boot.append(dict(split=src,dataset=ds,condition=condition,order=order,method=m,delta=values[0],low=b1,high=b2,adjusted_low=l,adjusted_high=r))
        print(src,ds,flush=True)
    return rows,boot
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool: out=list(pool.map(run,pools+['sibling']))
    metrics,boot=[pd.DataFrame([row for pair in out for row in pair[i]]) for i in range(2)]
    for row in boot.itertuples():
        sub=metrics[(metrics.split==row.split)&(metrics.dataset==row.dataset)&(metrics.condition==row.condition)]
        if row.order!='both':sub=sub[sub.order==int(row.order=='shifted')]
        u=sub.groupby('method').uar.mean()
        np.testing.assert_allclose(u.short_beam+u.long_beam,u['replace']+u.equal,atol=1e-8)
        d=u.short_beam-u['replace'] if row.method=='short_vs_replace' else u.short_beam-.5*(u.equal+u['replace']) if row.method=='short_vs_random_mix' else u[row.method]-u.equal
        np.testing.assert_allclose(row.delta,d,atol=1e-8)
    metrics.to_csv(R/'selective_beam_metrics.csv',index=False)
    boot.to_csv(R/'selective_beam_boot.csv',index=False)
    print("cut",cut)
    print(boot.query("condition=='speech' and order=='both' and method in ['short_beam','short_vs_replace']").round(3).to_string(index=False))
