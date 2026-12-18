from repair_analysis import R,np,pd,top,estimates
def main():
    z=np.load(R/'lock_predictions.npz')
    if not (R/'lock_original.npz').exists():
        old=np.load(R/'babble.npz')
        np.testing.assert_array_equal(old['sample_id'],z['ids'])
        assert old['condition'][0]=='original'
        np.savez_compressed(R/'lock_original.npz',p=old['p'][:,:,0,0,:,1],ids=z['ids'])
    anchor=np.load(R/'lock_original.npz')
    np.testing.assert_array_equal(anchor['ids'],z['ids'])
    rows=[];summary=[];diagnostic=[]
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds;y=z['label'][t];n=len(y)
        raw={k:z['p'][:,:,i][...,t] for i,k in enumerate(z['method'])}
        p=np.stack([raw['first'],raw['second']],axis=2)
        gate=top(-abs(p-.5),32)
        rng=np.random.default_rng(77163)
        random=top(rng.random(p.shape),32)
        assert (gate.sum(-1)==32).all() and n==128
        avg=lambda x:100*np.mean([x[...,y==c].mean(-1) for c in (0,1)],0)
        methods=[m for m in raw if m not in ['first','second','beam','reference','archived']]
        alt={m:np.where(gate,raw[m][:,:,None],p) for m in methods}
        alt.update(first_only=p,beam=np.broadcast_to(raw['beam'][:,:,None],p.shape),random=np.where(random,raw['agree'][:,:,None],p))
        baseline=(p>.5)==y
        clean=avg((anchor['p'][...,t]>.5)==y)
        report=estimates(y,z['source'][t])
        for m,x in alt.items():
            hit=(x>.5)==y
            u=avg(hit);fix=avg(hit&~baseline);harm=avg(~hit&baseline)
            np.testing.assert_allclose(u-avg(baseline),fix-harm,atol=1e-9)
            for ix in np.ndindex(u.shape):
                i,j,o=ix
                ok=hit[ix];pred=x[ix]>.5;c=np.maximum(x[ix],1-x[ix])
                ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],c),weights=ok-c)).sum()/n
                f1=np.mean([2*(ok&(y==l)).sum()/((pred==l).sum()+(y==l).sum()) for l in [0,1]])
                rows.append(dict(dataset=ds,method=m,arch=z['arch'][i],seed=z['seed'][j],order=o,uar=u[ix],macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ece,gap_from_archived_original=clean[i,j]-u[ix],fixed=fix[ix],broken=harm[ix],requests=0 if m=='first_only' else np.nan if m=='beam' else 32))
            if m in methods:
                loss=lambda a:abs(raw[a]-raw['reference'])
                diagnostic.append(dict(dataset=ds,method=m,before=avg(loss('observed')).mean(),after=avg(loss(m)).mean(),**report(loss('observed')-loss(m))))
        names=['observed','previous','simple','random_space','protect','first_only','length','strong','high','low','mute']
        groups,idx=np.unique(z['source'][t],return_inverse=True)
        ng=len(groups)
        W=rng.multinomial(ng,np.ones(ng)/ng,12000)[:,idx]
        U=rng.multinomial(6,np.ones(6)/6,12000)/6
        valid=(W[:,y==0].sum(1)>0)&(W[:,y==1].sum(1)>0)
        W=np.vstack([np.ones(n,int),W[valid]]);U=np.vstack([np.ones(6)/6,U[valid]])
        K=np.rint(W.sum(1)/4).astype(int);den=np.stack([2*W[:,y==l].sum(1) for l in [0,1]],1)
        result=np.zeros((len(W),len(names)))
        for i,j,o in np.ndindex(2,6,2):
            order=np.argsort(abs(p[i,j,o]-.5),kind='stable')
            def h(m):return ((raw[m][i,j]>.5)==y).astype(float) if m!='first_only' else baseline[i,j,o].astype(float)
            diff=np.stack([h('agree')-h(m) for m in names],1)[order]
            for start in range(0,len(W),512):
                sl=slice(start,start+512)
                w=W[sl][:,order]
                g=np.clip(K[sl,None]-w.cumsum(1)+w,0,w)
                assert np.all(g.sum(1)==K[sl])
                result[sl]+=((g/den[sl][:,y[order]])@diff)*U[sl,j,None]*25
        for k,m in enumerate(names):
            d=result[:,k]
            np.testing.assert_allclose(d[0],avg((alt['agree']>.5)==y).mean()-avg((alt[m]>.5)==y).mean(),atol=1e-9)
            lo,l,h,hi=np.percentile(d[1:],[.625,2.5,97.5,99.375])
            summary.append(dict(dataset=ds,control=m,delta=d[0],low=l,high=h,adjusted_low=lo,adjusted_high=hi,sources=ng,resamples=len(d)-1))
    for k,data in [('metrics',rows),('effects',summary),('diagnostic',diagnostic)]:
        pd.DataFrame(data).to_csv(R/f'lock_{k}.csv',index=False)
    print(pd.DataFrame(summary).query("control in ['observed','simple','first_only']").round(3).to_string(index=False))
    print(pd.DataFrame(diagnostic).query("method=='agree'").round(3).to_string(index=False))
if __name__=='__main__':main()
