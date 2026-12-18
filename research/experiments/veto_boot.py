from veto_analysis import np,pd,R,pools,cases
def one(src):
    rows=[]
    refs=pd.read_csv(R/('sibling_effects.csv' if src=='sibling' else 'veto_effects.csv'))
    for ds,y,group,p,alts,enter,modes,beam in cases(src):
        names,idx=np.unique(group,return_inverse=True)
        n=len(names);rng=np.random.default_rng(114472)
        W=rng.multinomial(n,np.full(n,1/n),12000)[:,idx]
        U=rng.multinomial(6,np.ones(6)/6,12000)/6
        valid=(W[:,y==0].sum(1)>0)&(W[:,y==1].sum(1)>0)
        W=np.vstack([np.ones(len(y),int),W[valid]])
        U=np.vstack([np.ones(6)/6,U[valid]])
        K=np.rint(W.sum(1)/4).astype(int)
        den=np.stack([2*W[:,y==c].sum(1) for c in (0,1)],1)
        active=alts["veto"]
        def hit(a):return np.broadcast_to(((a>.5)==y).astype(float),p.shape)
        controls={k:alts[k] for k in ('equal','simple','first','mute_veto','reference','reference_veto','confidence','reverse')}
        D=np.stack([hit(active)-hit(v) for v in controls.values()],-1)
        result=np.zeros((len(W),p.shape[3],len(controls)))
        for i,j,o,h in np.ndindex(p.shape[:4]):
            order=np.argsort(abs(p[i,j,o,h]-.5),kind='stable')
            delta=D[i,j,o,h][order]
            pos=np.flatnonzero((delta!=0).any(1))
            if not len(pos):continue
            for start in range(0,len(W),512):
                sl=slice(start,start+512)
                w=W[sl][:,order]
                prior=w.cumsum(1)[:,pos]-w[:,pos]
                selected=np.minimum(w[:,pos],np.maximum(0,K[sl,None]-prior))
                result[sl,h]+=((selected/den[sl][:,y[order[pos]]])@delta[pos])*U[sl,j,None]*25
        for k,control in enumerate(controls):
            for h,metric in enumerate(modes):
                d=result[:,h,k]
                old=refs.query("split==@src and dataset==@ds and control==@control and condition==@metric")
                np.testing.assert_allclose(old.delta.iloc[0],d[0],atol=1e-9)
                lo,l,h,hi=np.percentile(d[1:],[.625,2.5,97.5,99.375])
                rows.append(dict(split=src,dataset=ds,control=control,condition=metric,delta=d[0],low=l,high=h,adjusted_low=lo,adjusted_high=hi,resamples=len(d)-1))
        print(src,ds)
    return rows
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        out=pd.DataFrame(sum(pool.map(one,pools),[]))
    out.to_csv(R/'veto_boot.csv',index=False)
    print(out.query("condition=='speech' and control=='equal'").round(3).to_string(index=False))
