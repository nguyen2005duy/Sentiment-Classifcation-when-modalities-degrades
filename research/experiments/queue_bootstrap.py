"""Rebuild each 25% queue in every source bootstrap sample. Ties retain original row order."""
from repair_analysis import R,sources,np,pd
df=pd.read_csv(R/'mechanism_components.csv')
rows=[]
for src in sources:
    z=np.load(R/f'{src}.npz')
    H=2 if src=='alignment_mosi' else 3
    sets=z['dataset'] if H==3 else np.full(len(z['ids']),'CMU-MOSI')
    raw=z['p'][:,:,:3,-H:,:,1].astype(float)
    for ds in np.unique(sets):
        t=sets==ds;y=z['label'][t]
        group,idx=np.unique(z['source'][t],return_inverse=True)
        n=len(group);rng=np.random.default_rng(71613)
        W=rng.multinomial(n,np.full(n,1/n),12000)[:,idx]
        U=rng.multinomial(6,np.ones(6)/6,12000)/6
        valid=(W[:,y==0].sum(1)>0)&(W[:,y==1].sum(1)>0)
        W=np.vstack([np.ones(len(y),int),W[valid]])
        U=np.vstack([np.ones(6)/6,U[valid]])
        N=W.sum(1);K=np.rint(N/4).astype(int)
        a,m,b=[raw[:,:,i,1:][...,t] for i in range(3)]
        A,M,B=[((x>.5)==y).astype(float) for x in [a,m,b]]
        values=np.zeros((len(W),2))
        for i,j,h in np.ndindex(a.shape[:-1]):
            ix=i,j,h
            for p,base,other in [(a,A,B),(b,B,A)]:
                order=np.argsort(abs(p[ix]-.5),kind='stable')
                D=np.stack([(M[ix]-base[ix])*.5,(other[ix]-base[ix])*.25])[:,order].T
                c=y[order]
                for l in range(0,len(W),512):
                    sl=slice(l,l+512)
                    w=W[sl][:,order]
                    selected=np.minimum(w,np.maximum(0,K[sl,None]-w.cumsum(1)+w))
                    assert np.all(selected.sum(1)==K[sl])
                    denom=np.stack([2*w[:,c==r].sum(1) for r in (0,1)],1)[:,c]
                    part=(selected/denom)@D
                    part[:,0]-=K[sl]/N[sl]*((w/denom)@D[:,0])
                    values[sl]+=part*U[sl,j,None]*100/(2*(H-1))
        for name,d in [('total',values[:,0]),('side',values[:,1]),('mix',values[:,0]-values[:,1])]:
            old=df.query("split==@src and dataset==@ds and metric=='joint' and component==@name")
            np.testing.assert_allclose(d[0],old.delta.iloc[0],atol=1e-9)
            lo,l,h,hi=np.percentile(d[1:],[.625,2.5,97.5,99.375])
            rows.append(dict(split=src,dataset=ds,component=name,delta=d[0],low=l,high=h,adjusted_low=lo,adjusted_high=hi,resamples=len(d)-1))
        print(src,ds,flush=True)
out=pd.DataFrame(rows)
out.to_csv(R/'queue_bootstrap.csv',index=False)
print(out.round(3).to_string(index=False))
