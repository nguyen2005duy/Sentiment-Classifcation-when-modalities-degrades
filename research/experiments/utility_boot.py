from utility_analysis import scores,sources,R,pd,np
def bootstrap(src):
    rows=[]
    cond=pd.read_csv(R/'utility_conditional.csv')
    for ds,y,g,p,mix,S,beam in scores(src):
        groups,idx=np.unique(g,return_inverse=True)
        n=len(groups);rng=np.random.default_rng(71613)
        W=rng.multinomial(n,np.full(n,1/n),12000)[:,idx]
        U=rng.multinomial(6,np.ones(6)/6,12000)/6
        valid=(W[:,y==0].sum(1)>0)&(W[:,y==1].sum(1)>0)
        W=np.vstack([np.ones(len(y),int),W[valid]])
        U=np.vstack([np.ones(6)/6,U[valid]])
        N=W.sum(1);K=np.rint(N/4).astype(int)
        D=(((mix>.5)==y).astype(float)[:,:,None]-((p>.5)==y))
        values={}
        for name in ['utility','confidence','isotropic','crossing']:
            result=np.zeros((len(W),p.shape[3]))
            for ix in np.ndindex(p.shape[:-1]):
                i,j,o,h=ix
                order=np.argsort(-S[name][ix],kind='stable')
                change=D[ix][order]
                mask=change!=0
                if not mask.any():continue
                pos=np.flatnonzero(mask)
                # Positions needed only for clips whose binary decision changes.
                den=np.stack([2*W[:,y==c].sum(1) for c in (0,1)],1)[:,y[order[pos]]]
                for start in range(0,len(W),512):
                    sl=slice(start,start+512)
                    w=W[sl][:,order]
                    before=w.cumsum(1)[:,pos]-w[:,pos]
                    selected=np.minimum(w[:,pos],np.maximum(0,K[sl,None]-before))
                    result[sl,h]+=((selected/den[sl])@change[pos])*U[sl,j]*25
            values[name]=result
        values['never']=np.zeros_like(result)
        for control in list(values)[1:]:
            arr=values['utility']-values[control]
            for metric,d in [('joint',arr[:,1:].mean(1)),('original',arr[:,0])]:
                old=cond.query('split==@src and dataset==@ds and control==@control and metric==@metric')
                np.testing.assert_allclose(old.delta.iloc[0],d[0],atol=1e-9)
                lo,l,h,hi=np.percentile(d[1:],[.625,2.5,97.5,99.375])
                rows.append(dict(split=src,dataset=ds,control=control,metric=metric,delta=d[0],low=l,high=h,adjusted_low=lo,adjusted_high=hi,resamples=len(d)-1))
        print(src,ds)
    return rows
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        out=pd.DataFrame(sum(pool.map(bootstrap,sources),[]))
    out.to_csv(R/'utility_boot.csv',index=False)
    print(out.query("metric=='joint' and control=='confidence'").round(3).to_string(index=False))
