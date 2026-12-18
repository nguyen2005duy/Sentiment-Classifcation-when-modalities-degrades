import sys
from veto_analysis import cases,pools,R,np,pd,top
def analyze(src):
    rows=[]
    for ds,y,group,p,raw,enter,modes,beam in cases(src):
        n=len(y);k=round(n/4)
        gate=top(-abs(p-.5),k)
        names,idx=np.unique(group,return_inverse=True)
        rng=np.random.default_rng(73305)
        ng=len(names)
        W=rng.multinomial(ng,np.full(ng,1/ng),12000)[:,idx]
        U=rng.multinomial(6,np.ones(6)/6,12000)/6
        valid=(W[:,y==0].sum(1)>0)&(W[:,y==1].sum(1)>0)
        W=np.vstack([np.ones(n),W[valid]])
        U=np.vstack([np.ones(6)/6,U[valid]])
        den=np.stack([2*W[:,y==c].sum(1) for c in [0,1]],1)
        baseline=raw['equal']>.5
        for key,out in [('simple','veto'),('reference','reference_veto'),('mute','mute_veto')]:
            avail=gate&((raw[key]>.5)!=baseline)
            accepted=gate&((raw[out]>.5)!=baseline)
            assert not (accepted&~avail).any()
            good=baseline!=y
            avg=lambda x:100*np.mean([x[...,y==c].mean() for c in (0,1)])
            for h,cond in enumerate(modes):
                if cond!='speech':continue
                gain=np.zeros(len(W));random=np.zeros(len(W))
                for i,j,o in np.ndindex(2,6,2):
                    ix=i,j,o,h
                    cols=np.flatnonzero(avail[ix])
                    if not len(cols):continue
                    w=W[:,cols]
                    mask=accepted[ix][cols]
                    rate=np.divide(w[:,mask].sum(1),w.sum(1),out=np.zeros(len(W)),where=w.sum(1)>0)
                    net=(w/den[:,y[cols]])*np.where(good[i,j,0,h,cols],1.,-1.)
                    gain+=25*U[:,j]*net[:,mask].sum(1)
                    random+=25*U[:,j]*rate*net.sum(1)
                a=avail[:,:,:,h];b=accepted[:,:,:,h];c=good[:,:,:,h]
                pos=avg(a&c);neg=avg(a&~c)
                keep_pos=avg(b&c);keep_neg=avg(b&~c)
                np.testing.assert_allclose(gain[0],keep_pos-keep_neg,atol=1e-8)
                d=gain-random
                lo,l,r,hi=np.percentile(d[1:],[.625,2.5,97.5,99.375])
                rows.append(dict(split=src,dataset=ds,action=key,condition=cond,opportunity=pos,risks=neg,fix=keep_pos,harm=keep_neg,
                    keep_fix=keep_pos/pos if pos else np.nan,keep_harm=keep_neg/neg if neg else np.nan,
                    available=a.sum(),accepted=b.sum(),net=gain[0],expected=random[0],advantage=d[0],low=l,high=r,adjusted_low=lo,adjusted_high=hi))
    return rows
if __name__=='__main__':
    prefix=sys.argv[1] if len(sys.argv)>1 else 'veto'
    df=pd.DataFrame(sum([analyze(src) for src in (pools if prefix=='veto' else ['sibling'])],[]))
    df.to_csv(R/f'{prefix}_match.csv',index=False)
    print(df.query("action=='simple'").round(3).to_string(index=False))
