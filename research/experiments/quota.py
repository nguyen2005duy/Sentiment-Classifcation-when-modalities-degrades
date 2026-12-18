from veto_analysis import R,pools,cases,top,np,pd
from scipy.special import expit,logit
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor
def redistribute(g,b,a,k):
    idx=np.argsort(np.where(g,-a,np.inf),kind='stable')[...,:k]
    scores=-np.sort(np.where(g,-b,np.inf))[...,:k]
    x=b.copy()
    np.put_along_axis(x,idx,scores,-1)
    assert np.array_equal(x[~g],b[~g]) and np.array_equal(np.sort(x),np.sort(b))
    return x
def take(w,k):
    return np.minimum(w,np.maximum(0,k[:,None]-w.cumsum(1,dtype=np.int32)+w))
def bootstrap(y,group,p,raw,h):
    rng=np.random.default_rng(4932)
    groups,ix=np.unique(group,return_inverse=True)
    n=len(groups)
    W=np.vstack([np.ones(len(y)),rng.multinomial(n,np.ones(n)/n,12000)[:,ix]]).astype(np.int32)
    U=np.vstack([np.ones(6),rng.multinomial(6,np.ones(6)/6,12000)])/6
    N=W.sum(1); K=np.rint(N/4).astype(np.int32)
    P=W@y.astype(int)
    assert ((P>0)&(P<N)).all()
    vals={m:np.zeros(len(W)) for m in ['veto','simple','mute','bend','logmean','probmean','first_only','prob_bend','rank_bend']}
    for i,j,o in np.ndindex(2,6,2):
        q=np.argsort(abs(p[i,j,o,h]-.5),kind='stable')
        inv=np.argsort(q)
        old=(raw['equal'][i,j,0,h]>.5).astype(np.int32)
        ranks={m:np.argsort(-raw[m][i,j,0,h],kind='stable') for m in ['veto','simple','mute','rank_bend']}
        changes={}
        for m in vals.keys()-ranks.keys():
            candidate=p[i,j,o,h] if m=='first_only' else raw[m][i,j,0,h]
            d=(candidate>.5).astype(np.int32)-old
            changes[m]=np.stack([d*y,-d*(1-y)],1)
        for start in range(0,len(W),512):
            s=slice(start,start+512)
            w=take(W[s][:,q],K[s])[:,inv]
            M=w@old
            tp=w@(old*y)
            for m,d in changes.items():
                good=w@d
                vals[m][s]+=(good[:,0]/P[s]+good[:,1]/(N[s]-P[s]))*50*U[s,j]/4
            for m,r in ranks.items():
                diff=take(w[:,r],M)@y[r]-tp
                vals[m][s]+=diff*U[s,j]/4
    for m,v in vals.items():
        if m in ranks:v*=50*(1/P+1/(N-P))
        a,b,c,d=np.percentile(v[1:],[.625,2.5,97.5,99.375])
        yield dict(method=m,delta=v[0],low=b,high=c,adjusted_low=a,adjusted_high=d)
def run(src):
    rows=[];boot=[]
    z=np.load(R/f'veto_{src}.npz')
    a=np.load(R/f'veto_scalar_{src}.npz')
    f=np.load(R/'veto_scalar_fit.npz')
    assert set(z['source']).isdisjoint(f['source']) and np.array_equal(a['ids'],z['ids'])
    for ds,y,group,p,raw,_,modes,beam in cases(src):
        y=y.astype(np.int32)
        n=len(y);k=round(n/4);g=top(-abs(p-.5),k)
        b=np.where(g,raw['equal'],p)
        rng=np.random.default_rng(8436)
        random=rng.random(p.shape)
        raw['shuffle']=random
        raw['scalar']=expit(logit(raw['equal'])-f['alpha'][:,:,None,None,None]*a['coef'][:,z['dataset']==ds])
        raw['conservative']=np.where(p.min(2,keepdims=True)>.5,p.min(2,keepdims=True),np.minimum(.5,p.max(2,keepdims=True)))
        pred={m:redistribute(g,b,raw[m],k) for m in ['veto','simple','mute','scalar','first','probability','reference','shuffle','conservative']}
        center=logit(raw['equal'])
        end=logit(p).mean(2,keepdims=True)
        raw.update(bend=expit(2*center-end),logmean=expit(end),probmean=raw['probability'],
                   prob_bend=np.clip(2*raw['equal']-raw['probability'],0,1))
        raw['rank_bend']=raw['bend']
        pred['rank_bend']=redistribute(g,b,raw['bend'],k)
        for m in ['bend','logmean','probmean','prob_bend']:pred[m]=np.where(g,raw[m],p)
        pred['equal']=b
        pred['first_only']=p
        pred['free_veto']=np.where(g,raw['veto'],p)
        pred['random_queue']=np.where(top(random,k),raw['equal'],p)
        if beam is not None:pred['beam']=np.broadcast_to(beam[:,:,None],p.shape)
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
        if 'speech' in modes:
            for row in bootstrap(y,group,p,raw,modes.index('speech')):
                boot.append(dict(split=src,dataset=ds,**row))
        print(src,ds,'done',flush=True)
    return rows,boot
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool: out=list(pool.map(run,pools+['sibling']))
    for i,name in enumerate(['metrics','boot']):
        df=pd.DataFrame([row for pair in out for row in pair[i]])
        df.to_csv(R/f'quota_{name}.csv',index=False)
    print(df.round(3).to_string(index=False))
