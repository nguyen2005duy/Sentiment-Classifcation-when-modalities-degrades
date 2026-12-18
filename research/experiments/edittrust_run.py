from quota import R,np,pd,pools,cases,top,take,rankdata,expit,logit,ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
def fit():
    a=np.load(R/'edittrust_utility.npz')
    y=np.load(R/'edittrust_targets_utility.npz')
    np.testing.assert_array_equal(a['ids'],y['ids'])
    scale=StandardScaler().fit(a['x'])
    lr=LogisticRegression(C=1,tol=1e-9,max_iter=500).fit(scale.transform(a['x']),y['match'])
    assert lr.n_iter_.max()<500 and set(y['match'])=={0,1}
    np.savez(R/'edittrust_fit.npz',mean=scale.mean_,scale=scale.scale_,coef=lr.coef_[0],bias=lr.intercept_[0],prior=y['match'].mean(),source=a['source'])
    print('training prevalence',y['match'].mean(),lr.coef_)
def adjust(src):
    f=np.load(R/'edittrust_fit.npz');a=np.load(R/f'edittrust_{src}.npz')
    assert not set(f['source'])&set(a['source'])
    probs=expit(((a['x']-f['mean'])/f['scale'])@f['coef']+f['bias'])
    n=len(a['ids']);H=int(a['H']);idx=a['index']
    total=lambda q:np.bincount(idx,weights=q*a['w'],minlength=n*H).reshape(H,n)
    delta=total(probs-.5)
    shift=dict(trust=delta,reverse=-delta,remove=total(-.5),retain=total(.5),constant=total(f['prior']-.5))
    y=np.load(R/f'edittrust_targets_{src}.npz')
    np.testing.assert_array_equal(y['ids'],a['ids'])
    valid=y['match']>=0
    shift['reference']=total(np.where(valid,y['match']-.5,0.))
    return a['ids'],shift,probs,y['match'],idx
def run(src):
    rows=[];boot=[];diag=[]
    ids,shift,probs,target,idx=adjust(src)
    for ds,y,group,p,raw,_,modes,beam in cases(src):
        if src=="severity":modes=["0","10"]
        n=len(y);k=round(n/4);g=top(-abs(p-.5),k)
        b=np.where(g,raw['equal'],p)
        z=np.load(R/f'veto_{src}.npz')
        np.testing.assert_array_equal(z['ids'],ids)
        sel=z['dataset']==ds
        a=logit(raw['equal'])
        alt={m:np.broadcast_to(expit(a+d[:,sel]),p.shape) for m,d in shift.items() if m!='reference' or ds!='CMU-MOSI'}
        if beam is not None:alt['beam_fallback']=np.broadcast_to(beam[:,:,None],p.shape)
        for h,mode in enumerate(modes):
            take_idx=(idx//len(ids)==h)&sel[idx%len(ids)]&(target>=0)
            if not take_idx.any():continue
            v=target[take_idx];r=probs[take_idx]
            diag.append(dict(split=src,dataset=ds,condition=mode,terms=len(v),prevalence=v.mean(),estimate=r.mean(),auc=roc_auc_score(v,r),brier=np.mean((v-r)**2),nonzero=np.count_nonzero(shift['trust'][h,sel])))
        pred={m:np.where(g,x,p) for m,x in alt.items()}
        rnd=top(np.random.default_rng(8137).random(p.shape),k)
        pred.update(equal=b,first_only=p,random_mid=np.where(rnd,raw['equal'],p),random_trust=np.where(rnd,alt['trust'],p))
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
                for c in ['constant','remove','retain','reverse']:contrasts['trust_vs_'+c]=contrasts['trust']-contrasts[c]
                for m,values in contrasts.items():
                    l,b1,b2,r=np.percentile(values[1:],[.625,2.5,97.5,99.375])
                    boot.append(dict(split=src,dataset=ds,condition=condition,order=order,method=m,delta=values[0],low=b1,high=b2,adjusted_low=l,adjusted_high=r))
        print(src,ds,flush=True)
    return rows,boot,diag
if __name__=='__main__':
    fit()
    with ProcessPoolExecutor(4) as pool: out=list(pool.map(run,['beam','lock','holdout','sibling','severity','alignment_mosi']))
    metrics,boot,diag=[pd.DataFrame([row for pair in out for row in pair[i]]) for i in range(3)]
    for row in boot.itertuples():
        sub=metrics[(metrics.split==row.split)&(metrics.dataset==row.dataset)&(metrics.condition==row.condition)]
        if row.order!='both':sub=sub[sub.order==int(row.order=='shifted')]
        u=sub.groupby('method').uar.mean()
        d=u.trust-u[row.method[9:]] if row.method.startswith('trust_vs_') else u[row.method]-u.equal
        np.testing.assert_allclose(row.delta,d,atol=1e-8)
    ids=['dataset','arch','seed','order','method']
    clean=metrics[(metrics.split=='sibling')&(metrics.condition=='original')].set_index(ids).uar
    use=metrics.split=='severity'
    metrics.loc[use,'gap']=metrics[use].join(clean.rename('original'),on=ids).original-metrics[use].uar
    assert metrics[metrics.split!='lock'].gap.notna().all()
    for name,data in [('metrics',metrics),('boot',boot),('terms',diag)]:data.to_csv(R/f'edittrust_{name}.csv',index=False)
    print(boot.query("condition in ['speech','0','10'] and order=='both' and method=='trust'").round(3).to_string(index=False))
