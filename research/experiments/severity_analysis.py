from quota import R,np,pd,top,take,ProcessPoolExecutor
import sys
def load(src):
    z=dict(np.load(R/f'veto_{src}.npz'))
    s=np.load(R/f'severity_score_{src}.npz')
    np.testing.assert_array_equal(z['ids'],s['ids'])
    z['score']=s['score']
    return z
def batches(src):
    z=load('sibling' if src=='archived' else src)
    modes=['5'] if src=='lock' else ['original','white','5']
    if src=='archived':modes=['original','5']
    if src=='sibling':
        new=load('severity')
        for key in ['ids','dataset','source','label']:np.testing.assert_array_equal(z[key],new[key])
        for key in ['p','beam','score']:z[key]=np.concatenate([z[key],new[key]],-2)[...,[0,3,1,2],:]
        modes=['original','10','5','0']
    for ds in np.unique(z['dataset']):
        ix=z['dataset']==ds
        p=z['p'][:,:,0][...,ix]
        yield ds,modes,z['label'][ix].astype(np.int32),z['source'][ix],p[:,:,[0,2]],p[:,:,1,None],z['beam'][:,:,None,...,ix],z['score'][:,ix]
def boot(y,group,p,mid,beam,score,modes):
    groups,idx=np.unique(group,return_inverse=True)
    rng=np.random.default_rng(920451)
    L=len(groups)
    W=np.vstack([np.ones(len(y)),rng.multinomial(L,np.ones(L)/L,12000)[:,idx]]).astype(np.int32)
    U=np.vstack([np.ones(6),rng.multinomial(6,np.ones(6)/6,12000)])/6
    N=W.sum(1);K=np.rint(N/4).astype(np.int32);P=W@y
    assert ((P>0)&(P<N)).all()
    vals={}
    for h,mode in enumerate(modes):
        for fixed in ([False,True] if '0' in modes and mode in ('0','10') else [False]):
            B=np.zeros((2,len(W),4))
            for i,j,o in np.ndindex(2,6,2):
                q=np.argsort(abs(p[i,j,o,0 if fixed else h]-.5),kind='stable')
                d=(beam[i,j,0,h,q]>.5).astype(np.int32)-(mid[i,j,0,h,q]>.5)
                g=(score[h,q]>1).astype(np.int32)
                mat=np.column_stack([d*y[q],-d*(1-y[q]),d*y[q]*g,-d*(1-y[q])*g,g]).astype(np.int32)
                for start in range(0,len(W),512):
                    sl=slice(start,start+512)
                    a=take(W[sl][:,q],K[sl])@mat
                    allbeam=a[:,0]/P[sl]+a[:,1]/(N-P)[sl]
                    policy=a[:,2]/P[sl]+a[:,3]/(N-P)[sl]
                    B[o,sl]+=np.column_stack([allbeam,policy,policy-allbeam,policy-allbeam*a[:,4]/K[sl]])*25*U[sl,j,None]
            vals[mode,fixed]=B
    if '0' in modes:
        for fixed in [True,False]:vals['0_minus_10',fixed]=vals['0',fixed]-vals['10',fixed]
    for (mode,fixed),B in vals.items():
        for order,arr in [('both',B.mean(0)),('first',B[0]),('shifted',B[1])]:
            for name,v in zip(['beam_minus_mid','route_minus_mid','route_minus_beam','route_minus_mix'],arr.T):
                lo,a,b,hi=np.percentile(v[1:],[1.25,2.5,97.5,98.75])
                yield dict(condition=mode,fixed=fixed,order=order,contrast=name,delta=v[0],low=a,high=b,adjusted_low=lo,adjusted_high=hi)
def run(src):
    rows=[];effects=[];details=[]
    for ds,modes,y,group,p,mid,beam,score in batches(src):
        key=dict(split=src,dataset=ds)
        n=len(y);k=round(n/4)
        assert p.shape==(2,6,2,len(modes),n) and beam.shape==mid.shape
        gate=top(-abs(p-.5),k)
        rng=np.random.default_rng(293712)
        rand=top(rng.random(p.shape),k)
        route=score>1
        apply=lambda x:np.where(gate,x,p)
        pred=dict(first=p,mid=apply(mid),beam=apply(beam),route=apply(np.where(route,beam,mid)),reverse=apply(np.where(route,mid,beam)),probability=apply(p.mean(2,keepdims=True)),random_mid=np.where(rand,mid,p),random_beam=np.where(rand,beam,p),full_beam=np.broadcast_to(beam,p.shape))
        if src=='sibling':
            for name,x in [('fixed_mid',mid),('fixed_beam',beam),('fixed_route',np.where(route,beam,mid))]:
                pred[name]=np.where(gate[:,:,:,:1],x,p)
        old=(pred['mid']>.5)==y
        for name,x in pred.items():
            pos=x>.5;hit=pos==y
            rec=np.array([100*hit[...,y==c].mean(-1) for c in (0,1)])
            u=rec.mean(0)
            for ix in np.ndindex(u.shape):
                i,j,o,h=ix
                ok=hit[ix];c=np.maximum(x[ix],1-x[ix])
                ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],c),weights=ok-c)).sum()/n
                f1=np.mean([2*(ok&(y==v)).sum()/((pos[ix]==v).sum()+(y==v).sum()) for v in (0,1)])
                g=gate[i,j,o,0 if name.startswith('fixed') else h]
                rows.append(dict(**key,n=n,condition=modes[h],arch=['TMC','Softmax'][i],seed=42+j,order=o,method=name,uar=u[ix],acc2=100*ok.mean(),macro_f1=100*f1,ece=100*ece,negative=rec[0][ix],positive=rec[1][ix],gap=u[i,j,o,0]-u[ix] if src!='lock' else np.nan,requests=0 if name=='first' else np.nan if name=='full_beam' else k,beam_share=route[h,g].mean() if name in ('route','fixed_route') else np.nan,fix=(ok&~old[ix]).sum(),harm=(old[ix]&~ok).sum()))
        for h,mode in enumerate(modes):
            details.append(dict(**key,condition=mode,score=score[h].mean(),above=(score[h]>1).mean(),alignment_disagree=((p[:,:,0,h]>.5)!=(p[:,:,1,h]>.5)).mean(),decoder_disagree=((mid[:,:,:,h]>.5)!=(beam[:,:,:,h]>.5)).mean(),same_queue=(gate[:,:,:,0]&gate[:,:,:,h]).sum(-1).mean()/k if src!='lock' else np.nan))
        effects.extend(dict(**key,**r) for r in boot(y,group,p,mid,beam,score,modes))
        print(src,ds,flush=True)
    return rows,effects,details
if __name__=='__main__':
    prefix=sys.argv[1] if len(sys.argv)>1 else 'severity'
    with ProcessPoolExecutor(3) as pool:out=list(pool.map(run,['archived','beam','holdout','lock'] if prefix=='prior' else ['sibling']))
    for j,name in enumerate(['metrics','boot','signals']):
        df=pd.DataFrame([r for a in out for r in a[j]])
        if prefix=='severity' and (R/f'severity_prior_{name}.csv').exists():
            prior=pd.read_csv(R/f'severity_prior_{name}.csv',dtype={'condition':str})
            df=pd.concat([df,prior[prior.split!='archived']],ignore_index=True)
        df.to_csv(R/(f'severity_decode_{name}.csv' if prefix=='severity' else f'severity_prior_{name}.csv'),index=False)
        if j==1:print(df.query("condition=='0_minus_10' and order=='both'").round(3).to_string(index=False))
