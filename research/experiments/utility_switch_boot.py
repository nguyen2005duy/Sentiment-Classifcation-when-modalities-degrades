"""Exploratory source and seed uncertainty on noisy switch AUROC. A draw excludes undefined cells."""
from utility_fit import D,E,R,sources,features,moments,np,pd
def auc(score,y,W):
    idx=np.argsort(score)
    # Half credit on ties. Compute weighted negative ranks only at positive positions.
    s=score[idx]
    p=y[idx]
    lo=np.searchsorted(s,s[p],side='left')
    hi=np.searchsorted(s,s[p],side='right')
    total=[]
    for start in range(0,len(W),512):
        w=W[start:start+512][:,idx]
        wp=w[:,p]
        w[:,p]=0
        neg=np.column_stack([np.zeros(len(w)),w.cumsum(1)])
        num=(wp*(neg[:,lo]+neg[:,hi])).sum(1)*.5
        den=wp.sum(1)*neg[:,-1]
        total.append(np.divide(num,den,out=np.full_like(num,np.nan),where=den>0))
    return np.concatenate(total)
def run():
    donor=np.load(E/'paired_training/train.npz')
    x=donor['x'].astype(float)
    d=(x[:,1:]-x[:,0,None])/2
    ref=pd.read_csv(R/'utility_pilot_metrics.csv')
    rows=[]
    for src in sources:
        z=np.load(D/f'grad_{src}.npz')
        p=z['p'][:,:,[0,2],1:]
        event=(p>.5)!=(z['p'][:,:,1,None,1:]>.5)
        g=z['g'][:,:,:,1:].astype(float)
        s,i=moments(d,g,False)
        score={key:-features(p,val)[...,2] for key,val in [('interference',s),('isotropic',i)]}
        score['confidence']=-abs(p-.5)
        for ds in np.unique(z['dataset']):
            t=z['dataset']==ds
            groups,idx=np.unique(z['source'][t],return_inverse=True)
            n=len(groups)
            rng=np.random.default_rng(45823)
            W=np.vstack([np.ones(t.sum(),int),rng.multinomial(n,np.full(n,1/n),4000)[:,idx]])
            U=np.vstack([np.ones(6),rng.multinomial(6,np.ones(6)/6,4000)])
            vals={}
            for name,v in score.items():
                num=np.zeros(len(W));den=np.zeros(len(W))
                for ix in np.ndindex(p.shape[:-1]):
                    a=auc(v[ix][t],event[ix][t],W)
                    num+=U[:,ix[1]]*np.nan_to_num(a)
                    den+=U[:,ix[1]]*np.isfinite(a)
                assert den.min()>0
                vals[name]=num/den
                target=ref.query("split==@src and dataset==@ds and method==@name and condition!='original'").auc.mean()
                np.testing.assert_allclose(vals[name][0],target,atol=1e-9)
            for m,c in [('interference','confidence'),('isotropic','confidence'),('interference','isotropic')]:
                a=100*(vals[m]-vals[c])
                lo,l,h,hi=np.percentile(a[1:],[.625,2.5,97.5,99.375])
                rows.append(dict(split=src,dataset=ds,method=m,control=c,delta=a[0],low=l,high=h,adjusted_low=lo,adjusted_high=hi,draws=4000))
            print(src,ds)
    out=pd.DataFrame(rows)
    out.to_csv(R/'utility_switch_boot.csv',index=False)
    print(out.round(3).to_string(index=False))
if __name__=='__main__':run()
