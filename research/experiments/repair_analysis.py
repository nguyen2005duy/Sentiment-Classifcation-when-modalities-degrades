from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
sources=['beam','holdout','alignment_mosi']
def load(src):
    z=np.load(R/f'{src}.npz')
    xs=[]
    for arch in z['arch']:
        for s in z['seed']:
            with np.load(R/'repair_runs'/f'{src}_{arch}_{s}.npz') as f:
                np.testing.assert_array_equal(f['ids'],z['ids'])
                assert str(f['arch'])==arch and int(f['seed'])==s
                xs.append(f['p'])
    return z,np.array(xs).reshape(2,6,*xs[0].shape)
def estimates(y,g):
    groups,idx=np.unique(g,return_inverse=True);n=len(groups)
    r=np.random.default_rng(99146)
    w=r.multinomial(n,np.full(n,1/n),12000).astype(float)[:,idx]
    u=r.multinomial(6,np.ones(6)/6,12000)/6
    valid=(w[:,y==0].sum(1)>0)&(w[:,y==1].sum(1)>0)
    w=w[valid];u=u[valid]
    for c in [0,1]:w[:,y==c]/=2*w[:,y==c].sum(1,keepdims=True)
    def report(x):
        p=100*np.mean([x[...,y==c].mean(-1) for c in [0,1]],0)
        vals=100*((w@x.mean(0).T)*u).sum(1)
        a,b,c,d=np.percentile(vals,[.625,2.5,97.5,99.375])
        return dict(delta=p.mean(),low=b,high=c,adjusted_low=a,adjusted_high=d,positive_seeds=(p.mean(0)>0).sum(),tmc=p[0].mean(),softmax=p[1].mean())
    return report
def scores(X):
    logit=lambda x:np.log(np.maximum(x,1e-8))-np.log(np.maximum(1-x,1e-8))
    p,r,m,s=[logit(X[:,:,i]) for i in range(4)]
    side=np.where(p>0,1,-1)
    return dict(repair=-side*r,confidence=-abs(p),movement=abs(r-p),mismatch=-side*m,shrink=-side*s,
                random=np.random.default_rng(67272).random(p.shape))
def top(x,k):
    return np.argsort(np.argsort(-x,axis=-1,kind='stable'),axis=-1)<k
def run(title='repair',ranker=scores,primary='repair',transform=None):
    metrics=[];effects=[];utilities=[]
    for src in sources:
        z,x=load(src)
        H=x.shape[-2]
        sets=z['dataset'] if src!='alignment_mosi' else np.full(len(z['ids']),'CMU-MOSI')
        for ds in np.unique(sets):
            take=sets==ds
            X=x[...,take];y=z['label'][take]
            report=estimates(y,z['source'][take])
            base=X[:,:,0];q=z['p'][:,:,1,-H:,:,1][...,take]
            k=round(len(y)/4)
            ranks=ranker(X)
            gates={m:top(s,k) for m,s in ranks.items()}
            assert all((g.sum(-1)==k).all() for g in gates.values())
            gates['never']=np.zeros_like(base,bool);gates['always']=np.ones_like(base,bool)
            hit=((base>.5)==y);alt=((q>.5)==y)
            useful=~hit&alt;harmful=hit&~alt
            # The upper bound is class balanced. Select rare-class fixes first.
            weight=1/np.bincount(y)[y]
            gates['oracle']=top(useful*weight-harmful*weight,k)
            preds={m:np.where(g,q,base) for m,g in gates.items()}
            preds['reconstructed']=X[:,:,1]
            if 'beam_embed' in z['method']:
                preds['beam']=z['p'][:,:,list(z['method']).index('beam_embed'),:,:,1][...,take]
            if transform is not None:preds,gates=transform(src,z,take,base,q,gates["confidence"],y)
            avg=lambda a:100*np.mean([a[...,y==c].mean(-1) for c in [0,1]],0)
            values={}
            for m,p in preds.items():
                h=(p>.5)==y
                uar=avg(h)
                fixes=avg(h&~hit);breaks=avg(~h&hit)
                np.testing.assert_allclose(uar-avg(hit),fixes-breaks,atol=1e-6)
                values[m]=h.astype(float)
                key=dict(split=src,dataset=ds,method=m)
                fh=fixes[:,:,1:].mean();bh=breaks[:,:,1:].mean()
                utilities.append(dict(**key,original=uar[:,:,0].mean(),joint=uar[:,:,1:].mean(),fixed=fh,broken=bh,net=fh-bh,
                                     opportunity=avg(useful)[:,:,1:].mean(),capture=100*fh/avg(useful)[:,:,1:].mean() if m in gates and transform is None else np.nan))
                for i,j,l in np.ndindex(p.shape[:3]):
                    conf=np.maximum(p[i,j,l],1-p[i,j,l]);ok=h[i,j,l];pred=p[i,j,l]>.5
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/len(y)
                    f1=np.mean([2*(ok&(y==c)).sum()/((pred==c).sum()+(y==c).sum()) for c in [0,1]])
                    metrics.append(dict(**key,arch=z['arch'][i],seed=z['seed'][j],condition=['original','white','speech'][l],
                        uar=uar[i,j,l],acc2=100*ok.mean(),macro_f1=100*f1,ece=100*ece,gap=uar[i,j,0]-uar[i,j,l],
                        fixed=fixes[i,j,l],broken=breaks[i,j,l],requests=int(gates[m][i,j,l].sum()) if m in gates else 0))
            for m in preds:
                for c in (['never'] if m!=primary else [control for control in preds if control!=primary]):
                    d=values[m]-values[c]
                    for metric,v in [('joint',d[:,:,1:].mean(2)),('original',d[:,:,0])]:
                        effects.append(dict(split=src,dataset=ds,method=m,control=c,metric=metric,**report(v)))
    for name,data in [('metrics',metrics),('effects',effects),('utility',utilities)]:pd.DataFrame(data).to_csv(R/f'{title}_{name}.csv',index=False)
    df=pd.DataFrame(effects)
    print(df[(df.method==primary)&(df.metric=='joint')&df.control.isin(['confidence','never','random','equal','word_oracle'])].round(2).to_string(index=False))
if __name__=='__main__':run()
