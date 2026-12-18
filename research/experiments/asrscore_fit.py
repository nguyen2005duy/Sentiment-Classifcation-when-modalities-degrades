from repair_analysis import R,np,pd
from sklearn.linear_model import LogisticRegression
def fit(d,e):
    t=e!=0
    x=d[t];y=e[t]>0
    model=LogisticRegression(C=1,fit_intercept=False,tol=1e-10,max_iter=500).fit(np.r_[x,-x][:,None],np.r_[y,~y])
    assert model.n_iter_[0]<500
    return model.coef_[0,0]
def report(score,error,p,y,groups,names):
    # One pair per utterance, ties get half credit. Resample source and paired seed.
    rng=np.random.default_rng(93104)
    g,ix=np.unique(groups,return_inverse=True);n=len(g)
    W=rng.multinomial(n,np.ones(n)/n,12000)[:,ix].astype(float)
    U=rng.multinomial(6,np.ones(6)/6,12000)/6
    a=(p[:,:,0]>.5)==y;b=(p[:,:,2]>.5)==y
    metric={'words':np.broadcast_to(error[1]-error[0],a.shape),'sentiment':a.astype(int)-b}
    rows=[]
    for key,value in metric.items():
        for h,name in enumerate(names+['all']):
            mask=slice(None) if name=='all' else slice(h,h+1)
            q=value[:,:,mask]
            d=(score[0]-score[1])[mask]
            denominator=(q!=0).sum(2)
            numerator=(((q*d)>0)+0.5*((q!=0)&(d==0))).sum(2)
            total=lambda x:((W@x.mean(0).T)*U).sum(1)
            div=total(denominator);valid=div>0
            samples=100*total(numerator)[valid]/div[valid]
            lo,hi=np.percentile(samples,[2.5,97.5]) if len(samples) else [np.nan,np.nan]
            rows.append(dict(task=key,condition=name,clips=(denominator.sum((0,1))>0).sum(),mean_pairs=denominator.sum(-1).mean(),accuracy=100*numerator.sum()/max(1,denominator.sum()),low=lo,high=hi,valid=valid.sum()))
    return pd.DataFrame(rows)
if __name__=='__main__':
    t=np.load(R/'asrscore_utility.npz')
    d=t['score'][0]-t['score'][1];e=t['errors'][1]-t['errors'][0]
    slope=fit(d,e)
    np.savez(R/'asrscore_fit.npz',slope=slope,source=t['source'])
    r=report(t['score'],t['errors'],t['p'],t['label'],t['source'],['original','white','speech'])
    r.to_csv(R/'asrscore_training.csv',index=False)
    print('fitted coefficient',slope)
    print(r.round(3).to_string(index=False))
