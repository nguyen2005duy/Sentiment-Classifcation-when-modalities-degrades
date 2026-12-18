from repair_analysis import R,sources,np,pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from pathlib import Path
E=R.parents[1]/'experiments'
D=E/'utility_speech'
def moments(d,g,exclude):
    flat=d.reshape(-1,256)
    gram=flat.T@flat
    total=((g@gram)*g).sum(-1)
    energy=np.trace(gram)
    n=len(flat)
    if exclude:
        total-=np.square(np.einsum('...ni,nhi->...nh',g,d)).sum(-1)
        energy-=(d*d).sum((1,2))
        n-=d.shape[1]
    assert total.min()>-1e-6
    return np.sqrt(total.clip(0)/n),np.linalg.norm(g,axis=-1)*np.sqrt(energy/(256*n))
def features(p,s):
    m=abs(np.log(p)-np.log1p(-p))
    ratio=m/(s+1e-7)
    return np.stack([m,np.log(s+1e-7),np.log1p(ratio)],-1)
def fit(x,y,w):
    scale=StandardScaler().fit(x)
    lr=LogisticRegression(C=1,max_iter=2000).fit(scale.transform(x),y,sample_weight=w)
    np.testing.assert_array_equal(lr.classes_,[-1,0,1])
    assert lr.n_iter_.max()<2000
    return scale,lr
def predict(model,X):
    sc,lr=model
    pr=lr.predict_proba(sc.transform(X.reshape(-1,3)))
    return (pr[:,2]-pr[:,0]).reshape(X.shape[:-1])
def main():
    tx=np.load(D/'projected.npz')
    d=(tx['t'][:,:,1].astype(float)-tx['t'][:,:,0])/2
    models={};summary=[];saved={}
    for src in ['utility']+sources:
        z=np.load(D/f'grad_{src}.npz')
        p=z['p'][:,:,[0,2]]
        mix=z['p'][:,:,1]
        assert np.all((p>0)&(p<1))
        train=src=='utility'
        proj,iso=moments(d,z['g'].astype(float),train)
        X=features(p,proj);I=features(p,iso)
        if train:
            for key in ['source','ids','label']:np.testing.assert_array_equal(z[key],tx[key])
            y=z['label']
            outcome=(((mix>.5)==y).astype(int)[:,:,None]-((p>.5)==y))
            weights=len(y)/(2*np.bincount(y)[y])
            w=np.broadcast_to(weights,p.shape).flatten()/np.prod(p.shape[:-1])
            np.testing.assert_allclose(w.sum(),len(y))
            print('training outcome counts',np.unique(outcome,return_counts=True))
            for name,F in [('utility',X),('isotropic',I)]:
                sc,lr=models[name]=fit(F.reshape(-1,3),outcome.flatten(),w)
                for key,value in zip(['mean','scale','coef','bias'],[sc.mean_,sc.scale_,lr.coef_,lr.intercept_]):saved[name+'_'+key]=value
            np.savez_compressed(R/'utility_fit.npz',**saved,ids=z['ids'],source=z['source'],label=y,projected=X,isotropic=I,p=p,mix=mix,delta=d)
            continue
        assert set(tx['source']).isdisjoint(z['source'])
        rng=np.random.default_rng(67272)
        scores=dict(utility=predict(models['utility'],X),isotropic=predict(models['isotropic'],I),crossing=-X[...,2],gradient=I[...,1],
                    confidence=-abs(p-.5),random=rng.random(p.shape))
        assert all(np.isfinite(f).all() for f in scores.values())
        np.savez_compressed(R/f'utility_scores_{src}.npz',**scores,p=p,mix=mix,projected=X,isotropic_features=I,
             **{key:z[key] for key in ['ids','source','dataset','label']})
        for ds in np.unique(z['dataset']):
            t=z['dataset']==ds
            for h in range(p.shape[-2]):
                for k,s in scores.items():
                    vals=[]
                    for i,j,o in np.ndindex(2,6,2):
                        switch=(p[i,j,o,h,t]>.5)!=(mix[i,j,h,t]>.5)
                        if switch.any() and (~switch).any():vals.append(roc_auc_score(switch,s[i,j,o,h,t]))
                    summary.append(dict(split=src,dataset=ds,condition=['original','white','speech'][h],method=k,auc=np.mean(vals) if vals else np.nan,runs=len(vals)))
    pd.DataFrame(summary).to_csv(R/'utility_switch.csv',index=False)
if __name__=='__main__':main()
