from utility_fit import D,E,R,sources,features,moments,np,pd,roc_auc_score
from repair_analysis import top,estimates
donor=np.load(E/'paired_training/train.npz')
assert set(donor['ids'])<=set(np.load(R/'submission_benchmark.npz')['fit_ids'])
x=donor['x'].astype(float)
d=(x[:,1:]-x[:,0,None])/2
rot=np.linalg.qr(np.random.default_rng(331735).standard_normal((256,256)))[0]
rows=[];effects=[]
for src in sources:
    z=np.load(D/f'grad_{src}.npz')
    p=z['p'][:,:,[0,2]]
    g=z['g'].astype(float)
    s,i=moments(d,g,False)
    r,_=moments(d@rot,g,False)
    score={key:-features(p,val)[...,2] for key,val in [('interference',s),('rotation',r),('isotropic',i)]}
    score['confidence']=-abs(p-.5)
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds
        y=z['label'][t]
        mixer=z['p'][:,:,1][...,t]
        original=p[...,t]
        base=(original>.5)==y
        flip=(mixer[:,:,None]>.5)!=(original>.5)
        report=estimates(y,z['source'][t])
        values={}
        for k,raw in score.items():
            signal=raw[...,t]
            gate=top(signal,round(len(y)/4))
            a=np.where(gate,mixer[:,:,None],original)
            hit=(a>.5)==y
            values[k]=hit.astype(float)
            avg=lambda a:100*np.mean([a[...,y==c].mean(-1) for c in [0,1]],0)
            u=avg(hit);fix=avg(hit&~base);harm=avg(base&~hit)
            for ix in np.ndindex(u.shape):
                ai,j,o,h=ix
                ok=hit[ix];conf=np.maximum(a[ix],1-a[ix]);pred=a[ix]>.5
                ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/len(y)
                f1=np.mean([2*(ok&(y==c)).sum()/((pred==c).sum()+(y==c).sum()) for c in [0,1]])
                rows.append(dict(split=src,dataset=ds,method=k,arch=['TMC','Softmax'][ai],seed=j+42,order=o,condition=['original','white','speech'][h],uar=u[ix],macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ece,gap=u[ai,j,o,0]-u[ix],fixed=fix[ix],broken=harm[ix],auc=roc_auc_score(flip[ix],signal[ix]) if np.unique(flip[ix]).size==2 else np.nan))
        for k in ['rotation','isotropic','confidence']:
            diff=(values['interference']-values[k]).mean(2)
            for metric,v in [('joint',diff[:,:,1:].mean(2)),('original',diff[:,:,0])]:
                effects.append(dict(split=src,dataset=ds,control=k,metric=metric,**report(v)))
pd.DataFrame(rows).to_csv(R/'utility_pilot_metrics.csv',index=False)
out=pd.DataFrame(effects)
out.to_csv(R/'utility_pilot_effects.csv',index=False)
print(out.query("metric=='joint' and control=='confidence'").round(3).to_string(index=False))
