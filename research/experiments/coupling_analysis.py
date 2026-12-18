from repair_analysis import R,sources,top,estimates,np,pd
from scipy.special import logit,expit
def weight(x,y):
    return np.divide(y,x,out=np.ones_like(x),where=x>1e-6).clip(0,1)
def view(raw):
    p=raw[:,:,[0,2]]
    l=logit(raw)
    D,D0,Dv=[abs(l[:,:,k]-l[:,:,k+2])[:,:,None] for k in [0,3,6]]
    mid,mute,nv=[l[:,:,k,None] for k in [1,4,7]]
    return p,mid,mute,nv,D,D0,Dv
def cases(src):
    ref=np.load(R/'coupling_utility.npz')
    p,_,_,_,D,D0,_=view(ref['p'])
    cal=top(-abs(p-.5),round(len(ref['ids'])/4))
    fixed=(cal*weight(D,D0)).sum((2,3,4),keepdims=True)/cal.sum((2,3,4),keepdims=True)
    z=np.load(R/f'coupling_{src}.npz')
    assert set(z['source']).isdisjoint(ref['source'])
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds
        raw=z['p'][...,t]
        p,mid,mute,nv,D,D0,Dv=view(raw)
        w=weight(D,D0)
        def blend(x,y,b):return expit(x*b+y*(1-b))
        alts=dict(coupling=blend(mid,mute,w),equal=expit(mid),mute_audio=expit(mute),
            video=blend(mid,nv,weight(D,Dv)),reverse=blend(mid,mute,weight(D0,D)),fixed=blend(mid,mute,fixed),
            text_only=raw[:,:,9,None],probability=p.mean(2,keepdims=True),
            tie=np.median(np.concatenate([p,raw[:,:,10,None]],axis=2),axis=2,keepdims=True),never=p)
        beam=z['beam'][...,t] if 'beam' in z else None
        yield ds,z['label'][t],z['source'][t],p,alts,w,beam,fixed
def run():
    rows=[];effects=[];stats=[]
    for src in sources:
        for ds,y,group,p,alts,w,beam,fixed in cases(src):
            n=len(y);k=round(n/4)
            gate=top(-abs(p-.5),k)
            rand=top(np.random.default_rng(85513).random(p.shape),k)
            preds={key:np.where(gate,a,p) for key,a in alts.items()}
            preds['random']=np.where(rand,alts['coupling'],p)
            if beam is not None:preds['beam']=np.broadcast_to(beam[:,:,None],p.shape)
            report=estimates(y,group)
            avg=lambda x:100*np.mean([x[...,y==c].mean(-1) for c in [0,1]],0)
            base=(p>.5)==y;values={}
            for name,a in preds.items():
                hit=(a>.5)==y
                values[name]=hit.astype(float)
                u=avg(hit);fix=avg(hit&~base);harm=avg(~hit&base)
                np.testing.assert_allclose(u-avg(base),fix-harm,atol=1e-8)
                for ix in np.ndindex(u.shape):
                    i,j,o,h=ix;pred=a[ix]>.5;ok=hit[ix]
                    c=np.maximum(a[ix],1-a[ix])
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],c),weights=ok-c)).sum()/n
                    f1=np.mean([2*(ok&(y==l)).sum()/((pred==l).sum()+(y==l).sum()) for l in [0,1]])
                    rows.append(dict(split=src,dataset=ds,method=name,arch=['TMC','Softmax'][i],seed=j+42,order=o,condition=['original','white','speech'][h],uar=u[ix],macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ece,gap=u[i,j,o,0]-u[ix],fixed=fix[ix],broken=harm[ix],requests=0 if name=='never' else np.nan if name=='beam' else k))
            frac=(gate&(w<1)).sum(-1,keepdims=True)/k
            delta=values['mute_audio']-values['equal']
            for i,arch in enumerate(['TMC','Softmax']):
                for h in range(p.shape[3]):
                    dd=values['coupling']-values['equal']
                    stats.append(dict(split=src,dataset=ds,arch=arch,condition=['original','white','speech'][h],amplified=frac[i,:,:,h].mean(),
                        train_weight=fixed[i].mean(),test_weight=(gate*w)[i,:,:,h].sum()/gate[i,:,:,h].sum(),fix=avg(dd>0)[i,:,:,h].mean(),harm=avg(dd<0)[i,:,:,h].mean(),
                        changed=(dd[i,:,:,h]!=0).sum(),requests=gate[i,:,:,h].sum(),mute_advantage_vs_random=avg(delta*((w<1)-frac))[i,:,:,h].mean()))
            for name in values:
                if name=='coupling':continue
                d=(values['coupling']-values[name]).mean(2)
                for metric,x in [('joint',d[:,:,1:].mean(2)),('original',d[:,:,0])]:
                    effects.append(dict(split=src,dataset=ds,control=name,metric=metric,**report(x)))
            print(src,ds)
    for key,x in [('metrics',rows),('effects',effects),('stats',stats)]:pd.DataFrame(x).to_csv(R/f'coupling_{key}.csv',index=False)
    df=pd.DataFrame(effects)
    print(df.query("metric=='joint' and control in ['equal','mute_audio','never']").round(3).to_string(index=False))
if __name__=='__main__':run()
