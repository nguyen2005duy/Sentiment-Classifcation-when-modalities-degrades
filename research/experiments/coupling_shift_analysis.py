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
def previous(src):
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
def cases(src):
    f=np.load(R/f'coupling_shift_{src}.npz')
    z=np.load(R/f'coupling_{src}.npz')
    np.testing.assert_array_equal(z['ids'],f['ids'])
    for ds,y,group,p,old,w,beam,fixed in previous(src):
        t=z['dataset']==ds
        x=f['p'][...,t]
        alts={key:x[:,:,k,None] for k,key in enumerate(['equal','shift','white_only','joint_shift','euclidean','constant'])}
        alts.update({k:old[k] for k in ['mute_audio','coupling','never']})
        yield ds,y,group,p,alts,f['score'][t],beam,fixed
def run():
    rows=[];effects=[];stats=[]
    for src in sources:
        for ds,y,group,p,alts,w,beam,fixed in cases(src):
            n=len(y);k=round(n/4)
            gate=top(-abs(p-.5),k)
            rand=top(np.random.default_rng(85513).random(p.shape),k)
            preds={key:np.where(gate,a,p) for key,a in alts.items()}
            preds['random']=np.where(rand,alts['shift'],p)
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
            for h in range(p.shape[3]):
                stats.append(dict(split=src,dataset=ds,condition=['original','white','speech'][h],white=w[:,h,0].mean(),speech=w[:,h,1].mean(),clip_fraction=(w[:,h,1]>.5).mean()))
            for name in values:
                if name=='shift':continue
                d=(values['shift']-values[name]).mean(2)
                for metric,x in [('joint',d[:,:,1:].mean(2)),('original',d[:,:,0]),('white',d[:,:,1])]+([('speech',d[:,:,2])] if p.shape[3]==3 else []):
                    effects.append(dict(split=src,dataset=ds,control=name,metric=metric,**report(x)))
            print(src,ds)
    for key,x in [('metrics',rows),('effects',effects),('stats',stats)]:pd.DataFrame(x).to_csv(R/f'coupling_shift_{key}.csv',index=False)
    df=pd.DataFrame(effects)
    print(df.query("metric=='joint' and control in ['equal','mute_audio','never']").round(3).to_string(index=False))
if __name__=='__main__':run()
