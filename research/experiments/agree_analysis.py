from repair_analysis import R,sources,top,estimates,np,pd
from scipy.special import logit,expit
from protect_analysis import cases as old_cases
methods=['equal','agree','low','high','strong','simple','random_space']
def cases(src):
    f=np.load(R/f'agree_{src}.npz')
    z=np.load(R/f'coupling_{src}.npz')
    np.testing.assert_array_equal(z['ids'],f['ids'])
    for ds,y,group,p,old,w,beam,fixed in old_cases(src):
        t=z['dataset']==ds
        x=f['p'][...,t]
        alts={key:x[:,:,k,None] for k,key in enumerate(methods)}
        alts.update(previous=old['previous'],length=old['length'],protect=old['protect'],full=old['full'],mute_audio=old['mute_audio'],never=p)
        yield ds,y,group,p,alts,f['score'][t],beam,fixed
def run():
    rows=[];effects=[];stats=[]
    for src in sources:
        for ds,y,group,p,alts,w,beam,fixed in cases(src):
            n=len(y);k=round(n/4)
            gate=top(-abs(p-.5),k)
            rand=top(np.random.default_rng(85513).random(p.shape),k)
            preds={key:np.where(gate,a,p) for key,a in alts.items()}
            preds['random']=np.where(rand,alts['agree'],p)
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
                stats.append(dict(split=src,dataset=ds,condition=['original','white','speech'][h],mean=w[:,h,0].mean(),trigger=(w[:,h,0]>0).mean(),high=(w[:,h,0]>.5).mean(),low=(w[:,h,1]>0).mean(),inside=(w[:,h,2]>0).mean()))
            for name in values:
                if name=='agree':continue
                d=(values['agree']-values[name]).mean(2)
                for metric,x in [('joint',d[:,:,1:].mean(2)),('original',d[:,:,0]),('white',d[:,:,1])]+([('speech',d[:,:,2])] if p.shape[3]==3 else []):
                    effects.append(dict(split=src,dataset=ds,control=name,metric=metric,**report(x)))
            print(src,ds)
    for key,x in [('metrics',rows),('effects',effects),('stats',stats)]:pd.DataFrame(x).to_csv(R/f'agree_{key}.csv',index=False)
    df=pd.DataFrame(effects)
    print(df.query("metric=='joint' and control in ['equal','mute_audio','never']").round(3).to_string(index=False))
if __name__=='__main__':run()
