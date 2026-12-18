from pathlib import Path
from itertools import product
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
def changes(x):
    a,b,c,d=x
    text=((a!=b).astype(float)+(c!=d))/2
    audio=((a!=c).astype(float)+(b!=d))/2
    pure_t=(a==c)&(b==d)&(a!=b)
    pure_a=(a==b)&(c==d)&(a!=c)
    np.testing.assert_array_equal(text-audio,pure_t.astype(float)-pure_a)
    return dict(text=text,audio=audio,difference=text-audio,pure_text=pure_t,pure_audio=pure_a,
                joint_flip=a!=d,constant=(a==b)&(b==c)&(c==d),checker=(a==d)&(b==c)&(a!=b))
changes(np.array(list(product([0,1],repeat=4))).T)
rows=[];metrics=[];pairs=[]
for split in ['beam','holdout']:
    z=np.load(R/f'{split}.npz')
    runs=[]
    for arch in z['arch']:
        for seed in z['seed']:
            with np.load(R/f'crossed_runs/{split}_{arch}_{seed}.npz') as f:
                np.testing.assert_array_equal(f['ids'],z['ids'])
                assert str(f['arch'])==arch and int(f['seed'])==seed
                views=f['views'];methods=f['methods']
                p=f['p']
                np.testing.assert_allclose(p.sum(-1),1,atol=1e-7)
                assert p.min()>=0
                runs.append(p)
    P=np.array(runs).reshape(2,6,*p.shape)
    for ds in np.unique(z['dataset']):
        sel=z['dataset']==ds;y=z['label'][sel];n=len(y)
        assert len(set(z['source'][sel]))==n
        r=np.random.default_rng(711946)
        w=r.multinomial(n,np.full(n,1/n),16000).astype(float)
        u=r.multinomial(6,np.ones(6)/6,16000)/6
        for c in [0,1]:
            den=w[:,y==c].sum(1,keepdims=True)
            assert den.min()>0
            w[:,y==c]/=2*den
        def point(x):return 100*np.mean([x[...,y==c].mean(-1) for c in [0,1]],0)
        def report(x):
            mid=point(x)
            draws=100*((w@x.mean(0).T)*u).sum(1)
            a,b,c,d=np.percentile(draws,[.625,2.5,97.5,99.375])
            return dict(score=mid.mean(),low=b,high=c,family_low=a,family_high=d,tmc=mid[0].mean(),softmax=mid[1].mean(),positive_seeds=(mid.mean(0)>0).sum())
        for j,v in enumerate(views):
            saved={}
            for k,m in enumerate(methods):
                block=P[:,:,j,k][:,:,:,sel]
                pred=block.argmax(-1)
                ok=(pred==y).astype(float)
                q=changes(pred[:,:,1:].transpose(2,0,1,3))
                a,b,c,d=ok[:,:,1:].transpose(2,0,1,3)
                q.update(uar=(a+d)/2,both=a*d,original=ok[:,:,0],text_net=(b-a+d-c)/2,audio_net=(c-a+d-b)/2,
                      lost=a*(1-d),gained=d*(1-a))
                np.testing.assert_array_equal(q['text_net']+q['audio_net'],q['gained']-q['lost'])
                saved[m]=q
                for metric,x in q.items():
                    rows.append(dict(split=split,dataset=ds,view=v,method=m,metric=metric,**report(x)))
                uar=point(ok)
                for i,s,h in np.ndindex(block.shape[:3]):
                    good=ok[i,s,h];p=pred[i,s,h];conf=block[i,s,h].max(-1)
                    f1=np.mean([2*(good*(y==c)).sum()/((p==c).sum()+(y==c).sum()) for c in [0,1]])
                    ece=np.abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=good-conf)).sum()/n
                    metrics.append(dict(split=split,dataset=ds,view=v,method=m,arch=z['arch'][i],seed=z['seed'][s],
                        condition=['original','WW','WS','SW','SS'][h],uar=uar[i,s,h],gap=uar[i,s,0]-uar[i,s,h],
                        macro_f1=100*f1,acc2=100*good.mean(),ece=100*ece))
            for control in ['matched','beam_embed']:
                for metric in ['text','audio','difference','joint_flip','uar','both']:
                    diff=saved['blend'][metric].astype(float)-saved[control][metric]
                    pairs.append(dict(split=split,dataset=ds,view=v,control=control,metric=metric,**report(diff)))
        print(split,ds)
for name,items in [('effects',rows),('metrics',metrics),('comparisons',pairs)]:
    pd.DataFrame(items).to_csv(R/f'crossed_{name}.csv',index=False)
df=pd.DataFrame(rows)
print(df[(df.view=='mask')&(df.method=='matched')&df.metric.isin(['text','audio','difference'])].round(2).to_string(index=False))
