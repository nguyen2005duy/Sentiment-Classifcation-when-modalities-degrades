from repair_analysis import np,pd,R,sources,top,estimates
def cases(src):
    z=np.load(R/f'{src}.npz')
    e=np.load(R/f'enhance_{src}.npz')
    u=np.load(R/f'utility_scores_{src}.npz')
    for f in [e,u]:np.testing.assert_array_equal(f['ids'],z['ids'])
    H=e['p'].shape[3]
    old=z['p'][:,:,:,-H:,:,1]
    for ds in np.unique(u['dataset']):
        t=u['dataset']==ds
        beam=old[:,:,list(z['method']).index('beam_embed')][...,t] if 'beam_embed' in z['method'] else None
        yield ds,z['label'][t],z['source'][t],old[:,:,0][...,t],old[:,:,1][...,t],e['p'][:,:,1][...,t],e['p'][:,:,2][...,t],e['flat'][:,t],u['utility'][:,:,0][...,t],beam
def evaluate():
    metrics=[];effects=[];counts=[]
    for src in sources:
        for ds,y,group,p,q,e,r,flat,s,beam in cases(src):
            H,n=flat.shape;trigger=flat>=.30
            report=estimates(y,group)
            base=(p>.5)==y
            avg=lambda x:100*np.mean([x[...,y==c].mean(-1) for c in [0,1]],0)
            active=np.where(trigger,e,q)
            rng=np.random.default_rng(854123)
            rand=rng.random(p.shape)
            for mode in ['separate','mixed']:
                def schedule(x):
                    if mode=='separate':return top(x,round(n/4))
                    return top(x.reshape(2,6,-1),round(n*H/4)).reshape(p.shape)
                g=schedule(-abs(p-.5))
                use={'adaptive':active,'plain':q,'enhance':e,'reversed':np.where(trigger,q,e),
                     'enhanced_alone':r,'probability':(p+r)/2,'utility':active,'random':active,'always':active,'never':p}
                gates={m:g for m in use}
                gates.update(utility=schedule(s),random=schedule(rand),always=np.ones_like(g),never=np.zeros_like(g))
                preds={m:np.where(gates[m],x,p) for m,x in use.items()}
                if beam is not None:preds['beam']=beam
                vals={}
                for m,a in preds.items():
                    hit=(a>.5)==y;vals[m]=hit.astype(float)
                    u=avg(hit);fix=avg(hit&~base);harm=avg(base&~hit)
                    np.testing.assert_allclose(u-avg(base),fix-harm,atol=1e-8)
                    for ix in np.ndindex(u.shape):
                        i,j,h=ix
                        pred=a[ix]>.5;ok=hit[ix];conf=np.maximum(a[ix],1-a[ix])
                        ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/n
                        f1=np.mean([2*(ok&(y==c)).sum()/((pred==c).sum()+(y==c).sum()) for c in [0,1]])
                        metrics.append(dict(split=src,dataset=ds,queue=mode,method=m,arch=['TMC','Softmax'][i],seed=j+42,condition=['original','white','speech'][h],uar=u[ix],macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ece,gap=u[i,j,0]-u[ix],fixed=fix[ix],broken=harm[ix],requests=gates[m][ix].sum() if m in gates else np.nan))
                axes=(-1,) if mode=='separate' else (-2,-1)
                frac=(g&trigger).sum(axis=axes,keepdims=True)/g.sum(axis=axes,keepdims=True)
                vals['random_branch']=vals['plain']+frac*(vals['enhance']-vals['plain'])
                for h in range(H):
                    counts.append(dict(split=src,dataset=ds,queue=mode,condition=['original','white','speech'][h],clips=n,trigger=trigger[h].mean(),selected=g[:,:,h].sum(),enhanced=(g[:,:,h]&trigger[h]).sum(),selected_rate=(g[:,:,h]&trigger[h]).sum()/g[:,:,h].sum()))
                for control in vals:
                    if control=='adaptive':continue
                    diff=vals['adaptive']-vals[control]
                    for metric,v in [('original',diff[:,:,0]),('joint',diff[:,:,1:].mean(2)),('white',diff[:,:,1])]+([('speech',diff[:,:,2])] if H==3 else []):
                        effects.append(dict(split=src,dataset=ds,queue=mode,control=control,metric=metric,**report(v)))
            print(src,ds)
    for name,rows in [('metrics',metrics),('effects',effects),('counts',counts)]:pd.DataFrame(rows).to_csv(R/f'enhance_{name}.csv',index=False)
    d=pd.DataFrame(effects)
    print(d.query("metric=='joint' and queue=='separate' and control in ['plain','enhance','never']").round(3).to_string(index=False))
    raw=pd.read_csv(R/'enhance_audit.csv')
    raw['adaptive']=np.where(raw.flat>=.3,raw.enhanced,raw['shift'])
    w=raw.groupby(['split','dataset','condition'])[['first','shift','enhanced','adaptive','words']].sum()
    w=w.iloc[:,:4].div(w.words,axis=0)*100
    w.to_csv(R/'enhance_wer.csv')
    print(w.round(2))
if __name__=='__main__':evaluate()
