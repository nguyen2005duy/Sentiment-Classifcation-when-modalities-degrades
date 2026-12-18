from repair_analysis import R,np,pd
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
        a,b,c,d=np.percentile(vals,[1.25,2.5,97.5,98.75])
        return dict(delta=p.mean(),low=b,high=c,adjusted_low=a,adjusted_high=d,positive_seeds=(p.mean(0)>0).sum(),tmc=p[0].mean(),softmax=p[1].mean())
    return report
z=np.load(R/'severity_cross.npz')
rows=[];effects=[]
for ds in np.unique(z['dataset']):
    t=z['dataset']==ds
    y=z['label'][t];source=z['source'][t];x=z['p'][...,t]
    assert len(source)==len(np.unique(source))
    report=estimates(y,source)
    for decoder,q in [('greedy',x[:,:,:2]),('mid',x[:,:,2:3]),('beam',x[:,:,3:4])]:
        key=dict(dataset=ds,decoder=decoder)
        correct=((q>.5)==y)
        diffs={}
        for name,ok in [('text',correct),('audio',correct.swapaxes(-3,-2))]:
            weak=ok[:,:,:,1];strong=ok[:,:,:,0]
            harm=(weak&~strong).mean((2,3));benefit=(~weak&strong).mean((2,3))
            diffs[name+'_harm']=harm;diffs[name+'_benefit']=benefit
            diffs[name+'_switch']=harm+benefit
            diffs[name+'_loss']=harm-benefit
        f=correct.mean(2)
        diffs['total']=f[:,:,1,1]-f[:,:,0,0]
        np.testing.assert_allclose(diffs['total'],diffs['text_loss']+diffs['audio_loss'])
        diffs['loss_difference']=diffs['text_loss']-diffs['audio_loss']
        np.testing.assert_allclose(diffs['loss_difference'],f[:,:,1,0]-f[:,:,0,1])
        diffs['switch_difference']=diffs['text_switch']-diffs['audio_switch']
        diffs['interaction']=f[:,:,1,1]-f[:,:,0,1]-f[:,:,1,0]+f[:,:,0,0]
        for m,d in diffs.items():
            r=report(d)
            effects.append(dict(**key,contrast=m,**r))
        for i,j,o,h,l in np.ndindex(q.shape[:-1]):
            prob=q[i,j,o,h,l];label=prob>.5;ok=label==y
            c=np.maximum(prob,1-prob)
            ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],c),weights=ok-c)).sum()/len(y)
            f1=np.mean([2*(ok&(y==v)).sum()/((label==v).sum()+(y==v).sum()) for v in (0,1)])
            uar=lambda a:50*sum(a[y==v].mean() for v in [0,1])
            rows.append(dict(**key,arch=['TMC','Softmax'][i],seed=j+42,order=o,text_snr=h*10,audio_snr=l*10,uar=uar(ok),macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ece,gap_from_10=uar(correct[i,j,o,1,1])-uar(ok)))
pd.DataFrame(rows).to_csv(R/'severity_paths_metrics.csv',index=False)
d=pd.DataFrame(effects)
d.to_csv(R/'severity_paths_effects.csv',index=False)
print(d.query("contrast in ['loss_difference','audio_loss','text_loss','total']").round(3).to_string(index=False))
