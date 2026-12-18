from repair_analysis import R,np,pd,sources,top,estimates
pools=sources+['lock']
def cases(src):
    z=np.load(R/f'veto_{src}.npz')
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds
        x=z['p'][...,t]
        p=x[:,:,0,[0,2]]
        mid=lambda j:x[:,:,j,1,None]
        same=lambda j:((x[:,:,j,0,None]>.5)==(mid(j)>.5))&((x[:,:,j,2,None]>.5)==(mid(j)>.5))
        b,c,r,m=[mid(j) for j in range(4)]
        enter=same(1)
        apply=lambda flag,q:np.where(flag,q,b)
        raw=dict(equal=b,simple=c,veto=apply(enter,c),reverse=apply(~enter,c),
            original_agreement=apply((p[:,:,:1]>.5)==(p[:,:,1:]>.5),c),confidence=apply(abs(c-.5)>abs(b-.5),c),
            mute=m,mute_veto=apply(same(3),m),probability=p.mean(2,keepdims=True),first=p,
            reference=r,reference_veto=apply(same(2),r))
        modes=['original','speech'] if src=='sibling' else ['speech'] if src=='lock' else ['original','white','speech'][:p.shape[3]]
        yield ds,z['label'][t],z['source'][t],p,raw,enter,modes,z['beam'][...,t] if 'beam' in z else None
def run(selected=pools,prefix="veto"):
    rows=[];effects=[];parts=[]
    for src in selected:
        for ds,y,group,p,raw,enter,modes,beam in cases(src):
            n=len(y);k=round(n/4);gate=top(-abs(p-.5),k)
            avg=lambda x:100*np.mean([x[...,y==l].mean(-1) for l in [0,1]],0)
            report=estimates(y,group)
            pred={m:np.where(gate,x,p) for m,x in raw.items()}
            pred['random']=np.where(top(np.random.default_rng(6128).random(p.shape),k),raw['veto'],p)
            if beam is not None:pred['beam']=np.broadcast_to(beam[:,:,None],p.shape)
            vals={};base=(pred['equal']>.5)==y
            ref=(pred['reference']>.5)==y
            for m,x in pred.items():
                hit=(x>.5)==y;vals[m]=hit.astype(float)
                u=avg(hit);fix=avg(hit&~base);harm=avg(~hit&base)
                np.testing.assert_allclose(u-avg(base),fix-harm,atol=1e-8)
                for ix in np.ndindex(u.shape):
                    i,j,o,h=ix;c=np.maximum(x[ix],1-x[ix]);ok=hit[ix];label=x[ix]>.5
                    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],c),weights=ok-c)).sum()/n
                    f1=np.mean([2*(ok&(y==l)).sum()/((label==l).sum()+(y==l).sum()) for l in [0,1]])
                    rows.append(dict(split=src,dataset=ds,method=m,condition=modes[h],arch=['TMC','Softmax'][i],seed=j+42,order=o,
                        uar=u[ix],macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ece,gap=u[i,j,o,0]-u[ix] if src!='lock' else np.nan,
                        fixed=fix[ix],broken=harm[ix],requests=0 if m=='first' else np.nan if m=='beam' else k))
                if m in ('simple','veto','mute','mute_veto','reference','reference_veto'):
                    toward_good=avg(hit&~base&ref);toward_bad=avg(~hit&base&~ref)
                    away_bad=avg(hit&~base&~ref);away_good=avg(~hit&base&ref)
                    np.testing.assert_allclose(toward_good-toward_bad+away_bad-away_good,u-avg(base),atol=1e-8)
                    for h,cond in enumerate(modes):
                        mean=lambda a:a[:,:,:,h].mean()
                        parts.append(dict(split=src,dataset=ds,method=m,condition=cond,fix=mean(fix),harm=mean(harm),
                            toward_correct=mean(toward_good),toward_wrong=mean(toward_bad),away_wrong=mean(away_bad),away_correct=mean(away_good),
                            changed=((hit!=base)[:,:,:,h]).sum(),requests=gate[:,:,:,h].sum(),clips_changed=(hit!=base)[:,:,:,h].any((0,1,2)).sum()))
            frac=(enter&gate).sum(-1,keepdims=True)/k
            vals['random_accept']=vals['equal']+frac*(vals['simple']-vals['equal'])
            for m in vals:
                if m=='veto':continue
                d=(vals['veto']-vals[m]).mean(2)
                for h,cond in enumerate(modes):
                    effects.append(dict(split=src,dataset=ds,control=m,condition=cond,**report(d[:,:,h])))
            print(src,ds)
    for name,data in [('metrics',rows),('effects',effects),('components',parts)]:pd.DataFrame(data).to_csv(R/f'{prefix}_{name}.csv',index=False)
    print(pd.DataFrame(parts).query("condition=='speech' and method in ['simple','veto','reference']").round(3).to_string(index=False))
if __name__=='__main__':run()
