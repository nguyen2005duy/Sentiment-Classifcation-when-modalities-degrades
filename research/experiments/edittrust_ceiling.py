from quota import R,np,pd,top,cases,pools
from repair_analysis import estimates
rows=[];effects=[]
for src in pools+['sibling','severity']:
    for ds,y,group,p,raw,_,modes,beam in cases(src):
        if src=='severity':modes=['0','10']
        k=round(len(y)/4)
        first=(p>.5)==y
        gate=top(-abs(p-.5),k)
        report=estimates(y,group)
        avg=lambda a:50*sum(a[...,y==c].mean(-1) for c in (0,1))
        for name,x in [('mid',raw['equal']),('beam',beam[:,:,None] if beam is not None else None)]:
            if x is None:continue
            after=(x>.5)==y
            gain=after.astype(float)-first
            flip=abs(gain)
            # Diagnostic policies have advance access to decision changes or true labels.
            flip_gate=top(2*flip-abs(p-.5),k)
            oracle_gate=top(gain/np.bincount(y)[y],k)
            terms=dict(base=gate*gain,flip_only=flip_gate*gain,oracle=oracle_gate*gain,fix=gate*(gain>0),harm=gate*(gain<0),unrequested_fix=(~gate)*(gain>0),unrequested_harm=(~gate)*(gain<0))
            assert (avg(terms['oracle'])>=avg(terms['base'])-1e-9).all()
            for h,mode in enumerate(modes):
                key=dict(split=src,dataset=ds,condition=mode,decoder=name)
                rows.append(dict(**key,**{m:avg(d)[:,:,:,h].mean() for m,d in terms.items()},switch_rate=100*flip[:,:,:,h].mean(),switch_coverage=(flip*gate)[:,:,:,h].sum()/max(1,flip[:,:,:,h].sum())))
                for m in ['flip_only','oracle']:
                    d=(terms[m]-terms['base']).mean(2)
                    effects.append(dict(**key,method=m,**report(d[:,:,h])))
pd.DataFrame(rows).to_csv(R/'edittrust_ceiling.csv',index=False)
pd.DataFrame(effects).to_csv(R/'edittrust_ceiling_effects.csv',index=False)
print(pd.DataFrame(rows).query("decoder=='mid' and split in ['sibling','beam'] and condition=='speech'").round(3).to_string(index=False))
