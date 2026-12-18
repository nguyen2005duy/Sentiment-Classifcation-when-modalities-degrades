"""Count effective opportunities without treating correlated seed runs as fresh clips."""
from repair_analysis import R,np,pd,top,sources
rows=[]
for src in ['fit']+sources:
    z=np.load(R/('utility_fit.npz' if src=='fit' else f'utility_scores_{src}.npz'))
    p=z['p'];y=z['label']
    flip=(p>.5)!=(z['mix'][:,:,None]>.5)
    good=(p>.5)==y
    ds=z['dataset'] if src!='fit' else np.full(len(y),'CMU-MOSEI')
    for name in np.unique(ds):
        t=ds==name
        for cond,h in [('original',slice(0,1)),('joint',slice(1,None)),('all',slice(None))]:
            f=flip[:,:,:,h][...,t];a=good[:,:,:,h][...,t]
            fix=(f&~a).any((0,1,2,3));broken=(f&a).any((0,1,2,3))
            row=dict(split=src,dataset=name,condition=cond,clips=t.sum(),switch_clips=(fix|broken).sum(),fix_clips=fix.sum(),harm_clips=broken.sum(),both=(fix&broken).sum(),switch_rows=f.sum(),rows=f.size)
            if src!='fit':
                k=round(t.sum()/4)
                x,b=[top(z[m][:,:,:,h][...,t],k) for m in ['utility','confidence']]
                row.update(queue_overlap=(x&b).sum()/x.sum(),changed_decisions=(f&(x!=b)).mean(),affected_clips=(f&(x!=b)).any((0,1,2,3)).sum())
            rows.append(row)
d=pd.DataFrame(rows)
d.to_csv(R/'utility_support.csv',index=False)
print(d.query("(split=='fit' and condition=='all') or (split!='fit' and condition=='joint')").round(4).to_string(index=False))
