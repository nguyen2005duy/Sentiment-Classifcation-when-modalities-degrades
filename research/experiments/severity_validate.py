from severity_analysis import R,np,pd,batches,sys
from sklearn.metrics import f1_score,balanced_accuracy_score
prior=len(sys.argv)>1 and sys.argv[1]=='prior'
prefix='severity_prior' if prior else 'severity_decode'
d=pd.read_csv(R/f'{prefix}_metrics.csv',dtype={'condition':str})
boot=pd.read_csv(R/f'{prefix}_boot.csv',dtype={'condition':str})
keys=['split','dataset','condition','arch','seed','order']
assert not d.duplicated(keys+['method']).any()
assert set(d['split'])=={'beam','lock','holdout','archived' if prior else 'sibling'}
s=d[~d.method.isin(['full_beam','first'])]
assert (s.requests==np.rint(s.n/4)).all()
base=d[d.method=='mid'].set_index(keys)
allrows=d.join(base[['acc2','uar']],on=keys,rsuffix='_base')
np.testing.assert_allclose(allrows.acc2-allrows.acc2_base,100*(d.fix-d.harm)/d.n,atol=1e-9)
summary=d.groupby(keys[:3]+['method'])[['uar','macro_f1','acc2','ece','gap','negative','positive','beam_share','fix','harm']].mean()
summary.to_csv(R/f'{prefix}_summary.csv')
ua=d.pivot(index=keys,columns='method',values='uar')
share=d.set_index(keys+['method']).beam_share.unstack()
checks=[]
for fixed in [False,True]:
    if fixed and prior:continue
    a='fixed_' if fixed else ''
    q=ua[a+'beam']-ua[a+'mid']
    r=ua[a+'route']-ua[a+'mid']
    table=pd.DataFrame({'beam_minus_mid':q,'route_minus_mid':r,'route_minus_beam':r-q,'route_minus_mix':r-q*share[a+'route']}).dropna()
    for order,v in [('both',table),('first',table.xs(0,level='order')),('shifted',table.xs(1,level='order'))]:
        grouped=v.groupby(level=keys[:3]).mean()
        for row in boot[(boot.fixed==fixed)&(boot.order==order)].itertuples():
            def val(h):return grouped.loc[(row.split,row.dataset,h),row.contrast]
            point=val('0')-val('10') if row.condition=='0_minus_10' else val(row.condition)
            checks.append((point,row.delta))
np.testing.assert_allclose(*np.array(checks).T,atol=1e-8)
assert len(checks)==len(boot)
old=pd.read_csv(R/'selective_beam_boot.csv')
for row in boot.query("contrast=='beam_minus_mid' and not fixed and order=='both' and condition=='5'").itertuples():
    src='sibling' if row.split=='archived' else row.split
    prev=old[(old.split==src)&(old.dataset==row.dataset)&(old.condition=='speech')&(old.order=='both')&(old.method=='replace')]
    np.testing.assert_allclose(row.delta,prev.delta.item(),atol=1e-8)
tab=d[d.method=='route'].set_index(keys)
count=0
for src in d.split.unique():
    for ds,modes,y,groups,p,mid,beam,score in batches(src):
        for i,j,o,h in np.ndindex(p.shape[:-1]):
            x=p[i,j,o,h].copy()
            for t in sorted(range(len(y)),key=lambda k:abs(x[k]-.5))[:round(len(y)/4)]:
                x[t]=(beam if score[h,t]>1 else mid)[i,j,0,h,t]
            row=tab.loc[(src,ds,modes[h],['TMC','Softmax'][i],42+j,o)]
            np.testing.assert_allclose([row.uar,row.macro_f1],[100*balanced_accuracy_score(y,x>.5),100*f1_score(y,x>.5,average='macro')],atol=1e-8)
            count+=1
        if '0' in modes:
            print(ds,'fraction increasing from 10 to 0',(score[-1]>score[1]).mean(),'strict 10 to 5 to 0',((score[-1]>score[2])&(score[2]>score[1])).mean())
assert count==len(tab)
print('verified',count,'routed rows',len(checks),'bootstrap points',len(d),'total rows')
