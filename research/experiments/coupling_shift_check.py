from repair_analysis import R,pd,np,sources
from sklearn.metrics import balanced_accuracy_score,f1_score
d=pd.read_csv(R/'coupling_shift_metrics.csv')
r=pd.read_csv(R/'coupling_restore_metrics.csv')
checked=0
for src in sources:
    z=np.load(R/f'coupling_{src}.npz')
    shift=np.load(R/f'coupling_shift_{src}.npz')
    cl=np.load(R/f'coupling_clean_{src}.npz')
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds;y=z['label'][t];n=len(y)
        p=z['p'][:,:,[0,2]][...,t]
        for m,raw,df in [('shift',shift['p'][:,:,1][...,t],d),('restored',cl['p'][...,t],r)]:
            tbl=df.query('split==@src and dataset==@ds and method==@m').set_index(['arch','seed','order','condition'])
            for i,j,o,h in np.ndindex(p.shape[:-1]):
                a=p[i,j,o,h].copy()
                sel=abs(a-.5).argsort(kind='stable')[:round(n/4)]
                a[sel]=raw[i,j,h,sel]
                label=a>.5;c=np.maximum(a,1-a);ok=label==y
                bins=np.digitize(c,np.linspace(0,1,11),right=True)
                ece=sum(abs((ok-c)[bins==k].sum()) for k in np.unique(bins))/n
                row=tbl.loc[(['TMC','Softmax'][i],j+42,o,['original','white','speech'][h])]
                np.testing.assert_allclose(row[['uar','acc2','macro_f1','ece']].to_numpy(float),100*np.array([balanced_accuracy_score(y,label),ok.mean(),f1_score(y,label,average='macro'),ece]),atol=1e-7)
                checked+=1
for name,df,count in [('shift',d,76),('restore',r,57)]:
    x=pd.read_csv(R/f'coupling_{name}_boot.csv')
    assert len(x)==count and (x.resamples==12000).all()
    for row in x.itertuples():
        sub=df[(df.split==row.split)&(df.dataset==row.dataset)]
        v=sub[sub.condition!='original' if row.metric=='joint' else sub.condition==row.metric].groupby('method').uar.mean()
        if name=='shift':delta=v['shift']-v[row.control]
        else:delta=dict(restoration=v.restored-v.observed,removal_after=v.removed-v.restored,removal_before=v.removed-v.observed)[row.control]
        np.testing.assert_allclose(delta,row.delta,atol=1e-8)
print('verified contrasts',133,'independent metric rows',checked)
