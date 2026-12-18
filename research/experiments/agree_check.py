from repair_analysis import R,pd,np,sources
from sklearn.metrics import balanced_accuracy_score,f1_score
checked=0
for name,comparisons in [('protect',7),('agree',10)]:
    d=pd.read_csv(R/f'{name}_metrics.csv')
    boot=pd.read_csv(R/f'{name}_boot.csv')
    assert len(boot)==19*comparisons and (boot.resamples==12000).all()
    assert not d.duplicated(['split','dataset','method','arch','seed','order','condition']).any()
    assert d[['macro_f1','uar','acc2','ece']].apply(lambda a:a.between(0,100)).all().all()
    for row in boot.itertuples():
        a=d[(d.split==row.split)&(d.dataset==row.dataset)]
        v=a[a.condition!='original' if row.metric=='joint' else a.condition==row.metric].groupby('method').uar.mean()
        np.testing.assert_allclose(v[name]-v[row.control],row.delta,atol=1e-8)
    for src in sources:
        z=np.load(R/f'coupling_{src}.npz')
        out=np.load(R/f'{name}_{src}.npz')
        np.testing.assert_array_equal(z['ids'],out['ids'])
        np.testing.assert_allclose(z['p'][:,:,1],out['p'][:,:,0],atol=1e-6)
        if name=='agree':np.testing.assert_allclose(out['score'][...,0],out['score'][...,1:].min(-1))
        for ds in np.unique(z['dataset']):
            t=z['dataset']==ds;y=z['label'][t];n=len(y)
            p=z['p'][:,:,[0,2]][...,t]
            alt=out['p'][:,:,1][...,t]
            table=d[(d.split==src)&(d.dataset==ds)&(d.method==name)].set_index(['arch','seed','order','condition'])
            for i,j,o,h in np.ndindex(p.shape[:-1]):
                a=p[i,j,o,h].copy()
                sel=abs(a-.5).argsort(kind='stable')[:round(n/4)]
                a[sel]=alt[i,j,h,sel]
                label=a>.5;c=np.maximum(a,1-a);ok=label==y
                bins=np.digitize(c,np.linspace(0,1,11),right=True)
                ece=sum(abs((ok-c)[bins==k].sum()) for k in np.unique(bins))/n
                row=table.loc[(['TMC','Softmax'][i],j+42,o,['original','white','speech'][h])]
                np.testing.assert_allclose(row[['uar','acc2','macro_f1','ece']].to_numpy(float),100*np.array([balanced_accuracy_score(y,label),ok.mean(),f1_score(y,label,average='macro'),ece]),atol=1e-7)
                assert row.requests==round(n/4)
                checked+=1
    print(name,len(d),'rows',len(boot),'bootstrap checks')
print('independently reconstructed',checked)
