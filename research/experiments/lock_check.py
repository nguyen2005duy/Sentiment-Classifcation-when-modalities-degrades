from repair_analysis import np,pd,R
from sklearn.metrics import balanced_accuracy_score,f1_score
z=np.load(R/'lock_predictions.npz')
d=pd.read_csv(R/'lock_metrics.csv')
e=pd.read_csv(R/'lock_effects.csv')
assert len(e)==33 and (e.resamples==12000).all()
assert len(set(z['ids']))==384
rows=0
for ds in np.unique(z['dataset']):
    t=z['dataset']==ds;y=z['label'][t]
    a=d[d.dataset==ds]
    assert len(y)==128 and len(a)==14*24
    vals=a.groupby('method').uar.mean()
    for r in e[e.dataset==ds].itertuples():np.testing.assert_allclose(r.delta,vals.agree-vals[r.control],atol=1e-8)
    sub=a.set_index(['arch','seed','order','method'])
    for i,j,o in np.ndindex(2,6,2):
        x=z['p'][i,j,o,t]
        sel=np.argsort(abs(x-.5),kind='stable')[:32]
        for m in ['agree','simple','observed','beam','first_only']:
            p=x.copy()
            if m!='first_only':
                value=z['p'][i,j,list(z['method']).index(m),t]
                if m=='beam':p=value
                else:p[sel]=value[sel]
            label=p>.5;ok=label==y;c=np.maximum(p,1-p)
            bins=np.digitize(c,np.linspace(0,1,11),right=True)
            ece=sum(abs((ok-c)[bins==k].sum()) for k in np.unique(bins))/len(y)
            row=sub.loc[(z['arch'][i],z['seed'][j],o,m)]
            np.testing.assert_allclose(row[['uar','acc2','macro_f1','ece']].to_numpy(float),100*np.array([balanced_accuracy_score(y,label),ok.mean(),f1_score(y,label,average='macro'),ece]),atol=1e-7)
            rows+=1
print('independent',rows,'metrics',len(d),'contrasts',len(e))
