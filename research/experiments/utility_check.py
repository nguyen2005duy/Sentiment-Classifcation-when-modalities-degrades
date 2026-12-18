from utility_fit import R,D,E,np,pd,sources
from utility_analysis import scores
from sklearn.metrics import balanced_accuracy_score,f1_score
from scipy.special import softmax
fit=np.load(R/'utility_fit.npz')
data=pd.read_csv(R/'utility_metrics.csv')
assert len(data)==(4*9*3+8*2)*24
assert not data.duplicated(['split','dataset','order','condition','seed','arch','method']).any()
assert np.isfinite(data[['uar','macro_f1','acc2','ece','gap','fixed','broken']]).all().all()
assert len(set(fit['source']))==len(fit['ids'])==284
if (R/'submission_benchmark.npz').exists():
    ref=np.load(R/'submission_benchmark.npz')
    assert set(fit['ids'])<=set(ref['calibration_ids'])
    assert set(fit['ids']).isdisjoint(np.r_[ref['sample_id'],ref['fit_ids'],ref['validation_ids']])
    donors=np.concatenate([np.load(f)['donors'] for f in sorted((E/'replication_audio').glob('*.npz'))])
    print('utility training clips also used as test interferers',len(set(donors)&set(fit['ids'])))
    for src in ['utility']+sources:
        z=np.load(D/f'grad_{src}.npz')
        delta=fit['delta']
        g=z['g'].astype(float)
        F=fit['projected'] if src=='utility' else np.load(R/f'utility_scores_{src}.npz')['projected']
        for n in [0,17,g.shape[-2]-1]:
            d=delta[np.arange(len(delta))!=n] if src=='utility' else delta
            vals=g[...,n,:]@d.reshape(-1,256).T
            rms=np.sqrt((vals**2).mean(-1))
            np.testing.assert_allclose(np.log(rms+1e-7),F[...,n,1],atol=1e-9)
checked=0
for src in sources:
    z=np.load(R/f'utility_scores_{src}.npz')
    assert set(fit['source']).isdisjoint(z['source'])
    for name,key in [('utility','projected'),('isotropic','isotropic_features')]:
        x=(z[key]-fit[name+'_mean'])/fit[name+'_scale']
        prob=softmax(x@fit[name+'_coef'].T+fit[name+'_bias'],axis=-1)
        np.testing.assert_allclose(prob[...,2]-prob[...,0],z[name],atol=1e-10)
    for ds,y,g,p,mix,S,beam in scores(src):
        d=data[(data.split==src)&(data.dataset==ds)]
        k=round(len(y)/4)
        assert (d[d.method.isin(S)].requests==k).all()
        for m in ['utility','confidence']:
            view=d[d.method==m].set_index(['arch','seed','order','condition'])
            for i,j,o,h in np.ndindex(p.shape[:-1]):
                ix=i,j,o,h
                order=np.argsort(-S[m][ix],kind='stable')[:k]
                a=p[ix].copy();a[order]=mix[i,j,h,order]
                pred=a>.5;c=np.maximum(a,1-a);hit=pred==y
                bins=np.digitize(c,np.linspace(0,1,11),right=True)
                ece=sum(abs((hit-c)[bins==l].sum()) for l in np.unique(bins))/len(y)
                row=view.loc[(['TMC','Softmax'][i],j+42,['first','shifted'][o],['original','white','speech'][h])]
                np.testing.assert_allclose(row[['uar','macro_f1','acc2','ece']].to_numpy(float),100*np.array([balanced_accuracy_score(y,pred),f1_score(y,pred,average='macro'),hit.mean(),ece]),atol=1e-8)
                checked+=1
boot=pd.read_csv(R/'utility_boot.csv')
assert len(boot)==40 and (boot.resamples==12000).all()
for row in boot.itertuples():
    d=data[(data.split==row.split)&(data.dataset==row.dataset)&((data.condition=='original')==(row.metric=='original'))].groupby('method').uar.mean()
    np.testing.assert_allclose(d.utility-d[row.control],row.delta,atol=1e-9)
print('verified',len(data),'metric rows, independently reconstructed',checked,'and checked all bootstrap point estimates')
