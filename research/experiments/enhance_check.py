from enhance_analysis import cases,np,pd,R,sources
from sklearn.metrics import balanced_accuracy_score,f1_score
d=pd.read_csv(R/'enhance_metrics.csv')
a=pd.read_csv(R/'enhance_audit.csv')
boot=pd.read_csv(R/'enhance_boot.csv')
assert len(boot)==57 and (boot.resamples==12000).all()
assert len(a)==4096 and not a.duplicated(['split','sid','condition']).any()
assert np.isfinite(a[['ms','decode_ms','flat','words','first','shift','enhanced']]).all().all()
assert len(d)==(4*11*3+10*2)*12*2
keys=['split','dataset','queue','arch','seed','condition','method']
assert not d.duplicated(keys).any()
assert d[['acc2','macro_f1','uar','ece']].apply(lambda s:s.between(0,100)).all().all()
checked=0
for src in sources:
    for ds,y,group,p,q,e,r,flat,s,beam in cases(src):
        n=len(y);H=p.shape[2]
        sub=d[(d.split==src)&(d.dataset==ds)]
        raw=a[(a.split==src)&(a.dataset==ds)]
        np.testing.assert_allclose(flat,raw.flat.to_numpy().reshape(n,H).T)
        orig=np.load(R/f'{src}.npz')
        for mode in ['separate','mixed']:
            chosen=sub[sub.queue==mode]
            tbl=chosen.set_index(keys[3:])
            budget=chosen[~chosen.method.isin(['never','beam','always'])].groupby(['method','arch','seed']).requests.sum()
            assert (budget==(round(n/4)*H if mode=='separate' else round(n*H/4))).all()
            for i,j in np.ndindex(2,6):
                w=abs(p[i,j]-.5);g=np.zeros(w.shape,bool)
                if mode=='separate':
                    for h in range(H):g[h,np.argsort(w[h],kind='stable')[:round(n/4)]]=True
                else:g.ravel()[np.argsort(w.ravel(),kind='stable')[:round(n*H/4)]]=True
                for m,alt in [('plain',q[i,j]),('adaptive',np.where(flat<.3,q[i,j],e[i,j])),('enhance',e[i,j])]:
                    result=p[i,j].copy();result[g]=alt[g]
                    for h in range(H):
                        row=tbl.loc[(orig['arch'][i],orig['seed'][j],['original','white','speech'][h],m)]
                        x=result[h];labels=x>.5;hit=labels==y
                        conf=np.maximum(x,1-x);bins=np.digitize(conf,np.linspace(0,1,11),right=True)
                        ece=sum(abs((hit-conf)[bins==k].sum()) for k in np.unique(bins))/n
                        np.testing.assert_allclose(row[['uar','macro_f1','acc2','ece']].to_numpy(float),100*np.array([balanced_accuracy_score(y,labels),f1_score(y,labels,average='macro'),hit.mean(),ece]),atol=1e-7,err_msg=str((src,ds,mode,i,j,h,m)))
                        assert int(row.requests)==g[h].sum()
                        checked+=1
for row in boot.itertuples():
    f=d[(d.split==row.split)&(d.dataset==row.dataset)&(d.queue=='separate')]
    f=f[(f.condition!='original') if row.metric=='joint' else f.condition==row.metric]
    val=f.groupby('method').uar.mean()
    np.testing.assert_allclose(row.delta,val.adaptive-val[row.control],atol=1e-8)
print('waveforms',len(a),'metrics',len(d),'independent rows',checked,'bootstrap comparisons',len(boot))
