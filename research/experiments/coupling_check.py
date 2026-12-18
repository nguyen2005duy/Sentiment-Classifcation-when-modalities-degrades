from repair_analysis import R,np,pd,sources
from sklearn.metrics import balanced_accuracy_score,f1_score
d=pd.read_csv(R/'coupling_metrics.csv')
f=pd.read_csv(R/'coupling_factor_metrics.csv')
for frame in [d,f]:
    assert not frame.duplicated(['split','dataset','method','seed','arch','order','condition']).any()
    assert frame[['uar','macro_f1','acc2','ece']].apply(lambda x:x.between(0,100)).all().all()
    for _,g in frame.groupby(['split','dataset','method','seed','arch','order']):
        np.testing.assert_allclose(g.uar+g.gap,g[g.condition=='original'].uar.iloc[0],atol=1e-7)
checked=0
for src in sources:
    z=np.load(R/f'coupling_{src}.npz')
    for ds in np.unique(z['dataset']):
        t=z['dataset']==ds;y=z['label'][t];n=len(y)
        x=z['p'][...,t];l=np.log(x)-np.log(1-x)
        full=abs(l[:,:,2]-l[:,:,0]);muted=abs(l[:,:,5]-l[:,:,3])
        scale=1-np.maximum(0,full-muted)/np.maximum(full,1e-20)
        scale[full<=1e-6]=1
        score=l[:,:,4]+scale*(l[:,:,1]-l[:,:,4])
        midpoint=1/(1+np.exp(-score))
        keys=['arch','seed','order','condition','method']
        sel=lambda a:a[(a.split==src)&(a.dataset==ds)].set_index(keys)
        primary=sel(d);secondary=sel(f)
        for i,j,o,h in np.ndindex(2,6,2,x.shape[3]):
            first=x[i,j,2*o,h];chosen=abs(first-.5).argsort(kind='stable')[:round(n/4)]
            for m,b,tbl in [('coupling',midpoint[i,j,h],primary),('both',x[i,j,4,h],secondary),('mute',x[i,j,3+o*2,h],secondary)]:
                p=first.copy();p[chosen]=b[chosen]
                label=p>.5;ok=label==y
                c=np.maximum(p,1-p);bins=np.digitize(c,np.linspace(0,1,11),right=True)
                ece=sum(abs((ok-c)[bins==k].sum()) for k in np.unique(bins))/n
                row=tbl.loc[(['TMC','Softmax'][i],j+42,o,['original','white','speech'][h],m)]
                np.testing.assert_allclose(row[['uar','macro_f1','acc2','ece']].to_numpy(float),100*np.array([balanced_accuracy_score(y,label),f1_score(y,label,average='macro'),ok.mean(),ece]),atol=1e-7)
                checked+=1
for name,frame,n in [('coupling_boot',d,40),('coupling_factor_boot',f,90)]:
    z=pd.read_csv(R/(name+'.csv'))
    assert len(z)==n and (z.resamples==12000).all()
    for row in z.itertuples():
        a=frame[(frame.split==row.split)&(frame.dataset==row.dataset)]
        noisy=a[a.condition!='original'].groupby('method').uar.mean()
        clean=a[a.condition=='original'].groupby('method').uar.mean()
        v={'joint':noisy,'original':clean,'excess':noisy-clean}[row.metric]
        if name=='coupling_boot':delta=v.coupling-v[row.control]
        else:delta=dict(mute_blend=v.both-v.second,mute_first=v['mute']-v['first'],redecode_muted=v.both-v['mute'],interaction=(v.both-v['mute'])-(v.second-v['first']),both_first=v.both-v['first'],mute_video=v['mute']-v.video)[row.control]
        np.testing.assert_allclose(row.delta,delta,atol=1e-8)
print('checked metric rows',len(d)+len(f),'independent',checked,'bootstrap rows',130)
