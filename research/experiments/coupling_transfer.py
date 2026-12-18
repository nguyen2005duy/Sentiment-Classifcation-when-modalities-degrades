"""Exploratory dataset contrast, independent source resampling but shared model seeds."""
from repair_analysis import R,np,pd
rows=[]
for src in ['beam','holdout']:
    z=np.load(R/f'coupling_{src}.npz')
    shift=np.load(R/f'coupling_shift_{src}.npz')['p']
    clean=np.load(R/f'coupling_clean_{src}.npz')['p']
    rng=np.random.default_rng(227649)
    u=np.vstack([np.ones(6)/6,rng.multinomial(6,np.ones(6)/6,12000)/6])
    vals={}
    for ds in ['CMU-MOSEI','MELD']:
        t=z['dataset']==ds;y=z['label'][t]
        g,idx=np.unique(z['source'][t],return_inverse=True)
        w=rng.multinomial(len(g),np.full(len(g),1/len(g)),12000)[:,idx]
        w=np.vstack([np.ones(len(y)),w])
        for c in [0,1]:
            assert (w[:,y==c].sum(1)>0).all()
            w[:,y==c]/=2*w[:,y==c].sum(1,keepdims=True)
        def change(h):
            a=abs(shift[:,:,0,h,t]-clean[:,:,h,t])-abs(shift[:,:,1,h,t]-clean[:,:,h,t])
            return ((w@a.mean(0).T)*u).sum(1)*100
        speech=change(2)
        vals[ds]={'speech':speech,'white':change(1),'speech_minus_original':speech-change(0),'speech_minus_white':speech-change(1)}
    for metric,value in vals['CMU-MOSEI'].items():
        d=value-vals['MELD'][metric]
        lo,l,h,hi=np.percentile(d[1:],[1.25,2.5,97.5,98.75])
        rows.append(dict(split=src,metric=metric,delta=d[0],low=l,high=h,adjusted_low=lo,adjusted_high=hi))
out=pd.DataFrame(rows)
ref=pd.read_csv(R/'coupling_preserve.csv').query("method=='shift' and metric=='abs_prob'")
for r in out.query("metric=='speech' or metric=='white'").itertuples():
    d=ref[(ref.split==r.split)&(ref.condition==r.metric)].set_index('dataset')
    np.testing.assert_allclose(r.delta,d.delta['CMU-MOSEI']-d.delta['MELD'],atol=1e-8)
out.to_csv(R/'coupling_transfer.csv',index=False)
print(out.round(3).to_string(index=False))
