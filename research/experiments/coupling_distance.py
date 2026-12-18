from repair_run import inputs,R,np,pd,E
from repair_analysis import sources
f=np.load(R/'coupling_shift_fit.npz')
x=np.load(E/'utility_speech/projected.npz')
assert set(f['ids'])==set(x['ids'])
np.testing.assert_allclose(f['U'],(x['a'].astype(float)[:,1:]-x['a'].astype(float)[:,0,None]).mean(0),atol=1e-8)
rows=[]
for src in sources:
    z,t,a,v=inputs(src)
    d=np.load(R/f'coupling_shift_{src}.npz')
    np.testing.assert_allclose(((a-f['mean'])@f['dual']).clip(0,1),d['score'],atol=1e-10)
    ds=np.load(R/f'coupling_{src}.npz')['dataset']
    delta=a.astype(float)-a[:,0,None]
    corrected=delta-d['score'][:,:,1,None]*f['U'][1]
    for name in np.unique(ds):
        sel=ds==name
        for h in range(a.shape[1]):
            before=np.linalg.norm(delta[sel,h],axis=1);after=np.linalg.norm(corrected[sel,h],axis=1)
            rows.append(dict(split=src,dataset=name,condition=['original','white','speech'][h],before=before.mean(),after=after.mean(),closer=(after<before).mean(),relative=(after.mean()/before.mean()-1)*100 if h else np.nan))
df=pd.DataFrame(rows)
df.to_csv(R/'coupling_distance.csv',index=False)
print(df.round(3).to_string(index=False))
