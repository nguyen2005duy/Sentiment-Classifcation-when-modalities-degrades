import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'babble.npz')
m=pd.read_csv(R/'babble_metrics.csv')
e=pd.read_csv(R/'babble_effects.csv')
a=pd.read_csv(R/'babble_audit.csv')
np.testing.assert_array_equal(a.sample_id,z['sample_id'])
assert len(m)==1620 and len(e)==33 and len(a)==384 and a.sample_id.is_unique
assert not m.duplicated(['dataset','arch','method','seed','condition']).any()
assert a.hashes.is_unique and (a.hashes!=a.original).all()
for i,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(i*128,i*128+128)
    y=z['label'][ix]
    p=z['p'][:,:,:,:,ix]
    hits=p.argmax(-1)==y
    uar=100*np.mean([hits[...,y==c].mean(-1) for c in [0,1]],0)
    df=m[m.dataset==d].set_index(['arch','seed','method','condition'])
    for j,k,l,h in np.ndindex(uar.shape):
        if i==2 and h>=7:continue
        q=df.loc[(z['arch'][j],42+k,z['method'][l],z['condition'][h])]
        np.testing.assert_allclose([q.uar,q.gap,q.acc2],[uar[j,k,l,h],uar[j,k,l,0]-uar[j,k,l,h],100*hits[j,k,l,h].mean()],atol=1e-6)
    tab=e[e.dataset==d].set_index('contrast')
    S=uar.mean((0,1))
    speech=S[0,1]-S[0,2]
    white=S[0,4]-S[0,5]
    if i!=2:white=(white+S[0,7]-S[0,8])/2
    np.testing.assert_allclose([speech,white,speech-white],tab.loc[['extra transcript loss under speech','extra transcript loss under white noise','change in extra loss']].delta,atol=1e-6)
    for j,k in enumerate(z['method'][1:],1):
        np.testing.assert_allclose(S[j,3]-S[0,3],tab.loc[k+' minus base under speech'].delta,atol=1e-6)
print('Verified 384 sample IDs, 1620 metric rows, noise path comparisons and intervention effects')
