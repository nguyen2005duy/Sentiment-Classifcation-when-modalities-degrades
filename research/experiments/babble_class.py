"""Paired interaction of sentiment class with speech path on a common clip subset."""
import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'babble.npz')
p=z['p'][:,:,0]
aud=pd.read_csv(R/'babble_audit.csv')
a=pd.read_csv(R/'shared_audit.csv')
b=pd.read_csv(R/'mosi_audit.csv')
a=a[a.split=='test'].copy()
a['white']=(a.a+a.b)/2
b['white']=b.errors_noisy;b['original']=b.errors_original
orig=pd.concat([a,b]).set_index('sample_id').loc[z['sample_id']]
np.testing.assert_array_equal(orig.words,aud.words)
rows=[]
for j,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128);y=z['label'][ix]
    src,g=np.unique(z['source'][ix],return_inverse=True)
    n=len(src)
    rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    valid=(den[0]>0)&(den[1]>0)
    hit=(p[:,:,:,ix].argmax(-1)==y).mean(0)
    speech=hit[:,1]-hit[:,2]
    white=hit[:,4]-hit[:,5]
    if j<2:white=(white+hit[:,7]-hit[:,8])/2
    for name,v in [('white',white),('speech',speech),('speech_minus_white',speech-white)]:
        effects=[];draws=[]
        for c in [0,1]:
            sel=y==c
            a0=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in v])
            effects.append(v[:,sel].mean(1)*100)
            draws.append(100*((w[valid]@a0.T)*u[valid]).sum(1)/den[c][valid])
        gap=effects[0]-effects[1]
        lo,hi=np.percentile(draws[0]-draws[1],[2.5,97.5])
        row=dict(dataset=d,noise=name,n_negative=int((y==0).sum()),n_positive=int((y==1).sum()),negative_loss=effects[0].mean(),
                 positive_loss=effects[1].mean(),difference=gap.mean(),low=lo,high=hi,positive_seeds=int((gap>0).sum()))
        for c in [0,1]:
            sel=y==c
            x=orig.iloc[ix][sel]
            words=x.words.sum()
            err=aud.iloc[ix].errors.to_numpy()[sel].sum()
            row[f'wer_change_{c}']=100*({'white':x.white.sum()-x.original.sum(),'speech':err-x.original.sum(),
                                             'speech_minus_white':err-x.white.sum()}[name])/words
        rows.append(row)
out=pd.DataFrame(rows)
out.to_csv(R/'babble_class.csv',index=False)
print(out.round(2).to_string(index=False))
