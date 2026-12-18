"""Reproduce the primary switching table without media, transcripts, identifiers or weights."""
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
R=here if (here/'primary_patterns.npz').exists() else here.parent/'results'
z=np.load(R/'primary_patterns.npz')
bits=((np.arange(16)[:,None]>>np.arange(3,-1,-1))&1)
a,b,c,d=bits.T
text=((a!=b).astype(float)+(c!=d))/2
audio=((a!=c).astype(float)+(b!=d))/2
np.testing.assert_array_equal(text-audio,np.isin(np.arange(16),[5,10]).astype(int)-np.isin(np.arange(16),[3,12]))
for k,(split,ds) in enumerate([('beam','CMU-MOSEI'),('beam','MELD'),('holdout','CMU-MOSEI'),('holdout','MELD')]):
    codes,y=z[f'codes{k}'],z[f'label{k}']
    n=len(y)
    assert codes.shape==(2,6,n) and codes.max()<16
    rng=np.random.default_rng(711946)
    w=rng.multinomial(n,np.full(n,1/n),16000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,16000)/6
    for label in [0,1]:w[:,y==label]/=2*w[:,y==label].sum(1,keepdims=True)
    x=(text-audio)[codes].mean(0)
    draws=100*((w@x.T)*u).sum(1)
    ci=np.percentile(draws,[.625,99.375])
    rates=[100*np.mean([metric[codes[...,y==i]].mean() for i in [0,1]]) for metric in [text,audio]]
    row=[*rates,rates[0]-rates[1],*ci]
    print(split,ds,n,' '.join(f'{v:.2f}' for v in row))
    expected=[[17.26,6.41,10.85,6.41,15.81],[19.97,7.18,12.79,5.64,20.62],[13.42,5.88,7.54,1.97,13.65],[22.44,7.68,14.77,5.73,24.64]][k]
    np.testing.assert_allclose(row,expected,atol=.005,rtol=0)
df=pd.read_csv(R/'crossed_patterns.csv')
cols=[f'p{k:04b}' for k in range(16)]
assert (df[cols].sum(axis=1)==df.n).all()
diff=100*(df.p0101+df.p1010-df.p0011-df.p1100)/df.n
np.testing.assert_allclose(diff,df.difference,atol=1e-7)
for extra,count,positive in [([],60,60),(['label'],120,120),(['arch','seed'],720,718)]:
    vals=df.groupby(['split','dataset','view','method']+extra).difference.mean()
    assert len(vals)==count and (vals>0).sum()==positive
print('Verified primary table, adjusted intervals, and condition counts.')
