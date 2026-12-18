"""Direction agreement across disjoint fit sources and held-out corpora."""
from drift_features import *
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import rankdata
old=np.load(root/'experiments/directional_inputs.npz')
with np.load(root/'experiments/features_hubert_er.npz',allow_pickle=True) as hub:
    raw=b.matrix(hub,['hubert_clean','hubert_clean_logits'],b.cache_rows(hub,old['ids']))
sx=[]
b.projection(raw[old['fit']],{},192,sx)
training=np.stack([np.load(cache/f'audio_{i:04}.npz')['x'] for i in range(256)])
D=sx[1].transform(sx[0].transform(training)).astype(float)-z['audio'][256:,1:].astype(float).mean(1)
unit=lambda x:x/np.linalg.norm(x)
axis=unit(D.mean(0))
F=np.load(R/'drift_filters.npz')['contrast']
np.testing.assert_allclose(np.eye(len(F))-np.outer(axis,axis),F,atol=1e-6)
groups=z['source'][256:]
vals=[]
for a,c in GroupShuffleSplit(n_splits=200,test_size=.5,random_state=71).split(D,groups=groups):
    assert not set(groups[a]).intersection(groups[c])
    vals.append(unit(D[a].mean(0))@unit(D[c].mean(0)))
print('200 half splits by target source',len(set(groups)),np.round(np.quantile(vals,[.025,.5,.975]),4))
pd.DataFrame(dict(cosine=vals)).to_csv(R/'drift_source_halves.csv',index=False)
probe=np.load(root/'experiments/babble_speech/projected.npz')
idx=probe['mi']
np.testing.assert_array_equal(mz['ids'][idx],probe['ids'][256:])
white=np.concatenate([z['audio'][:256,1:].astype(float).mean(1),mz['audio'][idx,1]])
clean=np.concatenate([z['audio'][:256,0],mz['audio'][idx,0]])
speech=probe['audio']
out=[]
for i,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(i*128,i*128+128)
    delta=speech[ix]-white[ix]
    proj=delta@axis
    x=clean[ix]
    out.append(dict(dataset=d,cosine=unit(delta.mean(0))@axis,positive_pairs=int((proj>0).sum()),
                    remaining_shift=np.sum((delta@F)**2)/np.sum(delta**2),clean_distortion=np.sum((x@axis)**2)/np.sum(x*x)))
df=pd.DataFrame(out)
df.to_csv(R/'drift_geometry.csv',index=False)
print(df.round(4).to_string(index=False))
