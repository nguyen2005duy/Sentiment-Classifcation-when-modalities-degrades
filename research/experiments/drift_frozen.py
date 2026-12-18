"""Diagnostic only. Replace the projected component of one condition by the other's."""
from babble_features import *
import pandas as pd
data=np.load(cache/'projected.npz')
with np.load(root/'experiments/directional_inputs.npz') as f:
    vision=np.concatenate([f['v_s1'][z['ix'][:256]],mz['vision'][mi,1]])
F=np.load(R/'drift_filters.npz')['contrast']
P=np.eye(192)-F
text=np.concatenate([z['text'][:256,0],mz['text'][mi,1]])
y=np.r_[z['label'][:256],mz['label'][mi]]
B=data['audio']
blocks={'babble':B}
for j in [1,2]:
    W=np.concatenate([z['audio'][:256,j],mz['audio'][mi,1]])
    shift=((B-W)@P).astype('float32')
    blocks['white'+str(j)]=W
    blocks['remove'+str(j)]=B-shift
    blocks['add'+str(j)]=W+shift
inp=b.Inputs({'text':text},blocks,{'vision':vision},torch.device('cpu'))
orig=np.load(R/'babble.npz')
np.testing.assert_array_equal(orig['sample_id'],ids)
out=[]
for i,arch in enumerate(['TMC','Softmax']):
    for j,s in enumerate(range(42,48)):
        model=b.MODELS[arch](256,192,128,1,1,1,h=64)
        model.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{s}_base.pt',weights_only=True,map_location='cpu'))
        scores={k:b.infer(model,inp,np.arange(384),('vision',k,'text')) for k in blocks}
        for k,h in [('babble',1),('white1',4),('white2',7)]:
            np.testing.assert_allclose(scores[k],orig['p'][i,j,0,h],atol=1e-5)
        out.append(np.stack(list(scores.values())))
p=np.stack(out).reshape(2,6,7,384,2)
np.savez_compressed(R/'drift_frozen.npz',p=p,conditions=list(blocks),ids=ids,label=y)
rows=[]
for j,d in enumerate(['CMU-MOSEI','MELD','CMU-MOSI']):
    ix=slice(j*128,j*128+128)
    target=y[ix]
    sources,g=np.unique(orig['source'][ix],return_inverse=True)
    n=len(sources);rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    for metric,arr in [('positive probability',p[...,1]),('positive decisions',p.argmax(-1)),('UAR',p.argmax(-1)==y)]:
        block=arr[:,:,:,ix].astype(float).mean(0)
        S=block[:,0]
        W,A,T=[block[:,k] if j==2 else (block[:,k]+block[:,k+3])/2 for k in [1,2,3]]
        for effect,delta in [('observed',S-W),('remove component',A-W),('add component',T-W),('average contribution',((S-A)+(T-W))/2)]:
            pts=[];draws=[]
            for c in [0,1]:
                sel=target==c
                h=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in delta])
                den=w@np.bincount(g[sel],minlength=n)
                assert min(den)>0
                draws.append(100*((w@h.T)*u).sum(1)/den)
                pts.append(100*delta[:,sel].mean())
            lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
            rows.append(dict(dataset=d,metric=metric,effect=effect,delta=np.mean(pts),low=lo,high=hi,negative=pts[0],positive=pts[1]))
df=pd.DataFrame(rows)
df.to_csv(R/'drift_frozen.csv',index=False)
print(df[df.metric=='positive decisions'].round(2).to_string(index=False))
