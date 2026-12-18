from train_directional import b,root,R,torch,np
import pandas as pd
d=np.load(root/'experiments/paired_training/test.npz')
z=np.load(R/'beam.npz')
np.testing.assert_array_equal(d['ids'],z['ids'])
inp=b.Inputs({str(h):d['t'][:,h].copy() for h in [1,2]},{str(h):d['a'][:,h].copy() for h in [1,2]},{'mask':d['v']},torch.device('cpu'))
old=np.load(R/'joint_speech.npz')
np.testing.assert_array_equal(old['ids'],z['ids'])
P=np.empty((2,6,3,2,2,len(z['ids']),2))
for i,arch in enumerate(z['arch']):
    for j,seed in enumerate(z['seed']):
        with np.load(R/f'crossed_runs/beam_{arch}_{seed}.npz') as f:
            P[i,j,:2]=f['p'][0,:2,1:].reshape(2,2,2,len(z['ids']),2)
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
        for a,t in np.ndindex(2,2):
            x=b.infer(net,inp,np.arange(len(z['ids'])),('mask',str(a+1),str(t+1))).astype(float)
            P[i,j,2,a,t]=x/x.sum(1,keepdims=True)
np.testing.assert_allclose(P[:,:,2],old['p'][:,:,0,1:,1:],atol=1e-5)
rows=[]
for ds in np.unique(z['dataset']):
    sel=z['dataset']==ds
    x=P.argmax(-1)[...,sel]
    y=z['label'][sel];n=len(y)
    flips=x[:,:,:, :,0]!=x[:,:,:, :,1]
    between=flips[:,:,[0,2]].mean((2,3))
    repeat=(x[:,:,0]!=x[:,:,2]).mean((2,3))
    shift=(x[:,:,0]!=x[:,:,1]).mean((2,3))
    rng=np.random.default_rng(60243)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    for c in [0,1]:w[:,y==c]/=2*w[:,y==c].sum(1,keepdims=True)
    for name,v in [('background',between),('repeat',repeat),('shift',shift),('background minus repeat',between-repeat),('background minus shift',between-shift)]:
        point=100*np.mean([v[...,y==c].mean() for c in [0,1]])
        lo,hi=np.percentile(100*((w@v.mean(0).T)*u).sum(1),[2.5,97.5])
        rows.append(dict(dataset=ds,metric=name,score=point,low=lo,high=hi))
df=pd.DataFrame(rows)
df.to_csv(R/'crossed_repeat.csv',index=False)
print(df.round(2).to_string(index=False))
