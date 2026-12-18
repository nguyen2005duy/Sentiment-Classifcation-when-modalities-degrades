from train_directional import b,root,R,torch,np
import pandas as pd
d=np.load(root/'experiments/holdout_speech/projected.npz')
z=np.load(R/'holdout.npz')
np.testing.assert_array_equal(d['ids'],z['ids'])
inp=b.Inputs({str(h):d['t'][:,h,0].copy() for h in range(3)},{str(h):d['a'][:,h].copy() for h in range(3)},{'s1':d['v']},torch.device('cpu'))
P=np.empty((2,6,3,3,len(z['ids']),2))
for i,arch in enumerate(z['arch']):
    for j,s in enumerate(z['seed']):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{s}_base.pt',map_location='cpu',weights_only=True))
        for h,k in np.ndindex(3,3):
            x=b.infer(net,inp,np.arange(len(z['ids'])),('s1',str(h),str(k))).astype(float)
            P[i,j,h,k]=x/x.sum(1,keepdims=True)
            if h==k:np.testing.assert_array_equal(P[i,j,h,k],z['p'][i,j,0,h])
np.savez_compressed(R/'holdout_paths.npz',p=P,**{k:z[k] for k in ['ids','source','arch','seed','dataset','noise','label']})
rows=[]
for ds in np.unique(z['dataset']):
    sel=z['dataset']==ds
    y=z['label'][sel]
    n=len(y)
    rng=np.random.default_rng(33295)
    w=rng.multinomial(n,np.full(n,1/n),8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    for c in [0,1]:w[:,y==c]/=2*w[:,y==c].sum(1,keepdims=True)
    p=P[...,sel,1];ok=(P[...,sel,:].argmax(-1)==y).astype(float)
    a=p[:,:,2,1:].mean(2)-p[:,:,1,1:].mean(2)
    t=p[:,:,1:,2].mean(2)-p[:,:,1:,1].mean(2)
    np.testing.assert_allclose(a+t,p[:,:,2,2]-p[:,:,1,1],atol=1e-12)
    np.testing.assert_allclose(a-t,p[:,:,2,1]-p[:,:,1,2],atol=1e-12)
    def avg(x):return np.mean([x[...,y==c].mean() for c in [0,1]])
    def boot(x):return ((w@x.mean(0).T)*u).sum(1)
    for key,x,den in [('squared ratio',t*t,a*a),('audio pp squared',10000*a*a,None),('transcript pp squared',10000*t*t,None),
                    ('extra loss white',100*(ok[:,:,1,0]-ok[:,:,0,1]),None),('extra loss speech',100*(ok[:,:,2,0]-ok[:,:,0,2]),None)]:
        point=avg(x);draws=boot(x)
        if den is not None:point/=avg(den);draws/=boot(den)
        lo,hi=np.percentile(draws,[2.5,97.5])
        rows.append(dict(dataset=ds,metric=key,score=point,low=lo,high=hi))
df=pd.DataFrame(rows)
df.to_csv(R/'holdout_paths.csv',index=False)
print(df.round(2).to_string(index=False))
