from train_directional import b,cache,root,R,torch,np
import pandas as pd
ref=np.load(R/'submission_benchmark.npz')
d=np.load(cache)
index={k:i for i,k in enumerate(d['ids'])}
cal=np.array([index[k] for k in ref['calibration_ids']])
assert len(cal)==1182 and not set(cal)&set(np.r_[d['fit'],d['test'],d['val']])
np.testing.assert_array_equal(d['ids'][d['fit']],ref['fit_ids'])
ci=b.Inputs(*[{k[2:]:d[k] for k in d.files if k.startswith(prefix+'_')} for prefix in 'tav'],torch.device('cpu'))
mosi=np.load(root/'experiments/mosi_speech/projected.npz')
mi=b.Inputs({'0':mosi['text'][:,0].copy()},{str(h):mosi['audio'][:,h].copy() for h in range(2)},{'s1':mosi['vision'][:,1].copy()},torch.device('cpu'))
methods=['ratio','confidence','movement','random']
def rates(p,r):
    return np.stack([np.abs(p-r)/(np.abs(p-.5)+1e-6),-np.abs(p-.5),np.abs(p-r)])
th=np.empty((2,6,3))
mu=np.empty((2,6,2,656))
for i,arch in enumerate(['TMC','Softmax']):
    for j,s in enumerate(range(42,48)):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{s}_base.pt',map_location='cpu',weights_only=True))
        p,r=[b.infer(net,ci,cal,('s1','muffled',k))[:,1].astype(float) for k in ['whisper',None]]
        th[i,j]=np.quantile(rates(p,r),.75,axis=1)
        for h in range(2):mu[i,j,h]=b.infer(net,mi,np.arange(656),('s1',str(h),None))[:,1]
pd.DataFrame([dict(arch=a,seed=j+42,**dict(zip(methods[:3],th[i,j]))) for i,a in enumerate(['TMC','Softmax']) for j in range(6)]).to_csv(R/'redecode_thresholds.csv',index=False)
for name in ['alignment','alignment_mosi']:
    z=np.load(R/f'{name}.npz')
    if name=='alignment':
        ab=np.load(R/'offset.npz')
        np.testing.assert_array_equal(ab['ids'],z['ids'])
        r=ab['p'][:,:,5,:,:,1]
        condition=z['noise']
        dataset=z['dataset']
        start=0
    else:
        np.testing.assert_array_equal(z['ids'],mosi['ids'])
        r=mu;dataset=np.full(len(mosi['ids']),'CMU-MOSI')
        condition=['original','white'];start=1
    assert list(z['method'][:2])==['matched','blend']
    p=z['p'][:,:,0,start:,:,1]
    q=z['p'][:,:,1,start:,:,1]
    vals=rates(p,r).transpose(1,2,0,3,4)
    rng=np.random.default_rng(22194)
    random=rng.random((*p.shape[:2],1,*p.shape[2:]))
    scores=np.concatenate([vals,random],2)
    thresholds=np.concatenate([th,np.full((2,6,1),.75)],2)
    select=scores>thresholds[:,:,:,None,None]
    top=np.zeros_like(select)
    for ds in np.unique(dataset):
        ix=np.flatnonzero(dataset==ds)
        order=np.argsort(-scores[...,ix],axis=-1,kind='stable')
        top[...,ix]=np.argsort(order,axis=-1)<round(len(ix)/4)
    gate=np.concatenate([np.zeros_like(select[:,:,:1]),np.ones_like(select[:,:,:1]),select,top],2)
    output=np.where(gate,q[:,:,None],p[:,:,None])
    np.savez_compressed(R/f'redecode_{name}.npz',p=output,gate=gate,condition=condition,dataset=dataset,
        method=['never','always']+methods+['batch_'+m for m in methods],muted=r,**{k:z[k] for k in ['ids','source','label','arch','seed']})
    print(name,output.shape)
