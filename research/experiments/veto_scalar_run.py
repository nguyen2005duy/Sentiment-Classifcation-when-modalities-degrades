from agree_run import prep,corrections,R,E,b,torch,sys,np,sources
from scipy.special import logit
z,t,u,a,v=prep('utility')
n=len(t)
assert set(z['ids'])<=set(np.load(R/'submission_benchmark.npz')['calibration_ids'])
inp=b.Inputs({'mid':((t[:,2]+u[:,2])/2).copy()},{'speech':a[:,2].copy(),'original':a[:,0].copy()},{'mask':v},torch.device('cpu'))
raw=np.empty((2,6,2,n))
for i,arch in enumerate(['TMC','Softmax']):
    for j,seed in enumerate(range(42,48)):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
        for k,mode in enumerate(['speech','original']):
            x=b.infer(net,inp,np.arange(n),('mask',mode,'mid')).astype(float)
            raw[i,j,k]=x[:,1]/x.sum(1)
ref=np.load(R/'coupling_utility.npz')
np.testing.assert_array_equal(z['ids'],ref['ids'])
np.testing.assert_allclose(raw[:,:,0],ref['p'][:,:,1,2],atol=1e-6)
fit=np.load(R/'agree_fit.npz')
alpha=(logit(raw[:,:,0])-logit(raw[:,:,1])).mean(-1)/2
np.savez(R/'veto_scalar_fit.npz',p=raw,alpha=alpha,source=z['source'],ids=z['ids'])
print('training log odds',alpha)
for src in sources+['lock','sibling']:
    if src=='lock':
        f=np.load(E/'babble_speech/projected.npz');a=f['audio'][:,None]
    elif src=='sibling':
        f=np.load(E/'sibling_speech/projected.npz');a=f['a']
    else:
        f,_,_,a,_=prep(src)
    z0=np.load(R/f'veto_{src}.npz')
    np.testing.assert_array_equal(z0['ids'],f['ids'])
    assert not set(z['source'])&set(z0['source'])
    r=(a-fit['mean'])@fit['iso'][:,1]
    coef=((r-fit['cuts'][1])/(1-fit['cuts'][1])).clip(0,1)
    np.savez_compressed(R/f'veto_scalar_{src}.npz',ids=f['ids'],coef=coef.T)
