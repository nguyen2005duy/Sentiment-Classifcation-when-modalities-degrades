from utility_grad import prep,R,E,torch,b,np,sources,sys,subprocess
def fit():
    f=np.load(R/'protect_fit.npz')
    a=np.load(E/'directional_inputs.npz')
    np.testing.assert_array_equal(a['ids'][a['fit']],np.load(R/'submission_benchmark.npz')['fit_ids'])
    x=a['a_clean'][a['fit']].astype(float)
    def inside(q):
        A=f['U']@q
        return (q@A.T@np.linalg.inv(A@A.T))[:,1]
    w=np.stack([inside(f['Q']),inside(f['random'])],axis=1)
    np.testing.assert_allclose(f['U']@w,[[0,0],[1,1]],atol=1e-9)
    np.testing.assert_allclose((w*f['detectors'][:,[0,2]]).sum(0),0,atol=1e-9)
    c=np.quantile((x-f['mean'])@w,.95,axis=0)
    assert (c<1).all()
    np.savez(R/'agree_fit.npz',**dict(f),inside=w,inside_cut=c)
def corrections(a,f):
    raw=(a-f['mean'])@f['detectors']
    low=((raw-f['cuts'])/(1-f['cuts'])).clip(0,1)
    high=(((a-f['mean'])@f['inside']-f['inside_cut'])/(1-f['inside_cut'])).clip(0,1)
    l=low[:,:,0];h=high[:,:,0];joint=np.minimum(l,h)
    coef=[joint/2,l/2,h/2,joint,low[:,:,1]/2,np.minimum(low[:,:,2],high[:,:,1])/2]
    views=[a]+[a-u[:,:,None]*f['U'][1] for u in coef]
    return views,np.stack([joint,l,h],axis=-1),raw
def worker(src):
    z,t,u,a,v=prep(src)
    n,H=t.shape[:2]
    f=np.load(R/'agree_fit.npz')
    assert set(f['source']).isdisjoint(z['source'])
    views,score,raw=corrections(a,f)
    T={str(h):((t[:,h]+u[:,h])/2).copy() for h in range(H)}
    A={str(k)+str(h):x[:,h].astype('float32') for k,x in enumerate(views) for h in range(H)}
    inp=b.Inputs(T,A,{'mask':v},torch.device('cpu'))
    p=np.empty((2,6,len(views),H,n))
    for i,arch in enumerate(['TMC','Softmax']):
        for j,seed in enumerate(range(42,48)):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            for k,h in np.ndindex(len(views),H):
                x=b.infer(net,inp,np.arange(n),('mask',str(k)+str(h),str(h))).astype(float)
                p[i,j,k,h]=x[:,1]/x.sum(1)
        print(src,arch)
    z0=np.load(R/f'coupling_{src}.npz')
    np.testing.assert_array_equal(z['ids'],z0['ids'])
    np.testing.assert_allclose(p[:,:,0],z0['p'][:,:,1],atol=1e-6)
    np.savez_compressed(R/f'agree_{src}.npz',p=p,ids=z['ids'],score=score,raw=raw)
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:
        fit()
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,s]) for s in sources]
        assert all(code==0 for code in [j.wait() for j in jobs])
