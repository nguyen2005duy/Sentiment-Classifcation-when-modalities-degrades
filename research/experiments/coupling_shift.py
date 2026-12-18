from utility_grad import prep,R,E,torch,b,np,sources,sys,subprocess
def fit():
    z=np.load(E/'utility_speech/projected.npz')
    assert set(z['ids'])<=set(np.load(R/'submission_benchmark.npz')['calibration_ids'])
    x=z['a'].astype(float);means=x.mean(0);U=means[1:]-means[0]
    residual=(x-means).reshape(-1,192)
    C=residual.T@residual
    reg=np.trace(C)/192
    B=np.linalg.solve(C+np.eye(192)*reg,U.T)
    dual=B@np.linalg.inv(U@B)
    iso=U.T@np.linalg.inv(U@U.T)
    for d in [dual,iso]:np.testing.assert_allclose(U@d,np.eye(2),atol=1e-9)
    np.savez(R/'coupling_shift_fit.npz',ids=z['ids'],source=z['source'],U=U,mean=means[0],dual=dual,iso=iso,ridge=reg)
def worker(src):
    z,t,u,a,v=prep(src)
    n,H=t.shape[:2]
    f=np.load(R/'coupling_shift_fit.npz')
    assert set(f['source']).isdisjoint(z['source'])
    U=f['U'];score=((a-f['mean'])@f['dual']).clip(0,1)
    iso=((a-f['mean'])@f['iso']).clip(0,1)
    views=[a,a-score[:,:,1,None]*U[1],a-score[:,:,0,None]*U[0],a-score@U,a-iso[:,:,1,None]*U[1],a-U[1]]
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
    np.savez_compressed(R/f'coupling_shift_{src}.npz',p=p,ids=z['ids'],score=score,iso=iso)
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:
        fit()
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,s]) for s in sources]
        assert all(code==0 for code in [j.wait() for j in jobs])
