from utility_grad import prep,R,E,torch,b,np,sources,sys,subprocess
def fit():
    f=np.load(R/'coupling_shift_fit.npz')
    a=np.load(E/'directional_inputs.npz')
    ref=np.load(R/'submission_benchmark.npz')
    np.testing.assert_array_equal(a['ids'][a['fit']],ref['fit_ids'])
    assert set(f['ids'])<=set(ref['calibration_ids']) and not set(f['ids'])&set(ref['fit_ids'])
    x=a['a_clean'][a['fit']].astype(float)
    e,V=np.linalg.eigh(np.cov(x.T))
    k=np.searchsorted(np.cumsum(e[::-1])/e.sum(),.8)+1
    Q=V[:,-k:]
    random=np.linalg.qr(np.random.default_rng(87126).normal(size=Q.shape))[0]
    U=f['U']
    def dual(q):
        B=U-U@q@q.T
        w=(B.T@np.linalg.inv(B@B.T))[:,1]
        np.testing.assert_allclose(q.T@w,0,atol=1e-9)
        np.testing.assert_allclose(U@w,[0,1],atol=1e-9)
        return B[1],w
    v,w=dual(Q);u,r=dual(random)
    detectors=np.stack([w,f['iso'][:,1],r],axis=1)
    cuts=np.quantile((x-f['mean'])@detectors,.95,axis=0)
    assert (cuts<1).all()
    print('rank',k,'relative length',np.linalg.norm(v)/np.linalg.norm(U[1]),'cuts',cuts)
    np.savez(R/'protect_fit.npz',**dict(f),Q=Q,detectors=detectors,cuts=cuts,v=v,u=u,random=random)
def corrections(a,f):
    old=((a-f['mean'])@f['dual'][:,1]).clip(0,1)
    raw=(a-f['mean'])@f['detectors']
    score=((raw-f['cuts'])/(1-f['cuts'])).clip(0,1)
    s=score[:,:,0,None];v=f['v'];U=f['U'][1]
    views=[a,a-s*v,a-s*U,a-old[:,:,None]*v,a-raw[:,:,0,None].clip(0,1)*v,
           a-score[:,:,1,None]*U,a-s*U*np.linalg.norm(v)/np.linalg.norm(U),a-score[:,:,2,None]*f['u']]
    np.testing.assert_allclose((views[1]-a)@f['Q'],0,atol=1e-8)
    return views,score,raw
def worker(src):
    z,t,u,a,v=prep(src)
    n,H=t.shape[:2]
    f=np.load(R/'protect_fit.npz')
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
    np.savez_compressed(R/f'protect_{src}.npz',p=p,ids=z['ids'],score=score,raw=raw)
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:
        fit()
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,s]) for s in sources]
        assert all(code==0 for code in [j.wait() for j in jobs])
