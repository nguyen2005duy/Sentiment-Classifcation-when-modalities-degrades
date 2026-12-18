from utility_grad import prep,R,E,torch,b,np,sources,sys,subprocess
def worker(src):
    z,t,u,a,v=prep(src)
    n,H=t.shape[:2]
    T={str(k)+str(h):x[:,h].copy() for k,x in enumerate([t,(t+u)/2,u]) for h in range(H)}
    inp=b.Inputs(T,{str(h):a[:,h].copy() for h in range(H)},{'mask':v},torch.device('cpu'))
    p=np.empty((2,6,H,n))
    for i,arch in enumerate(['TMC','Softmax']):
        for j,seed in enumerate(range(42,48)):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            for h in range(H):
                x=b.infer(net,inp,np.arange(n),('mask','0','1'+str(h))).astype(float)
                p[i,j,h]=x[:,1]/x.sum(1)
        print(src,arch)
    z0=np.load(R/f'coupling_{src}.npz')
    np.testing.assert_array_equal(z0['ids'],z['ids'])
    np.testing.assert_allclose(p[:,:,0],z0['p'][:,:,1,0],atol=1e-8)
    np.savez_compressed(R/f'coupling_clean_{src}.npz',p=p,ids=z['ids'])
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,s]) for s in sources]
        assert all(code==0 for code in [j.wait() for j in jobs])
