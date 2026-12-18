from repair_run import E,R,np,torch,b,inputs,sys,subprocess
from repair_analysis import sources
def prep(src):
    if src=='utility':
        z=np.load(E/'utility_speech/projected.npz')
        return z,z['t'][:,:,0],z['t'][:,:,1],z['a'],z['v']
    z,t,a,v=inputs(src)
    raw=np.load(E/({'beam':'offset_speech','holdout':'holdout_speech','alignment_mosi':'alignment_mosi'}[src])/'projected.npz')
    np.testing.assert_array_equal(raw['ids'],z['ids'])
    return z,t,raw['t'] if src=='beam' else raw['t'][:,:,1],a,v
def worker(src):
    z,t,u,a,v=prep(src)
    n,H=t.shape[:2]
    T={str(k)+str(h):x[:,h].copy() for k,x in enumerate([t,(t+u)/2,u]) for h in range(H)}
    inp=b.Inputs(T,{str(h):a[:,h].copy() for h in range(H)},{'mask':v},torch.device('cpu'))
    pred=np.empty((2,6,3,H,n));G=np.empty((2,6,2,H,n,256),'float32')
    for i,arch in enumerate(['TMC','Softmax']):
        for j,seed in enumerate(range(42,48)):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            net.eval().requires_grad_(False)
            for k,h in np.ndindex(3,H):
                for l in range(0,n,256):
                    sl=slice(l,l+256)
                    x,*rest=inp.batch(np.arange(n)[sl],'mask',str(h),str(k)+str(h))
                    out=net(x.requires_grad_(True),*rest)['probs'].double()
                    pred[i,j,k,h,sl]=(out[:,1]/out.sum(1)).detach().numpy()
                    if k!=1:
                        loss=(out[:,1].log()-out[:,0].log()).sum()
                        G[i,j,k//2,h,sl]=torch.autograd.grad(loss,x)[0].numpy()
        print(src,arch)
    assert np.isfinite(G).all() and np.isfinite(pred).all()
    if src!='utility':np.testing.assert_allclose(pred,z['p'][:,:,:3,-H:,:,1],atol=2e-6)
    np.savez(E/f'utility_speech/grad_{src}.npz',p=pred,g=G,ids=z['ids'],source=z['source'],label=z['label'],
             dataset=z['dataset'] if 'dataset' in z else np.full(n,'CMU-MOSI'))
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,s]) for s in sources]
        assert all(code==0 for code in [j.wait() for j in jobs])
