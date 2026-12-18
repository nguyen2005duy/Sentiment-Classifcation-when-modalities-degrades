from agree_run import R,E,b,torch,np
torch.set_num_threads(1)
z=np.load(E/'severity_speech/projected.npz')
ref=np.load(R/'veto_severity.npz')
for key in ['ids','source','dataset','label']:np.testing.assert_array_equal(z[key],ref[key])
t,u,L,U=z['t'].transpose(2,0,1,3)
T={(m,h):x[:,h].copy() for m,x in enumerate([t,u,(t+u)/2,(L+U)/2]) for h in range(2)}
A={h:z['a'][:,h].copy() for h in range(2)}
n=len(t)
inp=b.Inputs(T,A,{'mask':z['v']},torch.device('cpu'))
p=np.empty((2,6,4,2,2,n))
for i,arch in enumerate(['TMC','Softmax']):
    for j,seed in enumerate(range(42,48)):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
        for m,h,l in np.ndindex(4,2,2):
            x=b.infer(net,inp,np.arange(n),('mask',l,(m,h))).astype(float)
            p[i,j,m,h,l]=x[:,1]/x.sum(1)
for h in range(2):
    for m,r in enumerate([0,2,1]):
        np.testing.assert_allclose(p[:,:,m,h,h],ref['p'][:,:,0,r,h],atol=1e-7)
    np.testing.assert_allclose(p[:,:,3,h,h],ref['beam'][:,:,h],atol=1e-7)
assert np.isfinite(p).all()
np.savez_compressed(R/'severity_cross.npz',p=p,**{k:z[k] for k in ['ids','source','dataset','label']})
