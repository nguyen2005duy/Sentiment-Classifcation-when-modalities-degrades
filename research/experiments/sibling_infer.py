from agree_run import prep,corrections,R,E,b,torch,sys,np,subprocess,sources
def infer():
    z=np.load(E/'sibling_speech/projected.npz')
    t,u,L,U=z['t'].transpose(2,0,1,3)
    a=z['a'];v=z['v'];orig=a[:,0]
    fit=np.load(R/'agree_fit.npz')
    assert set(z['source']).isdisjoint(fit['source'])
    n,H=t.shape[:2]
    views,_,_=corrections(a,fit)
    T={str(k)+str(h):x[:,h].copy() for k,x in enumerate([t,(t+u)/2,u]) for h in range(H)}
    T.update({f"b{h}":((L[:,h]+U[:,h])/2).copy() for h in range(H)})
    A={str(k)+str(h):x[:,h].astype('float32') for k,x in enumerate([a,views[5],np.broadcast_to(orig[:,None],a.shape)]) for h in range(H)}
    inp=b.Inputs(T,A,{'mask':v},torch.device('cpu'))
    p=np.empty((2,6,4,3,H,n))
    beam=np.empty((2,6,H,n))
    for i,arch in enumerate(['TMC','Softmax']):
        for j,seed in enumerate(range(42,48)):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            for k,l,h in np.ndindex(4,3,H):
                x=b.infer(net,inp,np.arange(n),('mask',str(k)+str(h) if k<3 else None,str(l)+str(h))).astype(float)
                p[i,j,k,l,h]=x[:,1]/x.sum(1)
            for h in range(H):
                x=b.infer(net,inp,np.arange(n),('mask','0'+str(h),'b'+str(h))).astype(float)
                beam[i,j,h]=x[:,1]/x.sum(1)
        print('sibling',arch)
    np.testing.assert_allclose(p[:,:,0,:,0],p[:,:,2,:,0],atol=1e-8)
    assert np.isfinite(p).all() and np.isfinite(beam).all()
    np.savez_compressed(R/'veto_sibling.npz',p=p,beam=beam,**{k:z[k] for k in ['source','label','ids','dataset']})
if __name__=='__main__':infer()
