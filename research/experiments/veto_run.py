from agree_run import prep,corrections,R,E,b,torch,sys,np,subprocess,sources
def extra():
    import lock_data as d
    tx=[]
    ids,_,_,_,_,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx)
    for ix,k in [(fit,'fit_ids'),(cal,'calibration_ids'),(val,'validation_ids'),(test,'sample_id')]:
        np.testing.assert_array_equal(ids[ix],d.ref[k])
    bank=np.load(d.cache/'projected.npz')
    z=np.load(R/'lock_predictions.npz')
    np.testing.assert_array_equal(z['ids'],bank['ids'])
    batches=[]
    for i in range(0,384,24):
        with np.load(d.dest/f'text_{i:04}.npz') as f:
            np.testing.assert_array_equal(f['ids'],z['ids'][i:i+24])
            batches.append(f['x'])
    t=tx[1].transform(tx[0].transform(np.concatenate(batches).reshape(-1,2181))).reshape(384,4,256).astype('float32')
    V=np.concatenate([v['s1'][d.z['ix'][:256]],d.mz['vision'][d.mi,1]])
    orig=np.concatenate([d.z['audio'][:256,0],d.mz['audio'][d.mi,0]])
    return z,t[:,0,None],t[:,1,None],bank['audio'][:,None],V,orig
def run(src):
    if src=='lock':z,t,u,a,v,orig=extra()
    else:
        _,t,u,a,v=prep(src)
        z=np.load(R/f'coupling_{src}.npz')
        orig=a[:,0]
    fit=np.load(R/'agree_fit.npz')
    assert set(z['source']).isdisjoint(fit['source'])
    n,H=t.shape[:2]
    views,_,_=corrections(a,fit)
    T={str(k)+str(h):x[:,h].copy() for k,x in enumerate([t,(t+u)/2,u]) for h in range(H)}
    A={str(k)+str(h):x[:,h].astype('float32') for k,x in enumerate([a,views[5],np.broadcast_to(orig[:,None],a.shape)]) for h in range(H)}
    inp=b.Inputs(T,A,{'mask':v},torch.device('cpu'))
    p=np.empty((2,6,4,3,H,n))
    for i,arch in enumerate(['TMC','Softmax']):
        for j,seed in enumerate(range(42,48)):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            for k,l,h in np.ndindex(4,3,H):
                x=b.infer(net,inp,np.arange(n),('mask',str(k)+str(h) if k<3 else None,str(l)+str(h))).astype(float)
                p[i,j,k,l,h]=x[:,1]/x.sum(1)
        print(src,arch)
    if src=='lock':
        get=lambda k:z['p'][:,:,list(z['method']).index(k),None]
        ref=[get(k) for k in ['observed','simple','reference','mute']]
        beam=get('beam')
        np.testing.assert_allclose(p[:,:,0,0],get('first'),atol=1e-6)
        np.testing.assert_allclose(p[:,:,0,2],get('second'),atol=1e-6)
    else:
        ref=[z['p'][:,:,1],np.load(R/f'agree_{src}.npz')['p'][:,:,5],np.load(R/f'coupling_clean_{src}.npz')['p'],z['p'][:,:,4]]
        beam=z['beam'] if 'beam' in z else None
        np.testing.assert_allclose(p[:,:,0],z['p'][:,:,:3],atol=1e-6)
    np.testing.assert_allclose(p[:,:,:,1],np.stack(ref,2),atol=1e-6)
    vals={k:z[k] for k in ['source','label','ids','dataset']}
    if beam is not None:vals['beam']=beam
    np.savez_compressed(R/f'veto_{src}.npz',p=p,**vals)
if __name__=='__main__':
    if len(sys.argv)>1:run(sys.argv[1])
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,s]) for s in sources+['lock']]
        assert all(code==0 for code in [j.wait() for j in jobs])
