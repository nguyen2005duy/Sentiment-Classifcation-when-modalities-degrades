from utility_grad import prep,R,E,torch,b,np,sources,sys,subprocess
def worker(src):
    z,t,u,a,v=prep(src)
    n,H=t.shape[:2]
    T={str(k)+str(h):x[:,h].copy() for k,x in enumerate([t,(t+u)/2,u]) for h in range(H)}
    inp=b.Inputs(T,{str(h):a[:,h].copy() for h in range(H)},{'mask':v},torch.device('cpu'))
    p=np.empty((2,6,11,H,n))
    for i,arch in enumerate(['TMC','Softmax']):
        for j,seed in enumerate(range(42,48)):
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            for h in range(H):
                views=[(vv,aa,str(k)+str(h)) for vv,aa in [('mask',str(h)),('mask',None),(None,str(h))] for k in range(3)]
                views.extend([(None,None,'1'+str(h)),('mask',str(h),None)])
                for c,view in enumerate(views):
                    x=b.infer(net,inp,np.arange(n),view).astype(float)
                    p[i,j,c,h]=x[:,1]/x.sum(1)
        print(src,arch)
    guard=np.load(E/f'utility_speech/grad_{src}.npz')
    np.testing.assert_array_equal(z['ids'],guard['ids'])
    np.testing.assert_allclose(p[:,:,:3],guard['p'],atol=1e-6)
    assert np.all((p>0)&(p<1))
    save={k:guard[k] for k in ['ids','source','dataset','label']}
    if src=='utility':
        assert set(z['ids'])<=set(np.load(R/'submission_benchmark.npz')['calibration_ids'])
    elif 'beam_embed' in z['method']:
        save['beam']=z['p'][:,:,list(z['method']).index('beam_embed'),:,:,1]
    np.savez_compressed(R/f'coupling_{src}.npz',p=p,**save)
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,s]) for s in ['utility']+sources]
        assert all(code==0 for code in [j.wait() for j in jobs])
