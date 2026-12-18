from train_directional import b,cache,root,R,torch,np
import sys,subprocess
dest=R/'crossed_runs'
dest.mkdir(exist_ok=True)
def worker(seed):
    d=np.load(cache)
    lookup={k:i for i,k in enumerate(d['ids'])}
    for split in ['beam','holdout']:
        z=np.load(R/f'{split}.npz')
        def get(key):
            x=np.load(root/f'experiments/{key}.npz')
            np.testing.assert_array_equal(x['ids'],z['ids'])
            return x
        if split=='beam':
            x=get('paired_training/test')
            g=get('offset_matched/projected')['t']
            u=get('offset_speech/projected')['t']
            a,c=get('beam_speech/projected')['t'].transpose(2,0,1,3)
        else:
            x=get('holdout_speech/projected')
            g,u,a,c=x['t'].transpose(2,0,1,3)
        ix=np.array([lookup[k] for k in z['ids']])
        assert set(ix).isdisjoint(d['fit'])
        np.testing.assert_array_equal(d['y'][ix],z['label'])
        np.testing.assert_array_equal(d['v_s1'][ix],x['v'])
        T={f'{k}_{h}':v[:,h].copy() for k,v in enumerate([g,u,(g+u)/2,a,(a+c)/2]) for h in range(3)}
        inp=b.Inputs(T,{str(h):x['a'][:,h].copy() for h in range(3)},{'mask':x['v'],'visible':d['v_clean'][ix]},torch.device('cpu'))
        methods=['matched','shift','blend','beam_first','beam_embed']
        views=['mask','visible','absent']
        pairs=[(0,0),(1,1),(1,2),(2,1),(2,2)]
        for i,arch in enumerate(z['arch']):
            path=dest/f'{split}_{arch}_{seed}.npz'
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
            p=np.empty((3,5,5,len(ix),2),float)
            for v,k,h in np.ndindex(3,5,5):
                l,r=pairs[h]
                q=b.infer(net,inp,np.arange(len(ix)),(None if v==2 else views[v],str(l),f'{k}_{r}')).astype(float)
                p[v,k,h]=q/q.sum(1,keepdims=True)
            for k,m in enumerate(methods):
                np.testing.assert_allclose(p[0,k,[0,1,4]],z['p'][i,seed-42,list(z['method']).index(m)],atol=1e-6)
            np.savez_compressed(path,p=p,arch=arch,seed=seed,views=views,methods=methods,pairs=pairs,ids=z['ids'])
            print(path.name)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]))
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(i)]) for i in range(42,48)]
        errors=[j.wait() for j in jobs]
        if any(errors):raise RuntimeError(errors)
