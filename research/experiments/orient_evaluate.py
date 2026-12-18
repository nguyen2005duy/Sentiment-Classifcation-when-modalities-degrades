from orient_train import b,root,R,torch,np,methods,dest
d=np.load(root/'experiments/paired_training/test.npz')
ref=np.load(R/'joint_speech.npz')
keys=['ids','dataset','label','source']
for k in keys:np.testing.assert_array_equal(d[k],ref[k])
inp=b.Inputs(*[{str(j):d[k][:,j].copy() for j in range(3)} for k in ['t','a']],{'s1':d['v']},torch.device('cpu'))
names=['base']+methods+['shared']
p=np.empty((2,6,len(names),3,3,len(d['ids']),2),dtype=np.float32)
for i,arch in enumerate(ref['arch']):
    for j,s in enumerate(range(42,48)):
        streams=set()
        for k,m in enumerate(names):
            path=(R/'paired_runs' if m=='shared' else dest if k else R/'mosi_models')/f'{arch}_{s}_{m}.pt'
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            if k:
                with np.load(path.with_suffix('.npz')) as f:streams.add(str(f['digest']))
            for h,t in np.ndindex(3,3):
                p[i,j,k,h,t]=b.infer(net,inp,np.arange(len(d['ids'])),('s1',str(h),str(t)))
        assert len(streams)==1
        np.testing.assert_allclose(p[i,j,0],ref['p'][i,j,0],atol=1e-5)
        print(arch,s,'baseline replicated and streams matched')
assert p.min()>=0
np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
np.savez_compressed(R/'orient_probe.npz',p=p,method=names,**{k:ref[k] for k in keys+['arch','seed','noise']})
