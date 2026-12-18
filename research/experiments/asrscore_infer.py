from babble_features import R,b,torch,root,np,sys,json
src=sys.argv[1];E=root/'experiments';folder=E/'asrscore'
train=src=='utility'
z=np.load(R/('coupling_utility.npz' if train else f'veto_{src}.npz'))
q=dict(np.load(folder/f'{src}_joined.npz'))
v=np.load(E/f'{src}_speech/projected.npz')
for u in [q,v]:np.testing.assert_array_equal(z['ids'],u['ids'])
x=v['t'][:,:,:2].copy()
changes=json.loads((folder/f'{src}_changes.json').read_text())
new=np.load(folder/f'{src}_new.npz')['t']
for (i,h,o,_),row in zip(changes,new,strict=True):
    assert q['changed'][o,h,i]
    x[i,h,o]=row
assert q['changed'].sum()==len(new)
n,H=x.shape[:2]
T={(j,h):a[:,h].copy() for j,a in enumerate([x[:,:,0],x.mean(2),x[:,:,1]]) for h in range(H)}
inp=b.Inputs(T,{h:v['a'][:,h].copy() for h in range(H)},{'mask':v['v']},torch.device('cpu'))
p=np.empty((2,6,3,H,n))
for i,arch in enumerate(['TMC','Softmax']):
    for j,seed in enumerate(range(42,48)):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{seed}_base.pt',map_location='cpu',weights_only=True))
        for m,h in np.ndindex(3,H):
            a=b.infer(net,inp,np.arange(n),('mask',h,(m,h))).astype(float)
            p[i,j,m,h]=a[:,1]/a.sum(1)
old=z['p'][:,:,:3] if train else z['p'][:,:,0]
for m,ch in enumerate([q['changed'][0],q['changed'].any(0),q['changed'][1]]):
    np.testing.assert_allclose(p[:,:,m][...,~ch],old[:,:,m][...,~ch],atol=1e-6)
assert np.isfinite(p).all()
q.update(p=p,label=z['label'])
if not train:q.update(beam=z['beam'])
np.savez_compressed(R/f'asrscore_{src}.npz',**q)
print(src,'predictions',p.shape,'new transcripts',len(new))
