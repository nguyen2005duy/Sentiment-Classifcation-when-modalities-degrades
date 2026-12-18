from beam_decode import *
import pandas as pd
tx=[]
oid,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx)
np.testing.assert_array_equal(oid[fit],ref['fit_ids'])
np.testing.assert_array_equal(oid[test][selected],sids)
d=np.load(root/'experiments/paired_training/test.npz')
align=np.load(R/'alignment.npz')
for key in ['ids','source','dataset','label']:np.testing.assert_array_equal(d[key],align[key])
np.testing.assert_array_equal(d['ids'],sids)
folders=[root/'experiments'/k for k in ['offset_matched','offset_speech']]
features=[];audit=[]
for start in range(0,len(sids),16):
    path=dest/f'text_{start:04}.npz'
    for _ in range(3600):
        if path.exists():break
        time.sleep(1)
    with np.load(path) as part,np.load(folders[0]/path.name) as prev:
        np.testing.assert_array_equal(part['ids'],sids[start:start+16])
        np.testing.assert_array_equal(part['hashes'],prev['hashes'])
        features.append(part['x'])
        for i in range(start,min(len(sids),start+16),8):
            raw=[json.loads((folder/f'decode_{i:04}.json').read_text()) for folder in folders+[dest]]
            for j,(l,u,r) in enumerate(zip(*raw,strict=True)):
                assert l['sid']==r['sid']==u['sid']==sids[i+j]
                np.testing.assert_array_equal(r['hashes'],part['hashes'][i+j-start])
                assert l['hashes']==r['hashes']==u['hashes']
                target=normalize_text(man[r['sid']]['transcript'])
                for h,c in enumerate(align['noise']):
                    x,y,z,w=map(normalize_text,[l['text'][h],u['text'][h],*r['text'][2*h:2*h+2]])
                    audit.append(dict(sample_id=l['sid'],dataset=d['dataset'][i+j],noise=c,sha=l['hashes'][h],words=len(target),
                               greedy=l['errors'][h],shift=u['errors'][h],top=Levenshtein.distance(target,z),runner=Levenshtein.distance(target,w),
                               align_change=int(x!=y),beam_change=int(z!=w),align_distance=Levenshtein.distance(x,y),beam_distance=Levenshtein.distance(z,w)))
    print('verified',start+len(features[-1]))
assert len(audit)==3*len(sids)
pd.DataFrame(audit).to_csv(R/'beam_audit.csv',index=False)
X=tx[1].transform(tx[0].transform(np.concatenate(features).reshape(-1,2181))).reshape(len(sids),3,2,256).astype('float32')
np.savez(dest/'projected.npz',ids=sids,t=X)
g,u=[np.load(folder/'projected.npz')['t'] for folder in folders]
T={str(k)+str(j):x[:,j].copy() for k,x in enumerate([X[:,:,0],X[:,:,1],X.mean(2),g,.5*(g+u)]) for j in range(3)}
inp=b.Inputs(T,{str(j):d['a'][:,j].copy() for j in range(3)},{'s1':d['v']},torch.device('cpu'))
methods=['matched','blend','shift','mean','repeat_blend','beam_first','beam_second','beam_embed','beam_mean']
P=np.empty((2,6,len(methods),3,len(sids),2),np.float64)
P[:,:,:5]=align['p'][:,:,[0,1,2,3,5]]
for i,arch in enumerate(align['arch']):
    for j,s in enumerate(align['seed']):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{s}_base.pt',map_location='cpu',weights_only=True))
        for h in range(3):
            def infer(k):
                x=b.infer(net,inp,np.arange(len(sids)),('s1',str(h),str(k)+str(h))).astype(float)
                return x/x.sum(1,keepdims=True)
            a,q,e,m,blend=map(infer,range(5))
            np.testing.assert_allclose([m,blend],P[i,j,:2,h],atol=1e-6)
            P[i,j,5:,h]=np.stack([a,q,e,(a+q)/2])
        print(arch,s)
np.savez_compressed(R/'beam.npz',p=P,method=methods,**{k:align[k] for k in ['ids','source','label','dataset','arch','seed','noise']})
