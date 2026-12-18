"""Projection audit and inference over fixed paired models. No test fitting."""
from offset_matched import *
import pandas as pd,time
tx=[]
oid,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx)
np.testing.assert_array_equal(oid[fit],ref['fit_ids'])
np.testing.assert_array_equal(oid[test][selected],sids)
d=np.load(root/'experiments/paired_training/test.npz')
joint=np.load(R/'joint_speech.npz')
for key in ['ids','source','dataset','label']:np.testing.assert_array_equal(d[key],joint[key])
np.testing.assert_array_equal(d['ids'],sids)
old=root/'experiments/joint_speech'
features=[];audit=[]
for start in range(0,len(sids),16):
    path=dest/f'text_{start:04}.npz'
    for _ in range(3600):
        if path.exists():break
        time.sleep(1)
    with np.load(path) as part,np.load(old/path.name) as prev:
        np.testing.assert_array_equal(part['ids'],sids[start:start+16])
        np.testing.assert_array_equal(part['hashes'],prev['hashes'])
        features.append(part['x'])
        for i in range(start,min(len(sids),start+16),8):
            filename=f'decode_{i:04}.json'
            left,right=[json.loads((folder/filename).read_text()) for folder in [old,dest]]
            for j,(l,r) in enumerate(zip(left,right)):
                assert l['sid']==r['sid']==sids[i+j] and l['words']==r['words']
                np.testing.assert_array_equal(r['hashes'],part['hashes'][i+j-start])
                assert l['hashes']==r['hashes']
                for h,c in enumerate(joint['noise']):
                    audit.append(dict(sample_id=l['sid'],dataset=d['dataset'][i+j],noise=c,sha=l['hashes'][h],words=l['words'],
                                      errors=l['errors'][h],shift_errors=r['errors'][h],changed=int(normalize_text(l['text'][h])!=normalize_text(r['text'][h]))))
    print('verified',start+len(features[-1]))
assert len(audit)==3*len(sids)
pd.DataFrame(audit).to_csv(R/'alignment_audit.csv',index=False)
X=tx[1].transform(tx[0].transform(np.concatenate(features).reshape(-1,2181))).reshape(len(sids),3,-1).astype('float32')
np.savez(dest/'projected.npz',ids=sids,t=X)

other=np.load(root/'experiments/offset_speech/projected.npz')
np.testing.assert_array_equal(other['ids'],sids)
shift=other['t']
orig=d['t']
T={str(k)+str(j):x[:,j].copy() for k,x in enumerate([X,shift,.5*(X+shift),orig,.5*(X+orig),.5*(orig+shift)]) for j in range(3)}
inp=b.Inputs(T,{str(j):d['a'][:,j].copy() for j in range(3)},{'s1':d['v']},torch.device('cpu'))
methods=['matched','blend','shift','mean','archived','repeat_blend','archive_shift','repeat_mean']
P=np.empty((2,6,len(methods),3,len(sids),2),np.float64)
prior=np.load(R/'offset.npz')['p']
for i,arch in enumerate(joint['arch']):
    for j,s in enumerate(joint['seed']):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{s}_base.pt',map_location='cpu',weights_only=True))
        for h in range(3):
            def infer(k):
                x=b.infer(net,inp,np.arange(len(sids)),('s1',str(h),str(k)+str(h))).astype(float)
                return x/x.sum(1,keepdims=True)
            p,q,blend,old,repeated,orig_shift=map(infer,range(6))
            np.testing.assert_allclose([q,old,orig_shift],prior[i,j,[2,0,4],h],atol=1e-6)
            P[i,j,:,h]=np.stack([p,blend,q,(p+q)/2,old,repeated,orig_shift,(p+old)/2])
        print(arch,s)
np.savez_compressed(R/'alignment.npz',p=P,method=methods,**{k:joint[k] for k in ['ids','source','label','dataset','arch','seed','noise']})
