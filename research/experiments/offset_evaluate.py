"""Projection audit and inference over fixed paired models. No test fitting."""
from offset_decode import *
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
pd.DataFrame(audit).to_csv(R/'offset_audit.csv',index=False)
X=tx[1].transform(tx[0].transform(np.concatenate(features).reshape(-1,2181))).reshape(len(sids),3,-1).astype('float32')
np.savez(dest/'projected.npz',ids=sids,t=X)
T={str(k)+str(j):x[:,j].copy() for k,x in enumerate([d['t'],X,.5*(X+d['t'])]) for j in range(3)}
inp=b.Inputs(T,{str(j):d['a'][:,j].copy() for j in range(3)},{'s1':d['v']},torch.device('cpu'))
methods=['base','median','offset','mean','embedding','no_text','three_mean','neutral','base_av']
P=np.empty((2,6,len(methods),3,len(sids),2),np.float64)
for i,arch in enumerate(joint['arch']):
    for j,s in enumerate(joint['seed']):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{s}_base.pt',map_location='cpu',weights_only=True))
        for h in range(3):
            def infer(k):
                x=b.infer(net,inp,np.arange(len(sids)),('s1',str(h),None if k is None else str(k)+str(h))).astype(float)
                return x[:,1]/x.sum(1)
            p,q,e,r=map(infer,[0,1,2,None])
            np.testing.assert_allclose(p,joint['p'][i,j,0,h,h,:,1],atol=1e-5)
            median=np.clip(r,np.minimum(p,q),np.maximum(p,q))
            neutral=np.clip(.5,np.minimum(p,q),np.maximum(p,q))
            neutral=np.where(neutral==.5,(p+q)/2,neutral)
            val=np.stack([p,median,q,(p+q)/2,e,r,(p+q+r)/3,neutral,(p+r)/2])
            P[i,j,:,h]=np.stack([1-val,val],-1)
        print(arch,s)
np.savez_compressed(R/'offset.npz',p=P,method=methods,**{k:joint[k] for k in ['ids','source','label','dataset','arch','seed','noise']})
