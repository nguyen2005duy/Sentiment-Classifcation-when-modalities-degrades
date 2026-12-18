from offset_mosi import *
import run_submission_benchmark as b
from run_real_masked_asr_eval_gpu import normalize_text
from run_paired_whisper_wer import Levenshtein
import time,pandas as pd
R=b.STEM.parent
tx=[]
oid,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx)
np.testing.assert_array_equal(oid[fit],np.load(R/'submission_benchmark.npz')['fit_ids'])
z=np.load(cache/'projected.npz')
ref=np.load(R/'mosi_transfer.npz')
np.testing.assert_array_equal(z['ids'],ids)
for k,v in [('sample_id',ids),('source',z['source']),('label',z['label'])]:np.testing.assert_array_equal(ref[k],v)
raw=[];audit=[]
for i in range(0,656,16):
    path=dest/f'text_{i:04}.npz'
    for _ in range(3600):
        if path.exists():break
        time.sleep(1)
    with np.load(path) as part:
        np.testing.assert_array_equal(part['ids'],ids[i:i+16])
        np.testing.assert_array_equal(part['hashes'],z['hashes'][i:i+16])
        raw.append(part['x'])
    for j in [i,i+8]:
        for k,r in enumerate(json.loads((dest/f'decode_{j:04}.json').read_text())):
            idx=j+k
            assert r['sid']==ids[idx]
            np.testing.assert_array_equal(r['hashes'],z['hashes'][idx])
            target=normalize_text(rows[idx]['text'])
            for h,name in enumerate(['original','white']):
                l,u=map(normalize_text,r['text'][2*h:2*h+2])
                audit.append(dict(sid=ids[idx],condition=name,words=len(target),errors=Levenshtein.distance(target,l),
                                  shifted_errors=Levenshtein.distance(target,u),changed=int(l!=u),sha=r['hashes'][h]))
    print('validated',i+16)
pd.DataFrame(audit).to_csv(R/'alignment_mosi_audit.csv',index=False)
raw=np.concatenate(raw)
assert raw.shape==(656,4,2181)
new=tx[1].transform(tx[0].transform(raw.reshape(-1,2181))).reshape(656,2,2,256).astype('float32')
save(dest/'projected.npz',ids=ids,t=new)
p,q=new[:,:,0],new[:,:,1]
old=z['text'][:,1:]
names=['matched','blend','shift','mean','archived','repeat_blend','archive_shift','repeat_mean']
T={str(k)+str(h):x[:,h].copy() for h in range(2) for k,x in enumerate([p,q,(p+q)/2,old,(p+old)/2,(q+old)/2])}
T['reference']=z['text'][:,0].copy()
inp=b.Inputs(T,*[{str(j):z[key][:,j].copy() for j in range(2)} for key in ['audio','vision']],torch.device('cpu'))
P=np.empty((2,6,len(names),3,656,2),float)
conditions=['clean','original','joint']
for i,arch in enumerate(ref['arch']):
    for j,s in enumerate(ref['seed']):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{s}_base.pt',map_location='cpu',weights_only=True))
        clean=b.infer(net,inp,np.arange(len(ids)),('0','0','reference'))
        np.testing.assert_allclose(clean,ref['probabilities'][i,j,0,0],atol=1e-5)
        P[i,j,:,0]=clean
        for h in range(2):
            def infer(k):
                x=b.infer(net,inp,np.arange(len(ids)),('1',str(h),str(k)+str(h))).astype(float)
                return x/x.sum(1,keepdims=True)
            a,u,blend,o,repeated,archshift=map(infer,range(6))
            np.testing.assert_allclose(o,ref['probabilities'][i,j,0,[2,5][h]],atol=1e-5)
            P[i,j,:,h+1]=np.stack([a,blend,u,(a+u)/2,o,repeated,archshift,(a+o)/2])
        print(arch,s)
np.savez_compressed(R/'alignment_mosi.npz',p=P,method=names,condition=conditions,arch=ref['arch'],seed=ref['seed'],ids=ids,label=z['label'],source=z['source'])
