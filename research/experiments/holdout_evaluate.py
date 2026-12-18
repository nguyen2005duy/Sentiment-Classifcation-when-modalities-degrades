from holdout_data import *
import pandas as pd
tx=[];ax=[]
oid,ds,label,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx,audio_transform=ax)
for ind,name in [(fit,'fit_ids'),(cal,'calibration_ids'),(val,'validation_ids'),(test,'sample_id')]:
    np.testing.assert_array_equal(oid[ind],ref[name])
lookup={k:j for j,k in enumerate(oid)}
ix=np.array([lookup[k] for k in sids])
assert set(ix).isdisjoint(np.r_[fit,cal,test])
np.testing.assert_array_equal(g[ix],groups)
np.testing.assert_array_equal(ds[ix],datasets)
assert set(ix[datasets=='CMU-MOSEI'])<=set(val)
assert set(ix[datasets=='MELD']).isdisjoint(val)
def wait(path):
    for _ in range(7200):
        if path.exists():return path
        time.sleep(1)
    raise TimeoutError(path)
audio=[];text=[];audit=[]
for start in range(0,len(sids),8):
    with np.load(wait(dest/f'text_{start:04}.npz')) as f:
        np.testing.assert_array_equal(f['ids'],sids[start:start+8])
        text.extend(f['x'])
        for j in range(start,min(len(sids),start+8),4):
            for k,r in enumerate(json.loads((dest/f'decode_{j:04}.json').read_text())):
                i=j+k
                assert r['sid']==sids[i] and len(r['text'])==12
                np.testing.assert_array_equal(f['hashes'][i-start],r['hashes'])
                assert set(r['donors'])<=set(ref['fit_ids']) and len({b.source_group(man[u]) for u in r['donors']})==4
                with np.load(wait(dest/f'audio_{i:04}.npz')) as raw:
                    assert str(raw['sid'])==sids[i] and raw['x'].shape==(3,2052)
                    np.testing.assert_array_equal(raw['hashes'],r['hashes'])
                    np.testing.assert_array_equal(raw['donors'],r['donors'])
                    audio.append(raw['x'])
                target=normalize_text(man[sids[i]]['transcript'])
                for h,c in enumerate(['original','white','speech']):
                    ts=[normalize_text(x) for x in r['text'][4*h:4*h+4]]
                    errs=[Levenshtein.distance(target,l) for l in ts]
                    audit.append(dict(sample_id=sids[i],dataset=datasets[i],source=groups[i],noise=c,sha=r['hashes'][h],
                        words=len(target),greedy=errs[0],shift=errs[1],top=errs[2],runner=errs[3],
                        align_change=int(ts[0]!=ts[1]),beam_change=int(ts[2]!=ts[3])))
    print('verified',len(audio))
assert len(audit)==3*len(sids)
pd.DataFrame(audit).to_csv(R/'holdout_audit.csv',index=False)
def transform(raw,params):
    x=np.stack(raw)
    sc,pc=params
    out=pc.transform(sc.transform(x.reshape(-1,x.shape[-1]))).reshape(len(sids),3,-1,pc.n_components).astype('float32')
    assert np.isfinite(out).all()
    return out
X=transform(text,tx)
A=transform(audio,ax)[:,:,0]
V=v['s1'][ix]
np.savez(dest/'projected.npz',ids=sids,t=X,a=A,v=V)
greedy,shift,first,second=X.transpose(2,0,1,3)
T={str(k)+str(h):x[:,h].copy() for k,x in enumerate([greedy,shift,(greedy+shift)/2,first,second,(first+second)/2]) for h in range(3)}
inp=b.Inputs(T,{str(h):A[:,h].copy() for h in range(3)},{'s1':V},torch.device('cpu'))
methods=['matched','blend','shift','mean','beam_first','beam_second','beam_embed','beam_mean','confidence','ratio']
P=np.empty((2,6,len(methods),3,len(sids),2),np.float64)
gate=np.zeros((2,6,2,3,len(sids)),bool)
muted=np.empty((2,6,3,len(sids)),float)
th=pd.read_csv(R/'redecode_thresholds.csv').set_index(['arch','seed'])
for i,arch in enumerate(['TMC','Softmax']):
    for j,s in enumerate(range(42,48)):
        net=b.MODELS[arch](256,192,128,1,1,1,h=64)
        net.load_state_dict(torch.load(R/'mosi_models'/f'{arch}_{s}_base.pt',map_location='cpu',weights_only=True))
        for h in range(3):
            def infer(k):
                x=b.infer(net,inp,np.arange(len(sids)),('s1',str(h),None if k is None else str(k)+str(h))).astype(float)
                return x/x.sum(1,keepdims=True)
            p,q,e,a,u,f=map(infer,range(6))
            r=infer(None)[:,1]
            muted[i,j,h]=r
            z=np.abs(p[:,1]-.5)
            cut=th.loc[(arch,s)]
            gate[i,j,0,h]=-z>cut.confidence
            gate[i,j,1,h]=np.abs(p[:,1]-r)/(z+1e-6)>cut.ratio
            P[i,j,:8,h]=np.stack([p,e,q,(p+q)/2,a,u,f,(a+u)/2])
            P[i,j,8:,h]=np.where(gate[i,j,:,h,:,None],e,p)
        print(arch,s)
np.savez_compressed(R/'holdout.npz',p=P,method=methods,gate=gate,muted=muted,source=groups,dataset=datasets,
                    label=label[ix],ids=sids,arch=['TMC','Softmax'],seed=np.arange(42,48),noise=['original','white','speech'])
