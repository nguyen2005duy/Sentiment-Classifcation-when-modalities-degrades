from utility_data import *
import pandas as pd
tx=[];ax=[]
oid,ds,label,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx,audio_transform=ax)
for ind,name in [(fit,'fit_ids'),(cal,'calibration_ids'),(val,'validation_ids'),(test,'sample_id')]:
    np.testing.assert_array_equal(oid[ind],ref[name])
lookup={k:j for j,k in enumerate(oid)}
ix=np.array([lookup[k] for k in sids])
assert set(ix).isdisjoint(np.r_[fit,val,test])
np.testing.assert_array_equal(g[ix],groups)
np.testing.assert_array_equal(ds[ix],datasets)
np.testing.assert_array_equal(np.sort(ix),np.sort(cal[np.isin(cal,ix)]))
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
                assert r['sid']==sids[i] and len(r['text'])==6
                np.testing.assert_array_equal(f['hashes'][i-start],r['hashes'])
                assert set(r['donors'])<=set(ref['fit_ids']) and len({b.source_group(man[u]) for u in r['donors']})==4
                with np.load(wait(dest/f'audio_{i:04}.npz')) as raw:
                    assert str(raw['sid'])==sids[i] and raw['x'].shape==(3,2052)
                    np.testing.assert_array_equal(raw['hashes'],r['hashes'])
                    np.testing.assert_array_equal(raw['donors'],r['donors'])
                    audio.append(raw['x'])
    print('verified',len(audio))
def transform(raw,params):
    x=np.stack(raw)
    sc,pc=params
    out=pc.transform(sc.transform(x.reshape(-1,x.shape[-1]))).reshape(len(sids),3,-1,pc.n_components).astype('float32')
    assert np.isfinite(out).all()
    return out
X=transform(text,tx)
A=transform(audio,ax)[:,:,0]
V=v['s1'][ix]
np.savez(dest/'projected.npz',ids=sids,t=X,a=A,v=V,label=label[ix],source=groups,dataset=datasets)
from utility_grad import worker
worker('utility')
