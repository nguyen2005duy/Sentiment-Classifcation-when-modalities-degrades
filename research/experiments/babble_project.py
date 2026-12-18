from babble_features import *
import time
tx=[];ax=[]
oid,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx,audio_transform=ax)
np.testing.assert_array_equal(oid[fit],ref['fit_ids'])
np.testing.assert_array_equal(oid[test],ref['sample_id'])
with np.load(root/'experiments/directional_inputs.npz') as f:
    for p,block in zip('tav',[t,a,v]):
        for k,value in block.items():np.testing.assert_allclose(value,f[p+'_'+k],atol=1e-4)
def wait(f):
    for _ in range(3600):
        if f.exists():return f
        time.sleep(1)
    raise TimeoutError(f)
audit=[];blocks={}
for k,step,(sc,pc) in [('text',16,tx),('audio',1,ax)]:
    raw=[]
    for i in range(0,384,step):
        with np.load(wait(cache/f'{k}_{i:04}.npz')) as f:
            if k=='text':
                np.testing.assert_array_equal(f['ids'],ids[i:i+16])
                raw.extend(f['x'][:,0])
                for j in [i,i+8]:
                    for r in json.loads((cache/f'decode_{j:04}.json').read_text()):
                        h=len(audit)
                        assert r['sid']==ids[h] and r['hashes']==f['hashes'][h-i]
                        assert len(set(b.source_group(man[s]) for s in r['donors']))==4 and set(r['donors'])<=set(oid[fit])
                        audit.append(dict(sample_id=r['sid'],hashes=r['hashes'],original=orig_hash[h],words=r['words'],
                                          errors=r['errors'],donors=' '.join(r['donors'])))
            else:
                assert str(f['sid'])==ids[i] and str(f['hashes'])==audit[i]['hashes']
                assert ' '.join(f['donors'])==audit[i]['donors']
                raw.append(f['x'])
    blocks[k]=pc.transform(sc.transform(np.stack(raw))).astype('float32')
    assert np.isfinite(blocks[k]).all()
    print(k,blocks[k].shape)
with (R/'babble_audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=audit[0]);w.writeheader();w.writerows(audit)
np.savez_compressed(cache/'projected.npz',ids=ids,mi=mi,**blocks)
print('Verified all speech pairs and donors')
