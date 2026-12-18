from paired_decode import *
import time
tx=[]
oid,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx)
np.testing.assert_array_equal(oid[fit],ref['fit_ids'])
np.testing.assert_array_equal(oid[test],ref['sample_id'])
np.testing.assert_array_equal(oid[z['ix'][256:]],ids)
assert set(z['ix'][256:])<=set(fit)
def project(raw):
    return tx[1].transform(tx[0].transform(np.stack(raw))).astype('float32')
def load(path,n):
    rows=[]
    for i in range(0,n,16):
        f=path/f'text_{i:04}.npz'
        for _ in range(1200):
            if f.exists():break
            time.sleep(1)
        with np.load(f) as part:
            rows.extend(part['x'])
            if n==256:
                np.testing.assert_array_equal(part['ids'],ids[i:i+16])
                for j,h in enumerate(part['hashes']):
                    with np.load(cache/f'audio_{i+j:04}.npz') as raw:
                        assert str(raw['hashes'])==str(h) and str(raw['sid'])==part['ids'][j]
            else:np.testing.assert_array_equal(part['ids'],rep['ids'][i:i+16])
    return project(np.array(rows).reshape(-1,2181)).reshape(n,-1,256)
speech=load(dest,256)[:,0]
train=np.concatenate([z['text'][256:],speech[:,None]],1)
assert np.isfinite(train).all()
np.savez(dest/'train.npz',x=train,ids=ids)
print('training pairs checked',train.shape)
rep=np.load(R/'replication.npz')
path=root/'experiments/joint_speech'
T=load(path,586)
ix=np.array([dict(zip(oid,range(len(oid))))[k] for k in rep['ids']])
assert set(ix)<=set(test)
ax=[]
with np.load(root/'experiments/features_hubert_er.npz',allow_pickle=True) as hub:
    raw=b.matrix(hub,['hubert_clean','hubert_clean_logits'],b.cache_rows(hub,oid))
b.projection(raw[fit],{},192,ax)
X=[]
for i,sid in enumerate(rep['ids']):
    with np.load(path/f'clean_{i:04}.npz') as f:
        assert str(f['sid'])==sid
        X.append(f['x'])
clean=ax[1].transform(ax[0].transform(np.stack(X))).astype('float32')
np.savez(dest/'test.npz',ids=rep['ids'],t=T,a=np.concatenate([clean[:,None],rep['acoustic']],1),v=v['s1'][ix],label=y[ix],dataset=ds[ix].astype(str),source=g[ix].astype(str))
print('held-out arrays checked')
