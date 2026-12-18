from drift_features import *
import time
old=np.load(root/'experiments/directional_inputs.npz')
allids=old['ids'];fit=old['fit']
np.testing.assert_array_equal(allids[fit],ref['fit_ids'])
with np.load(root/'experiments/features_hubert_er.npz',allow_pickle=True) as hub:
    order=b.cache_rows(hub,allids)
    raw=b.matrix(hub,['hubert_clean','hubert_clean_logits'],order)
sx=[]
check=b.projection(raw[fit],{'clean':raw},192,sx)
np.testing.assert_allclose(check['clean'],old['a_clean'],atol=1e-4)
print('fit-only acoustic subspace verified')
features=[];audit=[]
for i,sid in enumerate(ids):
    path=cache/f'audio_{i:04}.npz'
    for _ in range(1800):
        if path.exists():break
        time.sleep(1)
    with np.load(path) as f:
        assert str(f['sid'])==sid
        donors=f['donors']
        assert set(donors)<=set(ref['fit_ids'])
        assert len(set(b.source_group(man[s]) for s in [sid,*donors]))==5
        features.append(f['x'])
        audit.append(dict(sid=sid,sha=f['hashes'].item(),donors=' '.join(donors)))
with (R/'drift_audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=audit[0]);w.writeheader();w.writerows(audit)
speech=sx[1].transform(sx[0].transform(np.stack(features))).astype(float)
clean=z['audio'][256:,0].astype(float)
white=z['audio'][256:,1:].astype(float).mean(1)
D=speech-white
unit=lambda x:x/np.linalg.norm(x)
print('half-split cosine',unit(D[:128].mean(0))@unit(D[128:].mean(0)))
u=(white-clean).mean(0);v=(speech-clean).mean(0)
mat={};stats=[]
for k,U in [('contrast',[v-u]),('white',[u]),('speech',[v]),('span',[u,v]),('random',[np.random.default_rng(9743).normal(size=192)])]:
    Q=np.linalg.qr(np.stack(U).T)[0]
    F=np.eye(192)-Q@Q.T
    np.testing.assert_allclose(F@F,F,atol=1e-8)
    if k in ['contrast','span']:np.testing.assert_allclose(D.mean(0)@F,0,atol=1e-8)
    mat[k]=F.astype('float32')
    stats.append(dict(method=k,rank=len(U),remaining_mean=np.linalg.norm(D.mean(0)@F)/np.linalg.norm(D.mean(0)),
                 remaining_difference=np.sum((D@F)**2)/np.sum(D**2),clean_distortion=np.sum((clean@Q)**2)/np.sum(clean**2)))
    print(stats[-1])
np.savez(R/'drift_filters.npz',**mat)
with (R/'drift_fit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
