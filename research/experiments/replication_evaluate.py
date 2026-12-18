from replication_features import *
import time
data=np.load(root/'experiments/directional_inputs.npz')
ix=data['test'][selected]
np.testing.assert_array_equal(data['ids'][ix],sids)
np.testing.assert_array_equal(data['y'][ix],ref['label'][selected])
np.testing.assert_array_equal(data['ids'][data['fit']],ref['fit_ids'])
with np.load(root/'experiments/features_hubert_er.npz',allow_pickle=True) as hub:
    raw=b.matrix(hub,['hubert_clean','hubert_clean_logits'],b.cache_rows(hub,data['ids']))
sx=[]
orig=b.projection(raw[data['fit']],{'clean':raw},192,sx)
np.testing.assert_allclose(orig['clean'],data['a_clean'],atol=1e-4)
print('training-only projection verified')
parts=[];audit=[]
for i,sid in enumerate(sids):
    path=out/f'{i:04}.npz'
    for _ in range(7200):
        if path.exists():break
        time.sleep(1)
    with np.load(path) as f:
        assert str(f['sid'])==sid and set(f['donors'])<=set(ref['calibration_ids'])
        assert len(set(b.source_group(man[h]) for h in f['donors']))==4
        parts.append(f['x'])
        audit.append(dict(sample_id=sid,source=groups[selected[i]],dataset=ref['dataset'][selected[i]],samples=int(f['samples']),
                          white_sha=f['hashes'][0],speech_sha=f['hashes'][1],donors=' '.join(f['donors'])))
    if i%50==49:print('validated',i+1)
X=sx[1].transform(sx[0].transform(np.stack(parts).reshape(-1,2052))).reshape(len(sids),2,192).astype('float32')
assert np.isfinite(X).all()
with (R/'replication_audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=audit[0]);w.writeheader();w.writerows(audit)
inp=b.Inputs({k:data['t_'+k][ix] for k in ['reference','whisper']},
             {'white':X[:,0].copy(),'speech':X[:,1].copy(),'clean':data['a_clean'][ix]},
             {'s1':data['v_s1'][ix]},torch.device('cpu'))
methods=['base','contrast','white','speech','span','random','muted']
preds=[]
for arch in ['TMC','Softmax']:
    for seed in range(42,48):
        arm=[]
        for m in methods:
            folder='mosi_models' if m in ['base','muted'] else 'drift_runs'
            key='base' if m=='muted' else m
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/folder/f'{arch}_{seed}_{key}.pt',weights_only=True,map_location='cpu'))
            p=np.stack([b.infer(net,inp,np.arange(len(sids)),('s1',None if m=='muted' else a,t))
                        for t in ['reference','whisper'] for a in ['clean','white','speech']]).reshape(2,3,len(sids),2)
            if m!='muted':
                src='directional' if m=='base' else 'drift'
                with np.load(R/f'{src}_runs'/f'{arch}_{seed}_{m}.npz') as orig:
                    np.testing.assert_allclose(p[:,0],orig['probabilities'][[1,5]][:,selected],atol=1e-5)
            arm.append(p)
        preds.append(arm)
        print('replayed',arch,seed)
p=np.stack(preds).reshape(2,6,len(methods),2,3,len(sids),2)
np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
assert np.isfinite(p).all() and p.min()>=0
np.savez_compressed(R/'replication.npz',p=p,ids=sids,method=methods,source=groups[selected],label=ref['label'][selected],
           dataset=ref['dataset'][selected],arch=['TMC','Softmax'],seed=np.arange(42,48),text=['reference','whisper'],
           audio=['clean','white','speech'],acoustic=X)
