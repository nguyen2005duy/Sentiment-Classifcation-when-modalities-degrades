from joint_decode import *
import time
tx=[]
oid,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx)
np.testing.assert_array_equal(oid[fit],ref['fit_ids'])
np.testing.assert_array_equal(oid[test],ref['sample_id'])
np.testing.assert_array_equal(oid[test][selected],sids)
print('training-only coordinates verified')
prev=np.load(R/'replication.npz')
np.testing.assert_array_equal(prev['ids'],sids)
text=[];audits=[]
for start in range(0,len(sids),16):
    path=dest/f'text_{start:04}.npz'
    for _ in range(5400):
        if path.exists():break
        time.sleep(1)
    with np.load(path) as f:
        np.testing.assert_array_equal(f['ids'],sids[start:start+16])
        text.extend(f['x'])
        for i in range(start,min(start+16,len(sids)),8):
            for item in json.loads((dest/f'decode_{i:04}.json').read_text()):
                j=len(audits)
                assert item['sid']==sids[j]
                np.testing.assert_array_equal(f['hashes'][j-start],item['hashes'])
                with np.load(out/f'{j:04}.npz') as raw:
                    np.testing.assert_array_equal(raw['hashes'],item['hashes'][1:])
                audits.append(dict(sample_id=item['sid'],dataset=prev['dataset'][j],words=item['words'],
                                   err_orig=item['errors'][0],err_white=item['errors'][1],err_speech=item['errors'][2],
                                   hash_orig=item['hashes'][0],hash_white=item['hashes'][1],hash_speech=item['hashes'][2]))
    print('validated',len(text))
with (R/'joint_speech_audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=audits[0]);w.writeheader();w.writerows(audits)
T=tx[1].transform(tx[0].transform(np.stack(text).reshape(-1,2181))).reshape(len(sids),3,-1).astype('float32')
assert np.isfinite(T).all()
idx=test[selected]
ac={str(j+1):prev['acoustic'][:,j].copy() for j in range(2)}
# Re-extract the unperturbed recording under the same single-clip pooling rule for the direct path.
# The archived clean feature serves only as a control until the aligned raw features exist.
ax=[]
with np.load(root/'experiments/features_hubert_er.npz',allow_pickle=True) as hub:
    raw=b.matrix(hub,['hubert_clean','hubert_clean_logits'],b.cache_rows(hub,oid))
b.projection(raw[fit],{},192,ax)
clean=[]
for j,sid in enumerate(sids):
    path=dest/f'clean_{j:04}.npz'
    for _ in range(5400):
        if path.exists():break
        time.sleep(1)
    with np.load(path) as f:
        assert str(f['sid'])==sid and str(f['sha'])==audits[j]['hash_orig']
        clean.append(f['x'])
ac['0']=ax[1].transform(ax[0].transform(np.stack(clean))).astype('float32')
inp=b.Inputs({str(j):T[:,j].copy() for j in range(3)},ac,{'s1':v['s1'][idx]},torch.device('cpu'))
methods=['base','contrast','white','speech','span','random','muted','silent','mixture']
parts=[]
for arch in prev['arch']:
    for seed in prev['seed']:
        runs=[]
        for m in methods[:-1]:
            folder='mosi_models' if m in ['base','muted'] else 'silent_runs' if m=='silent' else 'drift_runs'
            key='base' if m=='muted' else m
            net=b.MODELS[arch](256,192,128,1,1,1,h=64)
            net.load_state_dict(torch.load(R/folder/f'{arch}_{seed}_{key}.pt',weights_only=True,map_location='cpu'))
            q=np.stack([b.infer(net,inp,np.arange(len(sids)),('s1',None if m in ['muted','silent'] else str(h),str(k)))
                        for h in range(3) for k in range(3)]).reshape(3,3,len(sids),2)
            runs.append(q)
        runs.append((runs[0]+runs[6])/2)
        parts.append(runs)
        print('saved',arch,seed)
p=np.array(parts).reshape(2,6,len(methods),3,3,len(sids),2)
np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
assert p.min()>=0 and np.isfinite(p).all()
np.savez_compressed(R/'joint_speech.npz',p=p,method=methods,noise=['original','white','speech'],
                    **{k:prev[k] for k in ['ids','label','source','dataset','arch','seed']})
