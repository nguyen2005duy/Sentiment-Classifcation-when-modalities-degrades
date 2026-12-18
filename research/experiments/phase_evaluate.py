from phase_features import *
import time
old=np.load(root/'experiments/directional_inputs.npz')
with np.load(root/'experiments/features_hubert_er.npz',allow_pickle=True) as hub:
    raw=b.matrix(hub,['hubert_clean','hubert_clean_logits'],b.cache_rows(hub,old['ids']))
sx=[]
check=b.projection(raw[old['fit']],{'clean':raw},192,sx)
np.testing.assert_allclose(check['clean'],old['a_clean'],atol=1e-4)
print('training-only projection verified')
parts=[];audit=[]
for i,sid in enumerate(ids):
    path=out/f'{i:04}.npz'
    for _ in range(7200):
        if path.exists():break
        time.sleep(1)
    with np.load(path) as f:
        assert str(f['sid'])==sid
        parts.append(f['x'])
        audit.append([sid,str(f['sha']),float(f['error']),float(f['snr'])])
    if i%32==31:print('validated',i+1)
X=sx[1].transform(sx[0].transform(np.stack(parts).reshape(-1,2052))).reshape(384,192).astype('float32')
assert np.isfinite(X).all()
v=np.concatenate([old['v_s1'][z['ix'][:256]],mz['vision'][mi,1]])
t=np.concatenate([z['text'][:256,0],mz['text'][mi,1]])
white=np.concatenate([z['audio'][:256,1],mz['audio'][mi,1]])
speech=np.load(cache/'projected.npz')['audio']
views=np.stack([white,X,speech])
inp=b.Inputs({'ref':t},{str(h):k for h,k in enumerate(views)},{'mask':v},torch.device('cpu'))
five=np.load(R/'drift_probe.npz')
np.testing.assert_array_equal(ids,five['sample_id'])
methods=five['method']
allp=[]
for i,arch in enumerate(five['arch']):
    for j,seed in enumerate(five['seed']):
        preds=[]
        for k,m in enumerate(methods):
            folder='mosi_models' if m=='base' else 'drift_runs'
            model=b.MODELS[arch](256,192,128,1,1,1,h=64)
            model.load_state_dict(torch.load(R/folder/f'{arch}_{seed}_{m}.pt',weights_only=True,map_location='cpu'))
            p=np.stack([b.infer(model,inp,np.arange(384),('mask',str(h),'ref')) for h in range(3)])
            np.testing.assert_allclose(p[[0,2]],five['p'][i,j,k,[4,1]],atol=1e-5)
            preds.append(p)
        print('verified',arch,seed)
        allp.append(preds)
p=np.stack(allp).reshape(2,6,len(methods),3,384,2)
assert p.min()>=0 and np.isfinite(p).all()
np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
np.savez_compressed(R/'phase.npz',p=p,ids=ids,source=five['source'],label=five['label'],method=methods,
                    arch=five['arch'],seed=five['seed'],noise=['white','surrogate','speech'],audio=views)
print('completed',p.shape)

with (R/'phase_audit.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['sample_id','sha','relative_error','snr']);w.writerows(audit)
