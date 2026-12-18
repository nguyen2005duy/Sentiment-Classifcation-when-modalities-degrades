from shared_features import *
import run_submission_benchmark as b
tx=[];ax=[]
ids,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx,audio_transform=ax)
ix=np.array([dict(zip(ids,range(len(ids))))[s] for s in sample])
assert set(ix[:256])<=set(test) and set(ix[256:])<=set(fit)
for i,k in [(test,'sample_id'),(fit,'fit_ids'),(val,'validation_ids'),(cal,'calibration_ids')]:
    np.testing.assert_array_equal(ids[i],ref[k])
data=dict(ids=ids.astype(str),y=y,emo=emo,fit=fit,val=val,test=test,
          **{p+'_'+k:z for p,d in zip('tav',[t,a,v]) for k,z in d.items()})
old=root/'experiments/directional_inputs.npz'
if old.exists():
    with np.load(old) as f:
        for k,z in data.items():
            if z.dtype.kind=='f': np.testing.assert_allclose(z,f[k],atol=1e-4)
            else: np.testing.assert_array_equal(z,f[k])
else: np.savez(old,**data)
print('Validated training projections')
out=dict(ix=ix,ids=ids[ix].astype(str),dataset=ds[ix].astype(str),source=g[ix],label=y[ix])
for mode,step,(sc,pc) in [('text',32,tx),('audio',8,ax)]:
    parts=[];hashes=[]
    for i in range(0,512,step):
        path=cache/f'{mode}_{i:04}.npz'
        for _ in range(2400):
            if path.exists():break
            time.sleep(1)
        with np.load(path) as f:
            np.testing.assert_array_equal(f['ids'],sample[i:i+step])
            hashes.extend(f['hashes'])
            x=f['x'].reshape(step*3,-1)
            parts.append(pc.transform(sc.transform(x)).astype('float32').reshape(step,3,-1))
    out[mode]=np.concatenate(parts)
    assert np.isfinite(out[mode]).all()
    if mode=='text': out['hashes']=np.array(hashes)
    else: np.testing.assert_array_equal(out['hashes'],hashes)
    print(mode,out[mode].shape)
np.savez(cache/'projected.npz',**out)
