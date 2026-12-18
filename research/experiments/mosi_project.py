"""Apply frozen fit-only transforms to raw MOSI caches and verify every join."""
from mosi_features import *
import time
import run_submission_benchmark as b
from run_real_masked_asr_eval_gpu import normalize_text
from run_paired_whisper_wer import Levenshtein
tx=[];ax=[];vx=[]
oid,ds,y,emo,g,fit,cal,val,test,t,a,v,_=b.load_data(text_transform=tx,audio_transform=ax,vision_transform=vx)
ref=np.load(b.STEM.with_suffix('.npz'))
for ix,k in [(fit,'fit_ids'),(val,'validation_ids'),(cal,'calibration_ids'),(test,'sample_id')]:
    np.testing.assert_array_equal(oid[ix],ref[k])
with np.load(root/'experiments/directional_inputs.npz') as f:
    for p,block in zip('tav',[t,a,v]):
        for k,value in block.items():np.testing.assert_allclose(value,f[p+'_'+k],atol=1e-4)
print('Validated training coordinates')
out=dict(ids=ids,source=[r['source_video_id'] for r in rows],label=np.array([int(r['sentiment']>0) for r in rows]))
frames=[];samples=[];hashes_by_mode={}
def wait(path):
    for _ in range(10800):
        if path.exists():return path
        time.sleep(1)
    raise TimeoutError(path)
for mode,step,transform in [('text',16,tx),('audio',1,ax),('vision',1,vx)]:
    raw=[];hs=[]
    for i in range(0,len(rows),step):
        path=cache/f'{mode}_{i:04}.npz'
        with np.load(wait(path)) as f:
            if mode=='text':
                np.testing.assert_array_equal(f['ids'],ids[i:i+step])
                hs.extend(f['hashes'])
                raw.extend(f['x'])
            else:
                assert str(f['sid'])==ids[i]
                raw.append(f['x'])
                if mode=='audio':
                    hs.append(f['hashes']);samples.append(int(f['samples']))
                else:frames.append(int(f['frames']))
    if hs:hashes_by_mode[mode]=hs
    x=np.stack(raw)
    assert np.isfinite(x).all()
    sc,pc=transform
    out[mode]=pc.transform(sc.transform(x.reshape(-1,x.shape[-1]))).reshape(len(rows),x.shape[1],-1).astype('float32')
    assert np.isfinite(out[mode]).all()
    print(mode,out[mode].shape)
np.testing.assert_array_equal(hashes_by_mode['text'],hashes_by_mode['audio'])
out['vision'][np.array(frames)==0]=0
out.update(frames=frames,samples=samples,hashes=hashes_by_mode['audio'])
audit=[]
for i,r in enumerate(rows):
    if i%8==0:records=json.loads((cache/f'decode_{i:04}.json').read_text())
    rec=records[i%8]
    assert rec['sid']==ids[i] and rec['text'][0]==r['text']
    np.testing.assert_array_equal(rec['hashes'],out['hashes'][i])
    words,orig,noisy=map(normalize_text,rec['text'])
    audit.append(dict(sample_id=ids[i],source=r['source_video_id'],label=out['label'][i],frames=frames[i],samples=samples[i],
                      words=len(words),errors_original=Levenshtein.distance(words,orig),errors_noisy=Levenshtein.distance(words,noisy),
                      sha_orig=rec['hashes'][0],sha_noise=rec['hashes'][1]))
with (b.STEM.parent/'mosi_audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=audit[0]);w.writeheader();w.writerows(audit)
np.savez_compressed(cache/'projected.npz',**out)
print('verified',len(rows),'clips with',sum(i==0 for i in frames),'missing faces')
