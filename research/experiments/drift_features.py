import os,sys,json,hashlib,csv,subprocess
from pathlib import Path
import numpy as np,torch,cv2
torch.set_num_threads(1);cv2.setNumThreads(1)
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments'))
from run_real_masked_asr_eval_gpu import load_wav_16k
import run_submission_benchmark as b
from mosi_features import waves as mosi_waves,rows as mr
cache=root/'experiments/drift_speech'
cache.mkdir(exist_ok=True)
R=b.STEM.parent
ref=np.load(R/'submission_benchmark.npz')
z=np.load(root/'experiments/shared_speech/projected.npz')
mz=np.load(root/'experiments/mosi_speech/projected.npz')
mi=np.random.default_rng(17821).permutation(656)[:128]
ids=z['ids'][256:]
orig_hash=z['hashes'][256:,0]
with b.MANIFEST.open() as f:man={r['sample_id']:r for r in csv.DictReader(f)}
pool={}
for sid in ref['fit_ids']:
    assert man[sid]['split']=='train'
    pool.setdefault(b.source_group(man[sid]),[]).append(sid)
sources=sorted(pool)
assert set(ids)<=set(ref['fit_ids'])
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def audio_clip(sid):return load_wav_16k(sid,man[sid]['split'],man[sid]['video_path'])[:160000].astype('float32')
def generate(i):
    x=audio_clip(ids[i])
    sources=sorted(set(pool)-{b.source_group(man[ids[i]])})
    assert sha(x)==orig_hash[i]
    rng=np.random.default_rng(892134+i)
    donor=[];mix=np.zeros(len(x))
    for j in rng.choice(len(sources),4,replace=False):
        sid=str(rng.choice(pool[sources[j]]));donor.append(sid)
        u=audio_clip(sid).astype(float)
        u-=u.mean()
        assert np.std(u)>1e-8,sid
        mix+=u[(np.arange(len(x))+rng.integers(len(u)))%len(u)]/np.std(u)
    mix-=mix.mean()
    y=(x+mix*np.linalg.norm(x.astype(float))/np.linalg.norm(mix)*10**(-.25)).astype('float32')
    assert abs(20*np.log10(np.linalg.norm(x)/np.linalg.norm(y-x))-5)<1e-4
    return y,donor
def audio(index):
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
    from extract_hubert_er_gpu import encode_batch
    path=Path.home()/'.cache/huggingface/hub/models--superb--hubert-large-superb-er/snapshots/ef1a2ebfd7cfc424dc7f0fbcdc406e8b794d63bb'
    feat=AutoFeatureExtractor.from_pretrained(path,local_files_only=True)
    model=AutoModelForAudioClassification.from_pretrained(path,local_files_only=True).eval()
    for i in index:
        dest=cache/f'audio_{i:04}.npz'
        if dest.exists():continue
        x,donors=generate(i)
        with torch.inference_mode():h,l=encode_batch([x],feat,model,'cpu')
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,x=np.concatenate([h,l],1)[0],sid=ids[i],hashes=sha(x),donors=donors)
        tmp.replace(dest)
        print('audio',i)
if __name__=='__main__':
    i,n=map(int,sys.argv[1:])
    audio(range(i,256,n))
