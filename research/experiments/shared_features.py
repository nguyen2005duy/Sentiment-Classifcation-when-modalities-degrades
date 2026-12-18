"""Three matched 16 kHz waveforms for each clip. Same data for HuBERT and Whisper."""
import os,sys,csv,hashlib,json,time,argparse
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from scipy.signal import filtfilt
torch.set_num_threads(1)
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments'))
from run_real_masked_asr_eval_gpu import load_wav_16k,normalize_text
from run_submission_benchmark import MANIFEST
cache=root/'experiments/shared_speech'
cache.mkdir(exist_ok=True)
ref=np.load(root/'research/results/submission_benchmark.npz')
rng=np.random.default_rng(40127)
sample=[]
for d in ['CMU-MOSEI','MELD']:
    sample+=list(rng.permutation(ref['sample_id'][ref['dataset']==d])[:128])
sample+=list(rng.permutation(ref['fit_ids'])[:256])
with MANIFEST.open() as f:
    man={r['sample_id']:r for r in csv.DictReader(f)}
assert len(set(sample))==512 and all(man[s]['split']==('test' if i<256 else 'train') for i,s in enumerate(sample))
def waveforms(idx):
    sid=sample[idx]
    row=man[sid]
    x=load_wav_16k(sid,row['split'],row['video_path'])[:160000].astype('float32')
    assert len(x)>800 and np.isfinite(x).all() and np.any(x),sid
    rms=np.sqrt(np.mean(x.astype(float)**2))
    waves=[x]
    for j in range(2):
        z=np.random.default_rng(114502+2*idx+j).standard_normal(len(x))
        z=z/np.sqrt(np.mean(z*z))*rms*10**(-5/20)
        waves.append((x+z).astype('float32'))
    return waves

def sha(x): return hashlib.sha256(x.tobytes()).hexdigest()
def audio(offset,stride):
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
    from extract_hubert_er_gpu import encode_batch
    path=Path.home()/'.cache/huggingface/hub/models--superb--hubert-large-superb-er/snapshots/ef1a2ebfd7cfc424dc7f0fbcdc406e8b794d63bb'
    feat=AutoFeatureExtractor.from_pretrained(path,local_files_only=True)
    model=AutoModelForAudioClassification.from_pretrained(path,local_files_only=True).eval()
    for start in (range(8*offset,len(sample),8*stride) if stride>0 else range(8*offset,-1,8*stride)):
        dest=cache/f'audio_{start:04}.npz'
        if dest.exists():continue
        out=[]; hashes=[]
        for i in range(start,start+8):
            waves=waveforms(i)
            hashes.append([sha(x) for x in waves])
            # All three copies have identical duration. No padding affects mean/std pooling.
            h,logit=encode_batch(waves,feat,model,'cpu')
            out.append(np.concatenate([h,logit],1))
        assert np.isfinite(out).all()
        tmp=dest.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp,ids=sample[start:start+8],hashes=hashes,x=out)
        if dest.exists(): tmp.unlink()
        else: tmp.replace(dest)
        print('HuBERT batch',start,flush=True)

def decode(offset,stride):
    from run_paired_whisper_wer import WhisperModel,Tokenizer,StorageView,Levenshtein
    model=WhisperModel(os.environ['HF_HOME']+'/whisper-base-en-ct2',device='cpu',compute_type='int8',cpu_threads=3,local_files_only=True)
    tok=Tokenizer(model.hf_tokenizer,language='en',task='transcribe',multilingual=model.model.is_multilingual)
    prompt=model.get_prompt(tok,[],without_timestamps=True)
    for start in (range(8*offset,len(sample),8*stride) if stride>0 else range(8*offset,-1,8*stride)):
        path=cache/f'decode_{start:04}.json'
        if path.exists():continue
        rows=[];features=[]
        for i in range(start,start+8):
            waves=waveforms(i)
            rows.append(dict(sid=str(sample[i]),hashes=[sha(x) for x in waves]))
            for x in waves:
                features.append(model.feature_extractor(x,padding=192000-len(x)))
        pred=model.model.generate(StorageView.from_array(np.ascontiguousarray(np.stack(features))),
            [prompt]*len(features),beam_size=1,max_length=len(prompt)+64,sampling_temperature=0)
        for j,r in enumerate(rows):
            target=normalize_text(man[r['sid']]['transcript'])
            r['words']=len(target)
            r['text']=[tok.decode(pred[3*j+k].sequences_ids[0]).strip() for k in range(3)]
            r['errors']=[Levenshtein.distance(target,normalize_text(x)) for x in r['text']]
        path.with_suffix('.tmp').write_text(json.dumps(rows))
        path.with_suffix('.tmp').replace(path)
        print('Whisper batch',start,flush=True)

if __name__=='__main__':
    mode,offset,stride=sys.argv[1:]
    {'audio':audio,'decode':decode}[mode](int(offset),int(stride))
