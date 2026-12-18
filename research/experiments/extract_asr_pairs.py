"""Decode a fixed MOSEI fit/dev sample twice, with identical decoder and waveform prefix."""
import sys, csv, os, json
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments'))
from run_paired_whisper_wer import (MANIFEST, WhisperModel, SAMPLE_RATE, load_wav_16k,
    _A, _B, filtfilt, add_snr_noise, Tokenizer, StorageView, normalize_text, Levenshtein)

torch.set_num_threads(1)
cache=root/'experiments/features_asr_pairs'
cache.mkdir(exist_ok=True)
rng=np.random.default_rng(23007)
b=np.load(root/'research/results/submission_benchmark.npz')
with MANIFEST.open() as f:
    manifest={r['sample_id']:r for r in csv.DictReader(f)}
sample=[(sid,key) for key,n in [('fit_ids',768),('validation_ids',256)] for sid in rng.permutation(b[key])[:n]]
model=WhisperModel(os.environ['HF_HOME']+'/whisper-base-en-ct2',device='cpu',compute_type='int8',cpu_threads=5,local_files_only=True)
tok=Tokenizer(model.hf_tokenizer,language='en',task='transcribe',multilingual=model.model.is_multilingual)
prompt=model.get_prompt(tok,[],without_timestamps=True)
# Optional independent reverse pass to populate the same deterministic cache.
reverse='--tail' in sys.argv
for start in (range(len(sample)-8,511,-8) if reverse else range(0,len(sample),8)):
    path=cache/f'part_{start:04d}.json'
    if path.exists():
        continue
    features=[]
    rows=[]
    for i,(sid,key) in enumerate(sample[start:start+8],start):
        row=manifest[sid]
        assert row['source_dataset']=='CMU-MOSEI' and row['split']==('train' if key=='fit_ids' else 'validation')
        wave=load_wav_16k(sid,row['split'],row['video_path'])[:10*SAMPLE_RATE]
        assert len(wave)>400 and np.any(wave)
        x=filtfilt(_B,_A,wave).astype(np.float32)
        for y in [x,add_snr_noise(x,5,np.random.RandomState(51101+i))]:
            features.append(model.feature_extractor(y,padding=12*SAMPLE_RATE-len(y)))
        rows.append(dict(sid=str(sid),split=key))
    pred=model.model.generate(StorageView.from_array(np.ascontiguousarray(np.stack(features))),
            [prompt]*len(features),beam_size=1,max_length=len(prompt)+64,sampling_temperature=0)
    for j,r in enumerate(rows):
        ref=normalize_text(manifest[r['sid']]['transcript'])
        r['words']=len(ref)
        for a,name in enumerate(['filtered','noise']):
            r[name]=tok.decode(pred[2*j+a].sequences_ids[0]).strip()
            r[name+'_edits']=Levenshtein.distance(ref,normalize_text(r[name]))
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(rows))
    temp.replace(path)
    if (start+8)%32==0 or start==0: print('Decoded',start+8,'of',len(sample),flush=True)
if reverse: sys.exit(0)
rows=sum([json.loads((cache/f'part_{i:04d}.json').read_text()) for i in range(0,len(sample),8)],[])
assert [(r['sid'],r['split']) for r in rows]==sample
for k in ['fit_ids','validation_ids']:
    part=[r for r in rows if r['split']==k]
    print(k,len(part),'WER filtered and noisy',*[sum(r[v+'_edits'] for r in part)/sum(r['words'] for r in part) for v in ['filtered','noise']])
(cache/'pairs.json').write_text(json.dumps(rows))
