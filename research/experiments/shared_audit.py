"""Regenerate the exact noise, verify waveforms, and quantify decoder variation."""
from shared_features import *
from run_real_masked_asr_eval_gpu import STREAMS
import soundfile as sf
from run_paired_whisper_wer import Levenshtein
dest=root/'research/results'
data=[]
for i,sid in enumerate(sample):
    row=man[sid]
    path=Path(STREAMS)/row['split']/(sid+'.wav')
    rate=sf.info(path).samplerate if path.exists() else None
    assert rate in (16000,None)
    x=waveforms(i)
    snr=[10*np.log10(np.sum(x[0].astype(float)**2)/np.sum((q.astype(float)-x[0])**2)) for q in x[1:]]
    assert max(abs(v-5) for v in snr)<1e-4
    if i%8==0:
        f=cache/f'decode_{i:04}.json'
        for _ in range(2400):
            if f.exists():break
            time.sleep(1)
        rows=json.loads(f.read_text())
    r=rows[i%8]
    assert r['sid']==sid and r['hashes']==[sha(q) for q in x]
    toks=[normalize_text(t) for t in r['text']]
    err=[Levenshtein.distance(normalize_text(row['transcript']),t) for t in toks]
    assert err==r['errors']
    data.append(dict(sample_id=sid,dataset=row['source_dataset'],split=row['split'],samples=len(x[0]),
                     words=r['words'],original=err[0],a=err[1],b=err[2],different=int(toks[1]!=toks[2]),
                     raw_different=int(r['text'][1]!=r['text'][2]),snr_A=snr[0],snr_B=snr[1],
                     **dict(zip(['sha_orig','sha_A','sha_B'],r['hashes']))))
    if i in [127,255,511]:
        part=data[0 if i==127 else (128 if i==255 else 256):]
        def total(k):return sum(r[k] for r in part)
        print(sid[:8],row['split'],len(part),'WER',np.round([total(k)/total('words') for k in ['original','a','b']],4),
              'draws differ',total('different'),'hit cap',sum(r['samples']==160000 for r in part))
with (dest/'shared_audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=data[0])
    w.writeheader();w.writerows(data)
