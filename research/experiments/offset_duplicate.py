"""Two unshifted copies and one shifted copy in the same decoder batch."""
from offset_decode import *
from itertools import combinations
j,n=map(int,sys.argv[1:])
model=WhisperModel(os.environ['HF_HOME']+'/whisper-base-en-ct2',device='cpu',compute_type='int8',cpu_threads=1,local_files_only=True)
tok=Tokenizer(model.hf_tokenizer,language='en',task='transcribe',multilingual=model.model.is_multilingual)
prompt=model.get_prompt(tok,[],without_timestamps=True)
rows=[]
for start in list(range(0,576,72))[j::n]:
    waves=[];items=[]
    records=json.loads((dest/f'decode_{start:04}.json').read_text())
    for i in range(start,start+8):
        x,_=new_pair(i)
        for h,v in enumerate([audio_clip(sids[i]),*x]):
            assert sha(v)==records[i-start]['hashes'][h]
            waves.append(v)
            items.append((str(sids[i]),['original','white','speech'][h]))
    for b0 in range(0,24,8):
        features=[]
        for v in waves[b0:b0+8]:
            for time in [0,5120,0]:
                feat=model.feature_extractor(np.pad(v,(time,0)),padding=192000-len(v)-time)
                features.append(feat)
        arr=np.ascontiguousarray(np.stack(features))
        np.testing.assert_array_equal(arr[0::3],arr[2::3])
        def decode():
            pred=model.model.generate(StorageView.from_array(arr.copy()),[prompt]*len(arr),beam_size=1,max_length=len(prompt)+64,sampling_temperature=0)
            return [tok.decode(t.sequences_ids[0]).strip() for t in pred]
        first,second=decode(),decode()
        for k,(sid,h) in enumerate(items[b0:b0+8]):
            a,t,b=first[3*k:3*k+3]
            rows.append(dict(sid=sid,noise=h,duplicate=int(a==b),same_process=int(a==second[3*k]),
                             shift=int(a==t),normalized_shift=int(normalize_text(a)==normalize_text(t))))
    print('verified',start,flush=True)
with (R/f'offset_duplicate_{j}.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader();writer.writerows(rows)
