from offset_decode import *
import time
dest=root/'experiments/beam_speech'
dest.mkdir(exist_ok=True)
def decoder():
    model=WhisperModel(os.environ['HF_HOME']+'/whisper-base-en-ct2',device='cpu',compute_type='int8',cpu_threads=1,local_files_only=True)
    tok=Tokenizer(model.hf_tokenizer,language='en',task='transcribe',multilingual=model.model.is_multilingual)
    prompt=model.get_prompt(tok,[],without_timestamps=True)
    def run(waves,width,offset=0):
        features=[]
        for x in waves:
            v=np.pad(x,(offset,0)) if offset else x
            assert len(v)<=192000
            features.append(model.feature_extractor(v,padding=192000-len(v)))
        p=model.model.generate(StorageView.from_array(np.ascontiguousarray(np.stack(features))),[prompt]*len(features),
            beam_size=width,num_hypotheses=width,max_length=len(prompt)+64,sampling_temperature=0)
        assert len(p)==len(waves) and all(len(r.sequences_ids)==width for r in p)
        return [[tok.decode(a).strip() for a in r.sequences_ids] for r in p]
    return run
def inputs(start):
    waves=[];items=[]
    for i in range(start,min(start+8,len(sids))):
        x,donors=new_pair(i)
        with np.load(out/f'{i:04}.npz') as f:
            np.testing.assert_array_equal(f['hashes'],[sha(v) for v in x])
            np.testing.assert_array_equal(f['donors'],donors)
        group=[audio_clip(sids[i]),*x]
        items.append(dict(sid=str(sids[i]),hashes=[sha(v) for v in group]))
        waves.extend(group)
    return waves,items
if __name__=='__main__':
    j,n=map(int,sys.argv[1:])
    run=decoder()
    for start in range(8*j,len(sids),8*n):
        path=dest/f'decode_{start:04}.json'
        if path.exists():continue
        waves,items=inputs(start)
        pairs=run(waves,2)
        for i,r in enumerate(items):
            r['text']=sum(pairs[3*i:3*i+3],[])
        path.with_suffix('.tmp').write_text(json.dumps(items))
        path.with_suffix('.tmp').replace(path)
        print('decoded',start)
