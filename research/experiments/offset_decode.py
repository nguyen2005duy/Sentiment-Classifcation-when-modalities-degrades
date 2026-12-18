from replication_features import *
from run_paired_whisper_wer import WhisperModel,Tokenizer,StorageView,Levenshtein
from run_real_masked_asr_eval_gpu import normalize_text
dest=root/'experiments/offset_speech'
dest.mkdir(exist_ok=True)
if __name__=='__main__':
    j,n=map(int,sys.argv[1:])
    model=WhisperModel(os.environ['HF_HOME']+'/whisper-base-en-ct2',device='cpu',compute_type='int8',cpu_threads=1,local_files_only=True)
    tok=Tokenizer(model.hf_tokenizer,language='en',task='transcribe',multilingual=model.model.is_multilingual)
    prompt=model.get_prompt(tok,[],without_timestamps=True)
    for start in range(8*j,len(sids),8*n):
        path=dest/f'decode_{start:04}.json'
        if path.exists():continue
        features=[];items=[]
        for i in range(start,min(start+8,len(sids))):
            x,donors=new_pair(i)
            with np.load(out/f'{i:04}.npz') as f:
                np.testing.assert_array_equal(f['hashes'],[sha(v) for v in x])
                np.testing.assert_array_equal(f['donors'],donors)
            waves=[audio_clip(sids[i]),*x]
            items.append(dict(sid=str(sids[i]),hashes=[sha(v) for v in waves]))
            for v in waves:
                shifted=np.pad(v,(5120,0))
                assert len(shifted)<=192000 and sha(shifted[5120:])==sha(v)
                features.append(model.feature_extractor(shifted,padding=192000-len(shifted)))
        pred=model.model.generate(StorageView.from_array(np.ascontiguousarray(np.stack(features))),[prompt]*len(features),beam_size=1,
                                  max_length=len(prompt)+64,sampling_temperature=0)
        for i,r in enumerate(items):
            ts=[tok.decode(pred[3*i+k].sequences_ids[0]).strip() for k in range(3)]
            target=normalize_text(man[r['sid']]['transcript'])
            r.update(text=ts,words=len(target),errors=[Levenshtein.distance(target,normalize_text(t)) for t in ts])
        path.with_suffix('.tmp').write_text(json.dumps(items))
        path.with_suffix('.tmp').replace(path)
        print('decoded',start)
