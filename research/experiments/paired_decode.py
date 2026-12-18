from drift_features import *
from run_paired_whisper_wer import WhisperModel,Tokenizer,StorageView
dest=root/'experiments/paired_training'
dest.mkdir(exist_ok=True)
if __name__=='__main__':
    j,n=map(int,sys.argv[1:])
    model=WhisperModel(os.environ['HF_HOME']+'/whisper-base-en-ct2',device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
    tok=Tokenizer(model.hf_tokenizer,language='en',task='transcribe',multilingual=model.model.is_multilingual)
    prompt=model.get_prompt(tok,[],without_timestamps=True)
    for start in range(8*j,256,8*n):
        path=dest/f'decode_{start:04}.json'
        if path.exists():continue
        features=[];items=[]
        for i in range(start,start+8):
            v,donors=generate(i)
            with np.load(cache/f'audio_{i:04}.npz') as f:
                assert sha(v)==str(f['hashes']) and str(f['sid'])==ids[i]
                np.testing.assert_array_equal(f['donors'],donors)
            items.append(dict(sid=str(ids[i]),hashes=sha(v)))
            features.append(model.feature_extractor(v,padding=192000-len(v)))
        pred=model.model.generate(StorageView.from_array(np.ascontiguousarray(np.stack(features))),[prompt]*len(features),beam_size=1,
                                  max_length=len(prompt)+64,sampling_temperature=0)
        for i,r in enumerate(items):r['text']=[tok.decode(pred[i].sequences_ids[0]).strip()]
        path.with_suffix('.tmp').write_text(json.dumps(items))
        path.with_suffix('.tmp').replace(path)
        print('decoded',start)
