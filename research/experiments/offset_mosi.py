from mosi_features import *
from run_paired_whisper_wer import WhisperModel,Tokenizer,StorageView
dest=root/'experiments/alignment_mosi'
dest.mkdir(exist_ok=True)
if __name__=='__main__':
    j,n=map(int,sys.argv[1:])
    ref=np.load(cache/'projected.npz')
    model=WhisperModel(os.environ['HF_HOME']+'/whisper-base-en-ct2',device='cpu',compute_type='int8',cpu_threads=1,local_files_only=True)
    tok=Tokenizer(model.hf_tokenizer,language='en',task='transcribe',multilingual=model.model.is_multilingual)
    prompt=model.get_prompt(tok,[],without_timestamps=True)
    for start in range(8*j,len(ids),8*n):
        path=dest/f'decode_{start:04}.json'
        if path.exists():continue
        feats=[];items=[]
        for i in range(start,start+8):
            xx=waves(i)
            np.testing.assert_array_equal(hashes(xx),ref['hashes'][i])
            items.append(dict(sid=ids[i],hashes=hashes(xx)))
            for x in xx:
                for k in [i%2,1-i%2]:
                    v=np.pad(x,(5120*k,0))
                    assert len(v)<=192000
                    feats.append(model.feature_extractor(v,padding=192000-len(v)))
        a=np.ascontiguousarray(np.stack(feats))
        pred=model.model.generate(StorageView.from_array(a),[prompt]*len(feats),beam_size=1,max_length=len(prompt)+64,sampling_temperature=0)
        for k,r in enumerate(items):
            r['text']=[tok.decode(pred[4*k+2*h+(j^(k%2))].sequences_ids[0]).strip() for h in range(2) for j in range(2)]
        path.with_suffix('.tmp').write_text(json.dumps(items))
        path.with_suffix('.tmp').replace(path)
        print('decoded',start)
