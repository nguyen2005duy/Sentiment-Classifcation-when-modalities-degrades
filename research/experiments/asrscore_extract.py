from beam_decode import *
from importlib import import_module
folder=root/'experiments/asrscore'
folder.mkdir(exist_ok=True)
def run(source,j,n,limit=None):
    data=import_module(source+'_data')
    model=WhisperModel(os.environ['HF_HOME']+'/whisper-base-en-ct2',device='cpu',compute_type='int8',cpu_threads=1,local_files_only=True)
    tok=Tokenizer(model.hf_tokenizer,language='en',task='transcribe',multilingual=model.model.is_multilingual)
    prompt=model.get_prompt(tok,[],without_timestamps=True)
    for start in range(4*j,min(limit or len(data.sids),len(data.sids)),4*n):
        path=folder/f'{source}_{start:04}.npz'
        if path.exists():continue
        rows=json.loads((data.dest/f'decode_{start:04}.json').read_text())
        feat=[];texts=[];ids=[];indices=[]
        for k,row in enumerate(rows):
            i=start+k
            assert row['sid']==data.sids[i]
            ids.append(row['sid'])
            xx,donors=data.waveforms(i)
            assert row['hashes']==[sha(x) for x in xx] and row['donors']==donors
            stride=2 if source=='utility' else 4
            for h,x in enumerate(xx):
                for o in [i%2,1-i%2]:
                    v=np.pad(x,(5120*o,0))
                    feat.append(model.feature_extractor(v,padding=192000-len(v)))
                    texts.append(row['text'][h*stride+o])
                    indices.append((k,h,o))
        ans=model.model.generate(StorageView.from_array(np.ascontiguousarray(np.stack(feat))),[prompt]*len(feat),beam_size=1,num_hypotheses=1,max_length=len(prompt)+64,sampling_temperature=0,return_scores=True)
        score=np.full((len(ids),len(xx),2),np.nan)
        size=np.zeros_like(score,dtype=int)
        fresh=np.empty_like(score,dtype=object)
        changed=np.zeros_like(score,dtype=bool)
        for out,text,ix in zip(ans,texts,indices,strict=True):
            tokens=out.sequences_ids[0]
            fresh[ix]=tok.decode(tokens).strip()
            changed[ix]=fresh[ix]!=text
            score[ix]=out.scores[0]
            size[ix]=len(tokens)
        assert np.isfinite(score).all()
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,ids=ids,score=score,size=size,changed=changed,fresh=fresh.astype(str))
        tmp.replace(path)
        print(source,start,score.size,'changed',changed.sum())
if __name__=='__main__':
    run(sys.argv[1],*map(int,sys.argv[2:]))
