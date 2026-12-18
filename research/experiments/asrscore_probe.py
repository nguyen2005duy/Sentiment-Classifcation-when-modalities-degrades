from beam_decode import *
from importlib import import_module
folder=root/'experiments/asrscore_probe'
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
        for extra in [{},{'return_scores':True},{'return_logits_vocab':True}]:
            ans=model.model.generate(StorageView.from_array(np.ascontiguousarray(np.stack(feat))),[prompt]*len(feat),beam_size=1,num_hypotheses=1,max_length=len(prompt)+64,sampling_temperature=0,**extra)
            print(start,extra,sum(tok.decode(out.sequences_ids[0]).strip()!=t for out,t in zip(ans,texts)),flush=True)
if __name__=='__main__':run('utility',3,12,13)
