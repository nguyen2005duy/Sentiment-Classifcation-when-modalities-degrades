"""Extract independent CPU shards for zero-shot sentiment transfer."""
import sys,os,json,hashlib,subprocess,csv
from pathlib import Path
import numpy as np,torch,cv2
torch.set_num_threads(1);cv2.setNumThreads(1)
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments'))
cache=root/'experiments/mosi_speech'
cache.mkdir(exist_ok=True)
rows=[json.loads(x) for x in (root/'data/processed/mosi_full.jsonl').read_text().splitlines()]
rows=[r for r in rows if r['split']=='test' and r['sentiment']!=0]
ids=[r['sample_id'] for r in rows]
sources={r['source_video_id'] for r in rows}
with (root/'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv').open() as f:
    assert not sources.intersection(r['original_sample_id'].split('$_$')[0] for r in csv.DictReader(f))
assert len(set(ids))==len(rows)==656 and len(sources)==31
def waves(i):
    p=root/rows[i]['video_path']
    x=np.frombuffer(subprocess.check_output(['ffmpeg','-loglevel','error','-threads','1','-i',str(p),'-vn','-ac','1','-ar','16000','-t','10','-f','f32le','pipe:1']),dtype='float32')
    assert len(x)>800 and np.isfinite(x).all() and np.any(x),p
    z=np.random.default_rng(734210+i).normal(size=len(x))
    y=(x+z*np.linalg.norm(x.astype(float))/np.linalg.norm(z)*10**(-.25)).astype('float32')
    assert abs(20*np.log10(np.linalg.norm(x)/np.linalg.norm(x-y))-5)<1e-4
    return [x,y]
def hashes(xx):return [hashlib.sha256(x.tobytes()).hexdigest() for x in xx]
def save(path,**kw):
    temp=path.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(temp,**kw)
    if path.exists():temp.unlink()
    else:temp.replace(path)
def audio(indices):
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
    from extract_hubert_er_gpu import encode_batch
    path=Path.home()/'.cache/huggingface/hub/models--superb--hubert-large-superb-er/snapshots/ef1a2ebfd7cfc424dc7f0fbcdc406e8b794d63bb'
    feat=AutoFeatureExtractor.from_pretrained(path,local_files_only=True)
    model=AutoModelForAudioClassification.from_pretrained(path,local_files_only=True).eval()
    for i in indices:
        path=cache/f'audio_{i:04}.npz'
        if path.exists():continue
        x=waves(i)
        h,l=encode_batch(x,feat,model,'cpu')
        save(path,x=np.concatenate([h,l],1),sid=ids[i],hashes=hashes(x),samples=len(x[0]))
        print('audio',i)
def vision(indices):
    from extract_micro_fer_gpu import _init_cpu,_decode_clip,_pool_fer,_gpu_encode_batch,AutoImageProcessor,AutoModelForImageClassification
    _init_cpu()
    path=Path.home()/'.cache/huggingface/hub/models--trpakov--vit-face-expression/snapshots/ef0bc6fc34241b6587e7e009e7711357be28c024'
    proc=AutoImageProcessor.from_pretrained(path,local_files_only=True)
    model=AutoModelForImageClassification.from_pretrained(path,local_files_only=True).eval()
    mean,std=[torch.tensor(a).view(1,3,1,1) for a in [proc.image_mean,proc.image_std]]
    for i in indices:
        path=cache/f'vision_{i:04}.npz'
        if path.exists():continue
        sid,data=_decode_clip(dict(rows[i],video_path=str(root/rows[i]['video_path'])))
        n=0;x=np.zeros((2,789),np.float32)
        if data is not None:
            n=len(data['clean'])
            with torch.inference_mode():
                h,l=_gpu_encode_batch(np.concatenate([data['clean'],data['s1']]),model,mean,std,'cpu',bs=12)
            x=np.stack([_pool_fer(h[j:j+n],l[j:j+n]) for j in (0,n)])
        save(path,x=x,sid=sid,frames=n)
        print('vision',i,n)
def decode(indices):
    from run_paired_whisper_wer import WhisperModel,Tokenizer,StorageView
    model=WhisperModel(os.environ['HF_HOME']+'/whisper-base-en-ct2',device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
    tok=Tokenizer(model.hf_tokenizer,language='en',task='transcribe',multilingual=model.model.is_multilingual)
    prompt=model.get_prompt(tok,[],without_timestamps=True)
    for start in indices:
        path=cache/f'decode_{start:04}.json'
        if path.exists():continue
        out=[];features=[]
        for i in range(start,start+8):
            xx=waves(i)
            out.append(dict(sid=ids[i],hashes=hashes(xx),text=[rows[i]['text']]))
            for x in xx:features.append(model.feature_extractor(x,padding=192000-len(x)))
        pred=model.model.generate(StorageView.from_array(np.ascontiguousarray(np.stack(features))),[prompt]*16,beam_size=1,max_length=len(prompt)+64,sampling_temperature=0)
        for j,r in enumerate(out):
            r['text']+=[tok.decode(pred[2*j+k].sequences_ids[0]).strip() for k in range(2)]
        path.with_suffix('.tmp').write_text(json.dumps(out))
        path.with_suffix('.tmp').replace(path)
        print('decode',start)
if __name__=='__main__':
    mode,i,n=sys.argv[1:]
    step=8 if mode=='decode' else 1
    globals()[mode](range(int(i)*step,656 if int(n)>0 else -1,int(n)*step))
