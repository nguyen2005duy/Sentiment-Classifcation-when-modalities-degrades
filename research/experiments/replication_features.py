"""Fresh source-disjoint 5 dB noise contrasts, with fixed reference or archived ASR text."""
from babble_features import *
from babble_features import sources as old_sources
out=root/'experiments/replication_audio'
out.mkdir(exist_ok=True)
rng=np.random.default_rng(550172)
selected=[]
for d in ['CMU-MOSEI','MELD']:
    groups=ref['source_group']
    eligible=sorted(set(groups[ref['dataset']==d])-set(z['source'][:256]))
    for g in eligible:selected.append(int(rng.choice(np.flatnonzero(groups==g))))
selected=np.array(selected)
sids=ref['sample_id'][selected]
assert len(sids)==586 and len(set(groups[selected]))==586
assert not set(groups[selected])&set(z['source'][:256])
donors={}
for sid in ref['calibration_ids']:
    assert man[sid]['split']=='train'
    donors.setdefault(b.source_group(man[sid]),[]).append(sid)
background=sorted(donors)
assert not set(background)&set(old_sources)
def new_pair(i):
    x=audio_clip(sids[i]).astype(float)
    assert len(x)>800 and np.any(x),sids[i]
    r=np.random.default_rng(4210000+i)
    white=r.standard_normal(len(x))
    blend=np.zeros(len(x));picked=[]
    for j in r.permutation(len(background)):
        sid=str(r.choice(donors[background[j]]))
        u=audio_clip(sid).astype(float)
        if len(u)<800 or np.std(u)<1e-8:continue
        u=(u-u.mean())/u.std()
        blend+=u[(np.arange(len(x))+r.integers(len(u)))%len(u)]
        picked.append(sid)
        if len(picked)==4:break
    assert len(picked)==4
    blend-=blend.mean()
    waves=[(x+h/np.linalg.norm(h)*np.linalg.norm(x)*10**(-.25)).astype('float32') for h in (white,blend)]
    for v in waves:assert abs(20*np.log10(np.linalg.norm(x)/np.linalg.norm(v-x))-5)<1e-4
    return waves,picked
if __name__=='__main__':
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
    from extract_hubert_er_gpu import encode_batch
    j,n=map(int,sys.argv[1:])
    path=Path.home()/'.cache/huggingface/hub/models--superb--hubert-large-superb-er/snapshots/ef1a2ebfd7cfc424dc7f0fbcdc406e8b794d63bb'
    feat=AutoFeatureExtractor.from_pretrained(path,local_files_only=True)
    model=AutoModelForAudioClassification.from_pretrained(path,local_files_only=True).eval()
    for i in range(j,len(sids),n):
        dest=out/f'{i:04}.npz'
        if dest.exists():continue
        x,pick=new_pair(i)
        with torch.inference_mode():h,l=encode_batch(x,feat,model,'cpu')
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,x=np.concatenate([h,l],1),sid=sids[i],hashes=[sha(v) for v in x],donors=pick,samples=len(x[0]))
        tmp.replace(dest)
        print(i,flush=True)
