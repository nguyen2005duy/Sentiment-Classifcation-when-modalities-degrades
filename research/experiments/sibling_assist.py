"""Process the same waveform triples from the end when the ASR workers free CPU."""
from sibling_data import *
from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
from extract_hubert_er_gpu import encode_batch
j,n=map(int,sys.argv[1:])
path=Path.home()/'.cache/huggingface/hub/models--superb--hubert-large-superb-er/snapshots/ef1a2ebfd7cfc424dc7f0fbcdc406e8b794d63bb'
feat=AutoFeatureExtractor.from_pretrained(path,local_files_only=True)
model=AutoModelForAudioClassification.from_pretrained(path,local_files_only=True).eval()
for i in reversed(range(j,len(sids),n)):
    path=dest/f'audio_{i:04}.npz'
    if path.exists():continue
    x,donors=waveforms(i)
    with torch.inference_mode():h,l=encode_batch(x,feat,model,'cpu')
    tmp=path.with_suffix('.assist.npz')
    np.savez_compressed(tmp,x=np.concatenate([h,l],1),sid=sids[i],hashes=[sha(v) for v in x],donors=donors)
    if path.exists():
        with np.load(path) as other,np.load(tmp) as part:np.testing.assert_array_equal(other["hashes"],part["hashes"])
        tmp.unlink()
    else:tmp.replace(path)
    print(i)
