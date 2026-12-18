from joint_decode import *
from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
from extract_hubert_er_gpu import encode_batch
j,n=map(int,sys.argv[1:])
path=Path.home()/'.cache/huggingface/hub/models--superb--hubert-large-superb-er/snapshots/ef1a2ebfd7cfc424dc7f0fbcdc406e8b794d63bb'
feat=AutoFeatureExtractor.from_pretrained(path,local_files_only=True)
model=AutoModelForAudioClassification.from_pretrained(path,local_files_only=True).eval()
for i in range(j,len(sids),n):
    path=dest/f'clean_{i:04}.npz'
    if path.exists():continue
    x=audio_clip(sids[i])
    with torch.inference_mode():h,l=encode_batch([x],feat,model,'cpu')
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=np.concatenate([h,l],1)[0],sid=sids[i],sha=sha(x))
    tmp.replace(path)
    print(i)
