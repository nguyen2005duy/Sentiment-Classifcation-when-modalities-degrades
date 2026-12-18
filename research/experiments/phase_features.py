from severity_features import *
out=root/'experiments/phase_audio'
out.mkdir(exist_ok=True)
def phase(i):
    if i<256:x,w=waveforms(i)[:2]
    else:x,w=mosi_waves(mi[i-256])
    y,_=generate(i)
    with np.load(cache/f'audio_{i:04}.npz') as f:assert sha(y)==str(f['hashes'])
    u=y.astype(float)-x
    spectrum=np.fft.rfft(u)
    theta=np.random.default_rng(910327+i).uniform(-np.pi,np.pi,len(spectrum))
    theta[0]=0
    if len(x)%2==0:theta[-1]=0
    signal=np.fft.irfft(spectrum*np.exp(1j*theta),n=len(x))
    noisy=(x+signal).astype('float32')
    actual=noisy.astype(float)-x
    err=np.linalg.norm(abs(np.fft.rfft(actual))-abs(spectrum))/np.linalg.norm(spectrum)
    snr=20*np.log10(np.linalg.norm(x)/np.linalg.norm(actual))
    assert err<1e-6 and abs(snr-5)<1e-4
    return noisy,err,snr
if __name__=='__main__':
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
    from extract_hubert_er_gpu import encode_batch
    j,n=map(int,sys.argv[1:])
    path=Path.home()/'.cache/huggingface/hub/models--superb--hubert-large-superb-er/snapshots/ef1a2ebfd7cfc424dc7f0fbcdc406e8b794d63bb'
    feat=AutoFeatureExtractor.from_pretrained(path,local_files_only=True)
    model=AutoModelForAudioClassification.from_pretrained(path,local_files_only=True).eval()
    for i in range(j,384,n):
        dest=out/f'{i:04}.npz'
        if dest.exists():continue
        x,err,snr=phase(i)
        with torch.inference_mode():h,l=encode_batch([x],feat,model,'cpu')
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,x=np.concatenate([h,l],1)[0],sid=ids[i],sha=sha(x),error=err,snr=snr)
        tmp.replace(dest)
        print(i,flush=True)
