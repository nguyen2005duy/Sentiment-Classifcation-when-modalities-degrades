from beam_decode import decoder,root,sha,sys,json,np,man,time,R
import holdout_data as dev, replication_features as test,mosi_features as transfer
from scipy.signal import stft,istft
from scipy.ndimage import uniform_filter
dest=root/'experiments/enhance_speech'
dest.mkdir(exist_ok=True)
def enhance(x):
    f,_,z=stft(x.astype(float),fs=16000,nperseg=400,noverlap=240,nfft=512)
    power=abs(z)**2
    floor=np.quantile(power,.2,axis=1)/(-np.log(.8))
    band=floor[(f>=250)&(f<=7500)]
    eps=max(power.max()*1e-12,1e-24)
    flat=np.exp(np.log(band+eps).mean())/(band.mean()+eps)
    smooth=uniform_filter(power,size=(3,3)).clip(0)
    gain=(smooth/(smooth+floor[:,None]+eps)).clip(.1,1)
    y=istft(z*gain,fs=16000,nperseg=400,noverlap=240,nfft=512)[1][:len(x)].astype('float32')
    assert len(y)==len(x) and np.isfinite(y).all() and 0<flat<1.000001
    return y,float(flat)
def sample(i):
    if i<342:return dev.sids[i],dev.waveforms(i)[0]
    if i<928:
        j=i-342
        return test.sids[j],[test.audio_clip(test.sids[j]),*test.new_pair(j)[0]]
    j=i-928
    return transfer.ids[j],transfer.waves(j)
if __name__=='__main__':
    j,n=map(int,sys.argv[1:])
    run=decoder()
    for start in range(8*j,1584,8*n):
        path=dest/f'decode_{start:04}.json'
        if path.exists():continue
        pairs=[];items=[]
        for i in range(start,start+8):
            sid,waves=sample(i)
            for h,x in enumerate(waves):
                t=time.perf_counter()
                y,flat=enhance(x)
                ms=1000*(time.perf_counter()-t)
                items.append(dict(sid=str(sid),h=h,sha=sha(x),enhanced_sha=sha(y),flat=flat,ms=ms))
                pairs.append(y)
        t=time.perf_counter()
        pred=run(pairs,1,5120)
        decode_ms=1000*(time.perf_counter()-t)/len(pairs)
        for item,p in zip(items,pred,strict=True):item.update(text=p[0],decode_ms=decode_ms)
        path.with_suffix('.tmp').write_text(json.dumps(items))
        path.with_suffix('.tmp').replace(path)
        print('decoded',start)
