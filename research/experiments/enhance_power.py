from enhance_data import enhance,root,R,np,test,dev
import pandas as pd
from scipy.signal import butter,sosfilt
bank=np.load(root/'experiments/paired_training/train.npz')
assert set(bank['ids'])<=set(test.ref['fit_ids'])
rng=np.random.default_rng(49115)
from scipy.signal import stft
from scipy.stats import spearmanr
def ratio_floor(x):
    p=np.abs(stft(x.astype(float),fs=16000,nperseg=400,noverlap=240,nfft=512)[2])**2
    return np.quantile(p,.2,axis=1).sum()/(-np.log(.8)*p.mean(1).sum())
old=pd.read_csv(R/'enhance_stress.csv')
eligible=sorted(set(bank['ids'])-set(old.sid))
rng=np.random.default_rng(9446)
rows=[]
for sid in rng.choice(eligible,64,replace=False):
    x=test.audio_clip(sid).astype(float);n=len(x)
    w=rng.normal(size=n);freq=np.maximum(np.fft.rfftfreq(n,1/16000),60)
    speech=np.zeros(n);count=0
    for src in rng.permutation(dev.donor_sources):
        if src==test.b.source_group(test.man[sid]):continue
        a=test.audio_clip(rng.choice(dev.donor_pool[src])).astype(float)
        if a.std()<1e-8:continue
        speech+=((a-a.mean())/a.std())[(np.arange(n)+rng.integers(len(a)))%len(a)]
        count+=1
        if count==4:break
    noises={'white':w,'pink':np.fft.irfft(np.fft.rfft(w)/np.sqrt(freq),n=n),
        'brown':np.fft.irfft(np.fft.rfft(w)/freq,n=n),'lowpass':sosfilt(butter(4,1500,fs=16000,output='sos'),w),
        'modulated':w*(1+.95*np.sin(6*np.pi*np.arange(n)/16000)),'speech':speech}
    def ratio(y):return 20*np.log10(np.linalg.norm(x)/np.linalg.norm(x-y))
    y,f=enhance(x)
    rows.append(dict(sid=sid,noise='original',snr=np.inf,flat=f,trigger=f>=.3,out=ratio(y),delta=np.nan,fraction=ratio_floor(x)))
    for name,v in noises.items():
        v=v-v.mean()
        for snr in (0,5,10):
            noisy=x+v*(np.linalg.norm(x)/np.linalg.norm(v))*10**(-snr/20)
            assert abs(ratio(noisy)-snr)<1e-7
            y,f=enhance(noisy)
            rows.append(dict(sid=sid,noise=name,snr=snr,flat=f,trigger=f>=.3,out=ratio(y),delta=ratio(y)-snr,fraction=ratio_floor(noisy)))
df=pd.DataFrame(rows)
assert len(df)==1216 and df.sid.nunique()==64
df['power_gate']=df.fraction>=.1
df.to_csv(R/'enhance_power.csv',index=False)
print(df.groupby(['noise','snr'])[['trigger','power_gate','delta']].mean().round(3))
for level in [0,5,10]:
    q=df[df.snr==level]
    k=q.trigger.sum()
    print('level',level,'n',k)
    for key in ['flat','fraction']:
        print(key,'rho',spearmanr(q[key],q.delta).statistic,'gain',q.nlargest(k,key).delta.mean())
