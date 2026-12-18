from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'alignment_mosi.npz')
audit=pd.read_csv(R/'alignment_mosi_audit.csv')
P=z['p'];names=list(z['method']);y=z['label']
metrics=[];effects=[]
pred=P.argmax(-1)
hits=pred==y
uar=100*np.mean([hits[...,y==c].mean(-1) for c in [0,1]],0)
for i,j,k,h in np.ndindex(P.shape[:4]):
    ok=hits[i,j,k,h];v=pred[i,j,k,h];conf=P[i,j,k,h].max(-1)
    f1=np.mean([2*(ok&(y==c)).sum()/((v==c).sum()+(y==c).sum()) for c in [0,1]])
    ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/len(y)
    metrics.append(dict(arch=z['arch'][i],seed=z['seed'][j],method=names[k],condition=z['condition'][h],
                        uar=uar[i,j,k,h],acc2=ok.mean()*100,macro_f1=f1*100,ece=ece*100,
                        gap=uar[i,j,k,0]-uar[i,j,k,h],masked_gap=uar[i,j,k,1]-uar[i,j,k,h]))
pd.DataFrame(metrics).to_csv(R/'alignment_mosi_metrics.csv',index=False)
dup=np.flatnonzero(audit[audit.condition=='original'].sha.duplicated(keep=False).to_numpy())
assert len(dup)==2
for skip in [-1,*dup]:
    mask=np.arange(len(y))!=skip
    label=y[mask]
    groups,g=np.unique(z['source'][mask],return_inverse=True)
    assert len(groups)==31
    w=np.random.default_rng(66510).multinomial(31,np.full(31,1/31),8000).astype(float)[:,g]
    u=np.random.default_rng(66511).multinomial(6,np.ones(6)/6,8000)/6
    valid=np.all([w[:,label==c].sum(1)>0 for c in [0,1]],0)
    w,u=w[valid],u[valid]
    for c in [0,1]:w[:,label==c]/=2*w[:,label==c].sum(1)[:,None]
    for k,q in [(i,0) for i in range(8)]+[(1,i) for i in range(2,8)]:
        d=100*(hits[:,:,k].astype(float)-hits[:,:,q])
        for name,x in [('original',d[:,:,1]),('joint',d[:,:,2]),('masked gap reduction',d[:,:,2]-d[:,:,1])]:
            sub=x[...,mask]
            scores=np.mean([sub[...,label==c].mean(-1) for c in [0,1]],0)
            draws=((w@sub.mean(0).T)*u).sum(1)
            low,high=np.percentile(draws,[2.5,97.5])
            effects.append(dict(excluded=skip,method=names[k],control=names[q],metric=name,delta=scores.mean(),
                              low=low,high=high,tmc=scores[0].mean(),softmax=scores[1].mean(),positive_seeds=(scores.mean(0)>0).sum()))
df=pd.DataFrame(effects)
df.to_csv(R/'alignment_mosi_effects.csv',index=False)
lines=['# Same-batch transfer to CMU-MOSI','',
'The two alignments were decoded in a single batch for each waveform. The first alignment alternates by clip. The 656 non-neutral test clips belong to 31 source videos. The baseline and shifted variant use one transcript each. Blend averages their embeddings. Mean averages their predictions. Repeat_blend averages the same-batch unshifted embedding with the earlier unshifted embedding. The other arms use the same definitions as the [matched comparison](alignment.md).','',
'Original uses unperturbed speech and a surgical overlay. Joint uses the same overlay with 5 dB white noise reaching the audio and text encoders. Clean bypasses the recognizer and uses visible faces. Percentages average both architectures and six seeds. Paired intervals resample seeds and entire source videos. [Protocol](../experiments/alignment_transfer_protocol.md).','',
'| Method | Clean UAR | Original UAR | Joint UAR | Joint Δ vs matched [95%] |','|---|---:|---:|---:|---:|']
for k,m in enumerate(names):
    s=df[(df.method==m)&(df.control=='matched')&(df.metric=='joint')&(df.excluded==-1)].iloc[0]
    lines.append('| '+m+' | '+' | '.join(f'{x:.2f}' for x in uar[:,:,k].mean((0,1)))+f' | {s.delta:+.2f} [{s.low:+.2f}, {s.high:+.2f}] |')
lines+=['','[Metrics](alignment_mosi_metrics.csv) · [Contrasts and duplicate exclusions](alignment_mosi_effects.csv) · [Waveform and word errors](alignment_mosi_audit.csv)']
(R/'alignment_mosi.md').write_text('\n'.join(lines)+'\n')
print(df[(df.method=='blend')&(df.metric=='joint')&(df.excluded==-1)].round(2).to_string(index=False))
