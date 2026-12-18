"""Evaluate the additional source-disjoint pairing on all source groups."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'replication.npz')
rows=[];effects=[]
P=np.eye(192)-np.load(R/'drift_filters.npz')['contrast']
axis=np.linalg.eigh(P)[1][:,-1]
# Orient with the original training-domain mechanism study only, not new labels.
old=np.load(R/'phase.npz')['audio']
if (old[2]-old[0]).mean(0)@axis<0:axis=-axis
lines=['# Additional test sources and independent background donors','',
'One new utterance per remaining test source. No foreground source appeared in the original 256-clip paired waveform probe. The background videos are from the training calibration partition and disjoint from the earlier donor pool. No temperature scaling is used. All models and directions were frozen before extracting these noise pairs. The test sets have prior archive results. [Protocol](../experiments/replication_protocol.md).','',
'Decision drift measures the class-balanced increase in positive predictions under competing speech versus white noise. Probability shift is the class-balanced mean absolute change in positive probability. Switch is the percentage of decisions that change. UAR averages both noise types. Both correct requires correctness under both. Intervals resample training seeds and sources independently 8,000 times. The mask stays fixed. Both speech paths below refer to different fixed transcript choices. Only acoustic inputs change.','']
for d in np.unique(z['dataset']):
    ix=z['dataset']==d
    y=z['label'][ix]
    groups,g=np.unique(z['source'][ix],return_inverse=True)
    n=len(groups)
    assert n==len(y)
    rng=np.random.default_rng(57120)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)[:,g]
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w[:,y==c].sum(1) for c in [0,1]]
    assert all((a>0).all() for a in den)
    geom=z['acoustic'][ix,1]-z['acoustic'][ix,0]
    lines+=[f'## {d}','',f'{n} sources. {int(np.sum(geom@axis>0))} paired acoustic changes projected positively on the earlier direction. Cosine agreement of the average change was {geom.mean(0)@axis/np.linalg.norm(geom.mean(0)):.3f}.','']
    for j,text in enumerate(z['text']):
        p=z['p'][:,:,:,j][:,:,:,:,ix]
        pred=p.argmax(-1)
        hits=pred==y
        uar=100*np.mean([hits[...,y==c].mean(-1) for c in (0,1)],0)
        for a,s,k,h in np.ndindex(p.shape[:4]):
            d0=pred[a,s,k,h];ok=hits[a,s,k,h];conf=p[a,s,k,h].max(-1).astype(float)
            ec=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/n
            f1=np.mean([2*(ok&(y==c)).sum()/((d0==c).sum()+(y==c).sum()) for c in [0,1]])
            rows.append(dict(dataset=d,text=text,arch=z['arch'][a],seed=s+42,method=z['method'][k],audio=z['audio'][h],
                uar=uar[a,s,k,h],macro_f1=100*f1,acc2=100*ok.mean(),ece=100*ec,gap=uar[a,s,k,0]-uar[a,s,k,h]))
        vals={'drift':pred[:,:,:,2]-pred[:,:,:,1],'probability shift':abs(p[:,:,:,2,:,1]-p[:,:,:,1,:,1]),
              'switch':pred[:,:,:,2]!=pred[:,:,:,1],'mean UAR':hits[:,:,:,1:].mean(3),'both correct':hits[:,:,:,1:].all(3)}
        table={}
        for key,v in vals.items():
            val=100*v.astype(float).mean(0)
            for k,m in enumerate(z['method']):
                # Compute score and difference against paired training with identical bootstrap draws.
                estimates=[];draws=[]
                for c in [0,1]:
                    sel=y==c
                    estimates.append(val[:,k,sel].mean(1))
                    draws.append(((w[:,sel]@val[:,k,sel].T)*u).sum(1)/den[c])
                est=np.mean(estimates);bs=np.mean(draws,0)
                if k==0:base=est;ref=bs
                lo,hi=np.percentile(bs-ref,[2.5,97.5]);a0,a1=np.percentile(bs,[2.5,97.5])
                effects.append(dict(dataset=d,text=text,method=m,metric=key,score=est,score_low=a0,score_high=a1,
                                    delta=est-base,low=lo,high=hi,negative=estimates[0].mean(),positive=estimates[1].mean()))
                table[m,key]=f'{est:.2f}' if not k else f'{est:.2f} ({est-base:+.2f} [{lo:+.2f}, {hi:+.2f}])'
        lines+=[f'### Fixed {text} transcript','','Each entry gives the score, followed by its difference from the baseline and a 95% interval.','',
                '| Method | Drift | Probability shift | Switch | Mean UAR | Both correct |','|---|---:|---:|---:|---:|---:|']
        for m in z['method']:lines.append('| '+m+' | '+' | '.join(table[m,k] for k in vals)+' |')
        lines+=['']
lines+=['Methods remove one direction between noise types (contrast), from clean audio to one noise type (white or speech), the span of both, or one random direction. Muted sets the direct audio input to zero. Its perfect invariance follows by construction.','',
        '[Per-seed scores](replication_metrics.csv) · [Effects](replication_effects.csv) · [Source and donor audit](replication_audit.csv)']
pd.DataFrame(rows).to_csv(R/'replication_metrics.csv',index=False)
df=pd.DataFrame(effects)
df.to_csv(R/'replication_effects.csv',index=False)
(R/'replication.md').write_text('\n'.join(lines)+'\n')
print(df[(df.method=='contrast')&(df.text=='reference')].round(3).to_string(index=False))
