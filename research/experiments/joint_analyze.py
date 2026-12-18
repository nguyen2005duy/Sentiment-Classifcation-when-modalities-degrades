from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'joint_speech.npz')
audit=pd.read_csv(R/'joint_speech_audit.csv')
np.testing.assert_array_equal(z['ids'],audit.sample_id)
metrics=[];effects=[];paths=[]
lines=['# Joint acoustic and transcript degradation on additional sources','',
'This internal replication uses one example per remaining source group in MOSEI and MELD. The same waveform is sent to both frozen encoders for the joint conditions. Original means unperturbed speech and its own Whisper transcript. The simulated surgical mask stays fixed. Each method is frozen. The test is exploratory because of earlier use of both corpora. [Design](../experiments/joint_protocol.md).','',
       'Reported percentages weight both classes equally. Joint UAR is mean recall averaged over the two 5 dB noise types. Both correct requires a correct prediction under both. Differences in parentheses compare against paired training, with 95% intervals over 8,000 paired source and seed draws.','']
for ds in np.unique(z['dataset']):
    sel=z['dataset']==ds
    y=z['label'][sel]
    sources,g=np.unique(z['source'][sel],return_inverse=True);n=len(sources)
    assert n==len(y)
    rng=np.random.default_rng(57120)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)[:,g]
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w[:,y==c].sum(1) for c in [0,1]]
    def paired(delta):
        draws=[];pts=[]
        for c in [0,1]:
            mask=y==c
            draws.append(100*((w[:,mask]@delta[:,mask].T)*u).sum(1)/den[c])
            pts.append(100*delta[:,mask].mean())
        lo,hi=np.quantile(np.mean(draws,0),[.025,.975])
        return dict(delta=np.mean(pts),low=lo,high=hi,negative=pts[0],positive=pts[1])
    p=z['p'][...,sel,:]
    pred=p.argmax(-1)
    hits=pred==y
    uar=100*np.mean([hits[...,y==c].mean(-1) for c in [0,1]],0)
    for i,s,k,a,t in np.ndindex(p.shape[:5]):
        r=pred[i,s,k,a,t];ok=hits[i,s,k,a,t];conf=p[i,s,k,a,t].max(-1).astype(float)
        ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/n
        f1=np.mean([2*(ok&(y==c)).sum()/((r==c).sum()+(y==c).sum()) for c in [0,1]])
        metrics.append(dict(dataset=ds,arch=z['arch'][i],seed=42+s,method=z['method'][k],audio=z['noise'][a],text=z['noise'][t],
                   uar=uar[i,s,k,a,t],macro_f1=f1*100,acc2=100*ok.mean(),ece=100*ece,gap=uar[i,s,k,0,0]-uar[i,s,k,a,t]))
    sub=audit[sel]
    wer=[100*sub[k].sum()/sub.words.sum() for k in ['err_orig','err_white','err_speech']]
    lines+=[f'## {ds}','',f'{n} clips. Original WER {wer[0]:.1f}%, white noise {wer[1]:.1f}%, competing speech {wer[2]:.1f}%.','',
            '| Changed path | White noise UAR loss | Competing speech UAR loss |','|---|---:|---:|']
    base=hits[:,:,0].mean(0)
    for title in ['Audio','Transcript','Joint','Extra transcript loss']:
        values=[]
        for h in [1,2]:
            diff={'Audio':base[:,0,0]-base[:,h,0],'Transcript':base[:,0,0]-base[:,0,h],
                  'Joint':base[:,0,0]-base[:,h,h],'Extra transcript loss':base[:,h,0]-base[:,0,h]}[title]
            r=paired(diff)
            paths.append(dict(dataset=ds,path=title,noise=z['noise'][h],**r))
            values.append('{delta:+.2f} [{low:+.2f}, {high:+.2f}]'.format(**r))
        lines.append('| '+title+' | '+' | '.join(values)+' |')
    lines+=['','| Method | Original UAR | Joint UAR | Both correct | Switch |','|---|---:|---:|---:|---:|']
    W=hits[:,:,:,1,1];B=hits[:,:,:,2,2]
    vals={'original':hits[:,:,:,0,0],'joint':(W.astype(float)+B)/2,'both correct':W&B,'switch':W!=B}
    table={}
    for key,v in vals.items():
        a=v.mean(0)
        for k,m in enumerate(z['method']):
            score=100*np.mean([a[:,k,y==c].mean() for c in [0,1]])
            r=paired(a[:,k]-a[:,0])
            effects.append(dict(dataset=ds,method=m,metric=key,control='base',score=score,**r))
            table[m,key]=f'{score:.2f}' if k==0 or key in ['original','switch'] else f'{score:.2f} ({r["delta"]:+.2f} [{r["low"]:+.2f}, {r["high"]:+.2f}])'
            if k>1:
                effects.append(dict(dataset=ds,method='contrast',metric=key,control=m,score=100*np.mean([a[:,1,y==c].mean() for c in [0,1]]),**paired(a[:,1]-a[:,k])))
    for m in z['method']:lines.append('| '+m+' | '+' | '.join(table[m,k] for k in vals)+' |')
    lines.append('')
lines+=['Extra transcript loss is transcript loss minus direct acoustic loss. The white and speech controls remove one direction relative to clean training audio. Contrast removes their difference. Span removes both. Muted and silent disable direct audio at inference only or throughout training and inference respectively. Mixture averages baseline and muted predictions.','',
        '[Per-run scores](joint_speech_metrics.csv) · [Paired comparisons](joint_speech_effects.csv) · [Noise paths](joint_speech_paths.csv) · [Waveform audit](joint_speech_audit.csv)']
pd.DataFrame(metrics).to_csv(R/'joint_speech_metrics.csv',index=False)
pd.DataFrame(effects).to_csv(R/'joint_speech_effects.csv',index=False)
pd.DataFrame(paths).to_csv(R/'joint_speech_paths.csv',index=False)
(R/'joint_speech.md').write_text('\n'.join(lines)+'\n')
