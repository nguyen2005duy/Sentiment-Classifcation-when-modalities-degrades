from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'holdout.npz')
audit=pd.read_csv(R/'holdout_audit.csv')
measures=[];effects=[];requests=[]
lines=['# Source-disjoint validation of transcript alignment','',
'Blend averages the embeddings of two greedy transcripts with a 320 ms shift. Beam_embed averages the two returned by width-two beam search at the original alignment. Mean and beam_mean average sentiment probabilities. Matched uses greedy decoding without the shift. Confidence and ratio reuse the fixed training-calibration thresholds. One example per validation source is evaluated. MOSEI validation has prior development use. Original uses unperturbed speech and masked video. Joint averages white noise and competing speech at 5 dB. Both correct requires correct decisions under both interference types. The two architectures and six training seeds remain fixed. Intervals resample sources and seeds 8,000 times. [Design](../experiments/holdout_protocol.md).','']
for ds in np.unique(z['dataset']):
    mask=z['dataset']==ds
    y=z['label'][mask]
    n=len(y)
    rng=np.random.default_rng(33295)
    w=rng.multinomial(n,np.full(n,1/n),8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    for c in [0,1]:w[:,y==c]/=2*w[:,y==c].sum(1)[:,None]
    def point(x):return np.mean([x[...,y==c].mean() for c in [0,1]])
    def boot(x):return ((w@x.T)*u).sum(1)
    def report(x,den=None):
        avg=x.mean(0)
        draws=boot(avg)
        val=point(avg)
        if den is not None:
            d=den.mean(0)
            b=boot(d)
            draws=draws[b>0]/b[b>0]
            val/=point(d)
        lo,hi=np.percentile(draws,[2.5,97.5])
        return dict(delta=val*100,low=lo*100,high=hi*100)
    p=z['p'][...,mask,:]
    pred=p.argmax(-1)
    hit=(pred==y).astype(float)
    uar=100*np.mean([hit[...,y==c].mean(-1) for c in [0,1]],0)
    for i,j,k,h in np.ndindex(p.shape[:4]):
        ok=hit[i,j,k,h];r=pred[i,j,k,h]
        f1=np.mean([2*(ok*(y==c)).sum()/((r==c).sum()+(y==c).sum()) for c in [0,1]])
        conf=p[i,j,k,h].max(-1)
        ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/n
        measures.append(dict(dataset=ds,arch=z['arch'][i],seed=z['seed'][j],method=z['method'][k],condition=z['noise'][h],
                        uar=uar[i,j,k,h],macro_f1=f1*100,acc2=ok.mean()*100,ece=100*ece,gap=uar[i,j,k,0]-uar[i,j,k,h]))
    lines+=[f'## {ds} · {n} sources','','| Waveform | Alignment pair differs | Beam pair differs | First beam WER |','|---|---:|---:|---:|']
    for h,name in enumerate(z['noise']):
        t=audit[(audit.dataset==ds)&(audit.noise==name)]
        np.testing.assert_array_equal(t.sample_id,z['ids'][mask])
        lines.append(f'| {name} | {100*t.align_change.mean():.2f} | {100*t.beam_change.mean():.2f} | {100*t.top.sum()/t.words.sum():.2f} |')
    lines+=['','| Method | Original UAR | Joint UAR | Both correct | Switch | Joint Δ vs matched [95%] |','|---|---:|---:|---:|---:|---:|']
    A=hit[:,:,:,1];B=hit[:,:,:,2]
    vals={'original':hit[:,:,:,0],'joint':(A+B)/2,'both':A*B,'switch':np.abs(A-B)}
    for k,m in enumerate(z['method']):
        scores=[]
        for metric,v in vals.items():
            score=100*point(v[:,:,k])
            scores.append(f'{score:.2f}')
            for j in ([0]+[h for h in range(2,len(z['method']))] if k==1 else [0,4,7] if k==6 else [0,1,6,9] if k==8 else [0]):
                diff=v[:,:,k]-v[:,:,j]
                s=report(diff)
                s.update(tmc=100*point(diff[0]),softmax=100*point(diff[1]),positive_seeds=sum(point(x)>0 for x in diff.mean(0)))
                if metric=='joint' and j==0:delta='{delta:+.2f} [{low:+.2f}, {high:+.2f}]'.format(**s)
                effects.append(dict(dataset=ds,method=m,control=z['method'][j],metric=metric,score=score,**s))
        lines.append('| '+' | '.join([m,*scores,delta])+' |')
    lines+=['','| Policy | Original requests | Noisy requests |','|---|---:|---:|']
    for k,name in enumerate(['confidence','ratio']):
        gate=z['gate'][:,:,k][...,mask]
        a=100*gate[:,:,0].mean()
        b=100*gate[:,:,1:].mean()
        requests.append(dict(dataset=ds,method=name,original=a,noisy=b))
        lines.append(f'| {name} | {a:.2f} | {b:.2f} |')
    lines.append('')
    for metric in ['joint','both','original']:
        row=next(x for x in effects if x['dataset']==ds and x['method']=='blend' and x['control']=='beam_embed' and x['metric']==metric)
        lines+=['Alignment minus beam embedding average for '+metric+' in points {delta:+.2f} [{low:+.2f}, {high:+.2f}].'.format(**row),'']
for key,rows in [('metrics',measures),('effects',effects),('requests',requests)]:pd.DataFrame(rows).to_csv(R/f'holdout_{key}.csv',index=False)
lines+=['[Per-run scores](holdout_metrics.csv) · [Contrasts](holdout_effects.csv) · [Decode audit](holdout_audit.csv)']
(R/'holdout.md').write_text('\n'.join(lines)+'\n')
