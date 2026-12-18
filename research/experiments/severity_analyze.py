from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]/'results'
z=np.load(R/'severity.npz')
p=z['p'];rows=[];metrics=[]
names=['CMU-MOSEI','MELD','CMU-MOSI']
for j,d in enumerate(names):
    ix=slice(j*128,j*128+128);y=z['label'][ix]
    groups,g=np.unique(z['source'][ix],return_inverse=True);n=len(groups)
    rng=np.random.default_rng(918)
    w=rng.multinomial(n,np.ones(n)/n,8000).astype(float)
    u=rng.multinomial(6,np.ones(6)/6,8000)/6
    den=[w@np.bincount(g[y==c],minlength=n) for c in [0,1]]
    assert all((t>0).all() for t in den)
    for h,snr in enumerate(z['snr']):
        q=p[:,:,:,h,:,ix]
        pred=q.argmax(-1);hits=pred==y
        for ia,s,k,r in np.ndindex(q.shape[:4]):
            dec=pred[ia,s,k,r]
            ok=hits[ia,s,k,r]
            conf=q[ia,s,k,r].max(-1).astype(float)
            ece=abs(np.bincount(np.searchsorted(np.linspace(0,1,11)[1:],conf),weights=ok-conf)).sum()/len(y)
            f1=np.mean([2*(ok&(y==c)).sum()/((dec==c).sum()+(y==c).sum()) for c in [0,1]])
            metrics.append(dict(dataset=d,arch=z['arch'][ia],seed=z['seed'][s],method=z['method'][k],noise=z['noise'][r],
                           snr=snr,uar=100*np.mean([ok[y==c].mean() for c in [0,1]]),acc2=100*ok.mean(),macro_f1=f1*100,ece=ece*100))
        vals={'positive drift':pred[:,:,:,1]-pred[:,:,:,0],'probability shift':abs(q[:,:,:,1,:,1]-q[:,:,:,0,:,1]),
              'switch':pred[:,:,:,1]!=pred[:,:,:,0],'mean UAR':hits.mean(3),'both correct':hits.all(3)}
        for metric,v in vals.items():
            v=100*v.astype(float).mean(0)
            for k,method in enumerate(z['method']):
                a=v[:,k];delta=a-v[:,0]
                pts=[];draws=[];scores=[]
                for c in [0,1]:
                    sel=y==c
                    scores.append(a[:,sel].mean())
                    pts.append(delta[:,sel].mean(1))
                    group=np.stack([np.bincount(g[sel],weights=r[sel],minlength=n) for r in delta])
                    draws.append(((w@group.T)*u).sum(1)/den[c])
                lo,hi=np.percentile(np.mean(draws,0),[2.5,97.5])
                rows.append(dict(dataset=d,method=method,snr=snr,metric=metric,score=np.mean(scores),delta=np.mean(pts),low=lo,high=hi,
                                 negative=scores[0],positive=scores[1],positive_seeds=int((np.mean(pts,0)>0).sum())))
df=pd.DataFrame(rows);df.to_csv(R/'severity_effects.csv',index=False)
mm=pd.DataFrame(metrics)
five=np.load(R/'drift_probe.npz')
base={}
for j,d in enumerate(names):
    ix=slice(j*128,j*128+128)
    y=five['label'][ix]
    hit=five['p'][:,:,:,0,ix].argmax(-1)==y
    uar=np.mean([hit[...,y==c].mean(-1) for c in [0,1]],0)*100
    for ia,s,k in np.ndindex(uar.shape):
        base[d,five['arch'][ia],s+42,five['method'][k]]=uar[ia,s,k]
mm['gap_from_unperturbed']=[base[r.dataset,r.arch,r.seed,r.method]-r.uar for r in mm.itertuples()]
mm['gap_from_10dB']=mm.groupby(['dataset','arch','seed','method','noise']).uar.transform('last')-mm.uar
mm.to_csv(R/'severity_metrics.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(11,4.5),sharey=True)
lines=['# Does the correction transfer to different signal-to-noise ratios?','',
       'The correction uses a single direction estimated at 5 dB. Every model is frozen. The 0 and 10 dB conditions were held out by severity. They reuse the same clips and noise realizations. The transcript from unperturbed speech and the surgical mask stay fixed. Lower SNR means more noise. A single white-noise realization is used throughout, including at 5 dB, so the central estimates may differ from the earlier two-draw analysis.','',
       '![Transfer by severity](../figures/severity.png)','',
       'Changes relative to paired training use 95% paired intervals resampling sources and training seeds. Mean UAR averages the two noise types. Both correct requires the prediction to be correct under each. Probability shift is the class-balanced mean absolute change in positive probability between competing speech and white noise. All scores are percentages or percentage points. [Protocol](../experiments/severity_protocol.md).','']
for ax,d in zip(axs,names):
    x=df[(df.dataset==d)&(df.method=='contrast')].set_index(['snr','metric'])
    lines+=[f'## {d}','','| SNR | Drift before → after | Probability shift Δ | Mean UAR Δ | Both correct Δ |','|---|---:|---:|---:|---:|']
    for i,snr in enumerate(z['snr']):
        a=x.loc[snr,'positive drift']
        def fmt(r):return f'{r.delta:+.2f} [{r.low:+.2f}, {r.high:+.2f}]'
        lines.append(f'| {snr} dB | {a.score-a.delta:+.2f} → {a.score:+.2f} | '+' | '.join(fmt(x.loc[snr,k]) for k in ['probability shift','mean UAR','both correct'])+' |')
        for k,(metric,col) in enumerate([('probability shift','#0f7281'),('mean UAR','#af5725')]):
            r=x.loc[snr,metric];y=i+(k-.5)*.23
            ax.plot([r.low,r.high],[y,y],lw=2,color=col)
            ax.scatter(r.delta,y,color=col,label=metric if i==0 else None,zorder=3)
    lines+=[''];ax.axvline(0,lw=1,color='#778b8d');ax.set_title(d)
    ax.set_yticks(range(3),['0 dB','5 dB','10 dB']);ax.set_ylim(2.5,-.5)
    ax.set_xlabel('Change in points');ax.grid(axis='x',alpha=.22);ax.spines[['left','top','right']].set_visible(False)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.tight_layout(rect=[0,.08,1,1]);fig.savefig(R.parent/'figures/severity.png',dpi=180,bbox_inches='tight')
lines+=['[Per-seed results](severity_metrics.csv) · [Controls and intervals](severity_effects.csv)']
(R/'severity.md').write_text('\n'.join(lines)+'\n')
