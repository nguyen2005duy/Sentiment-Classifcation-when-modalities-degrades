"""Compact report and paired contrasts with source-level confidence intervals."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
R=root/'results'
metrics=pd.read_csv(R/'shared_metrics.csv')
effects=pd.read_csv(R/'shared_effects.csv')
audit=pd.read_csv(R/'shared_audit.csv')
z=np.load(root.parent/'experiments/shared_speech/projected.npz')
lines=['# When background noise changes both sound and transcript','',
'The 72 training runs used TMC and Softmax, six fixed seeds and the same 12 epochs. The shared-noise arm changed the degraded pass for 256 of 6,478 fit clips. Each selected clip appeared six times with each noise draw in each channel before dropout. The crossed arm reversed the association between draws. The original arm used the unperturbed waveform for these clips. The base arm retained filtered audio and its Whisper transcript. Balanced and Brier use the previous loss controls.','',
'Each test subset contains 128 clips. HuBERT and Whisper received identical waveform bytes for each matched pair. The unperturbed condition uses Whisper too. The two independent white noise draws have 5 dB SNR each and share source speech. Scores average over draws after calculating each metric. All probe contrasts below hold the synthetic surgical mask fixed. Intervals use 4,000 paired source bootstrap draws conditional on the fitted models. All comparisons are exploratory.','',
'![Shared noise effects](../figures/shared.png)','']
fig,axs=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
labels=['Only sound degraded','Only transcript degraded','Both degraded','Shared vs crossed at test','Matched vs crossed training','Matched vs paired training']
keys=['mask_audio_loss','mask_text_loss','mask_joint_loss','mask_coupling','mask_same matched-crossed','mask_same matched-base']
extras=[]
for ax,d in zip(axs,['CMU-MOSEI','MELD']):
    a=audit[(audit.dataset==d)&(audit.split=='test')]
    m=metrics[(metrics.dataset==d)&(metrics.condition=='mask_same')]
    e=effects[(effects.dataset==d)&(effects.arch=='both')&(effects.metric=='uar')].set_index('contrast')
    n=m.sources.iloc[0]
    wer=[a[c].sum()*100/a.words.sum() for c in ['original','a','b']]
    cap=(a.samples==160000).sum()
    lines+=[f'## {d}','',f'{n} sources. Normalized transcripts differed between the two noisy draws on {a.different.sum()} clips. Word error rate was {wer[0]:.1f}% on unperturbed speech and {np.mean(wer[1:]):.1f}% averaged over noisy draws. The {cap} clips at the ten-second cap may have incomplete speech relative to the full transcript.','',
    '| Matched test noise | UAR | Macro-F1 | Acc-2 | ECE | Gap |','|---|---:|---:|---:|---:|---:|']
    for name,r in m.groupby('method',sort=False):
        lines.append('| '+name+' | '+' | '.join(f'{r[c].mean():.2f}' for c in ['uar','macro_f1','acc2','ece','gap'])+' |')
    lines+=['','Gap uses unperturbed speech, Whisper and unobstructed video as the reference. Reported scores are percentages. The first three contrasts measure UAR lost relative to masked video with unperturbed speech. Remaining contrasts are signed UAR differences.','',
            '| Contrast | UAR points | Paired 95% interval |','|---|---:|---:|']
    for i,(k,label) in enumerate(zip(keys,labels)):
        r=e.loc[k];sign=-1 if i<3 else 1
        lines.append(f'| {label} | {r.estimate:+.2f} | [{r.low:+.2f}, {r.high:+.2f}] |')
        ax.plot([sign*r.low,sign*r.high],[i,i],lw=2,color='#137370' if i<3 else '#993e27')
        ax.scatter(sign*r.estimate,i,s=45,color='#137370' if i<3 else '#993e27',zorder=3)
    ax.set_title(d);ax.axvline(0,lw=1,color='#627087');ax.set_xlim(-16,6);ax.set_ylim(5.6,-.6)
    ax.set_yticks(range(6),labels);ax.grid(axis='x',alpha=.2);ax.spines[['top','right','left']].set_visible(False)
    ax.set_xlabel('UAR change (percentage points)')
    # Per-class source resampling of channel contrast. No per-class test tuning.
    take=z['dataset'][:256]==d
    y=z['label'][:256][take]
    groups,g=np.unique(z['source'][:256][take],return_inverse=True)
    w=np.random.default_rng(492).multinomial(n,np.ones(n)/n,4000)
    clips=pd.read_csv(R/'shared_clip_effects.csv')
    for k in ['mask_text_loss','mask_audio_loss','mask_text_vs_audio_loss','mask_same matched-base']:
        rows=clips[(clips.dataset==d)&(clips.contrast==k)].set_index('sample_id').loc[z['ids'][:256][take]]
        delta=rows.delta_correct_pp.to_numpy()
        for c in [0,1]:
            msk=y==c
            draws=(w@np.bincount(g[msk],weights=delta[msk],minlength=n))/(w@np.bincount(g[msk],minlength=n))
            lo,hi=np.quantile(draws,[.025,.975])
            extras.append(dict(dataset=d,contrast=k,label=c,n=msk.sum(),delta=delta[msk].mean(),low=lo,high=hi))
    lines+=['']
pd.DataFrame(extras).to_csv(R/'shared_class.csv',index=False)
fig.suptitle('Effects under facial occlusion · higher favors the changed condition',fontsize=13)
fig.tight_layout();fig.savefig(root/'figures/shared.png',dpi=180,bbox_inches='tight')
lines+=['## Interpretation','',
'On MELD, replacing only the transcript cost 9.29 more UAR points than changing only the acoustic features [3.10, 15.28]. The corresponding estimate on MOSEI was 3.47 [−0.83, 7.99]. The noise realization itself had an uncertain effect on both corpora. These comparisons cannot establish equivalence.','',
'Excluding clips that reached the duration cap left matched minus crossed training at −0.15 on MOSEI and −0.12 on MELD. On all 3,126 archive test clips, matched minus base clean UAR changed by −0.03 on MOSEI and +0.03 on MELD. The matched schedule has no demonstrated advantage. Only about 4% of training clips received new waveforms. Larger exposure and other noise types remain open questions.','',
'## Did sentiment ranking improve?','',
'Compared with paired training, matched training increased negative recall by 5.04 points on MOSEI and 6.66 on MELD while decreasing positive recall by 2.45 and 8.33 points. Predicted positive frequency fell by 3.22 points [−4.75, −1.94] and 7.26 points [−9.15, −5.45]. ROC AUC changed by +0.01 [−0.66, +0.70] and +0.33 [−0.87, +1.55]. These data are consistent with a shift toward negative predictions. The intervals still allow modest changes in ranking. [AUC and prediction rates](shared_rank_effects.csv).','',
'Prior work already studied [noisy speech and text with one modality held clean](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2023.1039261/full). The more specific comparison here fixes both channel marginals and changes their pairing. It provides a control for future methods.','',
'[Protocol](../experiments/shared_protocol.md) · [Metrics](shared_metrics.csv) · [Contrasts](shared_effects.csv) · [Class diagnostics](shared_class.csv) · [Sensitivity](shared_sensitivity.csv) · [Waveform audit](shared_audit.csv) · [Reproduce](submission_reproducibility.md)']
(R/'shared.md').write_text('\n'.join(lines)+'\n')
